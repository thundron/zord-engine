"""Tiny synthetic tests for v1.2; no checkpoints or long GPU runs."""
from __future__ import annotations

import json
import os
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from zord_engine import (
    BaseDrafter,
    CascadeDrafter,
    DeepSeekDSparkDrafter,
    PromptLookupDrafter,
    QuantizedLinear,
    SpeculativeDecoder,
    VulkanBackend,
    build_synthetic_deepseek_dspark,
    build_synthetic_deepseek_v4,
    build_synthetic_qwen4,
    fused_gdn_decode_step_metal,
    fuse_linear_projections,
)
from zord_engine.bench import build_bench_parser, run_benchmark
from zord_engine.qwen4_runtime import _proj, _sample_next_mx
from zord_engine.server import _make_speculative_decoder, build_arg_parser


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32, mx.float16])
@pytest.mark.parametrize("bits", [None, 6, 8])
def test_fused_projection_matches_rows(dtype, bits):
    rng = np.random.default_rng(42)
    widths = (23, 29, 17)
    weights = [mx.array(rng.normal(0, .1, (n, 64)).astype(np.float32)).astype(dtype) for n in widths]
    if bits:
        weights = [QuantizedLinear.from_dense(w, bits=bits) for w in weights]
    fused, sizes = fuse_linear_projections(weights)
    assert sizes == widths and not isinstance(fused, list)
    for s_new in (1, 3):
        x = mx.array(rng.normal(0, .2, (1, s_new, 64)).astype(np.float32)).astype(dtype)
        expected = mx.concatenate([_proj(x, w) for w in weights], axis=-1)
        actual = _proj(x, fused)
        assert mx.max(mx.abs(actual - expected)).item() < (1e-5 if dtype == mx.float32 else 1e-3)


def test_projection_incompatible_groups_are_unchanged():
    w = mx.ones((4, 64))
    q6 = QuantizedLinear.from_dense(w, bits=6)
    q8 = QuantizedLinear.from_dense(w, bits=8)
    for weights in ([w, q6], [q6, q8], [w, mx.ones((9, 128))],
                    [q8, QuantizedLinear.from_dense(w, bits=8, group_size=32)]):
        packed, _ = fuse_linear_projections(weights)
        assert packed is weights


def _reference_gdn(args, state):
    q, k, v, a, b, alog, dt_bias = args
    q, k = normalize_qk(q, k, inv_scale=q.shape[-1] ** -.5, eps=1e-6)
    return gated_delta_update(q, k, v, a, b, alog, dt_bias, state=state, use_kernel=False)


def _gdn_inputs(dtype, dk):
    rng = np.random.default_rng(439)

    def w(shape):
        return mx.array(rng.normal(0, .4, shape).astype(np.float32)).astype(dtype)

    args = (w((2, 1, 2, dk)), w((2, 1, 2, dk)), w((2, 1, 6, 9)),
            w((2, 1, 6)), w((2, 1, 6)), w((6,)), w((6,)))
    return args, w((2, 6, 9, dk)).astype(mx.float32)


def _assert_gdn(actual, expected):
    for got, want in zip(actual, expected):
        err = mx.max(mx.abs(mx.array(got).astype(mx.float32) - want.astype(mx.float32))).item()
        assert err < 5e-4


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("dk", [17, 128])
def test_gdn_metal_matches_reference(dtype, dk):
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    with mx.stream(mx.gpu):
        args, state = _gdn_inputs(dtype, dk)
        actual = fused_gdn_decode_step_metal(*args, state)
        expected = _reference_gdn(args, state)
        _assert_gdn(actual, expected)
        _assert_gdn(fused_gdn_decode_step_metal(*args, actual[1]), _reference_gdn(args, expected[1]))


@pytest.fixture
def vk():
    backend = VulkanBackend()
    if not backend.is_available():
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(backend.unavailable_reason)
        pytest.skip(backend.unavailable_reason)
    return backend


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_gdn_vulkan_matches_reference_and_chains(vk, dtype):
    args, state = _gdn_inputs(dtype, 67)
    original = np.asarray(state).copy()
    actual = vk.gdn_decode_step(*args, state)
    expected = _reference_gdn(args, state)
    _assert_gdn(actual, expected)
    _assert_gdn(vk.gdn_decode_step(*args, actual[1]), _reference_gdn(args, expected[1]))
    _assert_gdn(vk.gdn_decode_step(*args), _reference_gdn(args, None))
    np.testing.assert_array_equal(np.asarray(state), original)
    with pytest.raises(ValueError, match="matching shape"):
        vk.gdn_decode_step(args[0], args[1][..., :-1], *args[2:])


def _legacy_greedy(rt, prompt, n):
    st = rt.new_state()
    logits = rt.prefill(prompt, st)
    out = []
    for _ in range(n):
        tok = int(np.argmax(logits))
        out.append(tok)
        if tok == rt.eos_token_id:
            break
        logits = rt.decode_token(tok, st)
    return out


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_qwen_fused_vs_unfused_greedy_and_mixed_prefill(tmp_path, dtype):
    rt = build_synthetic_qwen4(tmp_path, dtype=dtype, use_tiered_moe=False, kv_hayate=None)
    try:
        rt.cfg.eos_token_id = -1
        prompts = [[3, 5, 7, 11], [13], [14, 33, 99]]
        fused = [_legacy_greedy(rt, p, 6) for p in prompts]
        rt._fuse_projections = rt.use_gdn_kernel = False
        assert fused == [_legacy_greedy(rt, p, 6) for p in prompts]
    finally:
        rt.close()


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_vulkan_qwen_greedy_same_as_reference(vk, tmp_path, dtype):
    rt = build_synthetic_qwen4(tmp_path, dtype=dtype, use_tiered_moe=False, kv_hayate=None)
    try:
        baseline = _legacy_greedy(rt, [9, 31, 234, 19], 6)
        rt._vulkan = vk
        assert _legacy_greedy(rt, [9, 31, 234, 19], 6) == baseline
    finally:
        rt.close()


@pytest.fixture(params=["qwen", "deepseek"])
def runtime(request, tmp_path):
    if request.param == "qwen":
        rt = build_synthetic_qwen4(tmp_path, use_tiered_moe=False, kv_hayate=None)
    else:
        rt = build_synthetic_deepseek_v4(tmp_path, moe_backend="dense", mla_quant=(None, None))
    rt.cfg.eos_token_id = -1  # exercise every planned decode step
    try:
        yield rt
    finally:
        rt.close()


@pytest.mark.parametrize("with_host_table,bundle", [(True, False), (False, False), (True, True)])
def test_gpu_generation_matches_legacy_and_queues_next(runtime, with_host_table, bundle, monkeypatch):
    rt = runtime
    monkeypatch.setattr(rt, "_queue_host_embeddings", bundle)
    if not with_host_table:
        for layer in rt.weights.layers:
            for name in ("ple", "engram"):
                table = getattr(layer, name, None)
                if table is not None:
                    if hasattr(table.table, "close"):
                        table.table.close()
                    setattr(layer, name, None)
    prompt = [4, 12, 35, 67]
    n = 6
    expected = _legacy_greedy(rt, prompt, n)
    events = []
    orig_step, orig_async, orig_item = rt.step, mx.async_eval, mx.array.item

    def record_step(ids, *args, **kwargs):
        if isinstance(ids, mx.array):
            events.append("device")
        elif np.asarray(ids).size == 1:
            events.append("host")
        return orig_step(ids, *args, **kwargs)

    def record_async(*args):
        events.append("submit_pair" if len(args) == 2 else "submit")
        return orig_async(*args)

    def record_item(x):
        if x.ndim == 0 and x.dtype == mx.int32:
            events.append("read")
        return orig_item(x)

    def reject_cpu_decode(*args, **kwargs):
        pytest.fail("GPU generation must not use the legacy logits download")

    monkeypatch.setattr(rt, "step", record_step)
    monkeypatch.setattr(rt, "decode_token", reject_cpu_decode)
    monkeypatch.setattr(mx, "async_eval", record_async)
    monkeypatch.setattr(mx.array, "item", record_item)
    gen = rt.generate(prompt, max_new_tokens=n)
    first = next(gen)
    if not with_host_table:
        assert events[:4] == ["submit", "device", "submit", "read"]
    elif rt._queue_host_embeddings:
        assert events[:4] == ["submit_pair", "read", "host", "submit_pair"]
    else:
        assert events[:4] == ["submit", "submit", "read", "host"]
    assert [first, *gen] == expected
    assert events.count("host" if with_host_table else "device") == n - 1
    assert run_benchmark(rt, prompt_tokens=4, decode_tokens=3)["decode_tok_per_sec"] > 0


def test_device_sample_greedy_ties_and_top_p():
    logits = mx.array([1.0, 3.0, 3.0, 2.0])
    greedy = _sample_next_mx(logits)
    assert greedy.shape == () and greedy.dtype == mx.int32 and greedy.item() == 1
    for seed in range(3):
        assert _sample_next_mx(mx.array([1.0, 2.0, 4.0]), temperature=.7, top_p=.01,
                               key=mx.random.key(seed)).item() == 2


def test_cascade_uses_real_lookup_and_neural_fallback(runtime):
    rt = runtime
    # Guaranteed lookup misses at first, then matching zero n-grams appear.
    rt.weights.lm_head = mx.zeros_like(rt.weights.lm_head)
    spec = _make_speculative_decoder(rt, "cascade", num_tokens=2, synthetic=True)
    assert isinstance(spec.drafter, CascadeDrafter)
    prompt = [32, 33, 34]
    assert list(spec.generate(prompt, max_new_tokens=8)) == _legacy_greedy(rt, prompt, 8)
    assert spec.stats.primary_hits > 0 and spec.stats.fallback_calls > 0
    assert spec.stats.accepted > 0 and spec.stats.drafted >= spec.stats.accepted
    assert spec.stats.tokens_emitted == 8
    assert rt.get_metrics()["speculative"]["speculative_accepted"] >= spec.stats.accepted


def test_adaptive_depth_is_request_local_and_does_not_consume_rejected_token():
    class Target:
        eos_token_id = 63
        consumed = None

        def logits(self, tok):
            return np.eye(64, dtype=np.float32)[tok]

        def prefill_with_prefix_cache(self, prompt, **_):
            self.consumed = []
            return SimpleNamespace(), self.logits(1), 0

        def decode_token(self, tok, state):
            self.consumed.append(tok)
            return self.logits(tok + 1)

    class OracleThenWrong(BaseDrafter):
        def reset(self):
            self.depths = []

        def draft(self, history_ids, *, last_token, last_hidden, k):
            self.depths.append(k)
            return list(range(last_token + 1, last_token + k + 1)) if len(self.depths) <= 2 else [60] * k

    target, drafter = Target(), OracleThenWrong()
    spec = SpeculativeDecoder(target, drafter, num_speculative_tokens=3)
    for _ in range(2):
        assert list(spec.generate([20], max_new_tokens=18)) == list(range(1, 19))
        assert drafter.depths[:4] == [3, 3, 4, 2]
        assert spec.stats.initial_k == 3 and spec.stats.final_k == 2
        assert spec.stats.accepted == 6 and spec.stats.tokens_emitted == 18
        assert target.consumed == list(range(1, 18))


def test_cli_accepts_cascade_and_deterministic_depth():
    for parser in (build_bench_parser(), build_arg_parser()):
        args = parser.parse_args(["--synthetic", "--speculative", "cascade", "--no-adaptive-k"])
        assert args.speculative == "cascade" and not args.adaptive_k


def test_prepared_dspark_bundle_wires_into_cascade(tmp_path):
    rt = build_synthetic_deepseek_v4(tmp_path / "target", moe_backend="dense")
    try:
        src = build_synthetic_deepseek_dspark(rt)
        w = src.weights
        data = {f.name: getattr(w, f.name) for f in fields(w) if f.name not in ("layers", "confidence_proj")}
        for i, layer in enumerate(w.layers):
            p = f"layers.{i}"
            for f in fields(layer):
                value = getattr(layer, f.name)
                key = f"{p}.{f.name}"
                if f.name == "experts":
                    data[f"{key}.gate_up"] = value.gu.swapaxes(-1, -2)
                    data[f"{key}.down"] = value.down.swapaxes(-1, -2)
                elif f.name in ("attn_hc", "ffn_hc"):
                    data.update({f"{key}.{part.name}": getattr(value, part.name) for part in fields(value)})
                else:
                    data[key] = value
        path = tmp_path / "dspark.safetensors"
        opts = dict(num_layers=len(w.layers), noise_token_id=src.noise_token_id,
                    output_groups=src.output_groups, num_experts_per_tok=src.top_k, hc_sinkhorn_iters=2)
        mx.save_safetensors(str(path), data, metadata={"dspark_config": json.dumps(opts)})
        spec = _make_speculative_decoder(rt, "cascade", dspark_weights=str(path))
        assert isinstance(spec.drafter.fallback, DeepSeekDSparkDrafter)
        prompt = [29, 85, 15]
        assert list(spec.generate(prompt, max_new_tokens=5)) == _legacy_greedy(rt, prompt, 5)
        assert spec.stats.fallback_calls > 0
    finally:
        rt.close()
