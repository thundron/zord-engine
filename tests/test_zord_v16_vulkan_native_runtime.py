"""Tiny end-to-end Vulkan and Metal parity tests. No full checkpoints or EXL3 quantization."""
from __future__ import annotations

import builtins
from contextlib import ExitStack
from dataclasses import replace
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from zord_engine import VulkanBackend
from zord_engine.vulkan_runtime import (
    VulkanDeepSeekRuntime, VulkanQwen4Runtime,
    build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4,
)


def _without_mlx(code, *args):
    blocked = "import sys\nsys.modules['mlx'] = None\nsys.modules['mlx_lm'] = None\n"
    result = subprocess.run(
        [sys.executable, "-c", blocked + textwrap.dedent(code), *map(str, args)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    if not backend.is_available():
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(backend.unavailable_reason)
        pytest.skip(backend.unavailable_reason)
    return backend


def test_native_imports_and_cli_without_mlx():
    _without_mlx("""
        import zord_engine
        import zord_engine.bench
        import zord_engine.cli
        import zord_engine.server
        import zord_engine.vulkan_runtime as native
        assert zord_engine.__version__ == '1.20.0'
        assert zord_engine.VulkanQwen4Runtime is native.VulkanQwen4Runtime
        assert zord_engine.VulkanDeepSeekRuntime is native.VulkanDeepSeekRuntime
        zord_engine.cli.main(['info'])
        assert sys.modules['mlx'] is None
        assert not any(name.startswith('mlx.') for name in sys.modules)
    """)


def test_native_missing_library_is_reported_without_mlx(tmp_path):
    output = _without_mlx("""
        import os
        from zord_engine import cli
        os.environ['ZORD_VK_LIBRARY'] = sys.argv[1]
        cli.main(['info', '--vulkan-probe'])
        try:
            cli.main(['bench', '--synthetic', '--backend', 'vulkan-native'])
        except SystemExit as exc:
            assert 'vulkan-native unavailable:' in str(exc)
        else:
            raise AssertionError('bench should report the missing library')
    """, tmp_path / "missing")
    assert "Vulkan probe: skipped" in output


def test_native_device_info_and_probe(vk):
    info = vk.device_info()
    assert info["backend"] == "vulkan"
    assert info["device_name"]
    assert info["vendor_id"] > 0
    assert info["max_shared_memory_bytes"] >= 16 * 1024
    assert info["device_local_bytes"] > 0
    assert info["max_workgroup_size"][0] >= 64
    assert info["max_workgroup_invocations"] >= 64
    assert tuple(map(int, info["api_version"].split("."))) >= (1, 1)
    output = _without_mlx("""
        import runpy
        sys.argv = ['zord_engine.cli', 'info', '--vulkan-probe']
        runpy.run_module('zord_engine.cli', run_name='__main__')
    """)
    assert info["device_name"] in output
    assert "gemv_bf16: ok" in output and "rmsnorm: ok" in output
    assert "ms" in output and "GB/s effective" in output


@pytest.mark.parametrize("selector", ["--synthetic", "--synthetic-deepseek"])
def test_native_benchmark_command_without_mlx(vk, selector):
    output = _without_mlx("""
        import runpy
        sys.argv = ['zord_engine.bench', sys.argv[1], '--backend', 'vulkan-native',
                    '--format', 'json', '--prompt-tokens', '2', '--decode-tokens', '2', '--warmup', '0']
        runpy.run_module('zord_engine.bench', run_name='__main__')
    """, selector)
    data = json.loads(output)
    assert data["backend"] == "vulkan-native"
    assert data["prefill_tok_per_sec"] > 0 and data["decode_tok_per_sec"] > 0
    assert data["kv_compressed_bytes"] > 0
    assert 0 < data["peak_rss_mb"] < 250


@pytest.mark.parametrize("selector", ["--synthetic", "--synthetic-deepseek"])
def test_native_server_chat_without_mlx(vk, selector):
    _without_mlx("""
        import json
        from urllib.request import Request, urlopen
        from zord_engine import server

        def check_chat(self):
            host, port = self.start_background()
            try:
                url = f'http://{host}:{port}/v1/chat/completions'
                data = json.dumps({'messages': [{'role': 'user', 'content': 'Hi'}],
                                   'max_tokens': 2, 'temperature': 0}).encode()
                for _ in range(2):
                    with urlopen(Request(url, data=data, headers={'Content-Type': 'application/json'}),
                                 timeout=10) as response:
                        result = json.load(response)
                    assert result['choices'][0]['message']['role'] == 'assistant'
                    assert 0 < result['usage']['completion_tokens'] <= 2
                assert self.prefix_cache.hits == 1
                assert self.runtime.get_metrics()['backend'] == 'vulkan-native'
            finally:
                self.stop()

        server.ZordServer.serve_forever = check_chat
        server.main([sys.argv[1], '--backend', 'vulkan-native', '--port', '0', '--prefix-cache-size', '2'])
        assert sys.modules['mlx'] is None
    """, selector)


def test_native_ple_zig_decoder_without_mlx(tmp_path):
    from zord_engine.zig_io_backend import get_zig_io_backend

    if get_zig_io_backend() is None:
        pytest.skip("requires libzord_io")
    _without_mlx("""
        import numpy as np
        from zord_engine._vulkan_common import PLETable

        rows = np.random.default_rng(16).standard_normal((6, 128), dtype=np.float32)
        with PLETable.pack_array(sys.argv[1], rows, backend='zig') as table:
            ids = np.array([[1, 0], [1, 5]])
            actual = table.gather(ids)
            expected = table.decode_rows(ids, backend='numpy')
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(actual[0, 0], actual[1, 0])
    """, tmp_path / "rows.hple")


@pytest.fixture(scope="module")
def mx():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal reference unavailable")
    return mx


def _compare_outputs(metal, vulkan, limit, prompt=(13, 43, 117, 6, 9), steps=3):
    mstate, vstate = metal.new_state(), vulkan.new_state()
    want, got = metal.prefill(prompt, mstate), vulkan.prefill(prompt, vstate)
    error = 0.0
    for step in range(steps + 1):
        assert got.dtype == np.float32 and got.shape == (vulkan.cfg.vocab_size,)
        error = max(error, float(np.max(np.abs(want - got))))
        assert error < limit, f"step {step}: max_abs_diff {error:.8g} >= {limit:.8g}"
        token = int(np.argmax(want))
        assert int(np.argmax(got)) == token
        if step < steps:
            want, got = metal.decode_token(token, mstate), vulkan.decode_token(token, vstate)
    assert vstate.position == mstate.seq_len == len(prompt) + steps
    assert vstate.token_history == mstate.token_history
    return error


@pytest.mark.parametrize("dtype,limit", [("float32", 5e-4), ("bfloat16", 2e-3)])
def test_live_converted_dense_gdn_qsa_and_ple(vk, mx, tmp_path, monkeypatch, dtype, limit):
    from zord_engine.qwen4_runtime import build_synthetic_qwen4

    with ExitStack() as cleanup:
        metal = build_synthetic_qwen4(tmp_path, dtype=getattr(mx, dtype), use_tiered_moe=False,
                                     use_hayate_ple=False, kv_hayate=None)
        cleanup.callback(metal.close)
        load = builtins.__import__

        def no_mlx_import(name, *args, **kwargs):
            if name == "mlx" or name.startswith("mlx."):
                pytest.fail(f"Native weight conversion or inference tried to import {name}")
            return load(name, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(builtins, "__import__", no_mlx_import)
            vulkan = VulkanQwen4Runtime.from_qwen4_weights(metal.weights, backend=vk)
            cleanup.callback(vulkan.close)
            assert np.isfinite(vulkan.prefill([5], vulkan.new_state())).all()
        # A normal prefill followed by three independently greedy decode steps.
        _compare_outputs(metal, vulkan, limit)


@pytest.mark.parametrize("bits", [6, 8])
@pytest.mark.parametrize("dtype,limit", [("float32", 5e-4), ("bfloat16", 2e-3)])
def test_live_hero_and_affine_dense(vk, mx, monkeypatch, tmp_path, bits, dtype, limit):
    from zord_engine.hadamard_gptq_moe import QuantizedLinear
    from zord_engine.qwen4_runtime import build_synthetic_qwen4

    with ExitStack() as cleanup:
        metal = build_synthetic_qwen4(tmp_path, dtype=getattr(mx, dtype), use_hadamard_moe=True,
                                     use_hayate_ple=False, kv_hayate=None)
        cleanup.callback(metal.close)
        w = metal.weights
        # Packed embedding lookup plus Vulkan QMM; Q6 includes codes spanning word boundaries.
        w.embed_tokens = QuantizedLinear.from_dense(w.embed_tokens, bits=bits)
        w.lm_head = QuantizedLinear.from_dense(w.lm_head, bits=bits)
        w.layers[0].gdn.w_qkv = QuantizedLinear.from_dense(w.layers[0].gdn.w_qkv, bits=bits)
        w.layers[1].qsa.w_q = QuantizedLinear.from_dense(w.layers[1].qsa.w_q, bits=bits)
        native_calls = []
        affine = vk.qmm_dense_affine_resident

        def track(x, *args, **kwargs):
            assert isinstance(x, np.ndarray) and all(isinstance(h, int) for h in args)
            native_calls.append(kwargs["bits"])
            return affine(x, *args, **kwargs)

        monkeypatch.setattr(vk, "qmm_dense_affine_resident", track)
        vulkan = VulkanQwen4Runtime.from_qwen4_weights(w, backend=vk)
        cleanup.callback(vulkan.close)
        _compare_outputs(metal, vulkan, limit)
        assert native_calls.count(bits) >= 3
        assert set(native_calls) <= {2, 3, 4, bits}  # low-bit HERO experts can also be resident


@pytest.mark.parametrize("dtype,limit", [("float32", 5e-4), ("bfloat16", 2e-3)])
def test_live_exl3_routed_pairs(vk, mx, monkeypatch, dtype, limit):
    pytest.importorskip("exl3_mlx.linear")
    from zord_engine.deepseek_loader import EXL3LinearAdapter, EXL3MoEBank
    from zord_engine.qwen4_runtime import (HyperConnectionWeights, QSAWeights, Qwen4Config,
                                          Qwen4LayerWeights, Qwen4ModelWeights, Qwen4Runtime)

    rng = np.random.default_rng(42)
    cfg = Qwen4Config(model_name="tiny-exl3-qwen4", vocab_size=128, hidden_size=128,
                      hc_count=4, hc_lowrank=8, num_hidden_layers=1, layer_types=["full_attention"],
                      num_attention_heads=2, num_key_value_heads=1, head_dim=64, num_experts=3,
                      num_experts_per_tok=2, moe_intermediate_size=128, shared_expert_intermediate_size=64,
                      eos_token_id=127, ple_layer_index=None)

    def w(shape, scale=0.035):
        return mx.array(rng.standard_normal(shape, dtype=np.float32) * scale).astype(getattr(mx, dtype))

    def hc(inject=True):
        return HyperConnectionWeights(w((512,), 0.02), w((8, 512)), w((512, 8)), w((4, 512)) if inject else None)

    def exl3(k, n, rate, bias=False):
        trellis = mx.array(rng.integers(0, 65536, (k // 16, n // 16, int(16 * rate)), dtype=np.uint16))
        return EXL3LinearAdapter(trellis, 1 + w((k,)), 1 + w((n,)), out_scales=0.05 + w((n,), 0.002),
                                 bias=w((n,), 0.002) if bias else None)

    bank = EXL3MoEBank(3, 128, intermediate_size=128, experts={
        e: (exl3(128, 256, rate), exl3(128, 128, 2.5)) for e, rate in enumerate((1.5, 2, 3))
    })
    layer = Qwen4LayerWeights(0, "full_attention", hc(), hc(), w((3, 128)), w((64, 128)), w((64, 128)),
                              w((128, 64)), w((1, 128)), moe_bank=bank,
                              qsa=QSAWeights(w((256, 128)), w((64, 128)), w((64, 128)), w((128, 128)),
                                             w((64,), 0.02), w((64,), 0.02)))
    weights = Qwen4ModelWeights(cfg, w((128, 128), 0.1), [layer], hc(False), exl3(128, 128, 4, bias=True),
                                getattr(mx, dtype))
    calls = []
    fn = vk.exl3_mul1_qmm_resident

    def track(x, *args, **kwargs):
        assert isinstance(x, np.ndarray) and isinstance(args[0], int)
        calls.append(kwargs["N"])
        return fn(x, *args, **kwargs)

    monkeypatch.setattr(vk, "exl3_mul1_qmm_resident", track)
    with ExitStack() as cleanup:
        metal = Qwen4Runtime(weights, kv_hayate=None, enable_prefetch=False)
        cleanup.callback(metal.close)
        vulkan = VulkanQwen4Runtime.from_qwen4_weights(weights, backend=vk)
        cleanup.callback(vulkan.close)
        _compare_outputs(metal, vulkan, limit, prompt=(4, 13, 31), steps=2)
        assert 256 in calls  # fused expert gate/up dispatch, not just the head


def test_live_mrope_fork_and_kv_truncation(vk, mx, tmp_path, monkeypatch):
    from zord_engine.qwen4_runtime import build_synthetic_qwen4

    with ExitStack() as cleanup:
        metal = build_synthetic_qwen4(tmp_path, use_tiered_moe=False, use_hayate_ple=False, kv_hayate=None)
        cleanup.callback(metal.close)
        vulkan = VulkanQwen4Runtime.from_qwen4_weights(metal.weights, backend=vk)
        cleanup.callback(vulkan.close)
        pos = np.array([[0, 1, 1, 3], [0, 1, 2, 3], [0, 1, 4, 3]], dtype=np.int64)
        mstate, vstate = metal.new_state(), vulkan.new_state()
        tokens = [7, 9, 0, 43]  # EOS resets PLE hashing; physical KV and rotary positions diverge.
        want = np.asarray(metal.step(tokens, mstate, position_ids=pos))
        got = vulkan.step(tokens, vstate, position_ids=pos)
        np.testing.assert_allclose(got, want, atol=4e-5, rtol=0)
        assert vstate.rope_delta == mstate.rope_delta == 1

        clone = vstate.fork()
        np.testing.assert_allclose(vulkan.decode_token(12, clone), metal.decode_token(12, mstate), atol=4e-5, rtol=0)
        assert clone.position == 5 and vstate.position == 4
        cache = vstate.kv_caches[1]
        key, value = (a.copy() for a in cache.active())
        cache.truncate(2)
        np.testing.assert_array_equal(cache.active()[0], key[:, :2])
        np.testing.assert_array_equal(cache.active()[1], value[:, :2])
        seen = []
        sdpa = vk.sdpa_decode

        def record(q, k, v, **kwargs):
            seen.append(k.shape[1])
            return sdpa(q, k, v, **kwargs)

        from zord_engine.vulkan_backend import VulkanBatch

        batch_sdpa = VulkanBatch.sdpa_decode

        def record_batch(rec, q, k, v, out, batch, heads, kv_heads, seq_len, *args, **kwargs):
            seen.append(seq_len)
            return batch_sdpa(rec, q, k, v, out, batch, heads, kv_heads, seq_len, *args, **kwargs)

        monkeypatch.setattr(vk, "sdpa_decode", record)
        monkeypatch.setattr(VulkanBatch, "sdpa_decode", record_batch)
        vulkan.decode_token(12, vstate)
        assert seen == [3]
        assert cache.seq_len == 3 and clone.kv_caches[1].seq_len == 5
        assert vstate.position == clone.position == 5  # truncation changes KV, not rotary position


def test_synthetic_zig_ple_runs_without_metal(vk, tmp_path):
    from zord_engine.zig_io_backend import get_zig_io_backend

    if get_zig_io_backend() is None:
        pytest.skip("Zig I/O library unavailable")
    runtime = build_synthetic_vulkan_qwen4(tmp_path, use_hayate_ple=True, backend=vk)
    try:
        state = runtime.new_state()
        logits = runtime.prefill([5, 0, 31], state)
        assert np.isfinite(logits).all() and logits.shape == (runtime.cfg.vocab_size,)
        assert set(state.ple_conv_states) == {1}
        assert len(list(tmp_path.glob("*.hple"))) == 1
    finally:
        runtime.close()
        runtime.close()


@pytest.mark.parametrize("mode,dtype,dense_qmm", [
    ("dense", "float32", True), ("dense", "bfloat16", False),
    ("exl3", "float32", False), ("exl3", "bfloat16", False),
])
def test_converted_deepseek_logits_and_greedy_tokens(vk, tmp_path, monkeypatch, mode, dtype, dense_qmm):
    mx = pytest.importorskip("mlx.core")
    from zord_engine.deepseek_loader import EXL3_MLX_AVAILABLE
    from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4
    from zord_engine.hadamard_gptq_moe import QuantizedLinear

    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    if mode == "exl3" and not EXL3_MLX_AVAILABLE:
        pytest.skip("EXL3 Metal adapter unavailable")
    metal = build_synthetic_deepseek_v4(
        tmp_path, dtype=getattr(mx, dtype), moe_backend=mode, backend="metal", mla_quant=(None, None),
    )
    if dense_qmm:
        metal.weights.lm_head = QuantizedLinear.from_dense(metal.weights.lm_head, bits=6, group_size=32)
    native = None
    try:
        original_import = builtins.__import__

        def no_mlx_import(name, *args, **kwargs):
            assert name.split(".")[0] not in {"mlx", "mlx_lm", "exl3_mlx"}, name
            return original_import(name, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(builtins, "__import__", no_mlx_import)
            native = VulkanDeepSeekRuntime.from_deepseek_weights(metal.weights, backend=vk)
        state = native.new_state()
        gold_state = metal.new_state()
        prompt = [4, 17, 0, 5, 23, 33]  # EOS in history exercises the Engram segment reset.
        got = native.prefill(prompt, state)
        want = metal.prefill(prompt, gold_state)
        for _ in range(4):
            got, want = np.asarray(got).reshape(-1), np.asarray(want).reshape(-1)
            assert got.shape == want.shape == (native.vocab_size,)
            err = float(np.max(np.abs(got - want)))
            assert err < 2e-3, f"{mode}/{dtype} maximum absolute logit error: {err:.7g}"
            token = int(np.argmax(got))
            assert token == int(np.argmax(want))
            got = native.decode_token(token, state)
            want = metal.decode_token(token, gold_state)
        assert state.token_history == gold_state.token_history
        for cache in state.mla_caches.values():
            assert cache.latent.shape == (state.position, native.cfg.kv_lora_rank)
            assert cache.rope.shape == (state.position, native.cfg.qk_rope_head_dim)
        metrics = native.get_metrics()["kv_cache"]
        assert metrics["compressed_bytes"] == state.kv_nbytes > 0
        assert metrics["compression_ratio"] > 1
    finally:
        if native is not None:
            native.close()
        metal.close()


def test_deepseek_fork_and_limit(vk):
    runtime = build_synthetic_vulkan_deepseek(backend=vk, moe_backend="dense", num_layers=1,
                                              num_experts=4, top_k=2, max_seq_len=4)
    try:
        state = runtime.new_state()
        runtime.prefill([5, 7, 0], state)
        fork = state.fork()
        assert state.position == fork.position == 3
        assert not np.shares_memory(state.last_logits, fork.last_logits)
        for i, cache in state.mla_caches.items():
            assert not np.shares_memory(cache.latent, fork.mla_caches[i].latent)
        for i, window in state.engram_conv_states.items():
            assert not np.shares_memory(window, fork.engram_conv_states[i])
        first = runtime.decode_token(23, fork)
        np.testing.assert_array_equal(first, runtime.decode_token(23, state))
        with pytest.raises(ValueError, match="max_seq_len"):
            runtime.decode_token(11, state)
        assert state.position == 4
        assert state.token_history == [5, 7, 0, 23]
    finally:
        runtime.close()
    runtime.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        runtime.decode_token(11, state)


@pytest.mark.parametrize("routing_func,normalize,expected_ids", [
    ("sigmoid", True, [0, 3]), ("softmax", False, [2, 1]),
])
def test_deepseek_router_bias_changes_selection_not_weights(vk, routing_func, normalize, expected_ids):
    logits = np.array([-1, 0, 1, -2], dtype=np.float32)
    observed = []

    def experts(_backend, h, ids, weights):
        observed.append((ids.copy(), weights.copy()))
        return np.zeros_like(h)

    with build_synthetic_vulkan_deepseek(backend=vk, moe_backend="dense", num_layers=1,
                                         num_experts=4, top_k=2, engram=False) as base:
        cfg = replace(base.cfg, routing_func=routing_func, norm_topk_prob=normalize)
        layer, = base.weights.layers
        layer = replace(layer, router=lambda *_: logits, experts=experts,
                        router_bias=np.array([2, 0, 0, 1], dtype=np.float32))
        with VulkanDeepSeekRuntime(replace(base.weights, config=cfg, layers=(layer,)), backend=vk) as runtime:
            runtime.prefill([5], runtime.new_state())
    [(ids, weights)] = observed
    np.testing.assert_array_equal(ids, expected_ids)
    if routing_func == "sigmoid":
        scores = 1 / (1 + np.exp(-logits))
    else:
        scores = np.exp(logits)
        scores /= scores.sum()
    expected_weights = scores[expected_ids]
    if normalize:
        expected_weights /= expected_weights.sum()
    np.testing.assert_allclose(weights, expected_weights, rtol=2e-6)


def test_deepseek_exl3_without_mlx_imports(vk):
    # Block imports rather than checking only sys.modules: even a swallowed
    # optional MLX import from the inference path should fail the test.
    script = """
import importlib.abc
import numpy as np
import sys

class DenyMLX(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('mlx', 'mlx_lm', 'exl3_mlx'):
            raise AssertionError('MLX import on native path: ' + fullname)

sys.meta_path.insert(0, DenyMLX())
from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek
runtime = build_synthetic_vulkan_deepseek(num_layers=1, num_experts=3, top_k=2)
try:
    state = runtime.new_state()
    got = runtime.prefill([2, 4], state)
    assert np.asarray(got).dtype == np.float32
    token = int(np.argmax(got))
    assert np.isfinite(runtime.decode_token(token, state)).all()
    assert state.token_history == [2, 4, token]
finally:
    runtime.close()
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
