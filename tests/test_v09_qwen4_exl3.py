"""Tiny real Qwen4 EXL3 shard/Metal/Vulkan tests, with no external checkpoint."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from zord_engine import VulkanBackend


STEM = "model.language_model"
HIDDEN = 128
PROMPT = [5, 17, 5, 29]


def _mlx():
    try:
        import mlx.core as mx
    except (ImportError, OSError) as exc:
        raise unittest.SkipTest("MLX is required for Qwen4 EXL3") from exc
    return mx


def _require_metal():
    mx = _mlx()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise unittest.SkipTest("real Metal/MLX reference unavailable")
    try:
        import exl3_mlx.linear  # noqa: F401
    except ImportError as exc:
        raise unittest.SkipTest("exl3_mlx unavailable; add the mlx-stq-trainer src to PYTHONPATH") from exc


def _fixture(root: Path, *, with_index: bool) -> Path:
    """Use the builder's exact names and real random EXL3 ring words at several rates."""
    from zord_engine.hayate import HayatePLETable
    from zord_engine.qwen4_runtime import total_ple_table_rows

    mx = _mlx()
    rng = np.random.default_rng(907)
    config = dict(
        vocab_size=128, hidden_size=HIDDEN, hc_count=2, hc_lowrank=16,
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=2,
        num_attention_heads=1, num_key_value_heads=1, head_dim=128, eos_token_id=127,
        num_experts=3, num_experts_per_tok=2, moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        ple_layer_ids=[2], ngram_size=2, heads_per_ngram=1, ngram_vocab_size_base=17,
        ple_conv_kernel_size=2,
    )
    (root / "config.json").write_text(json.dumps({"text_config": config}))
    (root / "quantization_config.json").write_text(json.dumps(dict(
        quant_method="exl3", codebook="mul1", model_name="tiny-qwen4-exl3",
    )))

    native, weight_map = {}, {}

    def w(key, shape, std=0.06):
        native[key] = mx.array(rng.normal(0, std, shape).astype(np.float32)).astype(mx.bfloat16)

    def hc(prefix, inject=True):
        w(f"{prefix}.hc_norm.weight", (2 * HIDDEN,), 0.02)
        w(f"{prefix}.input_mix_weight_down.weight", (16, 2 * HIDDEN))
        w(f"{prefix}.input_mix_weight_up.weight", (2 * HIDDEN, 16))
        if inject:
            w(f"{prefix}.block_inject_weight.weight", (2, 2 * HIDDEN))

    def pack(shard, prefix, in_dim, out_dim, bpw, *, uint=False, bias=False, out_scales=True):
        shape = (in_dim // 16, out_dim // 16, int(16 * bpw))
        words = rng.integers(0, 65536, shape, dtype=np.uint16)
        shard[f"{prefix}.trellis"] = mx.array(words if uint else words.view(np.int16))
        shard[f"{prefix}.suh"] = mx.array((rng.uniform(0.7, 1.3, in_dim) * rng.choice(
            [-1, 1], size=in_dim)).astype(np.float16))
        svh_scale = 1.0 if out_scales else 0.08
        shard[f"{prefix}.svh"] = mx.array((svh_scale * rng.uniform(0.7, 1.3, out_dim)).astype(np.float16))
        if out_scales:
            shard[f"{prefix}.out_scales"] = mx.array(rng.uniform(0.04, 0.12, out_dim).astype(np.float32))
        if bias:
            shard[f"{prefix}.bias"] = mx.array(rng.normal(0, 0.02, out_dim).astype(np.float32))

    def save(name, shard):
        mx.save_safetensors(str(root / name), shard)
        weight_map.update(dict.fromkeys(shard, name))

    w(f"{STEM}.embed_tokens.weight", (128, HIDDEN), 0.13)
    hc(f"{STEM}.hyper_connection_mixer", inject=False)
    head = {}
    pack(head, "lm_head", HIDDEN, 128, 5, uint=True, bias=True)
    save("dense-02.safetensors", head)

    for layer_idx in range(2):
        p = f"{STEM}.layers.{layer_idx}"
        hc(f"{p}.attn_hyper_connection")
        hc(f"{p}.mlp_hyper_connection")
        w(f"{p}.mlp.gate.weight", (3, HIDDEN), 0.13)
        w(f"{p}.mlp.shared_expert_gate.weight", (1, HIDDEN))
        dense = {}
        for name in ("gate", "up", "down"):
            pack(dense, f"{p}.mlp.shared_expert.{name}_proj", HIDDEN, 128, 3.5)

        if layer_idx == 0:
            a = f"{p}.linear_attn"
            for name, in_dim, out_dim in (("in_proj_qkv", HIDDEN, 384),
                                          ("in_proj_z", HIDDEN, 128), ("out_proj", 128, HIDDEN)):
                pack(dense, f"{a}.{name}", in_dim, out_dim, 4)
            w(f"{a}.in_proj_a.weight", (1, HIDDEN))
            w(f"{a}.in_proj_b.weight", (1, HIDDEN))
            w(f"{a}.conv1d.weight", (384, 1, 2), 0.11)
            w(f"{a}.dt_bias", (1,))
            w(f"{a}.A_log", (1,))
            w(f"{a}.norm.weight", (128,))
        else:
            a = f"{p}.self_attn"
            for name, out_dim in (("q", 256), ("k", 128), ("v", 128), ("o", HIDDEN)):
                pack(dense, f"{a}.{name}_proj", HIDDEN, out_dim, 5)
            w(f"{a}.q_norm.weight", (128,))
            w(f"{a}.k_norm.weight", (128,))
            t = f"{p}.ple"
            native[f"{t}.ple_embedding.layer_multipliers"] = mx.array([101, 311], dtype=mx.int64)
            w(f"{t}.key_proj.weight", (2 * HIDDEN, 128))
            w(f"{t}.value_proj.weight", (HIDDEN, 128))
            w(f"{t}.norm_key.weight", (2 * HIDDEN,))
            w(f"{t}.norm_query.weight", (2 * HIDDEN,))
            w(f"{t}.norm_conv.weight", (2 * HIDDEN,))
            w(f"{t}.conv1d.weight", (2 * HIDDEN, 1, 2))
        save(f"dense-{layer_idx:02d}.safetensors", dense)

        routed = {}
        for expert, bpw in enumerate((1.5, 2, 2.5)):
            e = f"layers.{layer_idx}.experts.{expert}"
            pack(routed, f"{e}.gate_up", HIDDEN, 256, bpw)
            pack(routed, f"{e}.down", 128, HIDDEN, (3, 2.5, 1.5)[expert], out_scales=(expert != 0))
        save(f"routed-{layer_idx:02d}.safetensors", routed)

    save("native.safetensors", native)
    if with_index:
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    ple_path = root / "ple.hple"
    HayatePLETable.pack_array(ple_path, rng.normal(0, 0.12, (total_ple_table_rows(config), 128)).astype(
        np.float32), backend="numpy").close()
    return ple_path


def _trace(rt):
    state = rt.new_state()
    logits = rt.prefill(PROMPT, state)
    all_logits, ids = [logits], []
    for _ in range(3):
        ids.append(int(np.argmax(logits)))
        logits = rt.decode_token(ids[-1], state)
        all_logits.append(logits)
    assert state.token_history == PROMPT + ids
    assert state.seq_len == len(state.token_history)
    assert set(state.ple_conv_states) == {1}
    assert set(state.gdn_recurrent_states) == {0}
    assert set(state.kv_caches) == {1}
    return ids, np.stack(all_logits)


class TestQwen4EXL3(unittest.TestCase):
    def test_live_metal_shards_moe_and_token_parity(self):
        _require_metal()
        from exl3_mlx.reference import effective
        from zord_engine.qwen4_loader import EXL3MoEBank, load_qwen4_exl3_runtime

        mx = _mlx()
        with ExitStack() as cleanup:
            root = Path(cleanup.enter_context(tempfile.TemporaryDirectory()))
            hple = _fixture(root, with_index=False)
            self.assertLess(sum(p.stat().st_size for p in root.iterdir()), 3_000_000)
            with self.assertRaisesRegex(ValueError, "ple_hple_path"):
                load_qwen4_exl3_runtime(root, backend="metal")
            rt = load_qwen4_exl3_runtime(root, ple_hple_path=hple, backend="metal")
            cleanup.callback(rt.close)
            self.assertEqual(rt.model_name, "tiny-qwen4-exl3")

            # NumPy oracle for bit order, Hadamards, scales and bias order; test
            # both a packed dense projection and fused mixed-rate routed experts.
            def oracle(shard, prefix, x):
                def field(key):
                    return shard[f"{prefix}.{key}"]

                w = effective(np.asarray(field("trellis")), np.asarray(field("suh")),
                              np.asarray(field("svh")), "mul1")
                y = np.asarray(x.astype(mx.float32)) @ w
                for suffix, op in (("out_scales", np.multiply), ("bias", np.add)):
                    if f"{prefix}.{suffix}" in shard:
                        y = op(y, np.asarray(field(suffix)))
                return y.astype(np.float32)

            x = mx.array(np.random.default_rng(908).normal(0, 0.5, (3, HIDDEN)).astype(np.float32))
            head = mx.load(str(root / "dense-02.safetensors"))
            np.testing.assert_allclose(rt.weights.lm_head(x), oracle(head, "lm_head", x), atol=2e-6)
            bank = rt.weights.layers[0].moe_bank
            self.assertIsInstance(bank, EXL3MoEBank)
            routed = mx.load(str(root / "routed-00.safetensors"))
            idx = np.array([[0, 2], [2, 1], [1, 0]], dtype=np.int32)
            weights = np.array([[0.7, 0.3], [0.2, 0.8], [0.4, 0.6]], dtype=np.float32)
            expected = np.zeros(x.shape, dtype=np.float32)
            for expert in range(3):
                rows, slots = np.where(idx == expert)
                p = f"layers.0.experts.{expert}"
                gate, up = np.split(oracle(routed, f"{p}.gate_up", x[mx.array(rows)]), 2, axis=-1)
                hidden = gate / (1 + np.exp(-gate)) * up
                expected[rows] += oracle(routed, f"{p}.down", mx.array(hidden)) * weights[rows, slots, None]
            np.testing.assert_allclose(bank.forward_moe(x, mx.array(idx), mx.array(weights)), expected, atol=2e-6)

            ids, logits = _trace(rt)
            self.assertTrue(np.all(np.isfinite(logits)))
            self.assertGreater(float(np.ptp(logits[0])), 0.1)
            state = rt.new_state()
            for tok in PROMPT:
                new_logits = rt.decode_token(tok, state)
            self.assertEqual(int(np.argmax(new_logits)), ids[0])
            np.testing.assert_allclose(new_logits, logits[0], atol=0.015)
            for i, tok in enumerate(ids):
                self.assertEqual(int(np.argmax(new_logits)), tok)
                new_logits = rt.decode_token(tok, state)
                np.testing.assert_allclose(new_logits, logits[i + 1], atol=0.015)

            rt.close()
            rt.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                bank.forward_moe(x, mx.array(idx), mx.array(weights))

    def test_live_vulkan_metal_greedy_token_parity(self):
        _require_metal()
        vk = VulkanBackend()
        if not vk.is_available():
            reason = vk.unavailable_reason or "unknown Vulkan initialization error"
            required = os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1"
            required |= bool(os.environ.get("ZORD_VK_LIBRARY") or os.environ.get("ZORD_VK_SPV_DIR"))
            if required or "Vulkan compute library not found:" not in reason:
                self.fail(reason)
            self.skipTest(reason)
        from zord_engine.qwen4_loader import load_qwen4_exl3_runtime
        from zord_engine.vulkan_backend import VulkanEXL3Linear

        mx = _mlx()
        x = mx.array(np.random.default_rng(909).normal(0, 0.5, (3, HIDDEN)).astype(np.float32))
        with ExitStack() as cleanup:
            root = Path(cleanup.enter_context(tempfile.TemporaryDirectory()))
            hple = _fixture(root, with_index=True)
            self.assertLess(sum(p.stat().st_size for p in root.iterdir()), 3_000_000)
            for backend in ("metal", "vulkan"):
                rt = load_qwen4_exl3_runtime(root, ple_hple_path=hple, backend=backend)
                cleanup.callback(rt.close)
                ids, logits = _trace(rt)
                head = rt.weights.lm_head
                if backend == "metal":
                    m_ids, m_logits = ids, logits
                    m_head = np.asarray(head(x))
                else:
                    self.assertIsInstance(head, VulkanEXL3Linear)
                    np.testing.assert_allclose(head(x), m_head, atol=2e-6)
                    for layer in rt.weights.layers:
                        for gu, down in layer.moe_bank.experts.values():
                            self.assertIsInstance(gu, VulkanEXL3Linear)
                            self.assertIsInstance(down, VulkanEXL3Linear)
                    self.assertEqual(ids, m_ids)
                    # Small backend rounding differences compound across BF16 layers.
                    np.testing.assert_allclose(logits, m_logits, atol=0.02)

    def test_cli_wires_qwen4_exl3(self):
        _mlx()
        from zord_engine import bench, server

        args = ["--qwen4-exl3-dir", "shards", "--hple", "ple.hple", "--backend", "vulkan", "--kv-hayate", "none"]
        with patch.object(server, "load_qwen4_exl3_runtime") as load, patch.object(server, "_serve_runtime") as serve:
            server.main(args)
            load.assert_called_once_with("shards", ple_hple_path="ple.hple", kv_hayate=None, backend="vulkan")
            self.assertIs(serve.call_args.args[0], load.return_value)
            self.assertEqual(serve.call_args.kwargs["tokenizer_dir"], "shards")

        with patch.object(bench, "load_qwen4_exl3_runtime") as load, patch.object(bench, "run_benchmark") as run:
            run.return_value = {}
            with redirect_stdout(StringIO()):
                bench.main(args + ["--format", "json"])
            load.assert_called_once_with("shards", ple_hple_path="ple.hple", kv_hayate=None, backend="vulkan")
            self.assertIs(run.call_args.args[0], load.return_value)
            self.assertEqual(run.call_args.kwargs["backend"], "qwen4-exl3-vulkan")
            load.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
