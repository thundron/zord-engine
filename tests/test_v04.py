"""Comprehensive fast synthetic unit & integration tests for `zord_engine` v0.4.

Covers:
  1. Zero-Overhead Metal `L0-HC` Top-K (`prefetch_expert_ids`) + Adaptive Latency-Aware Prefetch Gate
     (`avg_ssd_read_ms`, `prefetch_skipped_adaptive`, auto re-engage under cold threshold / `f_nocache`)
  2. Multi-Turn System-Prompt Prefix Cache (`PrefixStateCache`) bit-exact parity on `Qwen4Runtime`
     + live `ZordServer` `/v1/metrics` (`prefix_cache_hits`, `prefix_tokens_saved`)
  3. Real `DeepSeek-V4.1-Flash-1214-MixedBit-EXL3` Loader Adapter (`inspect_exl3_directory`,
     `EXL3LinearAdapter` wrapping `exl3_mlx.linear.EXL3Linear(..., codebook="mul1")`,
     `EXL3MoEBank`, and end-to-end `load_deepseek_exl3_runtime` prefill/decode parity)
  4. Built-in Benchmark CLI (`zord_engine.bench`) JSON + Markdown table reporting
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

import mlx.core as mx
import numpy as np

import zord_engine
from zord_engine.bench import format_benchmark_markdown, main as bench_main, run_benchmark
from zord_engine.deepseek_loader import (
    EXL3_MLX_AVAILABLE,
    EXL3ShardReader,
    inspect_exl3_directory,
    load_deepseek_exl3_runtime,
)
from zord_engine.hayate import HayatePLETable
from zord_engine.prefix_cache import PrefixStateCache
from zord_engine.qwen4_runtime import (
    build_ple_layer_multipliers,
    build_synthetic_qwen4,
    total_ple_table_rows,
)
from zord_engine.server import SERVER_VERSION, build_arg_parser, create_server
from zord_engine.tiered_moe import ShadowPreRouter, TieredMoEBank, pack_expert_slab


def _make_mock_exl3_triplet(
    rng: np.random.Generator, in_features: int, out_features: int, bpw: float
) -> tuple[mx.array, mx.array, mx.array]:
    """Create valid uint16 trellis + f16 suh/svh tensors accepted by `exl3_mlx.linear.EXL3Linear`."""
    assert in_features % 128 == 0 and out_features % 128 == 0
    packed_last = int(round(16 * bpw))
    trellis = mx.array(
        rng.integers(0, 65536, size=(in_features // 16, out_features // 16, packed_last), dtype=np.uint16)
    )
    suh = mx.array((rng.standard_normal((in_features,)) * 0.05).astype(np.float16))
    svh = mx.array((rng.standard_normal((out_features,)) * 0.05).astype(np.float16))
    return trellis, suh, svh


class TestMetalL0HCAndAdaptivePrefetch(unittest.TestCase):
    def test_adaptive_prefetch_gate_and_ssd_latency_telemetry(self) -> None:
        rng = np.random.default_rng(801)
        n_exp, hidden, inter, top_k, k_hot = 16, 64, 32, 3, 2
        exp_gu = mx.array((rng.standard_normal((n_exp, 2 * inter, hidden)) * 0.05).astype(np.float32))
        exp_dn = mx.array((rng.standard_normal((n_exp, hidden, inter)) * 0.05).astype(np.float32))
        g_w = mx.array((rng.standard_normal((n_exp, hidden)) * 0.25).astype(np.float32))
        mx.eval(exp_gu, exp_dn, g_w)

        with tempfile.TemporaryDirectory(prefix="zord_adapt_") as tmp:
            slab = pack_expert_slab(
                Path(tmp) / "adapt.zmoe", exp_gu, exp_dn, dtype="float32", hot_expert_ids=[0, 1]
            )
            pre = ShadowPreRouter.from_frozen_gate(g_w, hc_count=1)

            # Case 1: High threshold (50 ms) -> warm OS page cache (< 50 ms) pauses speculative prefetch!
            with TieredMoEBank(
                slab,
                k_hot=k_hot,
                top_k=top_k,
                pre_router=pre,
                adaptive_prefetch=True,
                adaptive_threshold_ms=50.0,
                adaptive_probe_interval=100,
            ) as bank_warm:
                for step in range(6):
                    x = mx.array(rng.standard_normal((1, hidden)).astype(np.float32))
                    # Metal-style ID prefetch path
                    bank_warm.prefetch_expert_ids([4, 5, 6, 7])
                    top_idx = mx.array([[4, 5, 6]], dtype=mx.int32)
                    top_w = mx.array([[0.4, 0.3, 0.3]], dtype=mx.float32)
                    out = bank_warm.forward_moe(x, top_idx, top_w)
                    mx.eval(out)

                tel = bank_warm.telemetry
                self.assertGreater(tel.avg_ssd_read_ms, 0.0)
                self.assertGreater(tel.prefetch_skipped_adaptive, 0)
                self.assertIsNotNone(bank_warm.ssd_read_ema_ms)
                self.assertIn("avg_ssd_read_ms", tel.to_dict())

            # Case 2: Cold NVMe threshold (0.00001 ms) OR f_nocache=True -> full speculative prefetch engaged!
            with TieredMoEBank(
                slab,
                k_hot=k_hot,
                top_k=top_k,
                pre_router=pre,
                adaptive_prefetch=True,
                adaptive_threshold_ms=1e-5,
            ) as bank_cold:
                for _ in range(4):
                    x = mx.array(rng.standard_normal((1, hidden)).astype(np.float32))
                    bank_cold.prefetch_expert_ids([8, 9, 10, 11])
                    top_idx = mx.array([[8, 9, 10]], dtype=mx.int32)
                    top_w = mx.array([[0.4, 0.3, 0.3]], dtype=mx.float32)
                    out = bank_cold.forward_moe(x, top_idx, top_w)
                    mx.eval(out)

                self.assertEqual(bank_cold.telemetry.prefetch_skipped_adaptive, 0)
                self.assertGreater(bank_cold.telemetry.prefetch_hit_rate, 0.5)
                self.assertGreater(bank_cold.telemetry.avg_ssd_read_ms, 0.0)


class TestMultiTurnPrefixCache(unittest.TestCase):
    def test_qwen4_prefix_cache_bit_exact_parity_and_lru(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zord_pfx_") as tmp:
            rt = build_synthetic_qwen4(tmp, seed=802, dtype=mx.float32, kv_hayate=(4.0, 2.0))
            try:
                pc = PrefixStateCache(max_entries=2, min_prefix_tokens=4)
                sys_prefix = [11, 22, 33, 44, 55, 66]
                turn1 = sys_prefix + [77, 88, 99]
                turn2 = turn1 + [101, 102, 103]
                other_user = sys_prefix + [12, 13, 14]

                # Reference uncached logits for turn1, turn2, and other_user
                ref_t1 = rt.prefill(turn1, rt.new_state())
                ref_t2 = rt.prefill(turn2, rt.new_state())
                ref_other = rt.prefill(other_user, rt.new_state())

                # 1. Turn 1 with system-prefix split caching (miss -> caches sys_prefix AND turn1)
                _, lg_t1, matched_1 = rt.prefill_with_prefix_cache(
                    turn1, pc, cache_split_prefix_len=len(sys_prefix)
                )
                self.assertEqual(matched_1, 0)
                np.testing.assert_allclose(lg_t1, ref_t1, atol=1e-4, rtol=1e-4)
                self.assertEqual(len(pc), 2)

                # 2. Exact match on Turn 1 -> 0 tokens prefilled, bit-exact logits!
                _, lg_t1_exact, matched_exact = rt.prefill_with_prefix_cache(turn1, pc)
                self.assertEqual(matched_exact, len(turn1))
                np.testing.assert_array_equal(lg_t1_exact, lg_t1)

                # 3. Strict prefix match on Turn 2 (matches all 9 tokens of Turn 1!)
                _, lg_t2, matched_2 = rt.prefill_with_prefix_cache(turn2, pc)
                self.assertEqual(matched_2, len(turn1))
                np.testing.assert_allclose(lg_t2, ref_t2, atol=1e-4, rtol=1e-4)

                # 4. Eviction respected (max_entries=2)
                self.assertEqual(len(pc), 2)

                # 5. Shared system prompt with new user turn (insert sys_prefix again, then query other_user)
                pc2 = PrefixStateCache(max_entries=4, min_prefix_tokens=4)
                rt.prefill_with_prefix_cache(turn1, pc2, cache_split_prefix_len=len(sys_prefix))
                _, lg_other, matched_sys = rt.prefill_with_prefix_cache(other_user, pc2)
                self.assertEqual(matched_sys, len(sys_prefix))
                np.testing.assert_allclose(lg_other, ref_other, atol=1e-4, rtol=1e-4)
                self.assertEqual(pc2.hits, 1)
                self.assertEqual(pc2.tokens_saved, len(sys_prefix))
            finally:
                rt.close()

    def test_server_system_prompt_prefix_cache_metrics_and_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zord_http_pfx_") as tmp:
            rt = build_synthetic_qwen4(tmp, seed=803, dtype=mx.float32, kv_hayate=(4.0, 2.0))
            srv = create_server(rt, host="127.0.0.1", port=0, prefix_cache_max_entries=8)
            host, port = srv.start_background()
            base = f"http://{host}:{port}"
            try:
                sys_msg = {"role": "system", "content": "You are Zord, a concise assistant."}

                def _chat(user_text: str) -> dict:
                    req = urllib.request.Request(
                        f"{base}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "messages": [sys_msg, {"role": "user", "content": user_text}],
                                "max_tokens": 4,
                                "temperature": 0.0,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                r1 = _chat("First question about MLX")
                r2 = _chat("Second completely different question")
                r1_repeat = _chat("First question about MLX")

                # Repeated exact prompt produces identical output via prefix cache
                self.assertEqual(
                    r1["choices"][0]["message"]["content"],
                    r1_repeat["choices"][0]["message"]["content"],
                )
                self.assertGreater(r2["usage"]["completion_tokens"], 0)

                with urllib.request.urlopen(f"{base}/v1/metrics", timeout=5) as resp:
                    m = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(m["version"], SERVER_VERSION)
                    self.assertGreaterEqual(m["prefix_cache_hits"], 2)
                    self.assertGreater(m["prefix_tokens_saved"], 40)
            finally:
                srv.stop()
                rt.close()


class TestDeepSeekEXL3Loader(unittest.TestCase):
    def test_mock_exl3_manifest_reader_and_runtime_forward(self) -> None:
        rng = np.random.default_rng(804)
        # Use 128-multiple dims required by real `exl3_mlx.linear.EXL3Linear`!
        H = 128
        hc_count = 4
        hc_dim = hc_count * H
        hc_lr = 16
        vocab = 128  # multiple of 128 so 6-bit EXL3 `head` works with real EXL3Linear!
        q_rank = 128
        kv_rank = 128
        nh = 2
        d_nope = 64
        d_rope = 64
        d_v = 64
        n_exp = 2
        inter = 128

        with tempfile.TemporaryDirectory(prefix="zord_exl3_") as tmp:
            root = Path(tmp)
            cfg_dict = {
                "model_name": "thundron/DeepSeek-V4.1-Flash-1214-MixedBit-EXL3-Mock",
                "vocab_size": vocab,
                "hidden_size": H,
                "hc_count": hc_count,
                "hc_lowrank": hc_lr,
                "num_hidden_layers": 1,
                "rms_norm_eps": 1e-6,
                "num_attention_heads": nh,
                "q_lora_rank": q_rank,
                "kv_lora_rank": kv_rank,
                "qk_nope_head_dim": d_nope,
                "qk_rope_head_dim": d_rope,
                "v_head_dim": d_v,
                "rope_theta": 10000.0,
                "num_experts": n_exp,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": inter,
                "shared_expert_intermediate_size": inter,
                "norm_topk_prob": True,
                "routing_func": "sigmoid",
                "engram_layer_indices": [0],
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 17,
                "engram_row_dim": 32,
                "engram_conv_kernel_size": 4,
                "eos_token_id": 0,
            }
            (root / "config.json").write_text(json.dumps(cfg_dict, indent=2))
            (root / "quantization_config.json").write_text(
                json.dumps(
                    {
                        "quant_method": "exl3",
                        "version": "1.7.1",
                        "bits": 1.75,
                        "head_bits": 6,
                        "codebook": "mul1",
                        "out_scales": "always",
                    },
                    indent=2,
                )
            )

            def _bf(shape: tuple[int, ...], s: float = 0.04) -> mx.array:
                return mx.array((rng.standard_normal(shape) * s).astype(np.float32)).astype(mx.bfloat16)

            # 1. native.safetensors
            eg_heads = (cfg_dict["ngram_size"] - 1) * cfg_dict["heads_per_ngram"]
            eg_dim = eg_heads * cfg_dict["engram_row_dim"]
            pfx = "model.layers.0"
            native = {
                "model.embed_tokens.weight": _bf((vocab, H), 0.1),
                "model.hyper_connection_mixer.hc_norm.weight": _bf((hc_dim,), 0.02),
                "model.hyper_connection_mixer.input_mix_weight_down.weight": _bf((hc_lr, hc_dim)),
                "model.hyper_connection_mixer.input_mix_weight_up.weight": _bf((hc_dim, hc_lr)),
                f"{pfx}.attn_hc.hc_norm.weight": _bf((hc_dim,), 0.02),
                f"{pfx}.attn_hc.w_down.weight": _bf((hc_lr, hc_dim)),
                f"{pfx}.attn_hc.w_up.weight": _bf((hc_dim, hc_lr)),
                f"{pfx}.attn_hc.w_inject.weight": _bf((hc_count, hc_dim)),
                f"{pfx}.mlp_hc.hc_norm.weight": _bf((hc_dim,), 0.02),
                f"{pfx}.mlp_hc.w_down.weight": _bf((hc_lr, hc_dim)),
                f"{pfx}.mlp_hc.w_up.weight": _bf((hc_dim, hc_lr)),
                f"{pfx}.mlp_hc.w_inject.weight": _bf((hc_count, hc_dim)),
                f"{pfx}.self_attn.q_a_layernorm.weight": _bf((q_rank,), 0.02),
                f"{pfx}.self_attn.kv_a_layernorm.weight": _bf((kv_rank,), 0.02),
                f"{pfx}.mlp.gate.weight": _bf((n_exp, H), 0.1),
                f"{pfx}.mlp.gate.e_score_correction_bias": mx.zeros((n_exp,), dtype=mx.float32),
                f"{pfx}.engram.layer_multipliers": mx.array(
                    build_ple_layer_multipliers(vocab, cfg_dict["ngram_size"], 0, seed=42)
                ),
                f"{pfx}.engram.key_proj.weight": _bf((hc_dim, eg_dim)),
                f"{pfx}.engram.value_proj.weight": _bf((H, eg_dim)),
                f"{pfx}.engram.norm_key.weight": _bf((hc_dim,), 0.02),
                f"{pfx}.engram.norm_query.weight": _bf((hc_dim,), 0.02),
                f"{pfx}.engram.norm_conv.weight": _bf((hc_dim,), 0.02),
                f"{pfx}.engram.conv1d.weight": _bf((hc_dim, 1, 4), 0.1),
            }
            mx.save_safetensors(str(root / "native.safetensors"), native)

            # 2. dense-00.safetensors (EXL3 mul1 dense MLA + shared expert projections)
            dense0: dict[str, mx.array] = {}
            for name, in_d, out_d, bpw in [
                (f"{pfx}.self_attn.q_a_proj", H, q_rank, 3.0),
                (f"{pfx}.self_attn.q_b_proj", q_rank, nh * (d_nope + d_rope), 3.0),
                (f"{pfx}.self_attn.kv_a_proj_with_mqa", H, kv_rank + d_rope, 3.0),
                (f"{pfx}.self_attn.kv_b_proj", kv_rank, nh * (d_nope + d_v), 3.0),
                (f"{pfx}.self_attn.o_proj", nh * d_v, H, 3.0),
                (f"{pfx}.mlp.shared_experts.gate_proj", H, inter, 2.5),
                (f"{pfx}.mlp.shared_experts.up_proj", H, inter, 2.5),
                (f"{pfx}.mlp.shared_experts.down_proj", inter, H, 3.0),
            ]:
                # Note: kv_a_proj_with_mqa out_d = 128 + 64 = 192 (not mult of 128 -> store native)
                if out_d % 128 != 0:
                    dense0[f"{name}.weight"] = _bf((out_d, in_d))
                else:
                    t, su, sv = _make_mock_exl3_triplet(rng, in_d, out_d, bpw)
                    dense0[f"{name}.trellis"] = t
                    dense0[f"{name}.suh"] = su
                    dense0[f"{name}.svh"] = sv
            mx.save_safetensors(str(root / "dense-00.safetensors"), dense0)

            # 3. dense-40.safetensors (6-bit EXL3 head)
            ht, hsu, hsv = _make_mock_exl3_triplet(rng, H, vocab, 6.0)
            mx.save_safetensors(
                str(root / "dense-40.safetensors"),
                {"head.trellis": ht, "head.suh": hsu, "head.svh": hsv},
            )

            # 4. routed-00.safetensors (mixed 1.5-bit & 2.0-bit mul1 EXL3 experts!)
            routed0: dict[str, mx.array] = {}
            for e, bpw in [(0, 2.0), (1, 1.5)]:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    t, su, sv = _make_mock_exl3_triplet(rng, H, inter, bpw)
                    routed0[f"{pfx}.mlp.experts.{e}.{proj}.trellis"] = t
                    routed0[f"{pfx}.mlp.experts.{e}.{proj}.suh"] = su
                    routed0[f"{pfx}.mlp.experts.{e}.{proj}.svh"] = sv
            mx.save_safetensors(str(root / "routed-00.safetensors"), routed0)

            # 5. Packed .hple Engram table
            n_rows = total_ple_table_rows(cfg_dict)
            eg_path = root / "engram.hple"
            HayatePLETable.pack_array(
                eg_path,
                (rng.standard_normal((n_rows, 32)) * 0.1).astype(np.float32),
                bpw=2.5,
                block_size=32,
                seed=888,
            ).close()

            # Verify manifest & shard reader
            manifest = inspect_exl3_directory(root)
            self.assertEqual(manifest.quant_method, "exl3")
            self.assertEqual(manifest.codebook, "mul1")
            self.assertEqual(manifest.head_bits, 6)
            self.assertEqual(manifest.head_shard, "dense-40.safetensors")
            self.assertIn(0, manifest.dense_shards)
            self.assertIn(40, manifest.dense_shards)
            self.assertIn(0, manifest.routed_shards)
            self.assertEqual(manifest.exl3_prefixes["head"], 6.0)
            self.assertEqual(manifest.exl3_prefixes[f"{pfx}.mlp.experts.1.gate_proj"], 1.5)

            reader = EXL3ShardReader(root)
            head_lin = reader.read_exl3_linear("head")
            self.assertEqual(head_lin.bpw, 6.0)
            self.assertEqual(head_lin.codebook, "mul1")
            self.assertEqual((head_lin.in_features, head_lin.out_features), (H, vocab))

            # If exl3_mlx is installed (it is in our venv!), verify full end-to-end EXL3 runtime forward!
            if EXL3_MLX_AVAILABLE:
                rt = load_deepseek_exl3_runtime(root, engram_hple_path=eg_path, mla_quant=(4.0, 4.0), verbose=False)
                try:
                    seq = np.array([5, 19, 42, 7, 13, 28], dtype=np.int64)
                    full_lg = np.asarray(rt.step(seq, rt.new_state())[0], dtype=np.float32)
                    st = rt.new_state()
                    rt.prefill(seq[:3], st)
                    for t in range(3, len(seq)):
                        step_lg = rt.decode_token(int(seq[t]), st)
                        self.assertTrue(np.all(np.isfinite(step_lg)))
                        diff = float(np.max(np.abs(step_lg - full_lg[t])))
                        self.assertLess(diff, 2e-2, f"EXL3 DSv4 decode mismatch at t={t}: {diff}")
                finally:
                    rt.close()

        # Verify CLI parser flags for --deepseek-exl3-dir and --adaptive-prefetch
        parser = build_arg_parser()
        args = parser.parse_args(
            ["--deepseek-exl3-dir", "/ds", "--hple", "/eg.hple", "--adaptive-prefetch", "--prefix-cache-size", "32"]
        )
        self.assertEqual(args.deepseek_exl3_dir, "/ds")
        self.assertTrue(args.adaptive_prefetch)
        self.assertEqual(args.prefix_cache_size, 32)


class TestBenchmarkCLI(unittest.TestCase):
    def test_benchmark_runner_and_cli_markdown_json(self) -> None:
        self.assertEqual(zord_engine.__version__, SERVER_VERSION)

        with tempfile.TemporaryDirectory(prefix="zord_b_") as tmp:
            rt = build_synthetic_qwen4(tmp, seed=805, kv_hayate=(4.0, 2.0))
            try:
                res = run_benchmark(
                    rt,
                    backend="synthetic-qwen4",
                    prompt_tokens=16,
                    decode_tokens=6,
                    warmup=1,
                    runs=2,
                    use_prefix_cache=True,
                )
                md = format_benchmark_markdown(res)
                self.assertIn("Prefill Throughput", md)
                self.assertIn("Decode Throughput", md)
                self.assertIn("Avg SSD Read Latency", md)
                self.assertGreater(res["prefill_tok_per_sec"], 0.0)
                self.assertGreater(res["decode_tok_per_sec"], 0.0)
                self.assertGreater(res["ttft_ms"], 0.0)
                self.assertGreater(res["peak_rss_mb"], 0.0)
                self.assertGreater(res["kv_compression_ratio"], 4.0)
                self.assertGreaterEqual(res["prefix_cache_hits"], 1)
                self.assertGreaterEqual(res["prefix_tokens_saved"], 16)
            finally:
                rt.close()

        # Exercise `bench.main` CLI entry point directly
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_res = bench_main(
                ["--synthetic", "--prompt-tokens", "12", "--decode-tokens", "4", "--warmup", "0", "--format", "json"]
            )
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["backend"], "synthetic-qwen4")
        self.assertEqual(parsed["decode_tokens"], cli_res["decode_tokens"])
        for key in (
            "prefill_tok_per_sec",
            "decode_tok_per_sec",
            "ttft_ms",
            "peak_rss_mb",
            "hot_hit_pct",
            "lru_hit_pct",
            "prefetch_hit_pct",
            "cold_miss_pct",
            "avg_ssd_read_ms",
            "kv_compression_ratio",
        ):
            self.assertIn(key, parsed)


if __name__ == "__main__":
    unittest.main()
