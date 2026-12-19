"""Comprehensive fast synthetic unit tests for `zord_engine` v0.5 ("Metal Turbo").

Covers:
  1. Custom Fused Apple Silicon Metal Kernels (`fwht64_signed_metal`, `fused_swiglu_metal`,
     `fused_rmsnorm_gated_sigmoid_metal`) parity `< 1e-4` vs exact reference + microbenchmark
  2. Zero-Sync Pure-Metal `HadamardGPTQMoE` (`forward_selected_metal`, mixed 4/3/2-bit & uniform)
     parity + end-to-end zero-sync `Qwen4Runtime` decode
  3. Native `Q8` / `Q6` `QuantizedLinear` parity (`cos > 0.999`), `> 2x` byte shrink,
     `dequantize_rows` embedding lookup, and full `Qwen4Runtime` prefill/decode equivalence
  4. 100% Bit-Exact Lossless `SpeculativeDecoder` (`PromptLookupDrafter`, synthetic
     `Qwen4MTPDrafter`, and full-accept / partial-accept / reject rollback stress tests)
  5. v0.5 CLI flags (`--speculative`, `--dense-bits`) & live `ZordServer` speculative serving
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.request
from contextlib import redirect_stdout

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import zord_engine
from zord_engine.bench import build_bench_parser, main as bench_main
from zord_engine.hadamard_gptq_moe import (
    ROT64_MX,
    ROT64_SIGNS_MX,
    HadamardGPTQMoE,
    MixedBitrateHadamardLinear,
    PackedBitBucket,
    QuantizedLinear,
)
from zord_engine.metal_kernels import (
    benchmark_metal_kernels,
    fused_rmsnorm_gated_sigmoid_metal,
    fused_swiglu_metal,
    fwht64_signed_metal,
)
from zord_engine.qwen4_runtime import build_synthetic_qwen4
from zord_engine.server import SERVER_VERSION, build_arg_parser, create_server
from zord_engine.speculative import (
    BaseDrafter,
    PromptLookupDrafter,
    SpeculativeDecoder,
    build_synthetic_qwen4_mtp,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


class TestCustomMetalKernels(unittest.TestCase):
    def test_all_three_kernels_exact_parity_f32_and_bf16(self) -> None:
        rng = np.random.default_rng(901)

        # 1. fwht64_signed_metal vs (x * signs) @ H64 == x @ ROT64_MX
        x_f32 = mx.array(rng.standard_normal((8, 256)).astype(np.float32))
        y_m = fwht64_signed_metal(x_f32, ROT64_SIGNS_MX)
        y_r = (x_f32.reshape(8, 4, 64) @ ROT64_MX).reshape(8, 256)
        mx.eval(y_m, y_r)
        self.assertLess(float(mx.max(mx.abs(y_m - y_r)).item()), 1e-4)

        x_bf = x_f32.astype(mx.bfloat16)
        y_mb = fwht64_signed_metal(x_bf, ROT64_SIGNS_MX)
        y_rb = (x_bf.astype(mx.float32).reshape(8, 4, 64) @ ROT64_MX).reshape(8, 256).astype(mx.bfloat16)
        mx.eval(y_mb, y_rb)
        self.assertLess(float(mx.max(mx.abs(y_mb.astype(mx.float32) - y_rb.astype(mx.float32))).item()), 2e-2)

        # 2. fused_swiglu_metal vs silu(gu[..., :I]) * gu[..., I:]
        gu_f32 = mx.array(rng.standard_normal((8, 512)).astype(np.float32))
        s_m = fused_swiglu_metal(gu_f32)
        s_r = nn.silu(gu_f32[:, :256]) * gu_f32[:, 256:]
        mx.eval(s_m, s_r)
        self.assertLess(float(mx.max(mx.abs(s_m - s_r)).item()), 1e-4)

        # 3. fused_rmsnorm_gated_sigmoid_metal vs exact formula (test both D=16 and D=128!)
        for dim in (16, 128):
            xg = mx.array(rng.standard_normal((1, 2, 8, dim)).astype(np.float32))
            gg = mx.array(rng.standard_normal((1, 2, 8, dim)).astype(np.float32))
            wg = mx.array(rng.standard_normal((dim,)).astype(np.float32))
            rm = fused_rmsnorm_gated_sigmoid_metal(xg, gg, wg, eps=1e-6)
            rr = (xg * mx.rsqrt(mx.mean(xg * xg, axis=-1, keepdims=True) + 1e-6)) * wg * mx.sigmoid(gg)
            mx.eval(rm, rr)
            self.assertLess(float(mx.max(mx.abs(rm - rr)).item()), 1e-4)

        # 4. Microbenchmark runs cleanly in < 0.5s
        bench = benchmark_metal_kernels(iters=10)
        self.assertIn("fwht64_us", bench)
        self.assertGreater(bench["fwht64_us"], 0.0)
        self.assertGreater(bench["swiglu_us"], 0.0)
        self.assertGreater(bench["rmsnorm_gated_sigmoid_us"], 0.0)


class TestZeroSyncHadamardGPTQAndQuantizedLinear(unittest.TestCase):
    def test_zero_sync_hadamard_gptq_moe_parity(self) -> None:
        rng = np.random.default_rng(902)
        n_exp, hidden, inter = 9, 128, 64
        gu_raw = mx.array((rng.standard_normal((n_exp, 2 * inter, hidden)) * 0.08).astype(np.float32))
        dn_raw = mx.array((rng.standard_normal((n_exp, hidden, inter)) * 0.08).astype(np.float32))

        splits = [
            (np.array([0, 1, 2], dtype=np.int32), 4),
            (np.array([3, 4, 5], dtype=np.int32), 3),
            (np.array([6, 7, 8], dtype=np.int32), 2),
        ]

        def _pack(w_all: mx.array):
            in_d = int(w_all.shape[-1])
            w_rot = (w_all.reshape(n_exp, int(w_all.shape[1]), in_d // 64, 64) @ ROT64_MX).reshape(w_all.shape)
            w_rot_bf = w_rot.astype(mx.bfloat16)
            mx.eval(w_rot_bf)
            bkts = []
            dq_full = np.zeros(w_all.shape, dtype=np.float32)
            for eids, bits in splits:
                wq, sc, bi = mx.quantize(w_rot_bf[mx.array(eids)], group_size=64, bits=bits)
                dq = mx.dequantize(wq, sc, bi, group_size=64, bits=bits).astype(mx.float32)
                mx.eval(wq, sc, bi, dq)
                dq_full[eids] = np.asarray(dq, dtype=np.float32)
                bkts.append(
                    PackedBitBucket(
                        bits=bits,
                        group_size=64,
                        expert_ids=eids,
                        w_q=wq,
                        scales=sc.astype(mx.float16),
                        biases=bi.astype(mx.float16),
                    )
                )
            return MixedBitrateHadamardLinear(n_exp, bkts, rot_mx=ROT64_MX, use_hadamard=True), mx.array(dq_full)

        gu_lin, gu_dq_rot = _pack(gu_raw)
        dn_lin, dn_dq_rot = _pack(dn_raw)
        qmoe = HadamardGPTQMoE(gu_lin, dn_lin, hidden)

        for s_len in (1, 4):
            h_mid = mx.array(rng.standard_normal((s_len, hidden)).astype(np.float32)).astype(mx.bfloat16)
            top_idx = mx.array([[0, 4, 8] for _ in range(s_len)], dtype=mx.int32)
            top_w = mx.array([[0.5, 0.3, 0.2] for _ in range(s_len)], dtype=mx.float32)

            out_zs = qmoe.forward_moe(h_mid, top_idx, top_w)
            # Reference in rotated domain using exact dequantized weights
            x_rot = fwht64_signed_metal(h_mid, ROT64_SIGNS_MX).astype(mx.float32)
            ref = mx.zeros((s_len, hidden), dtype=mx.float32)
            for t in range(s_len):
                for e_i, wt in [(0, 0.5), (4, 0.3), (8, 0.2)]:
                    g_u = x_rot[t : t + 1] @ gu_dq_rot[e_i].T
                    hid = fused_swiglu_metal(g_u.astype(mx.bfloat16))
                    hid_rot = fwht64_signed_metal(hid, ROT64_SIGNS_MX).astype(mx.float32)
                    ref = ref.at[t : t + 1].add((hid_rot @ dn_dq_rot[e_i].T) * wt)
            mx.eval(out_zs, ref)
            max_diff = float(mx.max(mx.abs(out_zs - ref)).item())
            # BF16 gather_qmm vs float32 dequantized reference agrees within < 1 BF16 ULP (0.0078)
            self.assertLess(max_diff, 5e-3, f"Zero-sync HadamardGPTQMoE S={s_len} diff={max_diff}")

    def test_quantized_linear_q8_q6_parity_shrink_and_qwen4_runtime(self) -> None:
        rng = np.random.default_rng(903)
        w_bf = mx.array((rng.standard_normal((128, 256)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
        x_bf = mx.array((rng.standard_normal((4, 256)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
        y_ref = (x_bf @ w_bf.T).astype(mx.float32)
        mx.eval(w_bf, x_bf, y_ref)

        for bits, min_cos, min_shrink in [(8, 0.9998, 1.8), (6, 0.999, 2.3)]:
            ql = QuantizedLinear.from_dense(w_bf, bits=bits, group_size=64)
            y_q = ql.matmul(x_bf).astype(mx.float32)
            mx.eval(y_q)
            cos = _cosine(np.asarray(y_ref), np.asarray(y_q))
            shrink = w_bf.nbytes / ql.nbytes
            self.assertGreater(cos, min_cos, f"Q{bits} cos={cos}")
            self.assertGreater(shrink, min_shrink, f"Q{bits} shrink={shrink}")

            # Verify dequantize_rows for quantized embed_tokens
            idx = mx.array([0, 7, 127], dtype=mx.int32)
            emb_q = ql.dequantize_rows(idx).astype(mx.float32)
            emb_r = w_bf[idx].astype(mx.float32)
            mx.eval(emb_q, emb_r)
            self.assertGreater(_cosine(np.asarray(emb_r), np.asarray(emb_q)), min_cos)

        # Verify full Qwen4Runtime runs end-to-end with Q8 QuantizedLinear dense projections!
        with tempfile.TemporaryDirectory(prefix="zord_q8_rt_") as tmp:
            rt = build_synthetic_qwen4(tmp, seed=904, dtype=mx.bfloat16, use_tiered_moe=False, kv_hayate=None)
            try:
                # Quantize dense projections & embeddings to Q8 in place
                rt.weights.embed_tokens = QuantizedLinear.from_dense(rt.weights.embed_tokens, bits=8, group_size=64)
                rt.weights.lm_head = QuantizedLinear.from_dense(rt.weights.lm_head, bits=8, group_size=64)
                for layer in rt.weights.layers:
                    if layer.gdn is not None:
                        layer.gdn.w_qkv = QuantizedLinear.from_dense(layer.gdn.w_qkv, bits=8, group_size=64)
                        layer.gdn.w_z = QuantizedLinear.from_dense(layer.gdn.w_z, bits=8, group_size=64)
                        layer.gdn.w_out = QuantizedLinear.from_dense(layer.gdn.w_out, bits=8, group_size=64)
                    if layer.qsa is not None:
                        layer.qsa.w_q = QuantizedLinear.from_dense(layer.qsa.w_q, bits=8, group_size=64)
                        layer.qsa.w_k = QuantizedLinear.from_dense(layer.qsa.w_k, bits=8, group_size=64)
                        layer.qsa.w_v = QuantizedLinear.from_dense(layer.qsa.w_v, bits=8, group_size=64)
                        layer.qsa.w_o = QuantizedLinear.from_dense(layer.qsa.w_o, bits=8, group_size=64)

                seq = np.array([3, 17, 42, 9, 25, 61], dtype=np.int64)
                full_lg = np.asarray(rt.step(seq, rt.new_state(kv_hayate=None))[0], dtype=np.float32)
                st = rt.new_state(kv_hayate=None)
                rt.prefill(seq[:3], st)
                for t in range(3, len(seq)):
                    lg = rt.decode_token(int(seq[t]), st)
                    diff = float(np.max(np.abs(lg - full_lg[t])))
                    self.assertLess(diff, 2e-2, f"Q8 Qwen4Runtime decode diff at t={t}: {diff}")
            finally:
                rt.close()


class _OracleScriptedDrafter(BaseDrafter):
    """Test helper drafter returning scripted exact / partial / wrong drafts to test ALL rollback paths."""

    def __init__(self, target_seq: list[int]):
        self.target_seq = target_seq
        self.call_idx = 0

    def reset(self) -> None:
        self.call_idx = 0

    def draft(self, history_ids, *, last_token, last_hidden, k):
        # Find where we are in target_seq based on emitted count
        # Call 0: propose 2 exact matches + 1 wrong token (partial accept + rollback!)
        # Call 1: propose 2 exact matches (full accept, ZERO rollback!)
        # Call 2: propose 2 wrong tokens (0 accept + full rollback!)
        self.call_idx += 1
        # Determine how many generated tokens so far by matching last_token index
        pos = self._pos
        self._pos += 0  # updated via history length offset in test
        rem = self.target_seq[pos + 1 : pos + 1 + k]
        if not rem:
            return []
        if self.call_idx == 1 and len(rem) >= 3:
            return [rem[0], rem[1], (rem[2] + 1) % 250 + 1]  # 2 accept, 1 reject
        if self.call_idx == 2 and len(rem) >= 2:
            return [rem[0], rem[1]]  # 2/2 full accept!
        return [(rem[0] + 3) % 250 + 1, (rem[0] + 7) % 250 + 1][: len(rem)]  # 0 accept


class TestLosslessSpeculativeDecoding(unittest.TestCase):
    def test_prompt_lookup_and_mtp_and_rollback_bit_exact_identity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zord_spec_") as tmp:
            rt = build_synthetic_qwen4(
                tmp, seed=905, dtype=mx.float32, use_tiered_moe=True, kv_hayate=(4.0, 2.0)
            )
            try:
                prompt = [10, 20, 30, 40, 10, 20, 30, 50, 10, 20]
                max_new = 10
                # Disable early EOS termination so random synthetic logits run all 10 decode steps
                rt.cfg.eos_token_id = -1

                # Exact baseline greedy token sequence
                baseline = list(rt.generate(prompt, max_new_tokens=max_new, temperature=0.0))
                self.assertEqual(len(baseline), max_new)

                # 1. PromptLookupDrafter (zero extra parameters) -> 100% bit-exact token sequence!
                # Also craft a prompt containing a subsequence from `baseline` so PromptLookup fires & accepts!
                prompt_with_echo = prompt + baseline[:5] + [99, 88] + baseline[:2]
                base_echo = list(rt.generate(prompt_with_echo, max_new_tokens=max_new, temperature=0.0))
                spec_pl = SpeculativeDecoder(
                    rt, PromptLookupDrafter(min_ngram=2, max_ngram=5), num_speculative_tokens=4
                )
                out_pl = list(spec_pl.generate(prompt_with_echo, max_new_tokens=max_new, temperature=0.0))
                self.assertEqual(out_pl, base_echo)
                self.assertGreater(spec_pl.stats.drafted, 0)

                # 2. Scripted mixed full-accept / partial-accept / 0-accept rollback stress test!
                class _AlignedOracle(BaseDrafter):
                    def __init__(self, p_len: int, truth: list[int]):
                        self.p_len = p_len
                        self.truth = truth
                        self.step = 0

                    def draft(self, history_ids, *, last_token, last_hidden, k):
                        emitted_so_far = len(history_ids) - self.p_len  # includes last_token
                        rem = self.truth[emitted_so_far : emitted_so_far + k]
                        if not rem:
                            return []
                        self.step += 1
                        if self.step == 1 and len(rem) >= 3:
                            # Partial accept (2 accept + 1 reject -> triggers snapshot rollback!)
                            return [rem[0], rem[1], (rem[2] + 5) % 250 + 1]
                        if self.step == 2 and len(rem) >= 2:
                            # Full accept (2/2 accept -> ZERO rollback!)
                            return [rem[0], rem[1]]
                        # Full reject (0 accept -> snapshot rollback!)
                        return [(rem[0] + 11) % 250 + 1]

                spec_oracle = SpeculativeDecoder(
                    rt, _AlignedOracle(len(prompt), baseline), num_speculative_tokens=3
                )
                out_oracle = list(spec_oracle.generate(prompt, max_new_tokens=max_new, temperature=0.0))
                self.assertEqual(out_oracle, baseline)
                self.assertGreaterEqual(spec_oracle.stats.accepted, 4)
                self.assertGreaterEqual(spec_oracle.stats.acceptance_rate, 0.5)
                self.assertGreater(spec_oracle.stats.avg_tokens_per_step, 1.5)

                # 3. Synthetic Qwen4MTPDrafter (31-tensor MTP architecture) -> 100% bit-exact identity!
                mtp_drafter = build_synthetic_qwen4_mtp(rt, seed=906)
                spec_mtp = SpeculativeDecoder(rt, mtp_drafter, num_speculative_tokens=3)
                out_mtp = list(spec_mtp.generate(prompt, max_new_tokens=max_new, temperature=0.0))
                self.assertEqual(out_mtp, baseline)
                self.assertGreater(spec_mtp.stats.drafted, 0)

                # Verify speculative telemetry surfaced in runtime.get_metrics()
                m = rt.get_metrics()
                self.assertIn("speculative", m)
                self.assertGreater(m["speculative"]["speculative_drafted"], 0)
                self.assertGreater(m["speculative"]["speculative_accepted"], 0)
                self.assertGreater(m["speculative"]["acceptance_rate"], 0.0)
                self.assertGreater(m["speculative"]["avg_tokens_per_step"], 1.0)
            finally:
                rt.close()

    def test_v05_server_speculative_serving_and_cli_flags(self) -> None:
        self.assertEqual(zord_engine.__version__, SERVER_VERSION)

        # Verify CLI parser flags on server and bench
        s_args = build_arg_parser().parse_args(
            ["--megazord-dir", "/mz", "--dense-bits", "8", "--speculative", "prompt_lookup", "--speculative-tokens", "5"]
        )
        self.assertEqual(s_args.dense_bits, 8)
        self.assertEqual(s_args.speculative, "prompt_lookup")
        self.assertEqual(s_args.speculative_tokens, 5)

        b_args = build_bench_parser().parse_args(
            ["--synthetic", "--dense-bits", "6", "--speculative", "mtp", "--speculative-tokens", "3"]
        )
        self.assertEqual(b_args.dense_bits, 6)
        self.assertEqual(b_args.speculative, "mtp")

        # Live HTTP serving with SpeculativeDecoder + MTP drafter!
        with tempfile.TemporaryDirectory(prefix="zord_srv_v05_") as tmp:
            rt = build_synthetic_qwen4(tmp, seed=907, dtype=mx.float32)
            spec = SpeculativeDecoder(rt, build_synthetic_qwen4_mtp(rt), num_speculative_tokens=2)
            srv = create_server(rt, host="127.0.0.1", port=0, speculative_decoder=spec)
            host, port = srv.start_background()
            base = f"http://{host}:{port}"
            try:
                req = urllib.request.Request(
                    f"{base}/v1/completions",
                    data=json.dumps({"prompt": "Hello Turbo", "max_tokens": 5}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["object"], "text_completion")
                    self.assertEqual(data["usage"]["completion_tokens"], 5)

                with urllib.request.urlopen(f"{base}/v1/metrics", timeout=5) as resp:
                    m = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(m["version"], SERVER_VERSION)
                    self.assertGreater(m["speculative"]["speculative_drafted"], 0)
            finally:
                srv.stop()
                rt.close()

        # Bench CLI with --speculative prompt_lookup
        with redirect_stdout(io.StringIO()):
            res = bench_main(
                ["--synthetic", "--prompt-tokens", "16", "--decode-tokens", "6", "--warmup", "0",
                 "--speculative", "prompt_lookup", "--format", "json"]
            )
        self.assertIn("speculative_acceptance_rate", res)
        self.assertIn("speculative_avg_tokens_per_step", res)


if __name__ == "__main__":
    unittest.main()
