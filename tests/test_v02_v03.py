"""Comprehensive fast synthetic unit & integration tests for `zord_engine` v0.2 + v0.3.

Covers:
  1. `HadamardGPTQMoE` mixed-bitrate (`4/3/2-bit`) & uniform (`3-bit`) parity vs dequantized reference
  2. `HayateKVCache` incremental fast-decode (`cache_decoded=True`) bit-identity vs `cache_decoded=False`
  3. `TieredMoEBank` bounded Cold-LRU cache (`lru_hits`, eviction, zero extra SSD I/O) & `f_nocache`
  4. `DeepSeekV4Runtime` (MLA + `MLAKVCache` + Engram `.hple` + 4-stream HC + `TieredMoEBank` / `HadamardGPTQMoE`)
     full-sequence vs incremental prefill/decode parity
  5. `ZordServer` v0.3 `/v1/completions` (JSON + SSE), `/v1/chat/completions` (`enable_thinking`),
     live DeepSeek-V4 serving, `/v1/metrics`, and CLI parser flags
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import zord_engine
from zord_engine.deepseek_runtime import (
    MLAKVCache,
    build_synthetic_deepseek_v4,
)
from zord_engine.hadamard_gptq_moe import (
    ROT64_MX,
    HadamardGPTQMoE,
    MixedBitrateHadamardLinear,
    PackedBitBucket,
)
from zord_engine.hayate import HayateKVCache
from zord_engine.server import (
    SERVER_VERSION,
    build_arg_parser,
    create_server,
    format_chat_prompt,
    parse_kv_hayate,
)
from zord_engine.tiered_moe import ShadowPreRouter, TieredMoEBank, pack_expert_slab


def _dequant_rotated_reference_moe(
    h_mid: mx.array,
    gu_lin: MixedBitrateHadamardLinear,
    dn_lin: MixedBitrateHadamardLinear,
    top_idx: mx.array,
    top_w: mx.array,
) -> mx.array:
    """Explicit dequantize + inverse-rotation reference for `HadamardGPTQMoE` parity."""
    n_exp = gu_lin.num_experts

    def _reconstruct(lin: MixedBitrateHadamardLinear) -> mx.array:
        first_b = lin.buckets[0]
        out_dim = int(first_b.w_q.shape[1])
        in_dim = int(first_b.scales.shape[2]) * first_b.group_size
        full = np.zeros((n_exp, out_dim, in_dim), dtype=np.float32)
        for bkt in lin.buckets:
            dq_rot = mx.dequantize(
                bkt.w_q, bkt.scales, bkt.biases, group_size=bkt.group_size, bits=bkt.bits
            ).astype(mx.float32)
            # Undo right-side ROT64: W_orig = W_rot @ R^T
            w_orig = (dq_rot.reshape(len(bkt.expert_ids), out_dim, in_dim // 64, 64) @ lin.rot_mx.T).reshape(
                len(bkt.expert_ids), out_dim, in_dim
            )
            mx.eval(w_orig)
            full[bkt.expert_ids] = np.asarray(w_orig, dtype=np.float32)
        return mx.array(full, dtype=h_mid.dtype)

    w_gu_all = _reconstruct(gu_lin)
    w_dn_all = _reconstruct(dn_lin)

    mx.eval(top_idx, top_w)
    idx_np = np.asarray(top_idx, dtype=np.int64)
    w_np = np.asarray(top_w, dtype=np.float32)
    s_len, hidden = int(h_mid.shape[0]), int(h_mid.shape[1])
    out = mx.zeros((s_len, hidden), dtype=mx.float32)
    for t in range(s_len):
        for k_i in range(idx_np.shape[1]):
            ei = int(idx_np[t, k_i])
            wt = float(w_np[t, k_i])
            gu = h_mid[t : t + 1] @ w_gu_all[ei].T
            d_mid = int(gu.shape[-1]) // 2
            hid = (
                nn.silu(gu[:, :d_mid].astype(mx.float32)) * gu[:, d_mid:].astype(mx.float32)
            ).astype(h_mid.dtype)
            y = (hid @ w_dn_all[ei].T).astype(mx.float32) * wt
            out = out.at[t : t + 1].add(y)
    mx.eval(out)
    return out


class TestHadamardGPTQMoEParity(unittest.TestCase):
    def _build_qmoe(
        self, rng: np.random.Generator, splits: list[tuple[np.ndarray, int]], hidden: int = 128, inter: int = 64
    ) -> HadamardGPTQMoE:
        n_exp = sum(len(s[0]) for s in splits)
        gu_raw = mx.array((rng.standard_normal((n_exp, 2 * inter, hidden)) * 0.08).astype(np.float32))
        dn_raw = mx.array((rng.standard_normal((n_exp, hidden, inter)) * 0.08).astype(np.float32))

        def _pack(w_all: mx.array) -> MixedBitrateHadamardLinear:
            in_d = int(w_all.shape[-1])
            w_rot = (w_all.reshape(n_exp, int(w_all.shape[1]), in_d // 64, 64) @ ROT64_MX).reshape(w_all.shape)
            w_rot_bf = w_rot.astype(mx.bfloat16)
            mx.eval(w_rot_bf)
            bkts = []
            for eids, bits in splits:
                wq, sc, bi = mx.quantize(w_rot_bf[mx.array(eids)], group_size=64, bits=bits)
                mx.eval(wq, sc, bi)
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
            return MixedBitrateHadamardLinear(n_exp, bkts, rot_mx=ROT64_MX, use_hadamard=True)

        return HadamardGPTQMoE(_pack(gu_raw), _pack(dn_raw), hidden)

    def test_mixed_bitrate_4_3_2_and_uniform_3bit_parity(self) -> None:
        rng = np.random.default_rng(701)
        hidden, inter = 128, 64

        mixed_splits = [
            (np.array([0, 1, 2, 3], dtype=np.int32), 4),
            (np.array([4, 5, 6, 7], dtype=np.int32), 3),
            (np.array([8, 9, 10, 11], dtype=np.int32), 2),
        ]
        uniform_splits = [(np.arange(12, dtype=np.int32), 3)]

        for name, splits in [("mixed_4_3_2", mixed_splits), ("uniform_3bit", uniform_splits)]:
            qmoe = self._build_qmoe(rng, splits, hidden=hidden, inter=inter)
            self.assertGreater(qmoe.nbytes, 0)
            # Smaller than BF16 (12 * (128*128 + 128*64) * 2 = 589,824 bytes)
            self.assertLess(qmoe.nbytes, 12 * (2 * inter * hidden + hidden * inter) * 2)

            for s_len in (1, 5):
                h_mid = mx.array(rng.standard_normal((s_len, hidden)).astype(np.float32)).astype(mx.bfloat16)
                # Ensure all 3 buckets are hit across experts
                idx = np.array([[1, 5, 9, 2] for _ in range(s_len)], dtype=np.int32)
                w = np.full((s_len, 4), 0.25, dtype=np.float32)
                top_idx = mx.array(idx)
                top_w = mx.array(w)

                out_fast = qmoe.forward_moe(h_mid, top_idx, top_w)
                out_ref = _dequant_rotated_reference_moe(h_mid, qmoe.gate_up, qmoe.down, top_idx, top_w)
                mx.eval(out_fast, out_ref)

                # BF16 rounding of (x @ R) @ W_rot^T vs x @ (W_rot @ R^T)^T agrees within ~1 BF16 ULP
                max_diff = float(np.max(np.abs(np.asarray(out_fast) - np.asarray(out_ref))))
                self.assertLess(max_diff, 5e-3, f"{name} S={s_len} mismatch: {max_diff}")


class TestHayateKVCacheFastDecode(unittest.TestCase):
    def test_cached_decoded_bit_identical_to_on_demand_decode(self) -> None:
        rng = np.random.default_rng(702)
        B, n_kv, S, head_dim = 1, 2, 20, 256
        k_mx = mx.array(rng.standard_normal((B, n_kv, S, head_dim)).astype(np.float32)).astype(mx.bfloat16)
        v_mx = mx.array(rng.standard_normal((B, n_kv, S, head_dim)).astype(np.float32)).astype(mx.bfloat16)

        fast_cache = HayateKVCache(k_bpw=4.0, v_bpw=2.0, block_size=128, cache_decoded=True, capacity_step=8)
        lowram_cache = HayateKVCache(k_bpw=4.0, v_bpw=2.0, block_size=128, cache_decoded=False, capacity_step=8)

        # Prefill 6 tokens, then decode 14 tokens one by one
        kf, vf = fast_cache.update(k_mx[:, :, :6, :], v_mx[:, :, :6, :])
        kl, vl = lowram_cache.update(k_mx[:, :, :6, :], v_mx[:, :, :6, :])
        mx.eval(kf, vf, kl, vl)
        np.testing.assert_array_equal(np.asarray(kf.astype(mx.float32)), np.asarray(kl.astype(mx.float32)))
        np.testing.assert_array_equal(np.asarray(vf.astype(mx.float32)), np.asarray(vl.astype(mx.float32)))

        for t in range(6, S):
            kf, vf = fast_cache.update(k_mx[:, :, t : t + 1, :], v_mx[:, :, t : t + 1, :])
            kl, vl = lowram_cache.update(k_mx[:, :, t : t + 1, :], v_mx[:, :, t : t + 1, :])
            mx.eval(kf, vf, kl, vl)
            np.testing.assert_array_equal(
                np.asarray(kf.astype(mx.float32)), np.asarray(kl.astype(mx.float32))
            )
            np.testing.assert_array_equal(
                np.asarray(vf.astype(mx.float32)), np.asarray(vl.astype(mx.float32))
            )

        # Compressed payload metrics remain identical in both modes
        self.assertEqual(fast_cache.memory_bytes(), lowram_cache.memory_bytes())
        self.assertAlmostEqual(fast_cache.compression_ratio, lowram_cache.compression_ratio, places=6)
        self.assertGreater(fast_cache.compression_ratio, 4.8)


class TestTieredMoEColdLRUAndFNocache(unittest.TestCase):
    def test_cold_lru_hits_eviction_and_f_nocache_parity(self) -> None:
        rng = np.random.default_rng(703)
        n_exp, hidden, inter, top_k, k_hot = 20, 64, 32, 4, 4

        exp_gu = mx.array((rng.standard_normal((n_exp, 2 * inter, hidden)) * 0.08).astype(np.float32))
        exp_dn = mx.array((rng.standard_normal((n_exp, hidden, inter)) * 0.08).astype(np.float32))
        g_w = mx.array((rng.standard_normal((n_exp, hidden)) * 0.25).astype(np.float32))
        mx.eval(exp_gu, exp_dn, g_w)

        with tempfile.TemporaryDirectory(prefix="zord_lru_") as tmp:
            slab = pack_expert_slab(
                Path(tmp) / "lru.zmoe",
                exp_gu,
                exp_dn,
                dtype="float32",
                hot_expert_ids=[0, 1, 2, 3],
            )
            pre = ShadowPreRouter.from_frozen_gate(g_w, hc_count=1)
            with TieredMoEBank(
                slab,
                k_hot=k_hot,
                top_k=top_k,
                pre_router=pre,
                cold_lru_capacity=4,
                f_nocache=True,
            ) as bank:
                if sys.platform == "darwin":
                    self.assertTrue(bank.f_nocache_active)

                h1 = mx.array(rng.standard_normal((1, hidden)).astype(np.float32))
                w_uniform = mx.array([[0.25, 0.25, 0.25, 0.25]], dtype=mx.float32)

                # Step 1: cold miss on [10, 11, 12, 13] -> fills all 4 LRU slots
                idx_a = mx.array([[10, 11, 12, 13]], dtype=mx.int32)
                out_a1 = bank.forward_moe(h1, idx_a, w_uniform)
                bytes_after_first = bank.telemetry.bytes_read_ssd
                self.assertEqual(bank.telemetry.cold_misses, 4)
                self.assertEqual(bank.telemetry.lru_hits, 0)
                self.assertEqual(bytes_after_first, 4 * bank.expert_bytes)

                # Step 2: repeat [10, 11, 12, 13] -> 100% LRU hits, ZERO SSD reads!
                out_a2 = bank.forward_moe(h1, idx_a, w_uniform)
                mx.eval(out_a1, out_a2)
                np.testing.assert_allclose(np.asarray(out_a1), np.asarray(out_a2), atol=1e-6)
                self.assertEqual(bank.telemetry.lru_hits, 4)
                self.assertEqual(bank.telemetry.bytes_read_ssd, bytes_after_first)

                # Step 3: access [14, 15, 0, 1] -> 2 hot hits + 2 cold misses -> evicts 10, 11 from LRU
                idx_b = mx.array([[14, 15, 0, 1]], dtype=mx.int32)
                bank.forward_moe(h1, idx_b, w_uniform)
                self.assertEqual(bank.telemetry.hot_hits, 2)
                self.assertEqual(bank.telemetry.cold_misses, 6)
                self.assertEqual(len(bank._cold_lru), 4)
                self.assertNotIn(10, bank._cold_lru)
                self.assertNotIn(11, bank._cold_lru)
                self.assertIn(12, bank._cold_lru)
                self.assertIn(14, bank._cold_lru)

                # Verify telemetry rates sum strictly to 1.0
                tel = bank.telemetry
                total_rate = (
                    tel.hot_hit_rate + tel.lru_hit_rate + tel.prefetch_hit_rate + tel.cold_miss_rate
                )
                self.assertAlmostEqual(total_rate, 1.0, places=6)
                self.assertIn("lru_hits", tel.to_dict())
                self.assertIn("lru_hit_rate", tel.to_dict())


class TestDeepSeekV4Runtime(unittest.TestCase):
    def test_mla_kv_cache_compression_and_fast_decode_parity(self) -> None:
        rng = np.random.default_rng(704)
        c_kv = mx.array(rng.standard_normal((1, 14, 32)).astype(np.float32))
        k_pe = mx.array(rng.standard_normal((1, 1, 14, 16)).astype(np.float32))

        fast = MLAKVCache(
            latent_bpw=4.0, pe_bpw=4.0, block_size=16, cache_decoded=True,
            num_heads=16, qk_nope_head_dim=16, v_head_dim=16,
        )
        lowram = MLAKVCache(
            latent_bpw=4.0, pe_bpw=4.0, block_size=16, cache_decoded=False,
            num_heads=16, qk_nope_head_dim=16, v_head_dim=16,
        )
        fast.update(c_kv[:, :4, :], k_pe[:, :, :4, :])
        lowram.update(c_kv[:, :4, :], k_pe[:, :, :4, :])
        cf = pf = cl = pl = None
        for t in range(4, 14):
            cf, pf = fast.update(c_kv[:, t : t + 1, :], k_pe[:, :, t : t + 1, :])
            cl, pl = lowram.update(c_kv[:, t : t + 1, :], k_pe[:, :, t : t + 1, :])
        assert cf is not None and pf is not None and cl is not None and pl is not None
        mx.eval(cf, pf, cl, pl)
        np.testing.assert_array_equal(np.asarray(cf), np.asarray(cl))
        np.testing.assert_array_equal(np.asarray(pf), np.asarray(pl))
        # MLA + HayateQuant achieves > 30x compression vs uncompressed MHA BF16!
        self.assertGreater(fast.compression_ratio, 30.0)

    def _assert_ds_prefill_decode_parity(
        self, moe_backend: str, mla_quant: tuple[float | None, float | None], tol: float
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="zord_ds_") as tmp:
            rt = build_synthetic_deepseek_v4(
                tmp,
                seed=705,
                dtype=mx.float32 if moe_backend == "tiered" else mx.bfloat16,
                moe_backend=moe_backend,
                mla_quant=mla_quant,
                cold_lru_capacity=4,
            )
            try:
                # Include EOS token (0) mid-sequence to stress incremental Engram segmentation
                seq = np.array([9, 31, 4, 77, 0, 18, 63, 25, 11, 52], dtype=np.int64)
                full_state = rt.new_state(mla_quant=mla_quant)
                full_logits = np.asarray(rt.step(seq, full_state)[0], dtype=np.float32)

                inc_state = rt.new_state(mla_quant=mla_quant)
                pf_last = rt.prefill(seq[:4], inc_state)
                np.testing.assert_allclose(pf_last, full_logits[3], atol=tol, rtol=tol)

                for t in range(4, len(seq)):
                    lg = rt.decode_token(int(seq[t]), inc_state)
                    diff = float(np.max(np.abs(lg - full_logits[t])))
                    self.assertLess(
                        diff, tol, f"DSv4 ({moe_backend}, {mla_quant}) mismatch at t={t}: {diff}"
                    )

                metrics = rt.get_metrics()
                self.assertEqual(metrics["architecture"], "deepseek_v4_mla_engram")
                if mla_quant == (None, None):
                    # Pure MLA latent compression on tiny synthetic config: 192 / 48 = 4.0x
                    self.assertGreaterEqual(metrics["kv_cache"]["compression_ratio"], 4.0)
                else:
                    # MLA + HayateQuant combined compression > 10x
                    self.assertGreater(metrics["kv_cache"]["compression_ratio"], 10.0)
            finally:
                rt.close()

    def test_deepseek_v4_tiered_lossless_and_hayate_mla(self) -> None:
        self._assert_ds_prefill_decode_parity("tiered", (None, None), tol=1e-4)
        self._assert_ds_prefill_decode_parity("tiered", (4.0, 4.0), tol=1e-4)

    def test_deepseek_v4_hadamard_gptq_backend(self) -> None:
        self._assert_ds_prefill_decode_parity("hadamard_gptq", (4.0, 4.0), tol=2e-2)


class TestServerV03EndpointsAndCLI(unittest.TestCase):
    def test_deepseek_serving_completions_chat_thinking_and_metrics(self) -> None:
        self.assertEqual(zord_engine.__version__, SERVER_VERSION)
        self.assertEqual(SERVER_VERSION, "1.18.0")

        with tempfile.TemporaryDirectory(prefix="zord_http_v03_") as tmp:
            rt = build_synthetic_deepseek_v4(tmp, seed=706, moe_backend="tiered", mla_quant=(4.0, 4.0))
            srv = create_server(rt, host="127.0.0.1", port=0)
            host, port = srv.start_background()
            base = f"http://{host}:{port}"
            try:
                # 1. /health reports SERVER_VERSION
                with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["version"], SERVER_VERSION)
                    self.assertEqual(body["model"], rt.model_name)

                # 2. POST /v1/completions (non-streaming)
                req = urllib.request.Request(
                    f"{base}/v1/completions",
                    data=json.dumps({"prompt": "DeepSeek MLA", "max_tokens": 5, "stream": False}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["object"], "text_completion")
                    self.assertTrue(data["id"].startswith("cmpl-"))
                    self.assertEqual(len(data["choices"]), 1)
                    self.assertGreater(data["usage"]["completion_tokens"], 0)

                # 3. POST /v1/completions (streaming SSE)
                req_sse = urllib.request.Request(
                    f"{base}/v1/completions",
                    data=json.dumps({"prompt": "Stream MLA", "max_tokens": 4, "stream": True}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_sse, timeout=10) as resp:
                    raw_sse = resp.read().decode("utf-8")
                    lines = [ln for ln in raw_sse.splitlines() if ln.startswith("data: ")]
                    self.assertGreaterEqual(len(lines), 2)
                    self.assertEqual(lines[-1], "data: [DONE]")
                    first = json.loads(lines[0][len("data: ") :])
                    self.assertEqual(first["object"], "text_completion")

                # 4. POST /v1/chat/completions with enable_thinking=True
                req_chat = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "messages": [{"role": "user", "content": "Think step by step"}],
                            "max_tokens": 4,
                            "enable_thinking": True,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_chat, timeout=10) as resp:
                    chat_data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(chat_data["object"], "chat.completion")

                # 5. GET /v1/metrics shows telemetry + lru_hits + MLA compression
                with urllib.request.urlopen(f"{base}/v1/metrics", timeout=5) as resp:
                    m = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(m["version"], SERVER_VERSION)
                    self.assertEqual(m["total_requests"], 3)
                    self.assertEqual(m["architecture"], "deepseek_v4_mla_engram")
                    self.assertIn("lru_hits", m["moe"])
                    self.assertIn("lru_hit_rate", m["moe"])
                    self.assertGreater(m["kv_cache"]["compression_ratio"], 5.0)
            finally:
                srv.stop()
                rt.close()

    def test_chat_template_enable_thinking_and_cli_parsing(self) -> None:
        # Fallback ChatML thinking toggle
        msgs = [{"role": "user", "content": "Hi"}]
        p_no_think = format_chat_prompt(msgs, enable_thinking=False)
        p_think = format_chat_prompt(msgs, enable_thinking=True)
        self.assertIn("<think>\n\n</think>", p_no_think)
        self.assertTrue(p_think.endswith("<think>\n"))

        # Custom HF-like tokenizer with apply_chat_template
        class _MockHFTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return f"HF:{len(messages)}:think={enable_thinking}"

        self.assertEqual(
            format_chat_prompt(msgs, tokenizer=_MockHFTok(), enable_thinking=True),
            "HF:1:think=True",
        )

        # parse_kv_hayate & CLI parser coverage
        self.assertEqual(parse_kv_hayate("4.0,2.0"), (4.0, 2.0))
        self.assertEqual(parse_kv_hayate("k4v2"), (4.0, 2.0))
        self.assertIsNone(parse_kv_hayate("none"))

        parser = build_arg_parser()
        a1 = parser.parse_args(
            [
                "--model-dir", "/m", "--slabs-dir", "/s", "--hple", "/p.hple",
                "--k-hot", "64", "--cold-lru", "16", "--f-nocache",
                "--prerouter", "l0_hc", "--kv-hayate", "4.0,2.0",
            ]
        )
        self.assertEqual(a1.k_hot, 64)
        self.assertEqual(a1.cold_lru, 16)
        self.assertTrue(a1.f_nocache)
        self.assertEqual(a1.prerouter, "l0_hc")

        a2 = parser.parse_args(["--megazord-dir", "/mz", "--hple", "/p.hple", "--kv-hayate", "none"])
        self.assertEqual(a2.megazord_dir, "/mz")
        self.assertIsNone(parse_kv_hayate(a2.kv_hayate))


if __name__ == "__main__":
    unittest.main()
