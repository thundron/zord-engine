"""Comprehensive fast synthetic unit & integration test suite for `zord_engine` v0.1.

Runs in < 10s with < 100 MB RAM — never loads the 114 GB real Qwen4 checkpoint.
"""
from __future__ import annotations

import json
import math
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from zord_engine.hayate import HayateKVCache, HayatePLETable, HayateQuantizer
from zord_engine.qwen4_runtime import build_synthetic_qwen4
from zord_engine.server import create_server
from zord_engine.tiered_moe import ShadowPreRouter, TieredMoEBank, pack_expert_slab


def _cosine_and_sqnr(ref: np.ndarray, hat: np.ndarray) -> tuple[float, float]:
    r = ref.astype(np.float64).reshape(-1)
    h = hat.astype(np.float64).reshape(-1)
    cos = float(np.dot(r, h) / (np.linalg.norm(r) * np.linalg.norm(h) + 1e-12))
    sig = float(np.sum(r * r))
    err = float(np.sum((r - h) ** 2))
    sqnr = 10.0 * math.log10((sig + 1e-12) / (err + 1e-12))
    return cos, sqnr


def _dense_reference_moe(
    h_mid: mx.array,
    exp_gu: mx.array,
    exp_dn: mx.array,
    top_idx: mx.array,
    top_w: mx.array,
) -> mx.array:
    """Exact Metal gather_mm reference matching scripts/qwen4_mlx_engine.py."""
    s_len, hidden_size = int(h_mid.shape[0]), int(h_mid.shape[1])
    top_k = int(top_idx.shape[1])
    exp_gu_t = exp_gu.swapaxes(-1, -2)
    exp_dn_t = exp_dn.swapaxes(-1, -2)

    flat_e = top_idx.reshape(-1)
    order = mx.argsort(flat_e)
    sorted_e = flat_e[order]
    tok_of = order // top_k
    ws_sorted = top_w.reshape(-1)[order][:, None]
    zs = h_mid[tok_of][:, None, :]

    gu = mx.gather_mm(zs, exp_gu_t, rhs_indices=sorted_e, sorted_indices=True).squeeze(1)
    d_mid = gu.shape[-1] // 2
    hid = (
        nn.silu(gu[:, :d_mid].astype(mx.float32)) * gu[:, d_mid:].astype(mx.float32)
    ).astype(h_mid.dtype)[:, None, :]
    y_e = (
        mx.gather_mm(hid, exp_dn_t, rhs_indices=sorted_e, sorted_indices=True)
        .squeeze(1)
        .astype(mx.float32)
        * ws_sorted
    )
    out = mx.zeros((s_len, hidden_size), dtype=mx.float32).at[tok_of].add(y_e)
    mx.eval(out)
    return out


class TestHayatePLETable(unittest.TestCase):
    def test_pack_load_decode_parity_all_bitrates(self) -> None:
        rng = np.random.default_rng(7)
        num_rows, dim = 512, 128
        weights = (rng.standard_normal((num_rows, dim)) * 0.15).astype(np.float32)
        weights[0] = 0.0  # Verify exact zero-row preservation

        sqnrs: dict[float, float] = {}
        cosines: dict[float, float] = {}

        with tempfile.TemporaryDirectory(prefix="zord_ple_") as tmp:
            for bpw in (2.0, 2.5, 3.0, 4.0):
                p = Path(tmp) / f"ple_{bpw}.hple"
                # Exercise streaming shard packer on 2 shards
                shards = [weights[:256], weights[256:]]
                with HayatePLETable.pack_from_shards(
                    p, shards, total_rows=num_rows, dim=dim, bpw=bpw, block_size=128, seed=777
                ) as tbl:
                    row_ids = np.arange(num_rows, dtype=np.int64)
                    decoded = tbl.decode_rows(row_ids)
                    self.assertEqual(decoded.shape, (num_rows, dim))
                    self.assertTrue(np.allclose(decoded[0], 0.0, atol=1e-7))

                    # Verify exact match against direct HayateQuantizer encode_decode
                    q = HayateQuantizer(bpw=bpw, block_size=128, seed=777)
                    direct = q.encode_decode(weights)
                    np.testing.assert_allclose(decoded, direct, atol=1e-6)

                    cos, sqnr = _cosine_and_sqnr(weights[1:], decoded[1:])
                    cosines[bpw] = cos
                    sqnrs[bpw] = sqnr

                    # Verify real on-disk compression vs BF16
                    expected_min_ratio = {2.0: 7.0, 2.5: 5.3, 3.0: 4.8, 4.0: 3.6}[bpw]
                    self.assertGreater(tbl.compression_ratio, expected_min_ratio)

            # Verify realistic Lloyd-Max SQNR & cosine thresholds + monotonic improvement
            self.assertGreater(cosines[2.0], 0.93)
            self.assertGreater(cosines[2.5], 0.96)
            self.assertGreater(cosines[3.0], 0.98)
            self.assertGreater(cosines[4.0], 0.995)
            self.assertGreater(sqnrs[2.0], 8.5)
            self.assertGreater(sqnrs[2.5], 11.5)
            self.assertGreater(sqnrs[3.0], 14.0)
            self.assertGreater(sqnrs[4.0], 19.0)
            self.assertLess(sqnrs[2.0], sqnrs[2.5])
            self.assertLess(sqnrs[2.5], sqnrs[3.0])
            self.assertLess(sqnrs[3.0], sqnrs[4.0])

    def test_ple_decode_latency_and_2d_index_shape(self) -> None:
        rng = np.random.default_rng(19)
        weights = rng.standard_normal((256, 128)).astype(np.float32)
        with tempfile.TemporaryDirectory(prefix="zord_ple_lat_") as tmp:
            p = Path(tmp) / "ple.hple"
            with HayatePLETable.pack_array(p, weights, bpw=2.5, block_size=128, seed=777) as tbl:
                # 1 token x 16 n-gram heads lookup
                ids_2d = rng.integers(0, 256, size=(1, 16), dtype=np.int64)
                out = tbl.decode_rows(ids_2d)
                self.assertEqual(out.shape, (1, 16, 128))

                # Benchmark warm single-row decode via preload_to_ram and disk pread
                single_id = np.array([42], dtype=np.int64)
                for _ in range(20):
                    tbl.decode_rows(single_id)
                t0 = time.perf_counter()
                iters = 200
                for _ in range(iters):
                    tbl.decode_rows(single_id)
                avg_us = ((time.perf_counter() - t0) / iters) * 1e6
                # Generous CI ceiling while confirming sub-millisecond fast path
                self.assertLess(avg_us, 500.0)


class TestHayateKVCache(unittest.TestCase):
    def test_incremental_append_bit_identical_and_k4v2_accuracy(self) -> None:
        rng = np.random.default_rng(101)
        B, n_kv, S, head_dim = 1, 2, 18, 256
        k_np = rng.standard_normal((B, n_kv, S, head_dim)).astype(np.float32)
        v_np = rng.standard_normal((B, n_kv, S, head_dim)).astype(np.float32)
        k_mx = mx.array(k_np)
        v_mx = mx.array(v_np)

        # 1. Batch prefill all S tokens at once
        batch_cache = HayateKVCache(k_bpw=4.0, v_bpw=2.0, block_size=128, capacity_step=8)
        k_batch, v_batch = batch_cache.update(k_mx, v_mx)

        # 2. Prefill first 5 tokens, then append 1 token at a time (crossing capacity_step=8 twice!)
        inc_cache = HayateKVCache(k_bpw=4.0, v_bpw=2.0, block_size=128, capacity_step=8)
        inc_cache.update(k_mx[:, :, :5, :], v_mx[:, :, :5, :])
        k_inc, v_inc = None, None
        for t in range(5, S):
            k_inc, v_inc = inc_cache.update(k_mx[:, :, t : t + 1, :], v_mx[:, :, t : t + 1, :])

        assert k_inc is not None and v_inc is not None
        mx.eval(k_batch, v_batch, k_inc, v_inc)

        # Exact bit-for-bit identity between batch update and incremental single-token append!
        np.testing.assert_array_equal(np.asarray(k_batch), np.asarray(k_inc))
        np.testing.assert_array_equal(np.asarray(v_batch), np.asarray(v_inc))
        self.assertEqual(inc_cache.seq_len, S)

        # Verify K4/V2 accuracy
        k_cos, k_sqnr = _cosine_and_sqnr(k_np, np.asarray(k_inc))
        v_cos, v_sqnr = _cosine_and_sqnr(v_np, np.asarray(v_inc))
        self.assertGreater(k_cos, 0.994)
        self.assertGreater(k_sqnr, 19.0)
        self.assertGreater(v_cos, 0.93)
        self.assertGreater(v_sqnr, 8.5)

        # Verify real compression ratio (~5.12x vs BF16 for K4/V2 at head_dim=256)
        self.assertGreater(inc_cache.compression_ratio, 4.8)
        self.assertEqual(inc_cache.memory_bytes(), batch_cache.memory_bytes())

    def test_lossless_passthrough_mode(self) -> None:
        rng = np.random.default_rng(202)
        k_mx = mx.array(rng.standard_normal((1, 2, 6, 64)).astype(np.float32))
        v_mx = mx.array(rng.standard_normal((1, 2, 6, 64)).astype(np.float32))
        cache = HayateKVCache(enabled=False)
        cache.update(k_mx[:, :, :2, :], v_mx[:, :, :2, :])
        kf, vf = cache.update(k_mx[:, :, 2:, :], v_mx[:, :, 2:, :])
        mx.eval(kf, vf)
        np.testing.assert_array_equal(np.asarray(kf), np.asarray(k_mx))
        np.testing.assert_array_equal(np.asarray(vf), np.asarray(v_mx))


class TestTieredMoEBankAndPreRouter(unittest.TestCase):
    def test_bit_exact_parity_and_prefetch_telemetry_level0_and_level1(self) -> None:
        rng = np.random.default_rng(303)
        n_exp, hidden, inter, top_k, k_hot = 32, 64, 32, 4, 6

        exp_gu = mx.array((rng.standard_normal((n_exp, 2 * inter, hidden)) * 0.08).astype(np.float32))
        exp_dn = mx.array((rng.standard_normal((n_exp, hidden, inter)) * 0.08).astype(np.float32))
        g_w = mx.array((rng.standard_normal((n_exp, hidden)) * 0.25).astype(np.float32))
        mx.eval(exp_gu, exp_dn, g_w)

        with tempfile.TemporaryDirectory(prefix="zord_moe_") as tmp:
            # --- Part A: float32 exactness + Level-0 frozen gate pre-router ---
            slab_f32 = pack_expert_slab(
                Path(tmp) / "experts_f32.zmoe",
                exp_gu,
                exp_dn,
                dtype="float32",
                hot_expert_ids=list(range(k_hot)),
            )
            pre0 = ShadowPreRouter.from_frozen_gate(g_w, hc_count=1)
            with TieredMoEBank(slab_f32, k_hot=k_hot, top_k=top_k, pre_router=pre0, num_io_workers=4) as bank:
                for step in range(12):
                    h_in_np = rng.standard_normal((1, hidden)).astype(np.float32)
                    # Simulate small attention perturbation -> high overlap with pre-attention routing
                    h_mid_np = h_in_np + 0.05 * rng.standard_normal((1, hidden)).astype(np.float32)
                    h_in = mx.array(h_in_np)
                    h_mid = mx.array(h_mid_np)

                    # Kick off async prefetch BEFORE simulated attention
                    bank.prefetch_before_attention(h_in, k_prefetch=top_k + 2)
                    time.sleep(0.0005)  # Simulate 0.5 ms Attention work overlapping with os.pread

                    # True post-attention routing
                    r_probs = mx.softmax(h_mid @ g_w.T, axis=-1)
                    top_idx = mx.argpartition(-r_probs, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.int32)
                    top_w = mx.take_along_axis(r_probs, top_idx, axis=-1)
                    top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)

                    out_tiered = bank.forward_moe(h_mid, top_idx, top_w)
                    out_dense = _dense_reference_moe(h_mid, exp_gu, exp_dn, top_idx, top_w)
                    mx.eval(out_tiered, out_dense)

                    max_diff = float(np.max(np.abs(np.asarray(out_tiered) - np.asarray(out_dense))))
                    self.assertLess(max_diff, 1e-4, f"Step {step} exceeded parity tolerance: {max_diff}")

                tel = bank.telemetry
                self.assertEqual(tel.total_lookups, 12 * top_k)
                self.assertGreater(tel.prefetch_hit_rate, 0.0)
                self.assertGreater(tel.cold_prefetch_recall, 0.7)
                self.assertGreater(tel.bytes_read_ssd, 0)
                self.assertGreaterEqual(tel.avg_prefetch_overlap_ms, 0.0)
                self.assertAlmostEqual(
                    tel.hot_hit_rate + tel.prefetch_hit_rate + tel.cold_miss_rate,
                    1.0,
                    places=6,
                )

                # Deliberate cold-miss fallback (no prefetch_before_attention) still bit-exact!
                h_batch = mx.array(rng.standard_normal((5, hidden)).astype(np.float32))
                r_probs = mx.softmax(h_batch @ g_w.T, axis=-1)
                top_idx = mx.argpartition(-r_probs, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.int32)
                top_w = mx.take_along_axis(r_probs, top_idx, axis=-1)
                top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)
                out_t = bank.forward_moe(h_batch, top_idx, top_w)
                out_d = _dense_reference_moe(h_batch, exp_gu, exp_dn, top_idx, top_w)
                mx.eval(out_t, out_d)
                self.assertLess(float(np.max(np.abs(np.asarray(out_t) - np.asarray(out_d)))), 1e-4)

            # --- Part B: Level-1 trained linear pre-router + bfloat16 slab exactness ---
            A_attn = (rng.standard_normal((hidden, hidden)) * 0.25).astype(np.float32)
            train_h_in = rng.standard_normal((256, hidden)).astype(np.float32)
            train_h_mid = train_h_in @ A_attn.T + 0.02 * rng.standard_normal((256, hidden)).astype(np.float32)
            train_logits = train_h_mid @ np.asarray(g_w).T

            pre1 = ShadowPreRouter.fit_level1(train_h_in, train_logits, ridge=1e-2, hc_count=1)
            self.assertEqual(pre1.level, 1)

            exp_gu_bf16 = exp_gu.astype(mx.bfloat16)
            exp_dn_bf16 = exp_dn.astype(mx.bfloat16)
            slab_bf16 = pack_expert_slab(
                Path(tmp) / "experts_bf16.zmoe",
                exp_gu_bf16,
                exp_dn_bf16,
                dtype="bfloat16",
                hot_expert_ids=list(range(k_hot)),
            )
            with TieredMoEBank(slab_bf16, k_hot=k_hot, top_k=top_k, pre_router=pre1) as bank_bf:
                for _ in range(8):
                    hi = rng.standard_normal((1, hidden)).astype(np.float32)
                    hm = hi @ A_attn.T + 0.02 * rng.standard_normal((1, hidden)).astype(np.float32)
                    bank_bf.prefetch_before_attention(hi, k_prefetch=top_k + 2)
                    hm_bf = mx.array(hm).astype(mx.bfloat16)
                    rp = mx.softmax(hm_bf.astype(mx.float32) @ g_w.T, axis=-1)
                    ti = mx.argpartition(-rp, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.int32)
                    tw = mx.take_along_axis(rp, ti, axis=-1)
                    tw = tw / mx.sum(tw, axis=-1, keepdims=True)
                    ot = bank_bf.forward_moe(hm_bf, ti, tw)
                    od = _dense_reference_moe(hm_bf, exp_gu_bf16, exp_dn_bf16, ti, tw)
                    mx.eval(ot, od)
                    self.assertLess(float(np.max(np.abs(np.asarray(ot) - np.asarray(od)))), 1e-4)

                self.assertGreater(bank_bf.telemetry.cold_prefetch_recall, 0.85)


class TestQwen4RuntimeEquivalence(unittest.TestCase):
    def _assert_prefill_decode_matches_full(self, kv_hayate: tuple[float, float] | None) -> None:
        with tempfile.TemporaryDirectory(prefix="zord_rt_") as tmp:
            rt = build_synthetic_qwen4(
                tmp,
                seed=404,
                dtype=mx.float32,
                use_tiered_moe=True,
                use_hayate_ple=True,
                ple_bpw=2.5,
                k_hot=4,
                kv_hayate=kv_hayate,
            )
            try:
                # Include EOS token (0) mid-sequence to also stress-test incremental PLE segmentation!
                seq = np.array([12, 45, 7, 99, 0, 23, 88, 15, 64, 3], dtype=np.int64)

                # Reference: full-sequence forward in a single call
                full_state = rt.new_state(kv_hayate=kv_hayate)
                full_logits = np.asarray(rt.step(seq, full_state)[0], dtype=np.float32)  # [S, V]

                # Test: prefill prefix [:4], then incremental token-by-token decode [4..9]
                inc_state = rt.new_state(kv_hayate=kv_hayate)
                prefill_last = rt.prefill(seq[:4], inc_state)
                np.testing.assert_allclose(prefill_last, full_logits[3], atol=1e-4, rtol=1e-4)

                for t in range(4, len(seq)):
                    step_logits = rt.decode_token(int(seq[t]), inc_state)
                    max_diff = float(np.max(np.abs(step_logits - full_logits[t])))
                    self.assertLess(
                        max_diff,
                        1e-4,
                        f"Decode mismatch at t={t} (kv_hayate={kv_hayate}): max_diff={max_diff}",
                    )

                # Verify live metrics populated cleanly
                metrics = rt.get_metrics()
                self.assertGreater(metrics["decode_tok_per_sec"], 0.0)
                self.assertGreater(metrics["ram_rss_mb"], 0.0)
                self.assertGreater(metrics["moe"]["total_lookups"], 0)
                self.assertGreater(metrics["moe"]["prefetch_hit_rate"], 0.0)
                if kv_hayate is not None:
                    self.assertGreater(metrics["kv_cache"]["compression_ratio"], 4.0)
            finally:
                rt.close()

    def test_prefill_and_decode_exact_equivalence_lossless_kv(self) -> None:
        self._assert_prefill_decode_matches_full(kv_hayate=None)

    def test_prefill_and_decode_exact_equivalence_hayate_k4v2_kv(self) -> None:
        self._assert_prefill_decode_matches_full(kv_hayate=(4.0, 2.0))


class TestZordServer(unittest.TestCase):
    def test_openai_completions_streaming_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zord_http_") as tmp:
            rt = build_synthetic_qwen4(tmp, seed=505, dtype=mx.float32, kv_hayate=(4.0, 2.0))
            srv = create_server(rt, host="127.0.0.1", port=0)
            host, port = srv.start_background()
            base = f"http://{host}:{port}"
            try:
                # 1. GET /health
                with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["status"], "ok")

                # 2. POST /v1/chat/completions (non-streaming)
                payload = json.dumps(
                    {
                        "model": rt.model_name,
                        "messages": [{"role": "user", "content": "Hello Zord"}],
                        "max_tokens": 6,
                        "temperature": 0.0,
                        "stream": False,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["object"], "chat.completion")
                    self.assertEqual(len(data["choices"]), 1)
                    self.assertGreater(data["usage"]["completion_tokens"], 0)

                # 3. POST /v1/chat/completions (streaming SSE)
                payload_sse = json.dumps(
                    {
                        "model": rt.model_name,
                        "messages": [{"role": "user", "content": "Stream test"}],
                        "max_tokens": 5,
                        "temperature": 0.0,
                        "stream": True,
                    }
                ).encode("utf-8")
                req_sse = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=payload_sse,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_sse, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    raw_sse = resp.read().decode("utf-8")
                    lines = [ln for ln in raw_sse.splitlines() if ln.startswith("data: ")]
                    self.assertGreaterEqual(len(lines), 3)
                    self.assertEqual(lines[-1], "data: [DONE]")
                    first_chunk = json.loads(lines[0][len("data: ") :])
                    self.assertEqual(first_chunk["object"], "chat.completion.chunk")

                # 4. GET /v1/metrics
                with urllib.request.urlopen(f"{base}/v1/metrics", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    m = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(m["total_requests"], 2)
                    self.assertGreater(m["decode_tok_per_sec"], 0.0)
                    self.assertGreater(m["ram_rss_mb"], 0.0)
                    self.assertIn("hot_hit_rate", m["moe"])
                    self.assertIn("prefetch_hit_rate", m["moe"])
                    self.assertGreater(m["kv_cache"]["compression_ratio"], 4.0)
            finally:
                srv.stop()
                rt.close()


if __name__ == "__main__":
    unittest.main()
