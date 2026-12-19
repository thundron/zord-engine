"""Live v0.7 resident Vulkan/MoltenVK tests; no checkpoints or external fixtures."""
from __future__ import annotations

import os
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from zord_engine import VulkanBackend


MAX_ABS_ERROR = 5e-3
HIDDEN, INTERMEDIATE = 128, 64


def _mlx():
    try:
        import mlx.core as mx
    except (ImportError, OSError) as exc:
        raise unittest.SkipTest("MLX is required to produce the packed test fixtures") from exc
    return mx


def _require_metal():
    from zord_engine import get_active_backend

    try:
        get_active_backend("metal")  # The reference must not silently use the MLX fallback.
    except RuntimeError as exc:
        raise unittest.SkipTest("Metal/MLX reference unavailable") from exc


def _packed_linear(rng, shape, bits_by_expert, group_size):
    import mlx.core as mx
    from zord_engine import MixedBitrateHadamardLinear, PackedBitBucket

    # Quantize deterministic, nonsymmetric weights already in the rotated basis.
    weights = mx.array(rng.standard_normal(shape).astype(np.float16) * np.float16(0.18))
    bits_by_expert = np.asarray(bits_by_expert)
    buckets = []
    for bits in sorted(set(bits_by_expert.tolist())):
        ids = np.flatnonzero(bits_by_expert == bits).astype(np.int32)
        packed, scales, biases = mx.quantize(weights[mx.array(ids)], group_size=group_size, bits=bits)
        mx.eval(packed, scales, biases)
        buckets.append(PackedBitBucket(bits, group_size, ids, packed, scales, biases))
    return MixedBitrateHadamardLinear(shape[0], buckets)


def _linears(rng, gu_bits, dn_bits, gs):
    experts = len(gu_bits)
    return (
        _packed_linear(rng, (experts, 2 * INTERMEDIATE, HIDDEN), gu_bits, gs),
        _packed_linear(rng, (experts, HIDDEN, INTERMEDIATE), dn_bits, gs),
    )


class TestLiveVulkanMoE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = VulkanBackend()
        required = os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1"
        required |= bool(os.environ.get("ZORD_VK_LIBRARY") or os.environ.get("ZORD_VK_SPV_DIR"))
        if not cls.backend.is_available():
            reason = cls.backend.unavailable_reason
            # Match v0.6: only an optional, unbuilt Vulkan backend may skip.
            if required or "Vulkan compute library not found:" not in reason:
                raise RuntimeError(reason)
            raise unittest.SkipTest(reason)

    def assertParity(self, actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, np.float32)
        error = float(np.max(np.abs(actual - expected)))
        self.assertLess(error, MAX_ABS_ERROR, f"max absolute error: {error}")

    def test_device_caps_and_handle_lifecycle(self):
        vk = self.backend
        caps = vk.device_caps()
        self.assertIsInstance(caps, dict)
        self.assertEqual(caps["runtime_tag"], "zig-0.17.1-vulkan")
        self.assertGreater(caps["subgroup_size"], 0)
        self.assertIsInstance(caps["cooperative_matrix"], bool)
        self.assertIsInstance(caps["cooperative_matrix_compute"], bool)
        if caps["cooperative_matrix_compute"]:
            self.assertTrue(caps["cooperative_matrix"])

        # An odd logical byte count makes a read into allocation padding observable.
        payload = b"\x00\xffzord-v07\x00"
        uploaded = vk.upload_bytes(payload)
        try:
            self.assertIsInstance(uploaded, int)
            self.assertGreater(uploaded, 0)
            self.assertEqual(vk.download_bytes(uploaded, len(payload)), payload)
            self.assertEqual(vk.download_bytes(uploaded, 3), payload[:3])
            with self.assertRaises((ValueError, RuntimeError)):
                vk.download_bytes(uploaded, len(payload) + 1)
        finally:
            vk.free(uploaded)

        allocated = vk.alloc(len(payload))
        try:
            self.assertIsInstance(allocated, int)
            self.assertGreater(allocated, 0)
            self.assertNotEqual(allocated, uploaded)
            # alloc's initial contents aren't part of the contract.
            data = vk.download_bytes(allocated, len(payload))
            self.assertIsInstance(data, bytes)
            self.assertEqual(len(data), len(payload))
            with self.assertRaises((ValueError, RuntimeError)):
                vk.download_bytes(uploaded, 1)
        finally:
            vk.free(allocated)

    def test_mixed_bits_batched_prefill_and_decode_match_metal(self):
        _require_metal()
        mx = _mlx()
        from zord_engine import HadamardGPTQMoE, VulkanHadamardGPTQMoE

        rng = np.random.default_rng(707)
        prefill_routes = np.array([[0, 2, 4], [1, 0, 3], [2, 4, 1], [3, 2, 0]], dtype=np.int32)
        decode_routes = np.array([[3, 1, 2]], dtype=np.int32)
        for gs in (32, 64):
            # Buckets have two experts each, different bits on gate/up vs down,
            # and one inactive expert. Every active prefill expert has 2–3 rows.
            gu, dn = _linears(rng, (2, 3, 4, 2, 3, 4), (3, 4, 2, 3, 4, 2), gs)
            metal = HadamardGPTQMoE(gu, dn, HIDDEN)
            vulkan = VulkanHadamardGPTQMoE(gu, dn, HIDDEN, backend=self.backend)
            try:
                self.assertGreater(vulkan.nbytes, 0)
                for routes in (prefill_routes, decode_routes):
                    rows, k = routes.shape
                    with self.subTest(group_size=gs, rows=rows):
                        x = mx.array(rng.standard_normal((rows, HIDDEN)).astype(np.float32))
                        idx = mx.array(routes)
                        weights = rng.uniform(0.2, 1, size=(rows, k)).astype(np.float32)
                        w = mx.array(weights / weights.sum(axis=-1, keepdims=True))
                        resident = self.backend.moe_expert_forward_resident
                        with patch.object(self.backend, "moe_expert_forward_resident", wraps=resident) as dispatch:
                            actual = vulkan.forward_moe(x, idx, w)
                        batch_sizes = [call.args[0].shape[0] for call in dispatch.call_args_list]
                        self.assertEqual(sorted(batch_sizes), sorted(Counter(routes.ravel()).values()))
                        expected = metal.forward_moe(x, idx, w)
                        self.assertIsInstance(actual, mx.array)
                        self.assertEqual(actual.shape, (rows, HIDDEN))
                        self.assertGreater(float(np.max(np.abs(np.asarray(expected)))), 0.05)
                        self.assertParity(actual, expected)
            finally:
                vulkan.close()
            vulkan.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                vulkan.forward_moe(x, idx, w)

    def test_synthetic_qwen4_prefill_and_incremental_greedy_decode(self):
        _require_metal()
        from zord_engine import HadamardGPTQMoE, VulkanHadamardGPTQMoE, build_synthetic_qwen4

        with ExitStack() as cleanup:
            root = Path(cleanup.enter_context(tempfile.TemporaryDirectory()))
            options = dict(seed=707, use_hadamard_moe=True, use_tiered_moe=False,
                           use_hayate_ple=False, kv_hayate=None)
            metal = build_synthetic_qwen4(root / "metal", backend="metal", **options)
            cleanup.callback(metal.close)
            vulkan = build_synthetic_qwen4(root / "vulkan", backend="vulkan", **options)
            cleanup.callback(vulkan.close)
            for runtime, moe_cls in ((metal, HadamardGPTQMoE), (vulkan, VulkanHadamardGPTQMoE)):
                self.assertEqual(len(runtime.weights.layers), 2)
                for layer in runtime.weights.layers:
                    self.assertIsInstance(layer.moe_bank, moe_cls)

            prompt = [5, 17, 5, 29]
            m_state, v_state = metal.new_state(), vulkan.new_state()
            m_logits = metal.prefill(prompt, m_state)
            v_logits = vulkan.prefill(prompt, v_state)
            self.assertEqual(v_logits.shape, (vulkan.vocab_size,))
            self.assertParity(v_logits, m_logits)

            m_ids, v_ids = [], []
            for step in range(3):
                m_ids.append(int(np.argmax(m_logits)))
                v_ids.append(int(np.argmax(v_logits)))
                self.assertEqual(v_ids, m_ids, f"greedy IDs differ at step {step}")
                m_logits = metal.decode_token(m_ids[-1], m_state)
                v_logits = vulkan.decode_token(v_ids[-1], v_state)
                with self.subTest(decode_step=step):
                    self.assertParity(v_logits, m_logits)
            self.assertEqual(v_state.token_history, prompt + m_ids)

    def test_microbenchmark_resident_vs_five_host_stages(self):
        vk = self.backend
        rng = np.random.default_rng(708)
        gu_bits, dn_bits, gs = 3, 4, 32
        x = rng.standard_normal((4, HIDDEN)).astype(np.float32)
        signs = rng.choice(np.array([-1, 1], np.float32), 64)

        # Random packed code words are valid inputs; keep this latency test
        # NumPy-only so it can also run on hosts without MLX or Metal.
        def packed(rows, cols, bits):
            w = rng.integers(0, 2**32, size=(rows, cols * bits // 32), dtype=np.uint32)
            scale = rng.uniform(0.01, 0.06, (rows, cols // gs)).astype(np.float16)
            bias = (-(2**bits - 1) * 0.5 * scale).astype(np.float16)
            return w, scale, bias

        gu_words = packed(2 * INTERMEDIATE, HIDDEN, gu_bits)
        dn_words = packed(HIDDEN, INTERMEDIATE, dn_bits)
        handles = []
        for data in (*gu_words, *dn_words, signs):
            handle = vk.upload_bytes(data)
            handles.append(handle)
            self.addCleanup(vk.free, handle)

        def staged():
            x_rot = vk.fwht64_signed(x, signs)
            gate_up = vk.qmm_affine(x_rot, *gu_words, group_size=gs, bits=gu_bits)
            hidden = vk.fused_swiglu(gate_up)
            hidden_rot = vk.fwht64_signed(hidden, signs)
            return vk.qmm_affine(hidden_rot, *dn_words, group_size=gs, bits=dn_bits)

        def resident():
            return vk.moe_expert_forward_resident(x, handles, HIDDEN, INTERMEDIATE, gu_bits, dn_bits, gs)

        # Both measurements exclude warm-up, uploads for the resident path,
        # and fixture preparation; both calls synchronously return host output.
        actual = resident()
        self.assertIsInstance(actual, np.ndarray)
        self.assertParity(actual, staged())

        iters = 4

        def mean_us(fn):
            start = perf_counter()
            for _ in range(iters):
                fn()
            return (perf_counter() - start) * 1e6 / iters

        print(f"\nVulkan MoE (4 rows, mean of {iters}): resident {mean_us(resident):.1f} µs, "
              f"five host stages {mean_us(staged):.1f} µs")


if __name__ == "__main__":
    unittest.main()
