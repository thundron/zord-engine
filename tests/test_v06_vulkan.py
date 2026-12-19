"""Tiny live Vulkan tests; no model, checkpoint, or external test fixtures."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from zord_engine import SERVER_VERSION, VulkanBackend, __version__, get_active_backend
from zord_engine import metal_kernels

try:
    import mlx.core as mx
except (ImportError, OSError):
    mx = None


class TestVulkanDispatch(unittest.TestCase):
    def test_selection_order_and_explicit_failure(self):
        metal, vulkan, mlx = metal_kernels._METAL, metal_kernels._VULKAN, metal_kernels._MLX
        with (patch.object(metal, "is_available", return_value=True),
              patch.object(vulkan, "is_available", return_value=True) as ready):
            self.assertIs(get_active_backend(), metal)
            ready.assert_not_called()
            self.assertIs(get_active_backend("vulkan"), vulkan)
        with (patch.object(metal, "is_available", return_value=False),
              patch.object(vulkan, "is_available", return_value=True)):
            self.assertIs(get_active_backend(), vulkan)
            with self.assertRaises(RuntimeError):
                get_active_backend("metal")
        with (patch.object(metal, "is_available", return_value=False),
              patch.object(vulkan, "is_available", return_value=False),
              patch.object(mlx, "is_available", return_value=True)):
            self.assertIs(get_active_backend(), mlx)
            self.assertIs(get_active_backend("mlx"), mlx)
            with self.assertRaises(RuntimeError):
                get_active_backend("vulkan")
        with self.assertRaises(ValueError):
            get_active_backend("invalid")

    def test_missing_library_and_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = VulkanBackend(library_path=Path(tmp) / "missing")
            self.assertFalse(backend.is_available())
            self.assertIn("not found", backend.unavailable_reason)
        self.assertEqual(__version__, "1.20.0")
        self.assertEqual(SERVER_VERSION, __version__)

    def test_shape_and_dtype_validation_without_library(self):
        backend = VulkanBackend(library_path="does-not-exist")
        with self.assertRaises(ValueError):
            backend.fwht64_signed(np.zeros((2, 65)), np.ones(64))
        with self.assertRaises(ValueError):
            backend.fused_swiglu(np.zeros((2, 7)))
        with self.assertRaises(ValueError):
            backend.rmsnorm_gated_sigmoid(np.zeros((2, 64)), np.zeros(64), np.ones(64))
        with self.assertRaises(ValueError):
            backend.rmsnorm_gated_sigmoid(np.zeros(64), np.zeros(64), np.ones(64), eps=-1)
        with self.assertRaises(ValueError):
            backend.qmm_affine(np.ones(64), np.zeros((2, 6), np.int32), None, None, bits=3)
        with self.assertRaises(ValueError):
            backend.qmm_affine(np.ones(64), np.zeros((2, 6), np.uint32),
                               np.ones((2, 1), np.float32), np.zeros((2, 1), np.float16), bits=3)
        self.assertEqual(backend.fused_swiglu(np.empty((8, 0))).shape, (8, 0))


class TestLiveVulkan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = VulkanBackend()
        required = os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1"
        required |= bool(os.environ.get("ZORD_VK_LIBRARY") or os.environ.get("ZORD_VK_SPV_DIR"))
        if not cls.backend.is_available():
            reason = cls.backend.unavailable_reason
            # An optional unbuilt backend can skip; a present but broken build cannot.
            if required or "Vulkan compute library not found:" not in reason:
                raise RuntimeError(reason)
            raise unittest.SkipTest(reason)

    def assertParity(self, actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        self.assertEqual(actual.shape, expected.shape)
        error = float(np.max(np.abs(actual - expected)))
        self.assertLess(error, 1e-4, f"max absolute error: {error}")

    def test_device_info_and_fwht64_signed(self):
        vk = get_active_backend("vulkan")
        self.assertIsInstance(vk, VulkanBackend)
        self.assertEqual(vk.device_info()["backend"], "vulkan")
        self.assertTrue(vk.device_info()["device_name"])
        h = np.ones((1, 1), dtype=np.float32)
        for _ in range(6):
            h = np.block([[h, h], [h, -h]])
        rng = np.random.default_rng(42)
        signs = rng.choice(np.array([-1, 1], np.float32), 64)
        self.assertParity(vk.fwht64_signed(np.eye(64, dtype=np.float32), signs), signs[:, None] * h / 8)
        x = rng.normal(size=(3, 5, 384)).astype(np.float32)[..., ::2]
        ref = ((x.reshape(-1, 64) * signs) @ (h / 8)).reshape(x.shape)
        self.assertParity(vk.fwht64_signed(x, signs), ref)

    def test_swiglu_vector_tiles_and_tail(self):
        rng = np.random.default_rng(43)
        for inter in (1, 4, 13, 64, 259):
            with self.subTest(inter=inter):
                gu = rng.normal(size=(2, 3, 2 * inter)).astype(np.float32)
                g, u = np.split(gu, 2, axis=-1)
                self.assertParity(self.backend.fused_swiglu(gu), g / (1 + np.exp(-g)) * u)

    def test_rmsnorm_reduction(self):
        rng = np.random.default_rng(44)
        for dim in (1, 31, 64, 65, 191, 257):
            with self.subTest(dim=dim):
                x = rng.normal(size=(2, 3, dim)).astype(np.float32) * np.float32(0.01)
                gate = rng.normal(size=x.shape).astype(np.float32)
                weights = rng.normal(size=dim).astype(np.float32)
                eps = 2e-4
                expected = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
                expected = expected * weights / (1 + np.exp(-gate))
                self.assertParity(self.backend.rmsnorm_gated_sigmoid(x, gate, weights, eps), expected)

    def test_qmm_numpy_word_boundaries(self):
        # Basis vectors recover each code independently, including 3-bit
        # values split between words at starting bit offsets 30 and 31.
        codes = np.arange(32, dtype=np.uint32) % 8
        packed_int = sum(int(q) << (3 * i) for i, q in enumerate(codes))
        words = np.array([[(packed_int >> shift) & 0xFFFFFFFF for shift in (0, 32, 64)]], np.uint32)
        scales = np.array([[0.5]], np.float16).view(np.uint16)
        biases = np.array([[-1]], np.float16)
        out = self.backend.qmm_affine(np.eye(32, dtype=np.float32), words, scales, biases, 32, 3)
        self.assertParity(out, (codes * 0.5 - 1)[:, None])

    @unittest.skipIf(mx is None, "MLX not installed; cannot run the MLX producer/reference")
    def test_qmm_all_six_mlx_packing_variants_gemv_and_gemm(self):
        rng = np.random.default_rng(45)
        for gs in (32, 64):
            # Both shapes have odd metadata counts; In=160 also exercises
            # the group_size=32 workgroup tail after two full 64-element blocks.
            width = 160 if gs == 32 else 192
            w = mx.array(rng.normal(size=(11, width)).astype(np.float16))
            for bits in (2, 3, 4):
                w_q, scales, biases = mx.quantize(w, group_size=gs, bits=bits)
                self.assertEqual(w_q.shape, (11, width * bits // 32))
                self.assertEqual(w_q.dtype, mx.uint32)
                self.assertEqual(scales.dtype, mx.float16)
                self.assertEqual(biases.dtype, mx.float16)
                for rows in (1, 3):
                    with self.subTest(bits=bits, group_size=gs, rows=rows):
                        x = mx.array(rng.normal(size=(rows, width)).astype(np.float32))
                        ref = mx.quantized_matmul(x, w_q, scales, biases, transpose=True,
                                                  bits=bits, group_size=gs)
                        actual = self.backend.qmm_affine(x, w_q, scales, biases, gs, bits)
                        self.assertIsInstance(actual, mx.array)
                        self.assertParity(actual, ref)

    def test_repeated_dispatch_does_not_read_stale_buffers(self):
        # Reuse the same context/buffers, alternate shapes and kernel pipelines.
        signs = np.ones(64, np.float32)
        for step in range(1, 9):
            x = np.zeros((step, 64), np.float32)
            x[:, 0] = step
            self.assertParity(self.backend.fwht64_signed(x, signs), np.full_like(x, step / 8))
            gu = np.tile([0., step], (9 - step, 1)).astype(np.float32)
            self.assertParity(self.backend.fused_swiglu(gu), np.zeros_like(gu[:, :1]))


if __name__ == "__main__":
    unittest.main()
