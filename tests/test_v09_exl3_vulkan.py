"""Live EXL3 tests against the actual Metal implementation, using only small tiles."""
from __future__ import annotations

from contextlib import ExitStack
import os
import unittest

import numpy as np

from zord_engine import VulkanBackend, VulkanEXL3Linear


def _fixture(bpw, *, seed=91, k=256, n=384):
    rng = np.random.default_rng(seed)
    # Nontrivial words exercise wrapped and inter-word states, independent tiles,
    # signed I16 checkpoint storage and the odd/even increments at half bitrates.
    trellis = rng.integers(0, 65536, (k // 16, n // 16, int(bpw * 16)), dtype=np.uint16).view(np.int16)
    suh = rng.choice(np.array([-1, 1], np.float16), k)
    svh = rng.choice(np.array([-1, 1], np.float16), n) * rng.uniform(.25, 1.5, n).astype(np.float16)
    scales = rng.uniform(.25, 1.25, n).astype(np.float32)
    x = rng.standard_normal((9, 2 * k), dtype=np.float32)[:, ::2]  # strided host input
    return x, trellis, suh, svh, scales


class TestEXL3Validation(unittest.TestCase):
    def test_bad_arguments_without_vulkan(self):
        vk = VulkanBackend(library_path="missing")
        x, t, u, v, s = _fixture(1.5)
        for args in ((x, t[..., :-1], u, v, s), (x, t.astype(np.uint32), u, v, s),
                     (x[..., :-1], t, u, v, s), (x, t, u[:-1], v, s), (x, t, u, v, s[:, None])):
            with self.assertRaises(ValueError):
                vk.exl3_mul1_qmm(*args)
        with self.assertRaisesRegex(ValueError, "codebook"):
            VulkanEXL3Linear(t, u, v, codebook="mcg", backend=vk)
        self.assertEqual(vk.exl3_mul1_qmm(x[:0], t, u, v).shape, (0, v.size))


class TestLiveEXL3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vk = VulkanBackend()
        required = os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1"
        required |= bool(os.environ.get("ZORD_VK_LIBRARY") or os.environ.get("ZORD_VK_SPV_DIR"))
        if not cls.vk.is_available():
            reason = cls.vk.unavailable_reason
            if required or "Vulkan compute library not found:" not in reason:
                raise RuntimeError(reason)
            raise unittest.SkipTest(reason)

    def test_live_against_real_metal(self):
        try:
            import mlx.core as mx
            from exl3_mlx.linear import EXL3Linear
        except (ImportError, OSError) as exc:
            if os.environ.get("ZORD_EXL3_REQUIRE_METAL") == "1":
                raise
            self.skipTest(str(exc))
        if not mx.metal.is_available():
            if os.environ.get("ZORD_EXL3_REQUIRE_METAL") == "1":
                self.fail("MLX Metal is not available")
            self.skipTest("MLX Metal is not available")
        maximum = 0.0
        for bpw in (1, 1.5, 2, 2.5, 3, 4, 5, 6):
            x, t, u, v, s = _fixture(bpw, seed=92 + int(2 * bpw))
            ref = EXL3Linear(*(mx.array(a) for a in (t, u, v)), codebook="mul1", chunk_size=128)
            for m in (1, 4, 9):
                for scales in (None, s):
                    with self.subTest(bpw=bpw, m=m, scales=scales is not None):
                        expected = ref(mx.array(x[:m]))
                        if scales is not None:
                            expected = expected * mx.array(scales)
                        actual = self.vk.exl3_mul1_qmm(x[:m], t, u, v, scales)
                        error = float(np.max(np.abs(actual - np.asarray(expected))))
                        self.assertLess(error, 5e-3)
                        maximum = max(maximum, error)
        print(f"\nEXL3 mul1 on {self.vk.device_info()['device_name']}: max_abs_diff={maximum:.8g}")

    def test_resident_handles_and_adapter(self):
        x, t, u, v, s = _fixture(2.5)
        x = x[:4]
        k, n = u.size, v.size
        vk = self.vk
        expected = vk.exl3_mul1_qmm(x, t, u, v, s)
        bias = np.linspace(-1, 1, n, dtype=np.float32)
        with ExitStack() as stack:
            def retain(handle):
                stack.callback(vk.free, handle)
                return handle

            xh, th, uh, vh, sh = tuple(retain(vk.upload_bytes(a)) for a in (
                x, t, u.astype(np.float32), v.astype(np.float32), s,
            ))
            out = retain(vk.alloc(expected.nbytes))
            dims = dict(m=x.shape[0], in_features=k, out_features=n, bpw=2.5)
            vk.exl3_mul1_qmm_resident(xh, th, uh, vh, out, out_scales=sh, **dims)
            y = np.frombuffer(vk.download_bytes(out, expected.nbytes), np.float32).reshape(expected.shape)
            np.testing.assert_array_equal(y, expected)
            with self.assertRaisesRegex(RuntimeError, "alias"):
                vk.exl3_mul1_qmm_resident(xh, th, uh, vh, xh, **dims)
            with self.assertRaisesRegex(RuntimeError, "too small"):
                vk.exl3_mul1_qmm_resident(xh, th, uh, vh, sh, **dims)
            with self.assertRaisesRegex(RuntimeError, "Invalid Vulkan resident handle"):
                vk.exl3_mul1_qmm_resident(xh, 2**64 - 1, uh, vh, out, **dims)

            adapter = VulkanEXL3Linear(t.view(np.uint16), u, v, bias=bias, out_scales=s, backend=vk)
            stack.callback(adapter.close)
            self.assertEqual((adapter.in_features, adapter.out_features, adapter.bpw), (k, n, 2.5))
            np.testing.assert_array_equal(adapter(x.reshape(2, 2, k)), (expected + bias).reshape(2, 2, n))
            adapter.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                adapter(x)
            staged = VulkanEXL3Linear(t, u, v, out_scales=s, backend=vk, resident=False)
            stack.callback(staged.close)
            np.testing.assert_array_equal(staged(x), expected)


if __name__ == "__main__":
    unittest.main()
