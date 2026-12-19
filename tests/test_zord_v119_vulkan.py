"""Tiny Vulkan EXL3 checks; the dynamic two-stage shader is the reference."""
from contextlib import ExitStack
import os

import numpy as np
import pytest

from zord_engine._vulkan_common import round_precision
from zord_engine.vulkan_backend import VulkanBackend


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    if not backend.is_available():
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(backend.unavailable_reason)
        pytest.skip(backend.unavailable_reason)
    return backend


@pytest.mark.parametrize("rate,rows", [(3, 4), (4, 1), (5, 3), (6, 8), (7, 5), (8, 1), (10, 4), (16, 8), (7, 9)])
def test_packed_mul1_matches_two_stage(vk, rate, rows):
    # Two K and N blocks exercise the tile stride as well as wrapped states.
    # Ten rows always take the generic two-stage path, including for fixed rates.
    rng = np.random.default_rng(119 + rate)
    k = n = 256
    x = rng.normal(0, .05, (10, k)).astype(np.float32)
    ring = rng.integers(0, 65536, (k // 16, n // 16, 8 * rate), dtype=np.uint16)
    suh, svh = (rng.choice([-1, 1], size).astype(np.float32) for size in (k, n))
    scales = rng.uniform(.1, .9, n).astype(np.float32)
    bias = rng.normal(0, .02, n).astype(np.float32)
    want = vk.exl3_mul1_qmm(x, ring, suh, svh, scales)[:rows]
    raw = vk.exl3_mul1_qmm(x[:rows], ring, suh, svh, scales)
    np.testing.assert_allclose(raw, want, atol=1e-5, rtol=0)

    rounding = "float16" if rate % 2 else "bfloat16"
    with ExitStack() as cleanup:
        def upload(array):
            handle = vk.buf_create(array)
            cleanup.callback(vk.buf_destroy, handle)
            return handle

        operands = [upload(a) for a in (x[:rows], ring, suh, svh, scales, bias)]
        out = vk.buf_create_empty(raw.nbytes)
        cleanup.callback(vk.buf_destroy, out)
        with vk.batch() as recorder:
            recorder.exl3_mul1_qmm_epilogue(*operands, out, rows, k, n, rate, rounding=rounding)
        actual = np.empty_like(raw)
        vk.buf_read_into(out, actual)
    want_typed = round_precision(round_precision(raw, rounding) + round_precision(bias, rounding), rounding)
    np.testing.assert_array_equal(actual, want_typed)
