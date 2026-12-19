"""Small live coverage for the v1.19 split-dot and multi-projection paths."""

import mlx.core as mx
import numpy as np
import pytest

from zord_engine import deepseek_loader as loader, metal_kernels as kernels


@pytest.mark.skipif(not mx.metal.is_available(), reason='requires Metal')
def test_multi_projection_independent_bases_and_epilogues(monkeypatch):
    oracle = pytest.importorskip('exl3_mlx.linear').EXL3Linear
    rng = np.random.default_rng(119)
    k = 640  # uneven blocks in the one-launch K partition
    x = mx.array(rng.normal(0, .03, (1, 4, k)).astype(np.float32))
    weights = []
    for i, n in enumerate((128, 512, 256)):
        ring = mx.array(rng.integers(0, 65536, (k//16, n//16, 64), dtype=np.uint16))
        suh = mx.array(rng.choice([-1., 1.], k).astype(np.float32))
        svh = mx.array(rng.normal(0, .12, n).astype(np.float32))
        weights.append(loader.EXL3LinearAdapter(ring, suh, svh,
                        out_scales=mx.full((n,), .5) if i == 1 else None,
                        bias=mx.full((n,), .01) if i == 2 else None))
    packed, splits = loader.fuse_exl3_projections(weights)
    assert splits == (128, 640)
    calls = []
    create = kernels._metal_kernel

    def record(name, *args):
        calls.append(name)
        return create(name, *args)

    monkeypatch.setattr(kernels, '_metal_kernel', record)
    actual = packed(x)
    assert calls == ['exl3_mul1_qmm_multi']
    for i, (start, stop) in enumerate(zip((0, *splits), (*splits, packed.out_features))):
        w = weights[i]
        ref = oracle(w.trellis, w.suh, w.svh, bias=w.bias)(x)
        if w.out_scales is not None:
            ref *= w.out_scales
        assert np.max(np.abs(np.asarray(actual[..., start:stop] - ref))) < 5e-4
        view = packed.projection_view(start, stop)
        assert np.max(np.abs(np.asarray(view(x) - ref))) < 5e-4


@pytest.mark.skipif(not mx.metal.is_available(), reason='requires Metal')
@pytest.mark.parametrize('rate', [1.5, 2.5, 3.5, 4., 5., 8.])
def test_wide_split_k_matches_upstream(rate):
    oracle = pytest.importorskip('exl3_mlx.linear').EXL3Linear
    rng = np.random.default_rng(120)
    k, n = 1152, 1024
    bits = rng.integers(0, 65536, (k//16, n//16, int(rate*16)), dtype=np.uint16)
    # Offset the ring base by one uint32; no alignment assumption.
    ring = mx.array(np.pad(bits.ravel(), (2, 0)))[2:].reshape(bits.shape)
    suh, svh = [mx.array(rng.choice([-0.05, 0.05], a).astype(np.float32)) for a in (k, n)]
    x = mx.array(rng.normal(0, .2, (2, k)).astype(np.float32))
    scale, bias = mx.full((n,), .4), mx.full((n,), .023)
    got = kernels.exl3_mul1_qmm_metal(x, ring, suh, svh, out_scales=scale, bias=bias)
    want = oracle(ring, suh, svh)(x) * scale + bias
    assert np.max(np.abs(np.asarray(got - want))) < 5e-4
