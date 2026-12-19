"""Bounded live tests for bucketed Metal MoE (no model checkpoints)."""
from __future__ import annotations

import os
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np
import pytest


def _metal():
    try:
        import mlx.core as mx
        from exl3_mlx.linear import EXL3Linear
    except (ImportError, OSError):
        print("Optional Metal EXL3 oracle unavailable")
        raise SystemExit(77) from None
    if not mx.metal.is_available():
        print("Metal GPU unavailable")
        raise SystemExit(77)
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(0)
    return mx, EXL3Linear


def _peak():
    scale = 1024**2 if sys.platform == "darwin" else 1024
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    assert mib < 300, mib
    return mib


def _bank(mx, rng, k, i, split, rates):
    from zord_engine.deepseek_loader import EXL3LinearAdapter, EXL3MoEBank

    def proj(a, b, rate, extras):
        ring = rng.integers(0, 65536, (a // 16, b // 16, 8 * rate), dtype=np.uint16)
        signs = [mx.array((rng.uniform(.8, 1.1, n) * rng.choice([-1, 1], n)).astype(np.float16))
                 for n in (a, b)]
        scale = mx.array(rng.uniform(.025, .04, b).astype(np.float32)) if extras else None
        bias = mx.array(rng.uniform(-.015, .015, b).astype(np.float16)) if extras else None
        return EXL3LinearAdapter(mx.array(ring), *signs, bias=bias, out_scales=scale)

    experts = {}
    for eid, rate in enumerate(rates):
        # Distinct tuples of gate/up/down rates, with repeated entries to test
        # both bucket offsets and nonzero expert-local slots.
        up_rate = rates[(eid + 2) % len(rates)]
        down_rate = rates[(eid + 4) % len(rates)]
        gate = proj(k, i if split else 2*i, rate, eid % 3 != 0)
        down = proj(i, k, down_rate, eid % 3 != 1)
        experts[eid] = (gate, proj(k, i, up_rate, eid % 3 != 2), down) if split else (gate, down)
    return EXL3MoEBank(len(experts), k, experts=experts, intermediate_size=None if split else i)


def _reference(mx, upstream, bank, x, ids, w, split):
    from zord_engine.metal_kernels import fused_swiglu_metal, fused_swiglu_pair_metal

    def linear(p, v):
        y = upstream(p.trellis, p.suh, p.svh)(v.astype(mx.float32))
        if p.out_scales is not None:
            y = y * p.out_scales
        y = y.astype(v.dtype)
        return y if p.bias is None else y + p.bias.astype(v.dtype)

    rows = []
    for token, routes in enumerate(ids):
        terms = []
        for slot, expert in enumerate(routes):
            if expert not in bank.experts:
                terms.append(mx.zeros((1, x.shape[-1]), dtype=mx.float32))
                continue
            gate, *up, down = bank.experts[expert]
            v = x[token:token + 1]
            g = linear(gate, v)
            h = fused_swiglu_pair_metal(g, linear(up[0], v)) if split else fused_swiglu_metal(g)
            terms.append(linear(down, h).astype(mx.float32) * w[token, slot])
        rows.append(sum(terms) if split else mx.sum(mx.stack(terms), axis=0))
    return mx.concatenate(rows)


def _parity(mode):
    mx, upstream = _metal()
    rng = np.random.default_rng(119)
    split = mode == "split"
    if mode == "nano":
        k, i, b = 2048, 512, 1
        rates = (3, 4) * 4
        slots = [7, 1, 2, 0, 6, 3, 5, 4]
    elif mode in ("sram", "wide"):
        k, i, b = 128, 256 if mode == "sram" else 2176, 1
        rates = (3, 4, 6, 8, 14, 16) * 2
        slots = [6, 11, 1, -1, 5, 2**32 + 3, 2, 4]
    else:
        k, i, b = 640, 384, 2
        rates = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 2, 3, 4, 5, 6)
        slots = [7, 1, 6, 2, -1, 0, 8, 4, 12, 10, 15, 5, 9, 3, 11, 13, 14, 1, len(rates)]
    bank = _bank(mx, rng, k, i, split, rates)
    assert not bank.requires_host_dispatch
    assert bank._gpu_experts.buckets.shape[0] < len(rates)
    ids = np.stack([np.roll(slots, token) for token in range(b)]).astype(np.int64)
    w = rng.uniform(-.1, .2, ids.shape).astype(np.float32)
    w[(ids < 0) | (ids >= len(rates))] = np.nan  # Invalid routes must skip this weight.
    w = mx.array(w)
    inp = mx.array(rng.normal(0, .04, (b, k)).astype(np.float32))
    worst = 0.0
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        x = inp.astype(dtype)
        ref = np.asarray(_reference(mx, upstream, bank, x, ids, w, split))
        got = bank.forward_moe(x, mx.array(ids), w)
        assert got.shape == x.shape and got.dtype == mx.float32
        error = float(np.max(np.abs(np.asarray(got) - ref)))
        assert error < 5e-4, (mode, dtype, error)
        worst = max(worst, error)
    print(f"Metal {mode}: max absolute error {worst:.3g}, peak RSS {_peak():.1f} MiB")


@pytest.mark.parametrize("mode", ["nano", "packed", "split", "sram", "wide"])
def test_live_gather_moe_metal(mode):
    p = subprocess.run(
        [sys.executable, "-c", "import runpy,sys; runpy.run_path(sys.argv[1])['_parity'](sys.argv[2])",
         str(Path(__file__)), mode], capture_output=True, text=True, timeout=90,
    )
    if p.returncode == 77 and os.environ.get("ZORD_EXL3_REQUIRE_METAL") != "1":
        pytest.skip(p.stdout.strip())
    assert p.returncode == 0, p.stdout + p.stderr
    print(p.stdout.strip())
