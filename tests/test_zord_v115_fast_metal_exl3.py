"""Live v1.15 Metal parity and laziness, isolated from the suite's allocator."""
from __future__ import annotations

import os
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np
import pytest


RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
MIXED = (1.5, 2, 2.5, 3)


def _live(probe, *args):
    p = subprocess.run(
        [sys.executable, "-c", "import runpy,sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])",
         str(Path(__file__)), probe, *map(str, args)],
        capture_output=True, text=True, timeout=90,
    )
    if p.returncode == 77 and os.environ.get("ZORD_EXL3_REQUIRE_METAL") != "1":
        pytest.skip(p.stdout.strip())
    assert p.returncode == 0, p.stdout + p.stderr


def _metal():
    try:
        import mlx.core as mx
        from exl3_mlx.linear import EXL3Linear
        from zord_engine.metal_kernels import _metal_ready
    except (ImportError, OSError):
        print("Optional MLX/EXL3 training oracle unavailable")
        raise SystemExit(77) from None
    if not mx.metal.is_available():
        print("Metal GPU unavailable")
        raise SystemExit(77)
    mx.set_default_device(mx.gpu)
    assert _metal_ready()
    return mx, EXL3Linear


def _rss():
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 300 * 1024**2


def _projection(mx, rng, k, n, rate, extras=True):
    words = rng.integers(0, 65536, (k // 16, n // 16, int(16 * rate)), dtype=np.uint16)
    signs = [mx.array((rng.uniform(.8, 1.1, size) * rng.choice([-1, 1], size)).astype(np.float16))
             for size in (k, n)]
    scale = mx.array(rng.uniform(.035, .06, n).astype(np.float32)) if extras else None
    bias = mx.array(rng.uniform(-.01, .01, n).astype(np.float16)) if extras else None
    return (mx.array(words.view(np.int16) if extras else words), *signs), dict(out_scales=scale, bias=bias)


def _reference(mx, upstream, p, x):
    scales, bias = p.out_scales, p.bias
    impl = upstream(p.trellis, p.suh, p.svh, bias=bias if scales is None else None)
    if scales is None:
        return impl(x)
    y = (impl(x.astype(mx.float32)) * scales.astype(mx.float32)).astype(x.dtype)
    return y if bias is None else y + bias.astype(x.dtype)


def _assert_close(mx, out, ref, legend):
    error = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert error < 5e-4, (legend, error)


def _forbidden(*args, **kwargs):
    pytest.fail("Native inference reconstructed weights or synchronized on the host")


def _linear():
    mx, upstream = _metal()
    import exl3_mlx.linear as training
    from zord_engine import deepseek_loader as loader
    from zord_engine.metal_kernels import exl3_mul1_qmm_metal

    rng = np.random.default_rng(115)
    # 1024 inputs exercise decode split-K; 256 exercises the single-part path.
    for rate in (*RATES, 7, 8):
        k, n = (1024 if rate in (1.5, 2.5, 6) else 256), 384
        args, extras = _projection(mx, rng, k, n, rate, extras=rate != 1)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(loader, "_EXL3Linear", None)
            patch.setattr(loader, "EXL3_MLX_AVAILABLE", False)
            p = loader.EXL3LinearAdapter(*args, **extras)
            assert p._impl is None and not p.requires_host_dispatch
            assert loader._resolve_deepseek_exl3_backend("auto") is None
        for b in (1, 8):
            x = mx.array(rng.normal(0, .04, (1, b, k)).astype(np.float32))
            ref = _reference(mx, upstream, p, x)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(mx, "eval", _forbidden)
                patch.setattr(mx, "custom_function", _forbidden)
                patch.setattr(training, "materialize", _forbidden)
                patch.setattr(training, "reconstruct", _forbidden)
                patch.setattr(loader, "_EXL3Linear", _forbidden)
                actual = p(x)
                direct = exl3_mul1_qmm_metal(x, *args, **extras)
            _assert_close(mx, actual, ref, (rate, b))
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(direct))
        for dtype in (mx.float16, mx.bfloat16):
            v = (x * .08).astype(dtype)
            _assert_close(mx, p(v), _reference(mx, upstream, p, v), (rate, dtype))
        assert p(mx.zeros((0, k))).shape == (0, n)

    from zord_engine.qwen4_loader import _Qwen4EXL3Runtime
    runtime = object.__new__(_Qwen4EXL3Runtime)
    q = loader.EXL3LinearAdapter(p.trellis, p.suh, -p.svh, bias=p.bias, out_scales=p.out_scales)
    packed, splits = runtime._fuse_projection_group((p, q))
    joined = packed(x)
    assert splits == (n,)
    _assert_close(mx, joined[..., :n], _reference(mx, upstream, p, x), "packed first")
    _assert_close(mx, joined[..., n:], _reference(mx, upstream, q, x), "packed second")
    view = runtime._view_fused_projection(packed, n, 2*n)
    _assert_close(mx, view(x), joined[..., n:], "packed view")
    incompatible = loader.EXL3LinearAdapter(p.trellis, -p.suh, p.svh, bias=p.bias, out_scales=p.out_scales)
    assert runtime._fuse_projection_group((p, incompatible)) is None
    _rss()


def _mixed(family):
    mx, upstream = _metal()
    from zord_engine import deepseek_loader as loader
    from zord_engine.metal_kernels import fused_swiglu_metal, fused_swiglu_pair_metal

    rng = np.random.default_rng(116)
    split = family == "deepseek"
    for k, i in ((128, 256), (384, 512)):
        def make(a, b, rate, e):
            arrays, extras = _projection(mx, rng, a, b, rate, extras=e % 2 == 0)
            return loader.EXL3LinearAdapter(*arrays, **extras)

        experts = {}
        for e in (5, 0, 6, 1, 7, 2, 4, 3):
            gate_rate, down_rate = MIXED[e % 4], MIXED[(e + 1) % 4]
            gate = make(k, i if split else 2*i, gate_rate, e)
            down = make(i, k, down_rate, e + 1)
            experts[e] = (gate, make(k, i, MIXED[(e+2) % 4], e), down) if split else (gate, down)
        bank = loader.EXL3MoEBank(8, k, experts=experts, intermediate_size=None if split else i)
        try:
            assert not bank.requires_host_dispatch
            assert bank._gpu_experts.buckets.shape == (4, 7)
            for b in (1, 8):
                x = mx.array(rng.normal(0, .07, (b, k)).astype(np.float32))
                # Nontrivial bucket/local slots plus duplicate and invalid routes.
                indices = np.stack([np.roll([5, 0, 6, 1, 7, 2, 4, 3, 5, -1, 8], j) for j in range(b)])
                w = mx.array(rng.normal(.03, .04, indices.shape).astype(np.float32))
                rows = []
                for token, route in enumerate(indices):
                    terms = []
                    v = x[token:token + 1]
                    for slot, expert in enumerate(route):
                        if expert not in experts:
                            terms.append(mx.zeros((1, k)))
                            continue
                        gate, *rest, down = experts[expert]
                        g = _reference(mx, upstream, gate, v)
                        h = (fused_swiglu_pair_metal(g, _reference(mx, upstream, rest[0], v))
                             if rest else fused_swiglu_metal(g))
                        terms.append(_reference(mx, upstream, down, h) * w[token, slot])
                    rows.append(sum(terms) if split else mx.sum(mx.stack(terms), axis=0))
                ref = mx.concatenate(rows)
                ids = mx.array(indices.astype(np.int64))
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(loader.np, "asarray", _forbidden)
                    patch.setattr(mx, "eval", _forbidden)
                    patch.setattr(loader.EXL3LinearAdapter, "__call__", _forbidden)
                    got = bank.forward_moe(x, ids, w)
                _assert_close(mx, got, ref, (family, k, b))
                np.testing.assert_array_equal(mx.argmax(got, axis=-1).tolist(), mx.argmax(ref, axis=-1).tolist())
            with pytest.raises(ValueError, match="integer"):
                bank.forward_moe(x, ids.astype(mx.float32), w)
            assert bank.forward_moe(x, ids[:, :0], w[:, :0]).shape == x.shape
            invalid = mx.full((b, 1), 2**32 + 1, dtype=mx.uint64)
            assert mx.all(bank.forward_moe(x, invalid, w[:, :1]) == 0).item()
        finally:
            bank.close()
        with pytest.raises(RuntimeError, match="closed"):
            bank.forward_moe(x, ids, w)
    _rss()


def test_live_metal_linear_all_rates():
    _live("_linear")


@pytest.mark.parametrize("family", ["qwen", "deepseek"])
def test_live_metal_bucketed_experts(family):
    _live("_mixed", family)
