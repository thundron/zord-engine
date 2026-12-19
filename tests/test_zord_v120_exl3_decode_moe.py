"""Synthetic Metal oracles for the single-token Qwen4 EXL3 launch paths."""

import mlx.core as mx
import numpy as np
import pytest

from zord_engine import deepseek_loader as loader, metal_kernels as kernels


@pytest.fixture(autouse=True)
def metal_device():
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def _matrix(rng, k, n, rate=4, *, extras=True):
    ring = mx.array(rng.integers(0, 65536, (k // 16, n // 16, int(rate * 16)), dtype=np.uint16))
    suh = mx.array(rng.choice([-1., 1.], k).astype(np.float16))
    svh = mx.array(rng.choice([-.09, .09], n).astype(np.float16))
    scale = mx.array(rng.uniform(.25, .6, n).astype(np.float16)) if extras else None
    bias = mx.array(rng.normal(0., .02, n).astype(np.float16)) if extras else None
    return loader.EXL3LinearAdapter(ring, suh, svh, bias=bias, out_scales=scale)


def _same(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)), np.asarray(expected.astype(mx.float32)))


@pytest.mark.parametrize("dtype,gate_dtype", [(mx.bfloat16, mx.bfloat16), (mx.float16, mx.float16),
                                             (mx.float32, mx.bfloat16)])
@pytest.mark.parametrize("k,i", [(2048, 512), (1152, 640), (4096, 384)])
def test_shared_decode_matches_original_projection_rounding(monkeypatch, dtype, gate_dtype, k, i):
    rng = np.random.default_rng(120)
    pack, _ = loader.fuse_exl3_projections((_matrix(rng, k, i), _matrix(rng, k, i, extras=False)))
    down = _matrix(rng, i, k, 3.5)
    x = mx.array(rng.normal(0, .03, (1, k)).astype(np.float32)).astype(dtype)
    gate = mx.array(rng.normal(0, .25, (1, k)).astype(np.float32)).astype(gate_dtype)
    logit = x.astype(gate.dtype) @ gate.T
    original = mx.sigmoid(logit).astype(mx.float32) * down(
        kernels.fused_swiglu_metal(pack(x), round_silu=True)).astype(mx.float32)
    calls, partials = [], []
    create = kernels._metal_kernel

    def record(name, *args):
        calls.append(name)
        kernel = create(name, *args)
        if name != "exl3_shared_decode_dot":
            return kernel

        def observe(**kwargs):
            out = kernel(**kwargs)
            partials.extend(out)
            return out

        return observe

    monkeypatch.setattr(kernels, "_metal_kernel", record)
    actual = pack._shared_decode_metal(x, down, gate)
    assert calls == ["exl3_shared_decode_dot", "exl3_shared_decode_down"]
    _same(actual, original)
    _same(partials[0][-1:].reshape(1, 1).astype(gate_dtype), logit)
    assert pack._shared_decode_metal(x, down, gate.astype(mx.float32)) is None
    assert pack._shared_decode_metal(x, down, mx.ones((2, k), dtype=gate_dtype)) is None
    assert pack._shared_decode_metal(mx.broadcast_to(x, (2, k)), down, gate) is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_routed_decode_matches_resident_without_public_wrapper(monkeypatch, dtype):
    rng = np.random.default_rng(121)
    k, i = 2048, 512
    experts = {e: (_matrix(rng, k, 2 * i, r, extras=e % 2 == 0), _matrix(rng, i, k, r))
               for e, r in enumerate((2.5, 1.5, 2., 2.5))}
    bank = loader.EXL3MoEBank(4, k, experts=experts, intermediate_size=i)
    x = mx.array(rng.normal(0, .07, (1, k)).astype(np.float32)).astype(dtype)
    shared = mx.array(rng.normal(0, .001, (1, k)).astype(np.float32))
    # Exercise multiple bucket offsets, repeated routes, and both invalid IDs.
    ids = mx.array([[3, 0, 1, 2, 3, -1, 2, 4]], dtype=mx.int32)
    weights = mx.array(rng.normal(.03, .04, (1, 8)).astype(np.float32))
    expected = (bank.forward_moe(x, ids, weights) + shared).astype(dtype)
    calls = []
    create = kernels._metal_kernel

    def record(name, *args):
        calls.append(name)
        return create(name, *args)

    def forbid(*args, **kwargs):
        pytest.fail("decode entered the public/host MoE path")

    monkeypatch.setattr(kernels, "_metal_kernel", record)
    monkeypatch.setattr(bank, "_validate_routing", forbid)
    monkeypatch.setattr(bank, "_forward_grouped", forbid)
    actual = bank._forward_decode_metal(x, ids, weights, shared)
    assert calls == ["exl3_gather_decode_gate", "exl3_gather_moe_fused_down", "exl3_gather_decode_merge"]
    _same(actual, expected)
    assert bank._forward_decode_metal(x, ids, weights.astype(mx.float16), shared) is None
    assert bank._forward_decode_metal(x[:, :1024], ids, weights, shared[:, :1024]) is None
    bank.close()
    assert bank._forward_decode_metal(x, ids, weights, shared) is None


def test_run_moe_eager_and_compiled_switches_only_decode(monkeypatch):
    from zord_engine import qwen4_runtime as q

    rng = np.random.default_rng(122)
    k, i, streams, rank = 1024, 256, 2, 32
    width = k * streams

    def w(shape):
        return mx.array(rng.normal(0, .025, shape).astype(np.float32)).astype(mx.bfloat16)

    cfg = q.Qwen4Config(hidden_size=k, hc_count=streams, hc_lowrank=rank, num_hidden_layers=1,
                        layer_types=("full_attention",), ple_layer_index=None, num_experts=4,
                        num_experts_per_tok=4, moe_intermediate_size=i, shared_expert_intermediate_size=i)
    hc = q.HyperConnectionWeights(w((width,)), w((rank, width)), w((width, rank)), w((streams, width)))
    bank = loader.EXL3MoEBank(4, k, intermediate_size=i,
                             experts={e: (_matrix(rng, k, 2*i, 1.5), _matrix(rng, i, k, 2)) for e in range(4)})
    layer = q.Qwen4LayerWeights(0, "full_attention", hc, hc, w((4, k)), _matrix(rng, k, i),
                                _matrix(rng, k, i), _matrix(rng, i, k), w((1, k)), moe_bank=bank)
    rt = q.Qwen4Runtime(q.Qwen4ModelWeights(cfg, w((4, k)), [layer], hc, w((4, k))),
                        own_projection_weights=True)
    h = w((1, 1, width))
    try:
        monkeypatch.setattr(q, "_QWEN4_EXL3_MOE_REFERENCE", True)
        expected = rt._run_moe(layer, h)
        reference_compiled = mx.compile(lambda value: rt._run_moe(layer, value))
        _same(reference_compiled(h), expected)
        two_rows = mx.concatenate([h, -h], axis=1)
        expected_multi = rt._run_moe(layer, two_rows)
        monkeypatch.setattr(q, "_QWEN4_EXL3_MOE_REFERENCE", False)
        _same(rt._run_moe(layer, two_rows), expected_multi)
        _same(rt._run_moe(layer, h, continuous=True), expected)

        def forbid(*args, **kwargs):
            pytest.fail("single-token decode entered the public MoE path")

        monkeypatch.setattr(bank, "forward_moe", forbid)
        _same(rt._run_moe(layer, h), expected)
        compiled = mx.compile(lambda value: rt._run_moe(layer, value))
        _same(compiled(h), expected)
    finally:
        rt.close()
