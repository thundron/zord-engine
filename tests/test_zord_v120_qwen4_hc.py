"""Synthetic exact-parity tests for the four-stream BF16 HC decode path."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from zord_engine import metal_kernels as kernels, qwen4_loader as loader, qwen4_runtime as runtime


def _samples(seed):
    rng = np.random.default_rng(seed)

    def rand(shape, scale=0.1, dtype=mx.bfloat16):
        return mx.array(rng.standard_normal(shape, dtype=np.float32) * scale).astype(dtype)

    return rand


def _checkpoint_hc(cfg, rand, *, shared_norm=False, pack=True, inject=True):
    h, r = cfg.hidden_size, cfg.hc_lowrank
    n = 4 * h
    tensors = {
        "hc.hc_norm.weight": rand((h if shared_norm else n,), dtype=mx.float32 if shared_norm else mx.bfloat16),
        "hc.input_mix_weight_down.weight": rand((r, n)),
        "hc.input_mix_weight_up.weight": rand((n, r)),
        "hc.block_inject_weight.weight": rand((4, n)),
    }
    hc = loader._load_hc_weights(tensors.__getitem__, "hc", cfg, pack=pack, with_inject=inject)
    return hc, tensors


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert mx.array_equal(a, b).item()


def _metal_only():
    if not kernels._metal_ready():
        pytest.skip("Metal unavailable")


def test_hc_loader_keeps_unpacked_fallback(monkeypatch):
    cfg = runtime.Qwen4Config(hidden_size=576, hc_lowrank=128)
    monkeypatch.setattr(loader, "_metal_ready", lambda: False)
    hc, tensors = _checkpoint_hc(cfg, _samples(31))
    assert hc.w_down_inject is None
    assert hc.w_down is tensors["hc.input_mix_weight_down.weight"]
    assert hc.w_inject is tensors["hc.block_inject_weight.weight"]


@pytest.mark.parametrize("h,r,shared_norm", [(576, 128, True), (2048, 256, False)])
def test_hc_megakernel_matches_legacy_and_inject_norm(h, r, shared_norm):
    _metal_only()
    cfg = runtime.Qwen4Config(hidden_size=h, hc_lowrank=r)
    rand = _samples(43)
    hc, tensors = _checkpoint_hc(cfg, rand, shared_norm=shared_norm)
    assert hc.w_down_inject is not None
    _same(hc.w_down, tensors["hc.input_mix_weight_down.weight"])
    _same(hc.w_inject, tensors["hc.block_inject_weight.weight"])
    _same(hc.w_down_inject, mx.concatenate((hc.w_down, hc.w_inject), axis=0))
    x = rand((1, 1, 8 * h), 1.0)[..., ::2]
    delta = rand((1, 1, h))
    gate = mx.sigmoid(rand((1, 1, 4), dtype=mx.float32)) * 2.0
    def supported(x, packed):
        return kernels._qwen4_hc_mega_supported(x, hc.hc_norm, hc.w_down, hc.w_up, hc.w_inject, 4, h, packed)

    assert supported(x, hc.w_down_inject)
    assert not supported(x, None)
    assert not supported(x.astype(mx.float32), hc.w_down_inject)
    assert not supported(mx.broadcast_to(x, (2, 1, 4 * h)), hc.w_down_inject)
    for prior in (None, (delta, gate), (delta.astype(mx.float32), gate)):
        resid = (x if prior is None else
                 runtime._inject_residual(x.reshape(1, 1, 4, h), *prior).reshape(x.shape))
        norm = hc.hc_norm
        old = runtime.qwen4_gated_residual(resid, norm, hc.w_down, hc.w_up, hc.w_inject, 4, h)
        new = kernels._qwen4_gated_residual_mega(x, norm, hc.w_down_inject, hc.w_up, h, cfg.rms_norm_eps,
                                                with_inject=True, prior=prior)
        for a, b in zip(new, old):
            _same(a, b)
        if prior is None:
            assert new[1] is x
        no_inject = kernels._qwen4_gated_residual_mega(x, norm, hc.w_down, hc.w_up, h, cfg.rms_norm_eps,
                                                      with_inject=False, prior=prior)
        _same(no_inject, old[0])


def _decode_weights():
    rand = _samples(8711)
    cfg = runtime.Qwen4Config(
        hidden_size=576, hc_lowrank=128, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], vocab_size=128, ple_layer_index=None,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    )
    h = cfg.hidden_size
    layers = []
    for idx, kind in enumerate(cfg.layer_types):
        gdn = qsa = None
        if idx == 0:
            gdn = runtime.GDNWeights(
                w_qkv=rand((128, h), 0.02), w_z=rand((64, h), 0.02),
                w_b=rand((4, h), 0.02), w_a=rand((4, h), 0.02),
                w_conv=rand((128, 1, 4)), dt_bias=rand((4,)), A_log=rand((4,)),
                norm_w=mx.ones((16,), dtype=mx.bfloat16), w_out=rand((h, 64), 0.02),
            )
        else:
            qsa = runtime.QSAWeights(
                w_q=rand((512, h), 0.02), w_k=rand((128, h), 0.02),
                w_v=rand((128, h), 0.02), w_o=rand((h, 256), 0.02),
                q_norm=rand((64,)), k_norm=rand((64,)),
            )
        layers.append(runtime.Qwen4LayerWeights(
            idx, kind, _checkpoint_hc(cfg, rand)[0], _checkpoint_hc(cfg, rand)[0],
            rand((4, h), 0.02), rand((32, h), 0.02), rand((32, h), 0.02),
            rand((h, 32), 0.02), rand((1, h), 0.02), gdn=gdn, qsa=qsa,
            dense_exp_gu=rand((4, 64, h), 0.02), dense_exp_dn=rand((4, h, 32), 0.02),
        ))
    return runtime.Qwen4ModelWeights(
        cfg, rand((128, h)), layers, _checkpoint_hc(cfg, rand, inject=False)[0], rand((128, h), 0.02),
    )


@pytest.mark.parametrize("compile_decode", [False, True])
def test_hc_decode_legacy_oracle_and_multirow_fallback(monkeypatch, compile_decode):
    _metal_only()
    monkeypatch.setenv("ZORD_HC_MEGAKERNEL", "0")
    rt = runtime.Qwen4Runtime(_decode_weights(), compile_decode=compile_decode)
    calls = []
    mega = runtime._qwen4_gated_residual_mega

    def counted(*args, **kwargs):
        calls.append((kwargs["with_inject"], kwargs.get("prior") is not None))
        return mega(*args, **kwargs)

    monkeypatch.setattr(runtime, "_qwen4_gated_residual_mega", counted)

    def generate():
        state = rt.new_state()
        prefill = rt.step([3, 5, 7], state, last_only=True)
        assert calls == []
        trace = []
        token = int(mx.argmax(prefill).item())
        for _ in range(3):
            logits = rt.step([token], state)
            token = int(mx.argmax(logits).item())
            trace.append((token, logits, state.last_hidden))
        return trace

    try:
        assert not rt.use_hc_megakernel
        off = generate()
        assert calls == []
        rt.use_hc_megakernel = True
        on = generate()
        if compile_decode:
            # MLX can retrace a layer for a new cache shape. Both attention
            # types must still trace the fused residual/MLP seam at least once.
            assert calls.count((True, False)) == calls.count((True, True)) >= 2
            assert calls.count((False, False)) == 3
        else:
            assert calls == ([(True, False), (True, True)] * 2 + [(False, False)]) * 3
        for (off_id, off_logits, off_hidden), (on_id, on_logits, on_hidden) in zip(off, on):
            assert off_id == on_id
            _same(off_logits, on_logits)
            _same(off_hidden, on_hidden)
    finally:
        rt.close()
