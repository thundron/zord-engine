"""Synthetic exact-parity checks for multi-row Metal HC."""

import pytest

mx = pytest.importorskip("mlx.core")

from zord_engine import metal_kernels as kernels, qwen4_runtime as runtime
from zord_engine.speculative import CandidateTree

from test_zord_v120_qwen4_hc import _checkpoint_hc, _decode_weights, _same, _samples


def _batch_metal_only():
    if not (kernels._metal_ready() and kernels._qwen4_hc_batch_steel_compatible()):
        pytest.skip("multi-row HC is tested only on MLX 0.32.4 / Apple M4 Max")


@pytest.mark.parametrize("rows", [2, 4, 7, 8, 9, 16])
@pytest.mark.parametrize("h,r,shared_norm", [(2048, 256, False), (576, 128, True)])
def test_batch_hc_exact(rows, h, r, shared_norm):
    _batch_metal_only()
    cfg = runtime.Qwen4Config(hidden_size=h, hc_lowrank=r)
    rand = _samples(1729 + rows)
    hc, _ = _checkpoint_hc(cfg, rand, shared_norm=shared_norm)
    x = rand((1, rows, 8 * h), 1.0)[..., ::2]
    for with_inject in (False, True):
        inj = hc.w_inject if with_inject else None
        assert kernels._qwen4_hc_batch_supported(
            x, hc.hc_norm, hc.w_down, hc.w_up, inj, 4, h,
        )
        ref = runtime._qwen4_gated_residual_reference(
            x, hc.hc_norm, hc.w_down, hc.w_up, inj, 4, h, cfg.rms_norm_eps,
        )
        out = kernels._qwen4_gated_residual_batch(
            x, hc.hc_norm, hc.w_down, hc.w_up, inj, h, cfg.rms_norm_eps,
        )
        if with_inject:
            assert out[1] is x
            _same(ref[0], out[0])
            _same(ref[2], out[2])
        else:
            _same(ref, out)


def test_batch_hc_gating_and_fallback(monkeypatch):
    _batch_metal_only()
    monkeypatch.setenv("ZORD_HC_MEGAKERNEL", "1")
    monkeypatch.setenv("ZORD_HC_BATCH", "0")
    cfg = runtime.Qwen4Config(hidden_size=576, hc_lowrank=128)
    rand = _samples(123)
    hc, _ = _checkpoint_hc(cfg, rand)
    rt = runtime.Qwen4Runtime(_decode_weights())
    try:
        calls = []
        batch = runtime._qwen4_gated_residual_batch

        def counted(*args, **kwargs):
            calls.append(args[0].shape)
            return batch(*args, **kwargs)

        monkeypatch.setattr(runtime, "_qwen4_gated_residual_batch", counted)
        x = rand((1, 4, 4 * cfg.hidden_size), 1.0)
        ref = rt._apply_hc(x, hc)
        assert calls == []
        rt.use_hc_batch = True
        out = rt._apply_hc(x, hc)
        assert calls == [x.shape]
        for a, b in zip(ref, out):
            _same(a, b)
        calls.clear()
        for unsupported in (x[:, :1], x.swapaxes(0, 1), x.astype(mx.float32),
                            rand((1, 17, 4 * cfg.hidden_size))):
            rt._apply_hc(unsupported, hc)
        rt._apply_hc(x, hc, use_metal=False)
        rt.use_hc_megakernel = False
        rt._apply_hc(x, hc)
        rt.use_hc_megakernel = True
        assert calls == []
        # Multi-row never consumes stale packed projections if fields change.
        hc.w_inject = mx.zeros_like(hc.w_inject)
        ref = rt._apply_hc(x, hc, use_metal=False)
        for a, b in zip(ref, rt._apply_hc(x, hc)):
            _same(a, b)
        assert calls == [x.shape]
        monkeypatch.setattr(kernels, "_qwen4_hc_batch_steel_compatible", lambda: False)
        for a, b in zip(ref, rt._apply_hc(x, hc)):
            _same(a, b)
        assert calls == [x.shape]
    finally:
        rt.close()


def test_batch_and_tree_hc_exact_logits(monkeypatch):
    _batch_metal_only()
    monkeypatch.setenv("ZORD_HC_MEGAKERNEL", "1")
    monkeypatch.delenv("ZORD_HC_BATCH", raising=False)
    rt = runtime.Qwen4Runtime(_decode_weights())
    calls = []
    batch = runtime._qwen4_gated_residual_batch

    def counted(*args, **kwargs):
        calls.append((args[0].shape[1], args[4] is not None))
        return batch(*args, **kwargs)

    monkeypatch.setattr(runtime, "_qwen4_gated_residual_batch", counted)
    tree = CandidateTree(tokens=[1, 2, 3, 4, 5], parents=[-1, 0, -1, 1, 0])

    def run(enabled):
        rt.use_hc_batch = False
        states = [rt.new_state() for _ in range(4)]
        for i, state in enumerate(states):
            rt.step([3 + i, 5, 7], state, last_only=True)
        rt.use_hc_batch = enabled
        batch_logits = rt._step_batch([9, 11, 13, 15], states)
        mx.eval(batch_logits)
        tree_logits, branch = rt.forward_tree(tree, states[0])
        return batch_logits, tree_logits, branch.hidden, *(s.last_hidden for s in states)

    try:
        assert rt.use_hc_batch
        ref = run(False)
        assert calls == []
        out = run(True)
        assert calls == [(4, True)] * 4 + [(4, False)] + [(5, True)] * 4 + [(5, False)]
        for a, b in zip(ref, out):
            _same(a, b)
        for a, b in zip(ref[:2], out[:2]):
            _same(mx.argmax(a, axis=-1), mx.argmax(b, axis=-1))
    finally:
        rt.close()
