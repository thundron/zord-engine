"""Tiny CPU-only probes for DeepSeek's compiled MLA graph and rollback cursor."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4


def test_static_decode_retraces_only_at_capacity_growth(tmp_path, monkeypatch):
    with mx.stream(mx.cpu):
        rt = build_synthetic_deepseek_v4(tmp_path, moe_backend="dense", mla_quant=(None, None))
        try:
            prompt = [i % rt.vocab_size for i in range(254)]
            tokens = [6, 8, 11, 5, 23, 28]
            state = rt.new_state()
            rt.prefill(prompt, state)
            baseline = state.snapshot()
            original = state.clone()
            expected = rt.step(tokens, original.clone())[0]

            visits = []
            run_layer = rt._static_decode_layer

            def count(layer, h, latent, pe, pos):
                visits.append((layer.layer_idx, latent.shape[2]))
                return run_layer(layer, h, latent, pe, pos)

            monkeypatch.setattr(rt, "_static_decode_layer", count)
            got = np.stack([rt.decode_token(token, state) for token in tokens])
            np.testing.assert_allclose(got, expected, atol=5e-4, rtol=0)
            np.testing.assert_array_equal(got.argmax(axis=-1), np.array(expected).argmax(axis=-1))
            assert [cap for layer, cap in visits if layer == 0] == [256, 512]
            assert len([layer for layer, _ in visits if layer == 1]) == len(tokens)  # host Engram

            state.rollback(baseline)
            assert state.seq_len == len(prompt)
            for i, cache in state.mla_caches.items():
                assert cache._static.capacity == 512
                for rows, before in zip(cache.get_kv(mx.float32), original.mla_caches[i].get_kv(mx.float32)):
                    np.testing.assert_array_equal(rows, before)

            rt.compile_decode = False
            replacement = 71
            np.testing.assert_allclose(rt.decode_token(replacement, state),
                                       rt.decode_token(replacement, original), atol=5e-4, rtol=0)
        finally:
            rt.close()
