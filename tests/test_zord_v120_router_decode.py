"""Operation-group router, GDN and host-token decode contracts."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

mx = pytest.importorskip('mlx.core')

from zord_engine import metal_kernels as kernels
from zord_engine.qwen4_runtime import _decode_ngram_ids, build_synthetic_qwen4, compute_ple_ngram_ids


@pytest.mark.parametrize('shape,k', [((1, 256, 2048), 8), ((4, 33, 128), 8), ((16, 512, 96), 16), ((4, 129, 128), 8)])
@pytest.mark.parametrize('renorm', [True, False])
def test_router_keeps_fp32_scores_and_topk(shape, k, renorm):
    m, e, h = shape
    x = mx.random.normal((m, h), dtype=mx.bfloat16, key=mx.random.key(42))
    w = mx.random.normal((e, h), dtype=mx.bfloat16, key=mx.random.key(91)) * 0.125
    logits = x.astype(mx.float32) @ w.astype(mx.float32).T
    if shape == (1, 256, 2048) and kernels._metal_ready():
        np.testing.assert_array_equal(kernels._moe_router_dot_metal(x, w), logits)
    expected = kernels._softmax_topk_reference(logits, k, renorm)
    actual = kernels.fused_moe_router_topk_metal(x, w, k, renormalize=renorm)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], atol=5e-7, rtol=2e-6)


def test_router_stable_ties_rounded_probabilities_and_fallback():
    # Near-ties round to equal FP32 probabilities; ordering is by expert ID.
    vals = mx.zeros((2, 129)).at[:, 128].add(1e-8)
    for logits in (vals, mx.broadcast_to(mx.arange(129), (17, 129)).astype(mx.float32)):
        k = 8
        i, w = kernels.softmax_topk_renorm_metal(logits, k)
        j, v = kernels._softmax_topk_reference(logits, k, True)
        np.testing.assert_array_equal(i, j)
        np.testing.assert_allclose(w, v, atol=1e-7, rtol=1e-6)
    if kernels._metal_ready():
        np.testing.assert_array_equal(kernels.softmax_topk_renorm_metal(vals, 8)[0][0], np.arange(8))


@pytest.mark.parametrize('dtype', [mx.bfloat16, mx.float16])
def test_single_token_gdn_conv_and_tail(dtype):
    qkv = mx.random.normal((1, 1, 256), dtype=dtype, key=mx.random.key(105))
    tail = mx.random.normal((1, 3, 256), dtype=dtype, key=mx.random.key(496))
    w = mx.random.normal((1, 4, 256), key=mx.random.key(836))
    a, t = kernels.qwen4_gdn_conv_silu_metal(tail, qkv, w, dtype=dtype)
    with patch.object(kernels, '_metal_ready', return_value=False):
        b, u = kernels.qwen4_gdn_conv_silu_metal(tail, qkv, w, dtype=dtype)
    np.testing.assert_allclose(a.astype(mx.float32), b.astype(mx.float32), rtol=1e-3, atol=1e-5)
    np.testing.assert_array_equal(t.astype(mx.float32), u.astype(mx.float32))


@pytest.mark.parametrize('padding_eos', [1, -1])
def test_single_and_packed_ple_hashes_preserve_eos_prefix_and_overflow(padding_eos):
    cfg = dict(ngram_size=4, heads_per_ngram=3, ngram_vocab_size_base=2017, eos_token_id=1)
    eos = cfg['eos_token_id']
    multipliers = np.array([2**61 + 17, -2**58 - 3, 2**56 + 9, -2**53 - 1], dtype=np.int64)
    ids = [127, 3, eos, 321, 76]
    histories = [[], [10, 11], [10, 12, 9], [10, 11, eos, 13], [14, 17, 8, eos]]
    actual = _decode_ngram_ids(ids, histories, cfg, multipliers, padding_eos)
    windows = (np.array([padding_eos] * max(0, 3 - len(h)) + h[-3:] + [tok])
               for h, tok in zip(histories, ids))
    expected = np.stack([compute_ple_ngram_ids(window, cfg, multipliers)[-1] for window in windows])
    np.testing.assert_array_equal(actual, expected)


def test_host_token_lookahead_and_fixed_batch_match_reference(tmp_path):
    r = build_synthetic_qwen4(tmp_path, use_tiered_moe=False, use_hayate_ple=False, kv_hayate=None)
    assert r._ple_layers
    prompt = [4, 8, 15, 16, 23, 42]
    other = [4, 8, 16, 23, 42]

    def generate(queue):
        with patch.object(r, '_queue_host_embeddings', queue):
            return list(r.generate(prompt, max_new_tokens=8, temperature=0))

    def batch(queue):
        states, ids = [], []
        for p in (prompt, other):
            state = r.new_state()
            ids.append(int(np.argmax(r.prefill(p, state))))
            states.append(state)
        with patch.object(r, '_queue_host_embeddings', queue):
            picked = r._decode_batch_greedy_loop(ids, states, 5)
        return picked, [(s.seq_len, s.token_history) for s in states]

    try:
        assert generate(True) == generate(False)
        assert batch(True) == batch(False)
    finally:
        r.close()
