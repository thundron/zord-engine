"""Shared branch-local state gathers for the MLX hybrid runtimes."""

from __future__ import annotations

import mlx.core as mx
import numpy as np


def tree_windows(prev, rows, chains):
    """Gather [node, taps, channels] causal convolution windows.

    ``prev`` is the committed tail, ``rows`` are the new nodes, and every
    chain lists a node's ancestors including itself, oldest first. Taking
    ``windows[node, 1:]`` yields exactly the tail to install on acceptance.
    """
    width = prev.shape[1]
    if width == 0:
        return rows[0, :, None, :]
    indices = []
    for chain in chains:
        tail = chain[-(width + 1):]
        indices.append([*range(len(tail) - 1, width), *(width + i for i in tail)])
    combined = mx.concatenate((prev, rows), axis=1)[0]
    return mx.take(combined, mx.array(indices, dtype=mx.int32), axis=0)


def tree_ngram_ids(tokens, chains, history, cfg, multipliers, eos):
    """Use exactly the committed suffix and ancestors of each node (never siblings)."""
    from .qwen4_runtime import compute_ple_ngram_ids

    width = int(cfg["ngram_size"]) - 1
    suffix = list(history[-width:]) if width else []
    prefix = [eos] * (width - len(suffix)) + suffix
    return np.stack([
        compute_ple_ngram_ids(
            np.asarray([*prefix, *(tokens[i] for i in chain)][-(width + 1):], dtype=np.int64), cfg, multipliers,
        )[-1]
        for chain in chains
    ])
