"""Backend-independent validation, sampling and metrics for batched decode."""
from operator import index

import numpy as np


def batch_inputs(token_ids, states, vocab_size):
    ids, states = tuple(map(index, token_ids)), tuple(states)
    if len(ids) != len(states):
        raise ValueError("token_ids and states must have the same length")
    if len({id(state) for state in states}) != len(states):
        raise ValueError("Each batch row requires a distinct decode state")
    if any(not 0 <= token < vocab_size for token in ids):
        raise ValueError("Token id is outside the vocabulary")
    return ids, states


def sampling_inputs(size, temperatures, top_ps, rngs):
    values = tuple(temperatures), tuple(top_ps), tuple(rngs)
    if any(len(value) != size for value in values):
        raise ValueError("temperatures, top_ps and rngs must have one entry per batch row")
    return values


def sample_numpy(logits, temperature, top_p, rng):
    if temperature <= 0:
        return int(np.argmax(logits))
    scores = np.asarray(logits, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    probs = np.exp((scores[order] - scores[order[0]]) / temperature)
    probs /= probs.sum()
    if 0 < top_p < 1:
        keep = np.searchsorted(np.cumsum(probs), top_p) + 1
        order, probs = order[:keep], probs[:keep]
        probs /= probs.sum()
    return int(rng.choice(order, p=probs))


def batching_metrics(runtime):
    scheduler = getattr(runtime, "_batch_scheduler", None)
    if scheduler is not None:
        return scheduler.get_metrics()
    return dict(active_batch_size=0, max_batch_size_seen=0, avg_batch_size=0.0,
                batched_decode_steps=0, total_batched_tokens=0, aggregate_tok_per_sec=0.0)
