"""Shared, MLX-free final hidden-state normalization."""
from __future__ import annotations

import numpy as np


def normalize_embedding(hidden) -> np.ndarray:
    # Accumulate in double precision even for very small or large FP32 states.
    row = np.asarray(hidden, dtype=np.float32).reshape(-1).astype(np.float64)
    norm = np.linalg.norm(row)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Cannot normalize a zero or non-finite hidden state")
    return (row / norm).astype(np.float32)
