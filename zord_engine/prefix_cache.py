"""Bounded LRU of causal prefix snapshots with optional tail rewind points.

A KV length alone is not a causal checkpoint: recurrent, convolution and
position state (and exact-match logits) must come from the same boundary.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class CachedPrefixEntry:
    """Snapshot of a prefilled decode state at `token_count` prefix tokens."""

    prefix_ids: tuple[int, ...]
    state: Any
    last_logits: np.ndarray
    created_at: float
    rewind: dict[int, tuple[Any, np.ndarray]] = field(default_factory=dict)

    @property
    def token_count(self) -> int:
        return len(self.prefix_ids)


class PrefixStateCache:
    """Thread-safe bounded LRU prefix-state cache with longest-prefix matching."""

    def __init__(self, *, max_entries: int = 16, min_prefix_tokens: int = 4,
                 rewind_tokens: int = 4, rewind_bytes: int = 1 << 20):
        self.max_entries = max(0, int(max_entries))
        self.min_prefix_tokens = max(1, int(min_prefix_tokens))
        self.rewind_tokens = max(0, int(rewind_tokens))
        self.rewind_bytes = max(0, int(rewind_bytes))
        self._entries: OrderedDict[tuple[object, tuple[int, ...]], CachedPrefixEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits: int = 0
        self.misses: int = 0
        self.tokens_saved: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def match(self, token_ids: Sequence[int], *, namespace=None) -> tuple[Any | None, np.ndarray | None, int]:
        """Find the longest cached prefix in the caller's optional runtime namespace.

        Returns:
            `(cloned_state, last_logits_if_exact, matched_token_count)`:
              - Exact match (`matched_len == len(token_ids)`): returns `(cloned_state, logits_copy, len)`
                so caller needs ZERO prefill compute!
              - Strict prefix match (`0 < matched_len < len(token_ids)`): returns `(cloned_state, None, matched_len)`
                so caller only prefills `token_ids[matched_len:]`!
              - Miss: returns `(None, None, 0)`.
        """
        if self.max_entries <= 0:
            return None, None, 0
        key = tuple(int(t) for t in token_ids)
        n = len(key)
        if n < self.min_prefix_tokens:
            with self._lock:
                self.misses += 1
            return None, None, 0

        best_key: tuple[object, tuple[int, ...]] | None = None
        best_len = 0
        with self._lock:
            exact_key = namespace, key
            if exact_key in self._entries:
                best_key, best_len = exact_key, n
            else:
                for cached_key in reversed(self._entries):
                    channel, prefix = cached_key
                    if channel != namespace or len(prefix) <= best_len:
                        continue
                    if len(prefix) <= n and key[:len(prefix)] == prefix:
                        best_key, best_len = cached_key, len(prefix)
                        continue
                    rewind = self._entries[cached_key].rewind
                    if not rewind:
                        continue
                    first = min(rewind)
                    end = min(n, max(rewind))
                    if end <= best_len or end < first or key[:first] != prefix[:first]:
                        continue
                    shared = first
                    while shared < end and key[shared] == prefix[shared]:
                        shared += 1
                    position = max((p for p in rewind if best_len < p <= shared), default=0)
                    if position:
                        best_key, best_len = cached_key, position

            if best_key is None:
                self.misses += 1
                return None, None, 0

            entry = self._entries[best_key]
            self._entries.move_to_end(best_key)
            self.hits += 1
            self.tokens_saved += best_len
        # Entries are immutable snapshots. A potentially large fork need not
        # hold the LRU lock, and remains valid after eviction.
        if best_len < entry.token_count:
            aux, logits = entry.rewind[best_len]
            if callable(fork := getattr(entry.state, "_clone_prefix", None)):
                state = fork(best_len, aux)
            else:
                state = entry.state.clone()
                state._rewind_prefix(best_len, aux)
        else:
            state, logits = entry.state.clone(), entry.last_logits
        return state, logits.copy() if best_len == n else None, best_len

    def prefill_suffix(self, ids, state, start, prefill, *, namespace=None, split=None):
        """Append unmatched tokens, optionally retaining bounded, KV-free rewind data."""
        n = len(ids)
        rewind = {}
        if split is not None and start < split < n:
            logits = prefill(ids[start:split], state)
            self.insert(ids[:split], state, logits, namespace=namespace)
            start = split
        if (self.max_entries and self.rewind_tokens and self.rewind_bytes
                and callable(auxiliary := getattr(state, "_prefix_aux", None))
                and (start == 0 or n - start > self.rewind_tokens)):
            # Keep KV only at the terminal snapshot, not one full copy per
            # checkpoint. After a split or hit, a short unmatched suffix uses
            # the normal batch scheduler to avoid extra forward calls.
            boundary = max(start + 1, n - self.rewind_tokens, self.min_prefix_tokens)
            if boundary < n:
                logits = prefill(ids[start:boundary], state)
                start = boundary
                budget = self.rewind_bytes
                while start < n:
                    aux = auxiliary()
                    cost = _nbytes(aux) + logits.nbytes
                    if cost > budget:
                        break
                    rewind[start] = aux, logits.copy()
                    budget -= cost
                    if start + 1 == n:
                        break
                    logits = prefill(ids[start:start + 1], state)
                    start += 1
        logits = prefill(ids[start:], state)
        self.insert(ids, state, logits, namespace=namespace, rewind=rewind)
        return logits

    def insert(
        self, token_ids: Sequence[int], state: Any, last_logits: np.ndarray, *, namespace=None, rewind=None,
    ) -> bool:
        """Snapshot and store `(state, last_logits)` for `token_ids`."""
        if self.max_entries <= 0:
            return False
        key = tuple(int(t) for t in token_ids)
        if len(key) < self.min_prefix_tokens:
            return False

        entry = CachedPrefixEntry(
            prefix_ids=key,
            state=state.clone(),
            last_logits=np.asarray(last_logits, dtype=np.float32).copy(),
            created_at=time.time(),
            rewind=dict(rewind or ()),
        )
        with self._lock:
            cache_key = namespace, key
            self._entries[cache_key] = entry
            self._entries.move_to_end(cache_key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return True

    def to_dict(self) -> dict[str, int]:
        with self._lock:
            return {
                "prefix_cache_entries": len(self._entries),
                "prefix_cache_max_entries": self.max_entries,
                "prefix_cache_hits": self.hits,
                "prefix_cache_misses": self.misses,
                "prefix_tokens_saved": self.tokens_saved,
            }


def _nbytes(value):
    if isinstance(value, dict):
        return sum(map(_nbytes, value.values()))
    if isinstance(value, (list, tuple)):
        return sum(map(_nbytes, value))
    return getattr(value, "nbytes", 0)
