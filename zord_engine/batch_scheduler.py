"""Iteration-level scheduling for independent autoregressive requests."""
from __future__ import annotations

import logging
import math
import queue
import time
from collections import deque
from contextlib import contextmanager
from operator import index
from threading import Condition, Event, Thread

import numpy as np

from ._batch_decode import sample_numpy

_DEFAULT_MAX_BATCH_SIZE = 8
MAX_BATCH_SIZE = 16
_log = logging.getLogger(__name__)
_END = object()
_GRANTED = object()


class BatchQueueFull(RuntimeError):
    """All immediately available slots and waiting queue positions are taken."""


class BatchRequest:
    """A per-request output queue and cancellation handle. Close abandoned streams."""

    def __init__(self, scheduler, prompt, limit, temperature, top_p, seed, split, *, exclusive=False):
        self._scheduler = scheduler
        self._output = queue.SimpleQueue()
        self._cancelled = Event()
        self._done = Event()
        self.prompt = prompt
        self.limit = limit
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.split = split
        self.exclusive = exclusive
        # Only the model thread touches these mutable decode fields.
        self.state = self.rng = self.token = None
        self.emitted = 0

    @property
    def done(self):
        return self._done.is_set()

    def cancel(self):
        self._scheduler._cancel(self)

    close = cancel

    def __iter__(self):
        return self.tokens()

    def _receive(self, check_connected):
        while True:
            if check_connected is not None:
                check_connected()
            if self._cancelled.is_set():
                return _END
            try:
                value = self._output.get(timeout=0.025 if check_connected is not None else None)
                return _END if self._cancelled.is_set() else value
            except queue.Empty:
                continue

    def tokens(self, *, check_connected=None):
        """Consume once. Poll the connection even while awaiting prefill or decode."""
        try:
            while True:
                value = self._receive(check_connected)
                if value is _END:
                    return
                if isinstance(value, Exception):
                    raise value
                yield value
        finally:
            self.cancel()


class ContinuousBatchScheduler:
    """One model owner, a bounded FIFO, and one batch decode per iteration.

    Prefill emits the first sampled token. Subsequent ticks consume each lane's
    last emitted token once, unless EOS, cancellation or its token limit already
    released the slot. Non-batch model calls can claim an exclusive FIFO ticket.
    """

    def __init__(self, runtime, *, max_batch_size=_DEFAULT_MAX_BATCH_SIZE, max_queue_depth=16, prefix_cache=None):
        self.max_batch_size = index(max_batch_size)
        self.max_queue_depth = index(max_queue_depth)
        if not 1 <= self.max_batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"max_batch_size must be between 1 and {MAX_BATCH_SIZE}")
        if self.max_queue_depth < 0:
            raise ValueError("max_queue_depth must be non-negative")
        previous = getattr(runtime, "_batch_scheduler", None)
        if previous is not None and not previous._closed:
            raise RuntimeError("The runtime already has a batch scheduler")
        self.runtime = runtime
        self._vocab_size, self._eos = runtime.vocab_size, runtime.eos_token_id
        self.prefix_cache = prefix_cache
        self._cv = Condition()
        self._pending = deque()
        self._active = {}
        self._exclusive = None
        self._closing = self._closed = False
        self._worker = None
        self._max_seen = self._steps = self._tokens = self._rejected = 0
        self._decode_seconds = 0.0
        self._runtime_metrics = {}
        self._snapshot_at = 0.0
        self._snapshot(force=True)
        runtime._batch_scheduler = self

    def _snapshot(self, *, force=False):
        now = time.monotonic()
        if not force and now - self._snapshot_at < 0.25:
            return
        self._snapshot_at = now
        try:
            read = getattr(self.runtime, "get_metrics", None)
            if read is not None:
                snapshot = dict(read())
                snapshot.pop("batching", None)
                with self._cv:
                    self._runtime_metrics = snapshot
        except Exception:
            _log.exception("Could not sample runtime metrics")

    def get_metrics(self):
        with self._cv:
            return dict(active_batch_size=len(self._active), max_batch_size_seen=self._max_seen,
                        avg_batch_size=self._tokens / max(self._steps, 1), batched_decode_steps=self._steps,
                        total_batched_tokens=self._tokens,
                        aggregate_tok_per_sec=self._tokens / max(self._decode_seconds, 1e-9))

    def _waiting_depth(self):
        # Pending tickets that can start immediately reserve slots rather than
        # counting as waiting capacity. An exclusive ticket is a FIFO barrier.
        if self._exclusive is not None:
            return len(self._pending)
        reserved, free = 0, self.max_batch_size - len(self._active)
        for item in self._pending:
            if item.exclusive:
                if not self._active and reserved == 0:
                    reserved = 1
                break
            if reserved == free:
                break
            reserved += 1
        return len(self._pending) - reserved

    def server_metrics(self):
        with self._cv:
            return dict(self._runtime_metrics, batching=self.get_metrics(),
                        active_requests=len(self._active) + int(self._exclusive is not None),
                        queue_depth=self._waiting_depth(), max_queue_depth=self.max_queue_depth,
                        rejected_requests_total=self._rejected)

    def _enqueue(self, item):
        with self._cv:
            if self._closing:
                raise RuntimeError("Batch scheduler is closed")
            self._pending.append(item)
            if self._waiting_depth() > self.max_queue_depth:
                self._pending.pop()
                self._rejected += 1
                raise BatchQueueFull("Model request queue is full")
            if self._worker is None:
                self._worker = Thread(target=self._run, name="zord-batch-decode", daemon=True)
                self._worker.start()
            self._cv.notify()
        return item

    def submit(self, prompt_ids, *, max_new_tokens=32, temperature=0.0, top_p=1.0, seed=42,
               cache_split_prefix_len=None):
        """Enqueue text generation and return an iterable/cancellable BatchRequest."""
        prompt = tuple(index(token) for token in prompt_ids)
        limit, seed = index(max_new_tokens), index(seed)
        t, p = float(temperature), float(top_p)
        if limit < 0 or not math.isfinite(t) or t < 0 or not 0 <= p <= 1:
            raise ValueError("Invalid max_new_tokens, temperature, or top_p")
        if limit and (not prompt or any(not 0 <= token < self._vocab_size for token in prompt)):
            raise ValueError("Prompt must contain in-vocabulary token IDs")
        return self._enqueue(BatchRequest(self, prompt, limit, t, p, seed, cache_split_prefix_len))

    @contextmanager
    def exclusive(self, *, check_connected=None):
        """Run an operation outside the decode loop without racing model buffers."""
        item = self._enqueue(BatchRequest(self, (), 0, 0, 1, 0, None, exclusive=True))
        try:
            if item._receive(check_connected) is not _GRANTED:
                raise RuntimeError("Batch scheduler closed before exclusive admission")
            yield
        finally:
            item.cancel()

    def _cancel(self, item):
        with self._cv:
            if item.done:
                return
            item._cancelled.set()
            if item in self._pending:
                self._pending.remove(item)
                self._finish(item)
            self._cv.notify_all()

    def _finish(self, item, error=None, *, final_token=None):
        state, item.state = item.state, None
        item.prompt, item.rng = (), None
        try:
            close = getattr(state, "close", None)
            if close is not None:
                close()
        except Exception as exc:
            _log.exception("Could not close decode state")
            if error is None:
                error = exc
        with self._cv:
            self._active.pop(item, None)
            item._done.set()
            if final_token is not None and not item._cancelled.is_set():
                item._output.put_nowait(final_token)
            item._output.put_nowait(_END if error is None else error.with_traceback(None))
            self._cv.notify_all()

    def _emit(self, item, token):
        if item._cancelled.is_set():
            self._finish(item)
            return
        item.token = int(token)
        item.emitted += 1
        if item.emitted >= item.limit or item.token == self._eos:
            self._finish(item, final_token=item.token)
        else:
            item._output.put_nowait(item.token)

    def _prefill(self, item):
        if item._cancelled.is_set() or not item.limit:
            self._finish(item)
            return
        try:
            cached = getattr(self.runtime, "prefill_with_prefix_cache", None)
            if self.prefix_cache is not None and callable(cached):
                item.state, logits, _ = cached(item.prompt, self.prefix_cache, cache_split_prefix_len=item.split)
            else:
                item.state = self.runtime.new_state()
                logits = self.runtime.prefill(item.prompt, item.state)
            if item._cancelled.is_set():
                self._finish(item)
                return
            make_rng = getattr(self.runtime, "_new_batch_rng", np.random.default_rng)
            item.rng = make_rng(item.seed) if item.temperature > 0 else None
            sample = getattr(self.runtime, "_sample_batch_prefill", sample_numpy)
            self._emit(item, sample(logits, item.temperature, item.top_p, item.rng))
        except Exception as exc:
            self._finish(item, exc)

    def _decode(self, active):
        ids, states = [item.token for item in active], [item.state for item in active]
        start = time.perf_counter()
        try:
            fast = getattr(self.runtime, "decode_batch_tokens", None)
            if callable(fast):
                tokens = fast(ids, states, temperatures=[i.temperature for i in active],
                              top_ps=[i.top_p for i in active], rngs=[i.rng for i in active])
            else:
                logits = self.runtime.decode_batch(ids, states)
                tokens = [sample_numpy(row, item.temperature, item.top_p, item.rng)
                          for row, item in zip(logits, active, strict=True)]
            tokens = list(map(index, tokens))
            if len(tokens) != len(active) or any(not 0 <= t < self._vocab_size for t in tokens):
                raise ValueError("Batch decode must return one in-vocabulary token per slot")
        except Exception as exc:
            _log.exception("Batch decode failed for %d requests", len(active))
            for item in active:
                self._finish(item, (ValueError if isinstance(exc, ValueError) else RuntimeError)(str(exc)))
            return
        with self._cv:
            self._steps += 1
            self._tokens += len(active)
            self._decode_seconds += time.perf_counter() - start
        for item, token in zip(active, tokens):
            self._emit(item, token)

    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._active or self._pending or self._closing)
                cancelled = [item for item in self._active if item._cancelled.is_set()]
            for item in cancelled:
                self._finish(item)
            for _ in range(self.max_batch_size):
                with self._cv:
                    if not self._pending or len(self._active) == self.max_batch_size:
                        break
                    item = self._pending[0]
                    if item.exclusive and self._active:
                        break
                    self._pending.popleft()
                    if item.exclusive:
                        self._exclusive = item
                        item._output.put_nowait(_GRANTED)
                        self._cv.wait_for(item._cancelled.is_set)
                        self._exclusive = None
                        item._done.set()
                        break
                    self._active[item] = None
                    self._max_seen = max(self._max_seen, len(self._active))
                self._prefill(item)
            with self._cv:
                active = list(self._active)
                closing = self._closing
            runnable = []
            max_seq_len = getattr(self.runtime, "max_seq_len", None)
            for item in active:
                if item._cancelled.is_set():
                    self._finish(item)
                elif max_seq_len is not None and len(item.prompt) + item.emitted - 1 >= max_seq_len:
                    # Reject just the full lane, not the other requests in its batch.
                    self._finish(item, ValueError("Decode state has reached max_seq_len"))
                else:
                    runnable.append(item)
            if runnable:
                self._decode(runnable)
            with self._cv:
                idle = not self._active
            self._snapshot(force=idle)
            if closing and idle:
                return

    def close(self):
        """Cancel queued/active generation and join after the current model operation."""
        with self._cv:
            self._closing = True
            for item in list(self._pending) + list(self._active):
                self._cancel(item)
            self._cv.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join()
        with self._cv:
            # Keep telemetry on the runtime, but don't retain its weights or
            # prefix states through a stopped scheduler / request handle.
            self.runtime = self.prefix_cache = self._worker = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
