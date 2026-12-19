"""Ownership for request-local Vulkan tensors and immutable causal snapshots."""
from __future__ import annotations

from contextlib import ExitStack, suppress
from math import prod
from threading import RLock
from weakref import WeakSet

import numpy as np


class DeviceStorage:
    """The runtime can invalidate all its tensors, even retained prefix forks."""

    def __init__(self, backend):
        self.backend = backend
        self._live = WeakSet()
        self._lock = RLock()
        self._closed = False

    def allocate(self, shape):
        with self._lock:
            if self._closed:
                raise RuntimeError("Vulkan state storage is closed")
        value = DeviceTensor(self, shape)
        with self._lock:
            if not self._closed:
                self._live.add(value)
                return value
        value.close()
        raise RuntimeError("Vulkan state storage is closed")

    def close(self):
        with self._lock:
            self._closed = True
            live = tuple(self._live)
        with ExitStack() as cleanup:
            for value in live:
                cleanup.callback(value.close)


class DeviceTensor:
    """FP32 storage. Causal auxiliary tensors are immutable once committed."""

    def __init__(self, storage, shape):
        self.storage = storage
        self.shape = tuple(shape)
        self.nbytes = 4 * prod(shape)
        self._handle = storage.backend.buf_create_empty(self.nbytes)

    @property
    def handle(self):
        if self._handle is None:
            raise RuntimeError("Vulkan state tensor is closed")
        return self._handle

    def write(self, data):
        self.storage.backend.buf_write(self.handle, np.ascontiguousarray(data, dtype=np.float32))

    def read_rows(self, start, end):
        out = np.empty((end - start, *self.shape[1:]), dtype=np.float32)
        if out.size:
            offset = start * 4 * prod(self.shape[1:])
            self.storage.backend.buf_read_into(self.handle, out, offset=offset)
        return out

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("A device tensor requires a copy to NumPy")
        out = self.read_rows(0, self.shape[0])
        return out if dtype is None else out.astype(dtype, copy=False)

    def copy(self):
        # Forks can share immutable recurrence/convolution snapshots. The
        # next recorded step always writes a fresh version, including at trim.
        return self

    def close(self):
        with self.storage._lock:
            handle, self._handle = self._handle, None
        if handle is not None:
            self.storage.backend.buf_destroy(handle)

    def __del__(self):
        if hasattr(self, "_handle"):
            with suppress(Exception):
                self.close()


class VulkanDecodeState:
    """Shared lifetime/ownership protocol for the Qwen4 and DeepSeek states."""

    __slots__ = ()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for cache in self._caches():
            cache.close()
        # Replacing dictionaries drops only this state's reference. A fork or
        # a transaction may still own an immutable auxiliary snapshot.
        for name in ("gdn_conv_states", "gdn_recurrent_states", "ple_conv_states", "engram_conv_states"):
            if hasattr(self, name):
                setattr(self, name, {})
        self._device_active = False

    def _check_open(self):
        if self._closed or (self._device_storage is not None and self._device_storage._closed):
            raise RuntimeError("Vulkan decode state is closed")

    def _fork_caches(self, caches, length=None):
        copies = []
        result = {i: cache.fork(copies=copies, length=length) for i, cache in caches.items()}
        if copies:
            with copies[0][0].storage.backend.batch() as recorder:
                for src, dst in copies:
                    recorder.tensor_copy(src.handle, dst.handle, 1, dst.nbytes // 4)
        return result

    def _prefix_aux(self):
        # Forward transitions replace the arrays; retain only the committed
        # causal metadata, not the append-only KV storage.
        return tuple(v.copy() if isinstance(v, dict) else v for v in self._aux())

    def _clone_prefix(self, length, aux):
        return self.fork(length=length, aux=aux)

    def _materialize_device(self):
        for cache in self._caches():
            cache.materialize()
        for name in ("gdn_conv_states", "gdn_recurrent_states", "ple_conv_states", "engram_conv_states"):
            data = getattr(self, name, None)
            if data is not None:
                setattr(self, name, {key: np.asarray(value) for key, value in data.items()})
        self._device_active = False
