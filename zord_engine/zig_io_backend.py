"""Optional ctypes bridge to the Zig I/O kernels and suffix automaton.

CDLL releases the GIL for every native call. NumPy owns the buffers, and
callers must keep file descriptors open until the synchronous call returns.
"""
from __future__ import annotations

from array import array
import ctypes as ct
import errno
from functools import lru_cache
import operator
import os
from pathlib import Path
import sys
import threading
from typing import TYPE_CHECKING
from weakref import finalize

import numpy as np

if TYPE_CHECKING:
    from .hayate import HayatePLETable, HayateQuantizer

_WINDOWS = sys.platform == "win32"
_ABI_VERSION = 2 if _WINDOWS else 1
_BPW = {2.0: (20, 4), 2.5: (25, 6), 3.0: (30, 8), 4.0: (40, 16)}
_LIBRARY_NAME = {"darwin": "libzord_io.dylib", "win32": "zord_io.dll"}.get(sys.platform, "libzord_io.so")
_DEFAULT_LIBRARY = Path(__file__).with_name("zig_io") / "zig-out" / "lib" / _LIBRARY_NAME


def _file_arg(fd: int) -> int:
    if _WINDOWS:
        import msvcrt

        return msvcrt.get_osfhandle(fd)
    return fd


def _status(status: int, operation: str) -> None:
    if status == -1:
        raise OSError(errno.EIO, f"{operation}: short read")
    if status == -2:
        raise IndexError(f"{operation}: record ID out of range")
    if status:
        raise OSError(status, f"{operation}: {os.strerror(status)}")


def _unsigned(value: int, name: str, bits: int = 64) -> int:
    n = operator.index(value)
    if not 0 <= n < 1 << bits:
        raise ValueError(f"{name} out of range: {n}")
    return n


def _workers(value: int | None) -> int:
    return max(1, min(8, operator.index(value) if value is not None else (os.cpu_count() or 1)))


def _ids(values) -> np.ndarray:
    return np.require(values, dtype=np.int64, requirements=("C", "A"))


def bf16_bits_to_fp32(bits: np.ndarray) -> np.ndarray:
    """Expand uint16 BF16 bit patterns, not uint16 numeric values."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _f32(values: np.ndarray, size: int) -> np.ndarray:
    arr = np.require(values, dtype=np.float32, requirements=("C", "A"))
    if arr.shape != (size,):
        raise ValueError(f"Expected a float32 vector of length {size}, got {arr.shape}")
    return arr


class ZigIOBackend:
    """Probe or use the native codec. Explicit methods fail if it is unavailable."""

    def __init__(self, library_path: str | os.PathLike | None = None):
        self.library_path = Path(library_path or os.environ.get("ZORD_IO_LIBRARY") or _DEFAULT_LIBRARY).absolute()
        self.load_error: OSError | AttributeError | None = None
        self._lib = None
        self._sam_lib = None
        try:
            lib = ct.CDLL(os.fspath(self.library_path))
            lib.zord_io_abi_version.argtypes = []
            lib.zord_io_abi_version.restype = ct.c_uint32
            abi = lib.zord_io_abi_version()
            if abi != _ABI_VERSION:
                raise OSError(f"incompatible Zig I/O ABI: expected {_ABI_VERSION}, got {abi}")
            i, u, z, w, p = ct.c_int, ct.c_uint32, ct.c_size_t, ct.c_uint64, ct.c_void_p
            f = z if _WINDOWS else i
            lib.zord_hple_decode_rows.argtypes = [f, w, z, z, z, z, u, w, p, p, p, z, p]
            lib.zord_hple_encode_chunk.argtypes = [p, u, z, z, u, p, p, p, z, p, p]
            lib.zord_zmoe_pread_batch.argtypes = [f, w, z, p, z, z, p, p]
            for call in (lib.zord_hple_decode_rows, lib.zord_hple_encode_chunk, lib.zord_zmoe_pread_batch):
                call.restype = i
            self._lib = lib
        except (OSError, AttributeError) as exc:
            self.load_error = exc
        else:
            # SAM is an additive ABI extension. Older I/O libraries still
            # accelerate the existing codecs and use the Python matcher.
            try:
                _bind_sam(lib)
            except AttributeError:
                pass
            else:
                self._sam_lib = lib

    def is_available(self) -> bool:
        return self._lib is not None

    def _require(self):
        if self._lib is None:
            raise RuntimeError(
                f"Zig I/O library unavailable at {self.library_path}: {self.load_error}. "
                "Build zord_engine/zig_io with `zig build -Doptimize=ReleaseFast` "
                "or point ZORD_IO_LIBRARY at a compatible build."
            ) from self.load_error
        return self._lib

    def decode_rows(self, table: HayatePLETable, row_ids: np.ndarray | list[int]) -> np.ndarray:
        """Decode file-backed rows. Preserve the index shape and order, including duplicates."""
        lib = self._require()
        if table.block_size != 128 or table.n_blocks < 1 or table.dim != table.n_blocks * 128:
            raise ValueError("Zig .hple decode requires a valid block_size=128 layout")
        ids = _ids(row_ids)
        out = np.empty((*ids.shape, table.dim), dtype=np.float32)
        if not ids.size:
            return out
        fd = table._fd
        if fd is None:
            raise RuntimeError("HayatePLETable has been closed")
        q = table.quantizer
        signs = _f32(q.signs, 128)
        bpw_code, levels = _BPW[table.bpw]
        codebook = _f32(q.codebook, levels)
        status = lib.zord_hple_decode_rows(
            _file_arg(fd), _unsigned(table.data_offset, "data_offset"), _unsigned(table.row_bytes, "row_bytes"),
            _unsigned(table.code_bytes_per_row, "code_bytes_per_row"), table.n_blocks, table.block_size,
            bpw_code, _unsigned(table.num_rows, "num_rows"), signs.ctypes.data,
            codebook.ctypes.data, ids.ctypes.data, ids.size, out.ctypes.data,
        )
        _status(status, ".hple decode")
        return out

    def encode_chunk(
        self, rows: np.ndarray, quantizer: HayateQuantizer, *, workers: int | None = None,
        reference_parity: bool = True,
    ) -> np.ndarray:
        """Encode `[nr, n_blocks*128]` FP32 or raw uint16 BF16 to uint8 `.hple` rows.

        Near decision boundaries, replay only flagged blocks with the NumPy
        reference. Set `reference_parity=False` for the standalone Zig kernel
        with no replay; FP32 order can change a code or FP16 rounding at ties.
        """
        lib = self._require()
        q = quantizer
        if q.block_size != 128:
            raise ValueError("Zig .hple encode requires block_size=128")
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] == 0 or rows.shape[1] % 128:
            raise ValueError(f"Expected [nr, n_blocks*128], got {rows.shape}")
        if rows.dtype.kind == "u" and rows.dtype.itemsize == 2:
            dtype, kind = np.uint16, 1
        elif rows.dtype.kind == "f" and rows.dtype.itemsize == 4:
            dtype, kind = np.float32, 0
        else:
            raise TypeError("Zig .hple encode expects float32 or uint16 BF16 bits")
        arr = np.require(rows, dtype=dtype, requirements=("C", "A"))
        nr, dim = arr.shape
        nb = dim // 128
        signs = _f32(q.signs, 128)
        bpw_code, levels = _BPW[q.bpw]
        codebook, mids = _f32(q.codebook, levels), _f32(q.midpoints, levels - 1)
        out = np.empty((nr, nb * (q.code_bytes + 2)), dtype=np.uint8)
        flags = np.empty(nr * nb, dtype=np.uint8) if reference_parity else None
        status = lib.zord_hple_encode_chunk(
            arr.ctypes.data, kind, nr, nb, bpw_code, signs.ctypes.data,
            codebook.ctypes.data, mids.ctypes.data, _workers(workers), out.ctypes.data,
            flags.ctypes.data if flags is not None else None,
        )
        _status(status, ".hple encode")
        if flags is not None and (idx := np.flatnonzero(flags)).size:
            blocks = arr.reshape(-1, 128)
            # Keep GEMM rather than GEMV when replaying one block from a batch.
            subset = blocks[idx] if idx.size > 1 or len(blocks) == 1 else blocks[np.repeat(idx, 2)]
            if kind:
                subset = bf16_bits_to_fp32(subset)
            codes, scales = q.encode_blocks(subset)
            code_cols = nb * q.code_bytes
            row, block = np.divmod(idx, nb)
            out[:, :code_cols].reshape(nr, nb, q.code_bytes)[row, block] = codes[:idx.size]
            scale_bytes = scales[:idx.size].astype("<f2", copy=False).view(np.uint8).reshape(-1, 2)
            out[:, code_cols:].reshape(nr, nb, 2)[row, block] = scale_bytes
        return out

    def pread_batch(
        self, fd: int, data_offset: int, expert_bytes: int, expert_ids: np.ndarray | list[int],
        *, workers: int | None = None, timings_ns: np.ndarray | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read records into a contiguous uint8 `[count, expert_bytes]` output array.

        A caller may supply `out` and/or a uint64 array for per-read nanoseconds.
        Ignore all buffer contents on failure, since some reads may have run.
        """
        lib = self._require()
        offset = _unsigned(data_offset, "data_offset")
        stride = _unsigned(expert_bytes, "expert_bytes", 8 * ct.sizeof(ct.c_size_t))
        if not stride:
            raise ValueError("expert_bytes must be positive")
        ids = _ids(expert_ids)
        if ids.ndim != 1:
            raise ValueError("expert_ids must be one-dimensional")
        shape = (ids.size, stride)
        if out is None:
            out = np.empty(shape, dtype=np.uint8)
        elif not _valid_output(out, shape, np.uint8) or np.may_share_memory(out, ids):
            raise ValueError("out must be a separate writable contiguous uint8 array of shape [count, expert_bytes]")
        if timings_ns is not None:
            if (not _valid_output(timings_ns, ids.shape, np.uint64)
                    or np.may_share_memory(timings_ns, out) or np.may_share_memory(timings_ns, ids)):
                raise ValueError("timings_ns must be a separate writable contiguous uint64 array of shape [count]")
        status = lib.zord_zmoe_pread_batch(
            _file_arg(fd), offset, stride, ids.ctypes.data, ids.size, _workers(workers), out.ctypes.data,
            timings_ns.ctypes.data if timings_ns is not None else None,
        )
        _status(status, ".zmoe pread batch")
        return out


def _valid_output(arr: np.ndarray, shape: tuple[int, ...], dtype) -> bool:
    return (isinstance(arr, np.ndarray) and arr.dtype == dtype and arr.shape == shape
            and arr.flags.c_contiguous and arr.flags.aligned and arr.flags.writeable)


def _library_stamp(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class _LibraryProbe:
    def __init__(self, path: Path):
        self.path = path
        self._result = (_library_stamp(path), ZigIOBackend(path))

    def get(self) -> ZigIOBackend:
        stamp, backend = self._result
        # Never stat a working library in the decode hot path. But a failed
        # probe must not hide a build that appeared or changed since then.
        if not backend.is_available() and (current := _library_stamp(self.path)) != stamp:
            backend = ZigIOBackend(self.path)
            self._result = (current, backend)
        return backend


@lru_cache(maxsize=4)
def _cached_probe(path: Path) -> _LibraryProbe:
    return _LibraryProbe(path)


def _probe_zig_io_backend() -> ZigIOBackend:
    path = Path(os.environ.get("ZORD_IO_LIBRARY") or _DEFAULT_LIBRARY).absolute()
    return _cached_probe(path).get()


def get_zig_io_backend(*, required: bool = False) -> ZigIOBackend | None:
    """Load the optional default or user-specified library, reusing a successful probe."""
    backend = _probe_zig_io_backend()
    if required:
        backend._require()
    return backend if backend.is_available() else None


def _bind_sam(lib) -> None:
    p, u = ct.c_void_p, ct.c_uint32
    lib.zord_sam_create.argtypes = [u]
    lib.zord_sam_create.restype = p
    for call in (lib.zord_sam_destroy, lib.zord_sam_reset):
        call.argtypes = [p]
        call.restype = None
    lib.zord_sam_extend.argtypes = [p, p, u]
    lib.zord_sam_extend.restype = ct.c_int32
    lib.zord_sam_draft.argtypes = [p, u, u, p]
    lib.zord_sam_draft.restype = u


class _PythonSuffixMatcher:
    """Linear-time reference using the Z-array of the reversed history."""

    def __init__(self):
        self.tokens: list[int] = []
        self.match: tuple[int, int] | None = None

    def extend(self, tokens: np.ndarray) -> None:
        if tokens.size:
            self.tokens.extend(tokens.tolist())
            self.match = None

    def reset(self) -> None:
        self.tokens.clear()
        self.match = None

    def draft(self, min_match_len: int, max_k: int) -> list[int]:
        n = len(self.tokens)
        if min_match_len >= n or max_k == 0:
            return []
        if self.match is None:
            z = array("I", [0]) * n
            rev = self.tokens[::-1]
            lo = hi = length = start = 0
            # Smaller shifts are more recent. On ties retain the first one.
            for i in range(1, n):
                k = min(hi - i, z[i - lo]) if i < hi else 0
                while i + k < n and rev[k] == rev[i + k]:
                    k += 1
                z[i] = k
                if i + k > hi:
                    lo, hi = i, i + k
                if k > length:
                    length, start = k, n - i
                    if k >= n - i - 1:
                        break  # No later shift can improve on this match.
            self.match = length, start
        length, start = self.match
        return self.tokens[start:start + max_k] if length and length >= min_match_len else []


class ZigSuffixAutomaton:
    """Owned incremental token index; falls back if the optional SAM ABI is missing."""

    def __init__(self, max_tokens: int = 1_048_576, *, library_path: str | os.PathLike | None = None):
        self.max_tokens = _unsigned(max_tokens, "max_tokens", 32)
        if not 0 < self.max_tokens <= ((1 << 32) - 2) // 3:
            raise ValueError("max_tokens must be positive and within the SAM index range")
        backend = ZigIOBackend(library_path) if library_path is not None else _probe_zig_io_backend()
        self._lib = backend._sam_lib
        self._lock = threading.Lock()
        self._size = 0
        self._closed = False
        self._finalize = None
        self._fallback = None
        self._handle = None
        if self._lib is None:
            self._fallback = _PythonSuffixMatcher()
        else:
            self._handle = self._lib.zord_sam_create(self.max_tokens)
            if not self._handle:
                raise MemoryError("Could not allocate the Zig suffix automaton")
            self._finalize = finalize(self, self._lib.zord_sam_destroy, self._handle)

    @property
    def is_native(self) -> bool:
        return self._lib is not None

    def __len__(self) -> int:
        return self._size

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("The suffix automaton has been closed")

    def reset(self) -> None:
        with self._lock:
            self._require_open()
            if self._fallback is not None:
                self._fallback.reset()
            else:
                self._lib.zord_sam_reset(self._handle)
            self._size = 0

    def extend(self, tokens) -> None:
        values = np.asarray(tokens)
        if values.ndim != 1:
            raise ValueError("SAM tokens must be one-dimensional")
        if values.size and (values.dtype.kind not in "iu" or int(values.min()) < -(1 << 31)
                            or int(values.max()) >= 1 << 31):
            raise ValueError("SAM tokens must be signed 32-bit integers")
        arr = np.require(values, dtype=np.int32, requirements=("C", "A"))
        with self._lock:
            self._require_open()
            if self._size + arr.size > self.max_tokens:
                raise ValueError("SAM token capacity exceeded")
            if self._fallback is not None:
                self._fallback.extend(arr)
            elif arr.size:
                status = self._lib.zord_sam_extend(self._handle, arr.ctypes.data, arr.size)
                if status == errno.ENOMEM:
                    self._size = 0  # Native resets on allocation failure.
                    raise MemoryError("Could not extend the Zig suffix automaton")
                _status(status, "suffix automaton extend")
            self._size += arr.size

    def draft(self, min_match_len: int = 2, max_k: int = 4) -> list[int]:
        min_match_len = _unsigned(min_match_len, "min_match_len", 32)
        max_k = _unsigned(max_k, "max_k", 32)
        with self._lock:
            self._require_open()
            max_k = min(max_k, self._size - 1)
            if max_k <= 0 or min_match_len >= self._size:
                return []
            if self._fallback is not None:
                return self._fallback.draft(min_match_len, max_k)
            out = np.empty(max_k, dtype=np.int32)
            written = self._lib.zord_sam_draft(self._handle, min_match_len, max_k, out.ctypes.data)
            return out[:written].tolist()

    def close(self) -> None:
        with self._lock:
            if self._finalize is not None:
                self._finalize()
            self._fallback = None
            self._size = 0
            self._closed = True

    def __enter__(self) -> ZigSuffixAutomaton:
        self._require_open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
