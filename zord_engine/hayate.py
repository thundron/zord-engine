"""HayateQuant Folded-Rotation Codec for External PLE/Engram Tables & Asymmetric QSA KV Cache.

Implements vectorized Gaussian Lloyd-Max quantization (2.0 / 2.5 / 3.0 / 4.0 bpw) with:
  - Deterministic diagonal random sign-flip + orthogonal Walsh-Hadamard block rotation
  - Per-block RMS normalization + optimal scalar gain refit fused into a single FP16 scale
  - Real bit-packed binary storage (2-bit, base-6 2.5-bit, 3-bit, 4-bit) with L1-cache LUT decoders
  - `HayatePLETable`: offline `.hple` packer + lock-free POSIX `os.pread` sub-30us row decoder
  - `HayateKVCache`: incremental single/multi-token `K4/V2` asymmetric KV cache for QSA/GQA attention
"""
from __future__ import annotations

import json
import math
import os
import struct
from operator import index
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx

from .zig_io_backend import bf16_bits_to_fp32, get_zig_io_backend

# Optimal Gaussian N(0, 1) Lloyd-Max centroids matching scripts/qwen4_mlx_engine.py
LLOYD_GAUSS: dict[float, np.ndarray] = {
    2.0: np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float32),
    2.5: np.array([-1.8435, -1.0196, -0.3266, 0.3266, 1.0196, 1.8435], dtype=np.float32),
    3.0: np.array(
        [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519],
        dtype=np.float32,
    ),
    4.0: np.array(
        [
            -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
             0.1284,  0.3880,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326,
        ],
        dtype=np.float32,
    ),
}

_HPLE_MAGIC = b"HPLE0001"
_HADAMARD_CACHE: dict[int, np.ndarray] = {}


def make_hadamard_np(n: int = 128) -> np.ndarray:
    """Return normalized orthogonal Walsh-Hadamard matrix of size n x n (power of 2)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard block_size must be a power of 2, got {n}")
    cached = _HADAMARD_CACHE.get(n)
    if cached is not None:
        return cached
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    h = np.ascontiguousarray(h / math.sqrt(n), dtype=np.float32)
    _HADAMARD_CACHE[n] = h
    return h


def _build_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute L1-resident centroid unpack tables for 2.0, 2.5 (base-6), and 4.0 bpw."""
    vals = np.arange(256, dtype=np.uint16)

    # 2.0 bpw: 4 x 2-bit indices per uint8 -> [256, 4] float32 (4 KB)
    cb2 = LLOYD_GAUSS[2.0]
    lut2 = np.stack(
        [
            cb2[vals & 0x3],
            cb2[(vals >> 2) & 0x3],
            cb2[(vals >> 4) & 0x3],
            cb2[(vals >> 6) & 0x3],
        ],
        axis=-1,
    ).astype(np.float32)

    # 2.5 bpw: 3 x base-6 indices per uint8 (6^3 = 216 <= 256) -> [256, 3] float32 (3 KB)
    cb25 = LLOYD_GAUSS[2.5]
    v_clamped = np.minimum(vals, 215)
    c0 = v_clamped % 6
    c1 = (v_clamped // 6) % 6
    c2 = (v_clamped // 36) % 6
    lut25 = np.stack([cb25[c0], cb25[c1], cb25[c2]], axis=-1).astype(np.float32)

    # 4.0 bpw: 2 x 4-bit indices per uint8 -> [256, 2] float32 (2 KB)
    cb4 = LLOYD_GAUSS[4.0]
    lut4 = np.stack([cb4[vals & 0xF], cb4[(vals >> 4) & 0xF]], axis=-1).astype(np.float32)

    return np.ascontiguousarray(lut2), np.ascontiguousarray(lut25), np.ascontiguousarray(lut4)


_LUT_2BIT_F32, _LUT_25BIT_F32, _LUT_4BIT_F32 = _build_luts()
_SHIFTS_3BIT = np.array([0, 3, 6, 9, 12, 15, 18, 21], dtype=np.uint32)


def code_bytes_per_block(bpw: float, block_size: int = 128) -> int:
    """Exact packed code byte count for one block of `block_size` coordinates (excluding 2B fp16 scale)."""
    if bpw == 2.0:
        if block_size % 4 != 0:
            raise ValueError(f"block_size={block_size} must be divisible by 4 for 2.0 bpw")
        return block_size // 4
    if bpw == 2.5:
        return (block_size + 2) // 3
    if bpw == 3.0:
        if block_size % 8 != 0:
            raise ValueError(f"block_size={block_size} must be divisible by 8 for 3.0 bpw")
        return (block_size // 8) * 3
    if bpw == 4.0:
        if block_size % 2 != 0:
            raise ValueError(f"block_size={block_size} must be divisible by 2 for 4.0 bpw")
        return block_size // 2
    raise ValueError(f"Unsupported bpw={bpw}; expected one of {sorted(LLOYD_GAUSS.keys())}")


class HayateQuantizer:
    """Vectorized HayateQuant folded-rotation block codec (pack/unpack + encode/decode).

    Precomputes the signed Walsh-Hadamard transform matrices:
      - `fwd_mat = signs[:, None] * H`  so forward rotation is `v @ fwd_mat`
      - `inv_mat = H.T * signs[None, :]` so inverse rotation is `(zq * scale) @ inv_mat`
    """

    def __init__(self, bpw: float = 2.5, block_size: int = 128, seed: int = 42):
        bpw = float(bpw)
        if bpw not in LLOYD_GAUSS:
            raise ValueError(f"Unsupported bpw={bpw}; choose from {sorted(LLOYD_GAUSS.keys())}")
        self.bpw = bpw
        self.block_size = int(block_size)
        self.seed = int(seed)
        self.code_bytes = code_bytes_per_block(bpw, self.block_size)
        self.block_bytes = self.code_bytes + 2  # + 1 float16 scale per block

        self.codebook = LLOYD_GAUSS[bpw]
        self.midpoints = np.ascontiguousarray(
            0.5 * (self.codebook[:-1] + self.codebook[1:]), dtype=np.float32
        )

        h = make_hadamard_np(self.block_size)
        rng = np.random.default_rng(self.seed)
        self.signs = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float32), size=(self.block_size,)
        )
        self.fwd_mat = np.ascontiguousarray(self.signs[:, None] * h, dtype=np.float32)
        self.inv_mat = np.ascontiguousarray(h.T * self.signs[None, :], dtype=np.float32)

    @property
    def effective_bpw(self) -> float:
        """Actual storage bits per coordinate including the FP16 block scale."""
        return (self.block_bytes * 8.0) / self.block_size

    def pack_indices(self, idx: np.ndarray) -> np.ndarray:
        """Bit-pack centroid indices `[N, block_size]` (uint8) -> `[N, code_bytes]` (uint8)."""
        n = idx.shape[0]
        b = self.block_size
        idx_u8 = idx.astype(np.uint8, copy=False)

        if self.bpw == 2.0:
            g = idx_u8.reshape(n, b // 4, 4)
            return (g[:, :, 0] | (g[:, :, 1] << 2) | (g[:, :, 2] << 4) | (g[:, :, 3] << 6)).astype(
                np.uint8
            )

        if self.bpw == 2.5:
            n_triples = (b + 2) // 3
            pad = n_triples * 3 - b
            if pad:
                padded = np.zeros((n, n_triples * 3), dtype=np.uint8)
                padded[:, :b] = idx_u8
            else:
                padded = idx_u8
            g = padded.reshape(n, n_triples, 3)
            return (g[:, :, 0] + 6 * g[:, :, 1] + 36 * g[:, :, 2]).astype(np.uint8)

        if self.bpw == 3.0:
            g = idx_u8.reshape(n, b // 8, 8).astype(np.uint32)
            v = (
                g[:, :, 0]
                | (g[:, :, 1] << 3)
                | (g[:, :, 2] << 6)
                | (g[:, :, 3] << 9)
                | (g[:, :, 4] << 12)
                | (g[:, :, 5] << 15)
                | (g[:, :, 6] << 18)
                | (g[:, :, 7] << 21)
            )
            out = np.empty((n, b // 8, 3), dtype=np.uint8)
            out[:, :, 0] = (v & 0xFF).astype(np.uint8)
            out[:, :, 1] = ((v >> 8) & 0xFF).astype(np.uint8)
            out[:, :, 2] = ((v >> 16) & 0xFF).astype(np.uint8)
            return out.reshape(n, self.code_bytes)

        if self.bpw == 4.0:
            g = idx_u8.reshape(n, b // 2, 2)
            return (g[:, :, 0] | (g[:, :, 1] << 4)).astype(np.uint8)

        raise ValueError(f"Unsupported bpw={self.bpw}")

    def unpack_to_centroids(self, packed: np.ndarray) -> np.ndarray:
        """Ultra-fast LUT unpack from `[N, code_bytes]` uint8 directly to `[N, block_size]` float32 centroids."""
        n = packed.shape[0]
        b = self.block_size

        if self.bpw == 2.0:
            return _LUT_2BIT_F32[packed].reshape(n, b)

        if self.bpw == 2.5:
            out = _LUT_25BIT_F32[packed].reshape(n, -1)
            return out[:, :b]

        if self.bpw == 3.0:
            g = packed.reshape(n, b // 8, 3).astype(np.uint32)
            v = g[:, :, 0] | (g[:, :, 1] << 8) | (g[:, :, 2] << 16)
            idx = (v[:, :, None] >> _SHIFTS_3BIT[None, None, :]) & np.uint32(7)
            return self.codebook[idx.reshape(n, b)]

        if self.bpw == 4.0:
            return _LUT_4BIT_F32[packed].reshape(n, b)

        raise ValueError(f"Unsupported bpw={self.bpw}")

    def encode_blocks(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode float array `[..., block_size]` -> `(packed_codes [..., code_bytes], scales_fp16 [...])`."""
        orig_prefix = x.shape[:-1]
        if x.shape[-1] != self.block_size:
            raise ValueError(f"Expected last dim={self.block_size}, got {x.shape[-1]}")
        v = np.ascontiguousarray(x.reshape(-1, self.block_size), dtype=np.float32)

        rot = v @ self.fwd_mat
        rms = np.sqrt(np.mean(rot * rot, axis=-1, keepdims=True) + 1e-12)
        z = rot / rms

        idx = np.searchsorted(self.midpoints, z)
        zq = self.codebook[idx]

        # Optimal scalar gain refit fused directly into the stored FP16 scale!
        num = np.sum(z * zq, axis=-1, keepdims=True)
        den = np.sum(zq * zq, axis=-1, keepdims=True) + 1e-12
        eff_scale = (rms * (num / den)).reshape(-1).astype(np.float16)

        packed = self.pack_indices(idx)
        return packed.reshape(*orig_prefix, self.code_bytes), eff_scale.reshape(orig_prefix)

    def decode_blocks(self, packed: np.ndarray, scales_fp16: np.ndarray) -> np.ndarray:
        """Decode `(packed_codes [..., code_bytes], scales_fp16 [...])` -> float32 `[..., block_size]`."""
        orig_prefix = packed.shape[:-1]
        p2 = packed.reshape(-1, self.code_bytes)
        s2 = scales_fp16.reshape(-1, 1).astype(np.float32)
        zq = self.unpack_to_centroids(p2)
        # Apply scale after or before matmul: scaling [N, 1] * (zq @ inv_mat) saves a write copy!
        v_hat = (zq @ self.inv_mat) * s2
        return v_hat.reshape(*orig_prefix, self.block_size)

    def encode_decode(self, x: np.ndarray) -> np.ndarray:
        """Round-trip compress & reconstruct arbitrary `[..., D]` array where `D % block_size == 0`."""
        orig_shape = x.shape
        dim = orig_shape[-1]
        if dim % self.block_size != 0:
            raise ValueError(f"Last dim {dim} must be divisible by block_size={self.block_size}")
        n_blocks = dim // self.block_size
        blocks = x.reshape(*orig_shape[:-1], n_blocks, self.block_size)
        packed, scales = self.encode_blocks(blocks)
        recon = self.decode_blocks(packed, scales)
        return recon.reshape(orig_shape)


def hayate_encode_blocks(
    x: np.ndarray, bpw: float = 2.5, block_size: int = 128, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Functional helper for one-shot HayateQuant block encoding."""
    return HayateQuantizer(bpw=bpw, block_size=block_size, seed=seed).encode_blocks(x)


def hayate_decode_blocks(
    packed: np.ndarray,
    scales_fp16: np.ndarray,
    bpw: float = 2.5,
    block_size: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Functional helper for one-shot HayateQuant block decoding."""
    return HayateQuantizer(bpw=bpw, block_size=block_size, seed=seed).decode_blocks(
        packed, scales_fp16
    )


def _hple_backend(name: str, block_size: int):
    if name not in ("auto", "numpy", "zig"):
        raise ValueError(f"Unknown .hple backend {name!r}; expected 'auto', 'numpy', or 'zig'")
    if name == "numpy":
        return None
    if block_size != 128:
        if name == "zig":
            raise ValueError("Zig .hple backend requires block_size=128")
        return None
    zig = get_zig_io_backend()
    if zig is None and name == "zig":
        raise RuntimeError("Zig I/O library unavailable; build zord_engine/zig_io first")
    return zig


class HayatePLETable:
    """Compressed external PLE / Engram lookup table (`.hple` binary format) with sub-30us row decoder.

    Binary layout (`.hple`):
      - Bytes 0..7:   Magic `b"HPLE0001"`
      - Bytes 8..11:  Header JSON length (`<I`)
      - Header JSON:  `{num_rows, dim, block_size, n_blocks, bpw, seed, code_bytes_per_row, scale_bytes_per_row, row_bytes, data_offset}`
      - Zero-padding to 64-byte alignment -> `data_offset`
      - Row payload:  Contiguous `num_rows * row_bytes`, where each row is `[packed_codes | fp16_scales]`.

    Reading arbitrary rows uses lock-free POSIX `os.pread` (zero resident RAM, zero file-pointer lock,
    zero SSD writes). Supports optional `preload_to_ram=True` for small/pinned tables.
    """

    def __init__(self, path: str | Path, *, preload_to_ram: bool = False):
        self.path = Path(path)
        self._lock = RLock()
        self._fd: int | None = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            magic = self._read_at(8, 0)
            if magic != _HPLE_MAGIC:
                raise ValueError(f"Invalid .hple magic in {self.path}: {magic!r}")
            hlen = struct.unpack("<I", self._read_at(4, 8))[0]
            if hlen > 64 * 1024:
                raise ValueError(f"Oversized .hple header in {self.path}")
            hdr = json.loads(self._read_at(hlen, 12).decode("utf-8"))
        except Exception:
            os.close(self._fd)
            self._fd = None
            raise

        self.num_rows: int = int(hdr["num_rows"])
        self.dim: int = int(hdr["dim"])
        self.block_size: int = int(hdr["block_size"])
        self.n_blocks: int = int(hdr["n_blocks"])
        self.bpw: float = float(hdr["bpw"])
        self.seed: int = int(hdr["seed"])
        self.code_bytes_per_row: int = int(hdr["code_bytes_per_row"])
        self.scale_bytes_per_row: int = int(hdr["scale_bytes_per_row"])
        self.row_bytes: int = int(hdr["row_bytes"])
        self.data_offset: int = int(hdr["data_offset"])
        self.quantizer = HayateQuantizer(bpw=self.bpw, block_size=self.block_size, seed=self.seed)

        self._ram_codes: np.ndarray | None = None
        self._ram_scales: np.ndarray | None = None
        if preload_to_ram:
            raw = self._read_at(self.num_rows * self.row_bytes, self.data_offset)
            buf = np.frombuffer(raw, dtype=np.uint8).reshape(self.num_rows, self.row_bytes)
            self._ram_codes = np.ascontiguousarray(buf[:, : self.code_bytes_per_row])
            self._ram_scales = np.ascontiguousarray(
                buf[:, self.code_bytes_per_row :].view("<f2").reshape(self.num_rows, self.n_blocks)
            )

    def _read_at(self, size: int, offset: int) -> bytes:
        fd = self._fd
        if fd is None:
            raise RuntimeError("HayatePLETable has been closed")
        if hasattr(os, "pread"):
            return os.pread(fd, size, offset)
        with self._lock:
            os.lseek(fd, offset, os.SEEK_SET)
            return os.read(fd, size)

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> "HayatePLETable":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def file_size_bytes(self) -> int:
        return self.path.stat().st_size

    @property
    def bf16_equivalent_bytes(self) -> int:
        return self.num_rows * self.dim * 2

    @property
    def compression_ratio(self) -> float:
        return self.bf16_equivalent_bytes / max(self.file_size_bytes, 1)

    @classmethod
    def pack_array(
        cls,
        path: str | Path,
        weights: np.ndarray,
        *,
        bpw: float = 2.5,
        block_size: int = 128,
        seed: int = 777,
        chunk_rows: int = 16384,
        preload_to_ram: bool = False,
        backend: str = "auto",
    ) -> "HayatePLETable":
        """Pack a 2D float or uint16 BF16 bit-pattern table into a `.hple` file."""
        if weights.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {weights.shape}")
        num_rows, dim = int(weights.shape[0]), int(weights.shape[1])

        def _chunks() -> Iterable[np.ndarray]:
            for start in range(0, num_rows, chunk_rows):
                yield weights[start : start + chunk_rows]

        return cls.pack_from_shards(
            path,
            _chunks(),
            total_rows=num_rows,
            dim=dim,
            bpw=bpw,
            block_size=block_size,
            seed=seed,
            preload_to_ram=preload_to_ram,
            backend=backend,
        )

    @classmethod
    def pack_from_shards(
        cls,
        path: str | Path,
        shard_iter: Iterable[np.ndarray],
        *,
        total_rows: int,
        dim: int,
        bpw: float = 2.5,
        block_size: int = 128,
        seed: int = 777,
        preload_to_ram: bool = False,
        backend: str = "auto",
    ) -> "HayatePLETable":
        """Stream-pack float or raw BF16 chunks into `.hple` with O(chunk) RAM."""
        if dim % block_size != 0:
            raise ValueError(f"dim={dim} must be divisible by block_size={block_size}")
        zig = _hple_backend(backend, block_size)
        n_blocks = dim // block_size
        q = HayateQuantizer(bpw=bpw, block_size=block_size, seed=seed)
        code_bytes_per_row = n_blocks * q.code_bytes
        scale_bytes_per_row = n_blocks * 2
        row_bytes = code_bytes_per_row + scale_bytes_per_row

        meta = {
            "num_rows": int(total_rows),
            "dim": int(dim),
            "block_size": int(block_size),
            "n_blocks": int(n_blocks),
            "bpw": float(bpw),
            "seed": int(seed),
            "code_bytes_per_row": int(code_bytes_per_row),
            "scale_bytes_per_row": int(scale_bytes_per_row),
            "row_bytes": int(row_bytes),
            "data_offset": 0,
        }
        # Compute 64-byte aligned data_offset
        prelim = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        raw_end = 12 + len(prelim) + 16  # headroom for data_offset digits
        data_offset = ((raw_end + 63) // 64) * 64
        meta["data_offset"] = data_offset
        hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        assert 12 + len(hdr_bytes) <= data_offset

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with out_path.open("wb") as f:
            f.write(_HPLE_MAGIC)
            f.write(struct.pack("<I", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.write(b"\x00" * (data_offset - 12 - len(hdr_bytes)))

            for chunk in shard_iter:
                arr = np.asarray(chunk)
                if arr.ndim != 2 or arr.shape[1] != dim:
                    raise ValueError(f"Shard chunk shape {arr.shape} incompatible with dim={dim}")
                nr = arr.shape[0]
                bf16 = arr.dtype.kind == "u" and arr.dtype.itemsize == 2
                if zig is not None and n_blocks:
                    row_buf = zig.encode_chunk(arr if bf16 else np.asarray(arr, dtype=np.float32), q)
                else:
                    arr = bf16_bits_to_fp32(arr) if bf16 else np.asarray(arr, dtype=np.float32)
                    packed, scales = q.encode_blocks(arr.reshape(nr, n_blocks, block_size))
                    row_buf = np.empty((nr, row_bytes), dtype=np.uint8)
                    row_buf[:, :code_bytes_per_row] = packed.reshape(nr, code_bytes_per_row)
                    row_buf[:, code_bytes_per_row:] = np.ascontiguousarray(scales, dtype="<f2").view(np.uint8).reshape(
                        nr, scale_bytes_per_row
                    )
                f.write(memoryview(row_buf))
                written += nr

        if written != total_rows:
            raise ValueError(f"Expected {total_rows} rows across shards, wrote {written}")
        return cls(out_path, preload_to_ram=preload_to_ram)

    def decode_rows(self, row_ids: np.ndarray | list[int], *, backend: str = "auto") -> np.ndarray:
        """Decode indices `[...]` -> float32 `[..., dim]` using Zig or NumPy.

        `auto` prefers the RAM cache when preloaded and Zig for block-128
        disk reads when available. Explicit `zig` always reads from the fd.
        """
        if backend == "auto" and self._ram_codes is not None:
            backend = "numpy"
        zig = _hple_backend(backend, self.block_size)
        if zig is not None and (backend == "zig" or self.n_blocks > 0):
            with self._lock:
                return zig.decode_rows(self, row_ids)

        ids_arr = np.asarray(row_ids, dtype=np.int64)
        orig_shape = ids_arr.shape
        flat_ids = ids_arr.reshape(-1)
        n = len(flat_ids)
        if n == 0:
            return np.empty((*orig_shape, self.dim), dtype=np.float32)

        if self._ram_codes is not None and self._ram_scales is not None:
            codes = self._ram_codes[flat_ids].reshape(n * self.n_blocks, self.quantizer.code_bytes)
            scales = self._ram_scales[flat_ids].reshape(n * self.n_blocks)
            out = self.quantizer.decode_blocks(codes, scales)
            return out.reshape(*orig_shape, self.dim)

        fd = self._fd
        if fd is None:
            raise RuntimeError("HayatePLETable has been closed")

        row_bytes = self.row_bytes
        base = self.data_offset
        raw = b"".join(self._read_at(row_bytes, base + int(r) * row_bytes) for r in flat_ids)
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, row_bytes)
        codes = buf[:, : self.code_bytes_per_row].reshape(n * self.n_blocks, self.quantizer.code_bytes)
        scales = buf[:, self.code_bytes_per_row :].view("<f2").reshape(n * self.n_blocks)
        out = self.quantizer.decode_blocks(codes, scales)
        return out.reshape(*orig_shape, self.dim)

    lookup = decode_rows


class HayateKVCache:
    """Asymmetric Folded-Rotation KV Cache (default K4/V2) supporting incremental append.

    Each token and KV head is quantized independently in `block_size` (default 128) folded blocks,
    guaranteeing exact bit-for-bit identity between batch prefill and single-token incremental decode.
    Supports `enabled=False` passthrough mode for exact lossless reference comparisons.
    """

    def __init__(
        self,
        *,
        k_bpw: float = 4.0,
        v_bpw: float = 2.0,
        block_size: int = 128,
        k_seed: int = 101,
        v_seed: int = 202,
        enabled: bool = True,
        cache_decoded: bool = True,
        capacity_step: int = 256,
    ):
        self.k_bpw = float(k_bpw)
        self.v_bpw = float(v_bpw)
        self.requested_block_size = int(block_size)
        self.k_seed = int(k_seed)
        self.v_seed = int(v_seed)
        self.enabled = bool(enabled)
        self.cache_decoded = bool(cache_decoded)
        self.capacity_step = int(capacity_step)

        self.seq_len: int = 0
        self._batch: int = 0
        self._n_kv: int = 0
        self._head_dim: int = 0
        self._n_blocks: int = 0
        self._capacity: int = 0

        self._k_q: HayateQuantizer | None = None
        self._v_q: HayateQuantizer | None = None

        # Compressed storage buffers (used when enabled=True)
        self._k_codes: np.ndarray | None = None
        self._k_scales: np.ndarray | None = None
        self._v_codes: np.ndarray | None = None
        self._v_scales: np.ndarray | None = None

        # Materialized decoded cache (used when enabled=True and cache_decoded=True for O(1) decode)
        self._k_decoded: mx.array | None = None
        self._v_decoded: mx.array | None = None

        # Lossless passthrough buffers (used when enabled=False)
        self._k_raw: mx.array | None = None
        self._v_raw: mx.array | None = None

    def reset(self) -> None:
        self.seq_len = 0
        self._capacity = 0
        self._k_codes = None
        self._k_scales = None
        self._v_codes = None
        self._v_scales = None
        self._k_decoded = None
        self._v_decoded = None
        self._k_raw = None
        self._v_raw = None

    def truncate(self, seq_len: int) -> None:
        """Discard an appended suffix without requantizing or copying packed rows."""
        n = index(seq_len)
        if not 0 <= n <= self.seq_len:
            raise ValueError(f"KV cache length must be in [0, {self.seq_len}]")
        if n == self.seq_len:
            return
        self.seq_len = n
        if self._k_raw is not None:
            self._k_raw = self._k_raw[:, :, :n, :] if n else None
            self._v_raw = self._v_raw[:, :, :n, :] if n else None
        if self._k_decoded is not None:
            self._k_decoded = self._k_decoded[:, :, :n, :] if n else None
            self._v_decoded = self._v_decoded[:, :, :n, :] if n else None

    def clone(self) -> "HayateKVCache":
        """Create an independent snapshot clone for prefix-state caching (bit-exact)."""
        c = HayateKVCache(
            k_bpw=self.k_bpw,
            v_bpw=self.v_bpw,
            block_size=self.requested_block_size,
            k_seed=self.k_seed,
            v_seed=self.v_seed,
            enabled=self.enabled,
            cache_decoded=self.cache_decoded,
            capacity_step=self.capacity_step,
        )
        c.seq_len = self.seq_len
        c._batch = self._batch
        c._n_kv = self._n_kv
        c._head_dim = self._head_dim
        c._n_blocks = self._n_blocks
        c._k_q = self._k_q
        c._v_q = self._v_q
        if not self.enabled:
            # MLX arrays are immutable by value; reference copy is safe across subsequent concatenations
            c._k_raw = self._k_raw
            c._v_raw = self._v_raw
            return c
        if self.seq_len > 0 and self._k_codes is not None:
            assert self._k_scales is not None and self._v_codes is not None and self._v_scales is not None
            c._capacity = self._capacity
            c._k_codes = self._k_codes.copy()
            c._k_scales = self._k_scales.copy()
            c._v_codes = self._v_codes.copy()
            c._v_scales = self._v_scales.copy()
            c._k_decoded = self._k_decoded
            c._v_decoded = self._v_decoded
        return c

    def _init_layout(self, batch: int, n_kv: int, head_dim: int, needed: int) -> None:
        eff_block = min(self.requested_block_size, head_dim)
        if (eff_block & (eff_block - 1)) != 0 or head_dim % eff_block != 0:
            raise ValueError(
                f"head_dim={head_dim} incompatible with power-of-2 block_size={eff_block}"
            )
        self._batch = batch
        self._n_kv = n_kv
        self._head_dim = head_dim
        self._n_blocks = head_dim // eff_block
        self._k_q = HayateQuantizer(bpw=self.k_bpw, block_size=eff_block, seed=self.k_seed)
        self._v_q = HayateQuantizer(bpw=self.v_bpw, block_size=eff_block, seed=self.v_seed)
        cap = max(self.capacity_step, ((needed + self.capacity_step - 1) // self.capacity_step) * self.capacity_step)
        self._alloc(cap)

    def _alloc(self, new_cap: int) -> None:
        assert self._k_q is not None and self._v_q is not None
        kc = np.empty((self._batch, self._n_kv, new_cap, self._n_blocks, self._k_q.code_bytes), dtype=np.uint8)
        ks = np.empty((self._batch, self._n_kv, new_cap, self._n_blocks), dtype=np.float16)
        vc = np.empty((self._batch, self._n_kv, new_cap, self._n_blocks, self._v_q.code_bytes), dtype=np.uint8)
        vs = np.empty((self._batch, self._n_kv, new_cap, self._n_blocks), dtype=np.float16)
        if self.seq_len > 0 and self._k_codes is not None:
            s = self.seq_len
            kc[:, :, :s] = self._k_codes[:, :, :s]
            ks[:, :, :s] = self._k_scales[:, :, :s]
            vc[:, :, :s] = self._v_codes[:, :, :s]
            vs[:, :, :s] = self._v_scales[:, :, :s]
        self._k_codes, self._k_scales = kc, ks
        self._v_codes, self._v_scales = vc, vs
        self._capacity = new_cap

    def update(self, k_new: mx.array, v_new: mx.array) -> tuple[mx.array, mx.array]:
        """Append `[B, n_kv, S_new, head_dim]` K/V tensors and return full `(k_full, v_full)`."""
        self.append(k_new, v_new)
        return self.get_kv(k_new.dtype)

    def append(self, k_new: mx.array, v_new: mx.array) -> None:
        """Append without decoding earlier rows (for tiled attention)."""
        import mlx.core as mx

        if not self.enabled:
            if self._k_raw is None:
                self._k_raw = k_new
                self._v_raw = v_new
                self._batch, self._n_kv, _, self._head_dim = [int(d) for d in k_new.shape]
            else:
                self._k_raw = mx.concatenate([self._k_raw, k_new], axis=2)
                self._v_raw = mx.concatenate([self._v_raw, v_new], axis=2)
            self.seq_len = int(self._k_raw.shape[2])
            return

        orig_dtype = k_new.dtype
        batch, n_kv, s_new, head_dim = [int(d) for d in k_new.shape]
        needed = self.seq_len + s_new

        if self._k_q is None:
            self._init_layout(batch, n_kv, head_dim, needed)
        elif needed > self._capacity:
            new_cap = max(
                self._capacity * 2,
                ((needed + self.capacity_step - 1) // self.capacity_step) * self.capacity_step,
            )
            self._alloc(new_cap)

        assert self._k_q is not None and self._v_q is not None
        assert self._k_codes is not None and self._k_scales is not None
        assert self._v_codes is not None and self._v_scales is not None

        k_np = np.asarray(k_new.astype(mx.float32)).reshape(
            batch, n_kv, s_new, self._n_blocks, self._k_q.block_size
        )
        v_np = np.asarray(v_new.astype(mx.float32)).reshape(
            batch, n_kv, s_new, self._n_blocks, self._v_q.block_size
        )

        kc, ks = self._k_q.encode_blocks(k_np)
        vc, vs = self._v_q.encode_blocks(v_np)

        s0, s1 = self.seq_len, needed
        self._k_codes[:, :, s0:s1] = kc
        self._k_scales[:, :, s0:s1] = ks
        self._v_codes[:, :, s0:s1] = vc
        self._v_scales[:, :, s0:s1] = vs
        self.seq_len = s1

        if self.cache_decoded:
            # Fast incremental decode: decode ONLY the newly appended S_new tokens (O(1) per decode step!)
            k_hat_new = mx.array(
                self._k_q.decode_blocks(kc, ks).reshape(batch, n_kv, s_new, head_dim)
            ).astype(orig_dtype)
            v_hat_new = mx.array(
                self._v_q.decode_blocks(vc, vs).reshape(batch, n_kv, s_new, head_dim)
            ).astype(orig_dtype)
            if self._k_decoded is None:
                self._k_decoded = k_hat_new
                self._v_decoded = v_hat_new
            else:
                assert self._v_decoded is not None
                if self._k_decoded.dtype != orig_dtype:
                    self._k_decoded = self._k_decoded.astype(orig_dtype)
                    self._v_decoded = self._v_decoded.astype(orig_dtype)
                self._k_decoded = mx.concatenate([self._k_decoded, k_hat_new], axis=2)
                self._v_decoded = mx.concatenate([self._v_decoded, v_hat_new], axis=2)

    def get_kv(self, dtype: mx.Dtype | None = None) -> tuple[mx.array, mx.array]:
        """Reconstruct full cached `(k_full, v_full)` of shape `[B, n_kv, seq_len, head_dim]`."""
        if dtype is None:
            import mlx.core as mx

            dtype = mx.bfloat16
        return self.tile(0, self.seq_len, dtype)

    def tile(self, start: int, end: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        """Read only the requested active time range."""
        import mlx.core as mx

        if not self.enabled:
            if self._k_raw is None or self._v_raw is None:
                raise RuntimeError("HayateKVCache is empty")
            return self._k_raw[..., start:end, :].astype(dtype), self._v_raw[..., start:end, :].astype(dtype)

        if self.seq_len == 0 or self._k_q is None or self._v_q is None:
            raise RuntimeError("HayateKVCache is empty")
        if self.cache_decoded and self._k_decoded is not None and self._v_decoded is not None:
            return self._k_decoded[..., start:end, :].astype(dtype), self._v_decoded[..., start:end, :].astype(dtype)

        assert self._k_codes is not None and self._k_scales is not None
        assert self._v_codes is not None and self._v_scales is not None

        s = end - start
        k_hat = self._k_q.decode_blocks(
            self._k_codes[:, :, start:end], self._k_scales[:, :, start:end]
        ).reshape(self._batch, self._n_kv, s, self._head_dim)
        v_hat = self._v_q.decode_blocks(
            self._v_codes[:, :, start:end], self._v_scales[:, :, start:end]
        ).reshape(self._batch, self._n_kv, s, self._head_dim)
        return mx.array(k_hat).astype(dtype), mx.array(v_hat).astype(dtype)

    def memory_bytes(self) -> int:
        """Exact active compressed KV payload bytes for `seq_len` stored tokens."""
        if self.seq_len == 0:
            return 0
        if not self.enabled:
            assert self._k_raw is not None
            return int(self._k_raw.nbytes + self._v_raw.nbytes)
        assert self._k_q is not None and self._v_q is not None
        per_tok_head = self._n_blocks * (self._k_q.block_bytes + self._v_q.block_bytes)
        return self._batch * self._n_kv * self.seq_len * per_tok_head

    def bf16_equivalent_bytes(self) -> int:
        """Uncompressed BF16 K+V memory footprint for `seq_len` stored tokens."""
        if self.seq_len == 0:
            return 0
        return self._batch * self._n_kv * self.seq_len * self._head_dim * 2 * 2

    @property
    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        if mem == 0:
            return 1.0
        return self.bf16_equivalent_bytes() / mem
