"""Tiered Hot-RAM + Async-SSD Cold Expert Bank with Speculative Pre-Attention Routing.

Architecture:
  - `pack_expert_slab`: packs `[num_experts, 2*I, H]` gate_up and `[num_experts, H, I]` down weights
    into a flat binary `.zmoe` slab on SSD where each expert is contiguous for single-syscall reads.
  - `ShadowPreRouter`: predicts top-(K+2) experts BEFORE Attention runs using either:
      * Level-0 (zero-training): the layer's frozen post-attention router `W_gate`
      * Level-1 (trained predictor): a lightweight linear head `W_pre` (+ optional `b_pre`) trained
        to map pre-attention `h_in` directly to post-attention router logits
  - `TieredMoEBank`:
      * Pins top `K_hot` hottest experts permanently in MLX GPU/RAM (`hot_cache`)
      * Fetches cold experts asynchronously via `ThreadPoolExecutor` + lock-free POSIX `os.pread`
        (0 global file-pointer lock, 0 SSD writes / 0 NAND wear)
      * `prefetch_before_attention(h_in)` kicks off background cold `os.pread` overlapped with Attention
      * `forward_moe(h_mid, top_idx, top_w)` harvests prefetched hits with zero stall and falls back
        cleanly on misses -> 100% bit-exact numerical equivalence to dense in-memory MoE!
"""
from __future__ import annotations

import json
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import sys
from pathlib import Path
from typing import Iterator, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .zig_io_backend import ZigIOBackend, get_zig_io_backend

_ZMOE_MAGIC = b"ZMOE0001"

_DTYPE_INFO = {
    "float32": (np.float32, mx.float32, 4),
    "float16": (np.float16, mx.float16, 2),
    "bfloat16": (np.uint16, mx.bfloat16, 2),
}


def _mx_to_raw_bytes(arr: mx.array, dtype_name: str) -> bytes:
    if dtype_name == "bfloat16":
        a = arr.astype(mx.bfloat16).view(mx.uint16)
        mx.eval(a)
        return np.ascontiguousarray(np.asarray(a, dtype=np.uint16)).tobytes()
    np_dt, mx_dt, _ = _DTYPE_INFO[dtype_name]
    a = arr.astype(mx_dt)
    mx.eval(a)
    return np.ascontiguousarray(np.asarray(a, dtype=np_dt)).tobytes()


def _raw_bytes_to_np(raw: bytes | memoryview, shape: tuple[int, ...], dtype_name: str) -> np.ndarray:
    """Pure-CPU/NumPy buffer view (safe on background I/O threads with zero MLX stream touch)."""
    np_dt = _DTYPE_INFO[dtype_name][0]
    return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()


def _np_to_mx(arr: np.ndarray, dtype_name: str) -> mx.array:
    """Wrap deserialized NumPy array into MLX array on the caller's active MLX thread."""
    mx_dt = _DTYPE_INFO[dtype_name][1]
    if dtype_name == "bfloat16":
        return mx.array(arr).view(mx.bfloat16)
    return mx.array(arr).astype(mx_dt)


def pack_expert_slab(
    path: str | Path,
    gate_up: mx.array | np.ndarray,
    down: mx.array | np.ndarray,
    *,
    dtype: str = "bfloat16",
    model_family: str = "qwen4_moe",
    hot_expert_ids: Sequence[int] | None = None,
) -> Path:
    """Pack dense MoE experts into a flat binary `.zmoe` slab for single-syscall `os.pread` fetches.

    Args:
        path: Output `.zmoe` file path.
        gate_up: `[num_experts, 2 * intermediate_size, hidden_size]`
        down: `[num_experts, hidden_size, intermediate_size]`
        dtype: Storage dtype (`"bfloat16"`, `"float16"`, or `"float32"`).
    """
    if dtype not in _DTYPE_INFO:
        raise ValueError(f"Unsupported dtype={dtype}; choose from {list(_DTYPE_INFO)}")

    gu_mx = gate_up if isinstance(gate_up, mx.array) else mx.array(gate_up)
    dn_mx = down if isinstance(down, mx.array) else mx.array(down)

    num_experts, two_inter, hidden_size = [int(d) for d in gu_mx.shape]
    if dn_mx.shape != (num_experts, hidden_size, two_inter // 2):
        raise ValueError(
            f"down shape {dn_mx.shape} does not match gate_up shape {gu_mx.shape}"
        )
    intermediate_size = two_inter // 2
    elem_bytes = _DTYPE_INFO[dtype][2]
    gu_bytes = two_inter * hidden_size * elem_bytes
    dn_bytes = hidden_size * intermediate_size * elem_bytes
    expert_bytes = gu_bytes + dn_bytes

    meta = {
        "model_family": model_family,
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "dtype": dtype,
        "gate_up_shape": [two_inter, hidden_size],
        "down_shape": [hidden_size, intermediate_size],
        "gate_up_bytes": gu_bytes,
        "down_bytes": dn_bytes,
        "expert_bytes": expert_bytes,
        "hot_expert_ids": [int(e) for e in (hot_expert_ids or [])],
        "data_offset": 0,
    }
    prelim = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    raw_end = 12 + len(prelim) + 16
    data_offset = ((raw_end + 4095) // 4096) * 4096  # 4 KiB page-aligned for SSD pread
    meta["data_offset"] = data_offset
    hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    assert 12 + len(hdr_bytes) <= data_offset

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(_ZMOE_MAGIC)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(b"\x00" * (data_offset - 12 - len(hdr_bytes)))
        for e in range(num_experts):
            f.write(_mx_to_raw_bytes(gu_mx[e], dtype))
            f.write(_mx_to_raw_bytes(dn_mx[e], dtype))

    return out_path


@dataclass
class MoETelemetry:
    """Live per-bank or aggregated telemetry for TieredMoEBank."""

    hot_hits: int = 0
    lru_hits: int = 0
    prefetch_hits: int = 0
    cold_misses: int = 0
    prefetch_issued: int = 0
    prefetch_wasted: int = 0
    prefetch_skipped_adaptive: int = 0
    bytes_read_ssd: int = 0
    total_prefetch_overlap_ms: float = 0.0
    prefetch_overlap_samples: int = 0
    total_ssd_read_ms: float = 0.0
    ssd_read_count: int = 0

    @property
    def total_lookups(self) -> int:
        return self.hot_hits + self.lru_hits + self.prefetch_hits + self.cold_misses

    @property
    def hot_hit_rate(self) -> float:
        return self.hot_hits / max(self.total_lookups, 1)

    @property
    def lru_hit_rate(self) -> float:
        return self.lru_hits / max(self.total_lookups, 1)

    @property
    def prefetch_hit_rate(self) -> float:
        return self.prefetch_hits / max(self.total_lookups, 1)

    @property
    def cold_prefetch_recall(self) -> float:
        cold_total = self.prefetch_hits + self.cold_misses
        return self.prefetch_hits / max(cold_total, 1)

    @property
    def cold_miss_rate(self) -> float:
        return self.cold_misses / max(self.total_lookups, 1)

    @property
    def avg_prefetch_overlap_ms(self) -> float:
        if self.prefetch_overlap_samples == 0:
            return 0.0
        return self.total_prefetch_overlap_ms / self.prefetch_overlap_samples

    @property
    def avg_ssd_read_ms(self) -> float:
        if self.ssd_read_count == 0:
            return 0.0
        return self.total_ssd_read_ms / self.ssd_read_count

    def to_dict(self) -> dict[str, float | int]:
        return {
            "total_lookups": self.total_lookups,
            "hot_hits": self.hot_hits,
            "lru_hits": self.lru_hits,
            "prefetch_hits": self.prefetch_hits,
            "cold_misses": self.cold_misses,
            "prefetch_issued": self.prefetch_issued,
            "prefetch_wasted": self.prefetch_wasted,
            "prefetch_skipped_adaptive": self.prefetch_skipped_adaptive,
            "hot_hit_rate": round(self.hot_hit_rate, 5),
            "lru_hit_rate": round(self.lru_hit_rate, 5),
            "prefetch_hit_rate": round(self.prefetch_hit_rate, 5),
            "cold_prefetch_recall": round(self.cold_prefetch_recall, 5),
            "cold_miss_rate": round(self.cold_miss_rate, 5),
            "avg_prefetch_overlap_ms": round(self.avg_prefetch_overlap_ms, 4),
            "avg_ssd_read_ms": round(self.avg_ssd_read_ms, 4),
            "ssd_read_count": self.ssd_read_count,
            "bytes_read_ssd": self.bytes_read_ssd,
        }

    def merge(self, other: "MoETelemetry") -> None:
        self.hot_hits += other.hot_hits
        self.lru_hits += other.lru_hits
        self.prefetch_hits += other.prefetch_hits
        self.cold_misses += other.cold_misses
        self.prefetch_issued += other.prefetch_issued
        self.prefetch_wasted += other.prefetch_wasted
        self.prefetch_skipped_adaptive += other.prefetch_skipped_adaptive
        self.bytes_read_ssd += other.bytes_read_ssd
        self.total_prefetch_overlap_ms += other.total_prefetch_overlap_ms
        self.prefetch_overlap_samples += other.prefetch_overlap_samples
        self.total_ssd_read_ms += other.total_ssd_read_ms
        self.ssd_read_count += other.ssd_read_count


class ShadowPreRouter:
    """Speculative Pre-Attention Expert Router (Level-0 frozen gate OR Level-1 trained `W_pre`).

    Accepts either single-stream hidden states `[..., hidden_size]` or multi-stream hyper-connection
    states `[..., hc_count * hidden_size]`. If `weight.shape[1] == hidden_size` and the input has
    `hc_count * hidden_size` features, it automatically averages across streams in O(H) with zero
    extra matmuls.
    """

    def __init__(
        self,
        weight: mx.array | np.ndarray,
        *,
        bias: mx.array | np.ndarray | None = None,
        level: int = 0,
        hc_count: int = 4,
    ):
        w_np = np.asarray(weight.astype(mx.float32) if isinstance(weight, mx.array) else weight, dtype=np.float32)
        if w_np.ndim != 2:
            raise ValueError(f"ShadowPreRouter weight must be 2D [num_experts, in_dim], got {w_np.shape}")
        self.weight_np: np.ndarray = np.ascontiguousarray(w_np)
        self.bias_np: np.ndarray | None = (
            None
            if bias is None
            else np.ascontiguousarray(
                np.asarray(bias.astype(mx.float32) if isinstance(bias, mx.array) else bias, dtype=np.float32)
            )
        )
        self.num_experts, self.in_dim = self.weight_np.shape
        self.level = int(level)
        self.hc_count = int(hc_count)

    @classmethod
    def from_frozen_gate(cls, gate_weight: mx.array | np.ndarray, hc_count: int = 4) -> "ShadowPreRouter":
        """Level-0 zero-training pre-router reusing the layer's frozen router matrix."""
        return cls(gate_weight, bias=None, level=0, hc_count=hc_count)

    @classmethod
    def fit_level1(
        cls,
        h_in_samples: np.ndarray,
        target_logits: np.ndarray,
        *,
        ridge: float = 1e-2,
        hc_count: int = 4,
    ) -> "ShadowPreRouter":
        """Fit a Level-1 linear predictor `W_pre, b_pre` via closed-form ridge regression."""
        x = np.asarray(h_in_samples, dtype=np.float32)
        y = np.asarray(target_logits, dtype=np.float32)
        n, d = x.shape
        ones = np.ones((n, 1), dtype=np.float32)
        xa = np.concatenate([x, ones], axis=1)  # [N, d + 1]
        reg = ridge * np.eye(d + 1, dtype=np.float32)
        reg[-1, -1] = 0.0
        sol = np.linalg.solve(xa.T @ xa + reg, xa.T @ y)  # [d + 1, E]
        w_pre = sol[:-1, :].T  # [E, d]
        b_pre = sol[-1, :]     # [E]
        return cls(w_pre, bias=b_pre, level=1, hc_count=hc_count)

    def predict_logits(self, h_in: mx.array | np.ndarray) -> np.ndarray:
        """Compute predicted expert scores `[S, num_experts]` on CPU without blocking Metal."""
        h_np = np.asarray(
            h_in.astype(mx.float32) if isinstance(h_in, mx.array) else h_in,
            dtype=np.float32,
        )
        if h_np.ndim == 3:
            h_np = h_np.reshape(-1, h_np.shape[-1])
        elif h_np.ndim == 1:
            h_np = h_np[None, :]

        if h_np.shape[-1] != self.in_dim:
            if h_np.shape[-1] == self.in_dim * self.hc_count:
                h_np = h_np.reshape(h_np.shape[0], self.hc_count, self.in_dim).mean(axis=1)
            else:
                raise ValueError(
                    f"ShadowPreRouter expected in_dim={self.in_dim} (or {self.in_dim * self.hc_count}), "
                    f"got {h_np.shape[-1]}"
                )

        logits = h_np @ self.weight_np.T
        if self.bias_np is not None:
            logits = logits + self.bias_np[None, :]
        return logits

    def predict_topk(self, h_in: mx.array | np.ndarray, k_prefetch: int = 10) -> list[int]:
        """Return unique predicted expert IDs (ordered by max score across tokens)."""
        logits = self.predict_logits(h_in)  # [S, E]
        k = min(int(k_prefetch), self.num_experts)
        if logits.shape[0] == 1:
            scores = logits[0]
            top = np.argpartition(-scores, kth=k - 1)[:k]
            top = top[np.argsort(-scores[top])]
            return [int(e) for e in top]

        # Multi-token prefill: union of per-token top-k ordered by peak score
        seen: dict[int, float] = {}
        for row in logits:
            top = np.argpartition(-row, kth=k - 1)[:k]
            for e in top:
                ei = int(e)
                sc = float(row[ei])
                if ei not in seen or sc > seen[ei]:
                    seen[ei] = sc
        return [e for e, _ in sorted(seen.items(), key=lambda kv: -kv[1])]


class TieredMoEBank:
    """Tiered Hot-RAM + Async-SSD Cold Expert Bank with Speculative Pre-Attention Prefetch.

    - Top `K_hot` experts are permanently pinned in MLX GPU/RAM (`hot_cache`).
    - Cold experts reside in a `.zmoe` binary slab on SSD and are fetched asynchronously via
      `ThreadPoolExecutor` + POSIX `os.pread` (thread-safe, zero file-pointer lock, zero writes).
    - Guarantees 100% bit-exact output vs dense in-memory MoE regardless of prefetch hit/miss.
    """

    def __init__(
        self,
        slab_path: str | Path,
        *,
        hot_expert_ids: Sequence[int] | None = None,
        k_hot: int | None = None,
        top_k: int = 8,
        pre_router: ShadowPreRouter | None = None,
        num_io_workers: int = 4,
        cold_lru_capacity: int = 0,
        f_nocache: bool = False,
        adaptive_prefetch: bool = False,
        adaptive_threshold_ms: float = 0.20,
        adaptive_ema_alpha: float = 0.25,
        adaptive_probe_interval: int = 32,
        zig_io: bool = True,
    ):
        self.slab_path = Path(slab_path)
        self._fd: int | None = os.open(str(self.slab_path), os.O_RDONLY)
        self.f_nocache: bool = bool(f_nocache)
        self.f_nocache_active: bool = False
        if self.f_nocache and sys.platform == "darwin":
            try:
                # macOS F_NOCACHE (48): bypass unified OS page cache for true cold NVMe benchmarking
                fcntl.fcntl(self._fd, 48, 1)
                self.f_nocache_active = True
            except (AttributeError, OSError):
                self.f_nocache_active = False
        try:
            magic = os.pread(self._fd, 8, 0)
            if magic != _ZMOE_MAGIC:
                raise ValueError(f"Invalid .zmoe magic in {self.slab_path}: {magic!r}")
            hlen = struct.unpack("<I", os.pread(self._fd, 4, 8))[0]
            hdr = json.loads(os.pread(self._fd, hlen, 12).decode("utf-8"))
        except Exception:
            os.close(self._fd)
            self._fd = None
            raise

        self.model_family: str = str(hdr.get("model_family", "qwen4_moe"))
        self.num_experts: int = int(hdr["num_experts"])
        self.hidden_size: int = int(hdr["hidden_size"])
        self.intermediate_size: int = int(hdr["intermediate_size"])
        self.dtype_name: str = str(hdr["dtype"])
        self.gate_up_shape: tuple[int, int] = tuple(int(x) for x in hdr["gate_up_shape"])
        self.down_shape: tuple[int, int] = tuple(int(x) for x in hdr["down_shape"])
        self.gate_up_bytes: int = int(hdr["gate_up_bytes"])
        self.down_bytes: int = int(hdr["down_bytes"])
        self.expert_bytes: int = int(hdr["expert_bytes"])
        self.data_offset: int = int(hdr["data_offset"])
        self.top_k: int = int(top_k)
        self.pre_router: ShadowPreRouter | None = pre_router

        if hot_expert_ids is not None:
            pinned = [int(e) for e in hot_expert_ids]
        elif hdr.get("hot_expert_ids"):
            pinned = [int(e) for e in hdr["hot_expert_ids"]]
        elif k_hot is not None:
            pinned = list(range(min(int(k_hot), self.num_experts)))
        else:
            pinned = []

        if k_hot is not None:
            pinned = pinned[: int(k_hot)]

        self.hot_ids: frozenset[int] = frozenset(pinned)
        self.hot_cache: dict[int, tuple[mx.array, mx.array]] = {}
        for e in pinned:
            gu_np, dn_np = self._pread_expert_np(e)
            gu = _np_to_mx(gu_np, self.dtype_name)
            dn = _np_to_mx(dn_np, self.dtype_name)
            mx.eval(gu, dn)
            self.hot_cache[e] = (gu, dn)

        self.cold_lru_capacity: int = max(0, int(cold_lru_capacity))
        self._cold_lru: OrderedDict[int, tuple[mx.array, mx.array]] = OrderedDict()

        # Adaptive latency-aware prefetch gate
        self.adaptive_prefetch: bool = bool(adaptive_prefetch)
        self.adaptive_threshold_ms: float = float(adaptive_threshold_ms)
        self.adaptive_ema_alpha: float = float(adaptive_ema_alpha)
        self.adaptive_probe_interval: int = max(1, int(adaptive_probe_interval))
        self._ssd_read_ema_ms: float | None = None
        self._adaptive_skip_streak: int = 0

        self._zig_io_enabled = zig_io
        self._io_workers = max(1, int(num_io_workers))
        self._executor = ThreadPoolExecutor(
            max_workers=self._io_workers,
            thread_name_prefix="zord-pread",
        )
        # Map expert_id -> (Future[(gu, dn, io_dur_ms)], submit_timestamp)
        self._inflight: dict[int, tuple[Future, float]] = {}
        self._lock = threading.Lock()
        self.telemetry = MoETelemetry()

    def close(self) -> None:
        with self._lock:
            self._inflight.clear()
            self._cold_lru.clear()
        self._executor.shutdown(wait=True)
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "TieredMoEBank":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _pread_expert_np(self, expert_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Single lock-free POSIX `os.pread` for one cold expert (pure CPU/NumPy, MLX-thread-safe)."""
        fd = self._fd
        if fd is None:
            raise RuntimeError("TieredMoEBank has been closed")
        offset = self.data_offset + int(expert_id) * self.expert_bytes
        raw = os.pread(fd, self.expert_bytes, offset)
        if len(raw) != self.expert_bytes:
            raise IOError(
                f"Short os.pread for expert {expert_id}: got {len(raw)}/{self.expert_bytes} bytes"
            )
        return self._unpack_expert(raw)

    def _unpack_expert(self, raw: bytes | memoryview) -> tuple[np.ndarray, np.ndarray]:
        view = memoryview(raw)
        gu_np = _raw_bytes_to_np(view[: self.gate_up_bytes], self.gate_up_shape, self.dtype_name)
        dn_np = _raw_bytes_to_np(view[self.gate_up_bytes :], self.down_shape, self.dtype_name)
        return gu_np, dn_np

    def _pread_experts_zig(
        self, zig: ZigIOBackend, miss_ids: list[int],
    ) -> Iterator[tuple[int, tuple[np.ndarray, np.ndarray, float]]]:
        fd = self._fd
        if fd is None:
            raise RuntimeError("TieredMoEBank has been closed")
        if any(e < 0 or e >= self.num_experts for e in miss_ids):
            raise IndexError(".zmoe expert ID out of range")
        ns = np.empty(len(miss_ids), dtype=np.uint64)
        raw = zig.pread_batch(fd, self.data_offset, self.expert_bytes, miss_ids,
                              workers=self._io_workers, timings_ns=ns)
        def unpack() -> Iterator[tuple[int, tuple[np.ndarray, np.ndarray, float]]]:
            for i, e in enumerate(miss_ids):
                gu_np, dn_np = self._unpack_expert(memoryview(raw[i]))
                yield e, (gu_np, dn_np, float(ns[i]) / 1e6)

        return unpack()

    def _pread_expert_timed(self, expert_id: int) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        gu_np, dn_np = self._pread_expert_np(expert_id)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return gu_np, dn_np, dt_ms

    def _lru_put(self, expert_id: int, weights: tuple[mx.array, mx.array]) -> None:
        if self.cold_lru_capacity <= 0 or expert_id in self.hot_ids:
            return
        self._cold_lru[expert_id] = weights
        self._cold_lru.move_to_end(expert_id)
        while len(self._cold_lru) > self.cold_lru_capacity:
            self._cold_lru.popitem(last=False)

    @property
    def ssd_read_ema_ms(self) -> float | None:
        return self._ssd_read_ema_ms

    def _record_ssd_read_ms(self, io_ms: float) -> None:
        self.telemetry.total_ssd_read_ms += io_ms
        self.telemetry.ssd_read_count += 1
        if self._ssd_read_ema_ms is None:
            self._ssd_read_ema_ms = io_ms
        else:
            a = self.adaptive_ema_alpha
            self._ssd_read_ema_ms = a * io_ms + (1.0 - a) * self._ssd_read_ema_ms

    def _should_prefetch_locked(self) -> bool:
        """Adaptive gate: pause speculative prefetching when OS page cache reads are < threshold."""
        if not self.adaptive_prefetch or self.f_nocache:
            return True
        if self._ssd_read_ema_ms is None:
            return True
        if self._ssd_read_ema_ms >= self.adaptive_threshold_ms:
            self._adaptive_skip_streak = 0
            return True
        # Warm OS page cache (< threshold): skip speculative over-fetching, but periodically probe
        self._adaptive_skip_streak += 1
        if self._adaptive_skip_streak >= self.adaptive_probe_interval:
            self._adaptive_skip_streak = 0
            return True
        self.telemetry.prefetch_skipped_adaptive += 1
        return False

    def prefetch_expert_ids(self, predicted_ids: Sequence[int]) -> list[int]:
        """Schedule async `os.pread` directly from pre-computed expert IDs (e.g. Metal L0-HC top-K)."""
        now = time.perf_counter()
        with self._lock:
            self._inflight.clear()
            if not self._should_prefetch_locked():
                return []
            cold_to_fetch = [
                int(e) for e in predicted_ids
                if int(e) not in self.hot_ids and int(e) not in self._cold_lru
            ]
            for e in cold_to_fetch:
                fut = self._executor.submit(self._pread_expert_timed, e)
                self._inflight[e] = (fut, now)
            self.telemetry.prefetch_issued += len(cold_to_fetch)
        return cold_to_fetch

    def prefetch_before_attention(
        self,
        h_in: mx.array | np.ndarray,
        *,
        k_prefetch: int | None = None,
    ) -> list[int]:
        """Predict top-(K+2) experts BEFORE Attention and kick off async `os.pread` for cold misses."""
        if self.pre_router is None:
            return []

        kp = int(k_prefetch) if k_prefetch is not None else (self.top_k + 2)
        predicted = self.pre_router.predict_topk(h_in, k_prefetch=kp)
        return self.prefetch_expert_ids(predicted)

    def _resolve_experts(
        self, unique_ids: list[int]
    ) -> dict[int, tuple[mx.array, mx.array]]:
        """Collect hot/LRU hits, harvest inflight prefetches, and fetch any misses in parallel."""
        t_collect = time.perf_counter()
        resolved: dict[int, tuple[mx.array, mx.array]] = {}
        miss_ids: list[int] = []

        with self._lock:
            inflight = self._inflight
            self._inflight = {}

        used_prefetch: set[int] = set()
        for e in unique_ids:
            if e in self.hot_cache:
                resolved[e] = self.hot_cache[e]
            elif e in self._cold_lru:
                self._cold_lru.move_to_end(e)
                resolved[e] = self._cold_lru[e]
            elif e in inflight:
                used_prefetch.add(e)
            else:
                miss_ids.append(e)

        zig = get_zig_io_backend() if self._zig_io_enabled and len(miss_ids) >= 2 else None
        if zig is None:
            miss_futures = [(e, self._executor.submit(self._pread_expert_timed, e)) for e in miss_ids]
            misses = ((e, fut.result()) for e, fut in miss_futures)
        else:
            # Run the batch now so it can overlap outstanding async preads.
            # Defer deserialization to the same point as the Python misses.
            misses = self._pread_experts_zig(zig, miss_ids)

        # Harvest prefetched hits (wrap into MLX arrays on the caller's thread)
        for e in used_prefetch:
            fut, t_sub = inflight[e]
            gu_np, dn_np, io_ms = fut.result()
            pair = (_np_to_mx(gu_np, self.dtype_name), _np_to_mx(dn_np, self.dtype_name))
            resolved[e] = pair
            self._lru_put(e, pair)
            overlap_ms = min((t_collect - t_sub) * 1000.0, io_ms)
            with self._lock:
                self.telemetry.bytes_read_ssd += self.expert_bytes
                self.telemetry.total_prefetch_overlap_ms += max(overlap_ms, 0.0)
                self.telemetry.prefetch_overlap_samples += 1
                self._record_ssd_read_ms(io_ms)

        # Count unused speculative prefetches
        unused_count = len(inflight) - len(used_prefetch)
        if unused_count > 0:
            for e, (fut, _) in inflight.items():
                if e not in used_prefetch:
                    if not fut.cancel():
                        with self._lock:
                            self.telemetry.bytes_read_ssd += self.expert_bytes
            with self._lock:
                self.telemetry.prefetch_wasted += unused_count

        # Harvest synchronous cold misses
        for e, (gu_np, dn_np, io_ms) in misses:
            pair = (_np_to_mx(gu_np, self.dtype_name), _np_to_mx(dn_np, self.dtype_name))
            resolved[e] = pair
            self._lru_put(e, pair)
            with self._lock:
                self.telemetry.bytes_read_ssd += self.expert_bytes
                self._record_ssd_read_ms(io_ms)

        return resolved

    def forward_moe(
        self,
        h_mid: mx.array,
        top_idx: mx.array,
        top_w: mx.array,
    ) -> mx.array:
        """Compute bit-exact routed SwiGLU MoE output `[S, hidden_size]` (float32).

        Args:
            h_mid: `[S, hidden_size]` post-attention hidden states (dtype matches model, e.g. bf16/f32)
            top_idx: `[S, top_k]` int32 selected expert indices
            top_w: `[S, top_k]` float32 normalized routing weights
        """
        mx.eval(top_idx, top_w)
        idx_np = np.asarray(top_idx, dtype=np.int64)
        w_np = np.asarray(top_w, dtype=np.float32)
        s_len = int(h_mid.shape[0])

        unique_ids = sorted({int(e) for e in idx_np.reshape(-1)})

        # Record per-selection telemetry (hot / lru / prefetch / cold miss) cleanly before resolving
        with self._lock:
            inflight_keys = set(self._inflight.keys())
            lru_keys = set(self._cold_lru.keys())
            for e in idx_np.reshape(-1):
                ei = int(e)
                if ei in self.hot_ids:
                    self.telemetry.hot_hits += 1
                elif ei in lru_keys:
                    self.telemetry.lru_hits += 1
                elif ei in inflight_keys:
                    self.telemetry.prefetch_hits += 1
                else:
                    self.telemetry.cold_misses += 1

        weights_map = self._resolve_experts(unique_ids)

        # Group token indices per active expert to avoid duplicate matmuls when S > 1
        tok_by_exp: dict[int, tuple[list[int], list[float]]] = {}
        for t in range(s_len):
            for k_i in range(idx_np.shape[1]):
                ei = int(idx_np[t, k_i])
                wt = float(w_np[t, k_i])
                if ei not in tok_by_exp:
                    tok_by_exp[ei] = ([t], [wt])
                else:
                    tok_by_exp[ei][0].append(t)
                    tok_by_exp[ei][1].append(wt)

        routed_out = mx.zeros((s_len, self.hidden_size), dtype=mx.float32)
        in_dtype = h_mid.dtype

        if s_len == 1:
            for ei, (_, wt_list) in tok_by_exp.items():
                w_gu, w_dn = weights_map[ei]
                x_e = h_mid.astype(w_gu.dtype)
                gu = x_e @ w_gu.T
                d_mid = gu.shape[-1] // 2
                hid = (
                    nn.silu(gu[:, :d_mid].astype(mx.float32)) * gu[:, d_mid:].astype(mx.float32)
                ).astype(in_dtype)
                y_e = (hid.astype(w_dn.dtype) @ w_dn.T).astype(mx.float32) * float(wt_list[0])
                routed_out = routed_out + y_e
            return routed_out

        for ei, (tok_list, wt_list) in tok_by_exp.items():
            w_gu, w_dn = weights_map[ei]
            tok_mx = mx.array(tok_list, dtype=mx.int32)
            wt_mx = mx.array(wt_list, dtype=mx.float32)[:, None]

            x_e = h_mid[tok_mx].astype(w_gu.dtype)  # [N_e, H]
            gu = x_e @ w_gu.T                       # [N_e, 2*I]
            d_mid = gu.shape[-1] // 2
            hid = (
                nn.silu(gu[:, :d_mid].astype(mx.float32)) * gu[:, d_mid:].astype(mx.float32)
            ).astype(in_dtype)
            y_e = (hid.astype(w_dn.dtype) @ w_dn.T).astype(mx.float32) * wt_mx
            routed_out = routed_out.at[tok_mx].add(y_e)

        return routed_out

    def reset_telemetry(self) -> None:
        with self._lock:
            self.telemetry = MoETelemetry()
