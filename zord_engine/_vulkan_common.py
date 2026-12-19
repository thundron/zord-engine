"""NumPy-only state, projection, and expert adapters for native Vulkan inference."""
from __future__ import annotations

import ctypes as ct
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from inspect import signature
from math import prod
from operator import index
from threading import RLock
from typing import Sequence

import numpy as np

from ._batch_decode import batch_inputs, batching_metrics, sample_numpy, sampling_inputs
from ._vulkan_graph import Graph, GraphScratch, UnsupportedGraph
from ._vulkan_state import DeviceStorage, VulkanDecodeState
from .hayate import HayatePLETable
from .prefix_cache import PrefixStateCache
from .vulkan_backend import VulkanBackend
from .zig_io_backend import get_zig_io_backend


def get_process_rss_mb() -> float:
    """Peak process resident memory, in MiB."""
    if sys.platform == "win32":
        class Counters(ct.Structure):
            _fields_ = [("cb", ct.c_uint32), ("faults", ct.c_uint32),
                        ("peak_working_set", ct.c_size_t), ("working_set", ct.c_size_t),
                        ("peak_paged_pool", ct.c_size_t), ("paged_pool", ct.c_size_t),
                        ("peak_nonpaged_pool", ct.c_size_t), ("nonpaged_pool", ct.c_size_t),
                        ("pagefile", ct.c_size_t), ("peak_pagefile", ct.c_size_t)]

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ct.c_void_p
        query = kernel.K32GetProcessMemoryInfo
        query.argtypes = [ct.c_void_p, ct.POINTER(Counters), ct.c_uint32]
        query.restype = ct.c_int
        info = Counters()
        info.cb = ct.sizeof(info)
        if not query(kernel.GetCurrentProcess(), ct.byref(info), info.cb):
            raise ct.WinError(ct.get_last_error())
        return info.peak_working_set / 2**20
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def dtype_name(value) -> str:
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    return str(getattr(value, "dtype", value)).rsplit(".", 1)[-1]


def _bf16_words(value):
    # MLX already belongs to the caller of from_*_weights. BF16 is not a
    # NumPy buffer dtype; view its bits through that existing array provider.
    provider = sys.modules.get(type(value).__module__)
    uint16 = getattr(provider, "uint16", None)
    if uint16 is not None and type(value).__module__.startswith("mlx."):
        return np.asarray(value.view(uint16), dtype=np.uint16)
    return np.asarray(value).view(np.uint16)


def _bf16_to_f32(words):
    return (np.asarray(words, dtype=np.uint32) << 16).view(np.float32)


def _numpy(value, dtype=None):
    # Don't leave a buffer view that pins an MLX array or its allocator.
    if type(value).__module__.startswith("mlx."):
        return np.array(value, dtype=dtype, copy=True)
    return np.asarray(value, dtype=dtype)


def as_f32(value):
    """Read a NumPy-compatible or caller-provided BF16 tensor as float32."""
    if dtype_name(value) == "bfloat16":
        return _bf16_to_f32(_bf16_words(value))
    return _numpy(value, np.float32)


def bf16_bits(value):
    bits = as_f32(value).view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def round_precision(value, precision):
    if precision == "bfloat16":
        return _bf16_to_f32(bf16_bits(value))
    if precision == "float16":
        return np.asarray(value, dtype=np.float16).astype(np.float32)
    return as_f32(value)


def _packed_bf16(words):
    packed = words[:, ::2].astype(np.uint32, order="C")
    packed[:, :words.shape[1] // 2] |= words[:, 1::2].astype(np.uint32) << 16
    return packed


@dataclass(frozen=True)
class DenseLinear:
    words: np.ndarray
    shape: tuple[int, int]
    precision: str = "bfloat16"
    residual: np.ndarray | None = None
    low: np.ndarray | None = None

    @classmethod
    def from_array(cls, weight):
        precision = dtype_name(weight)
        if precision in ("uint16", "bfloat16"):
            words = _bf16_words(weight) if precision == "bfloat16" else np.asarray(weight)
            return cls(_packed_bf16(words), words.shape)
        w = as_f32(weight)
        # Split FP32 into BF16 limbs so FP32 checkpoints use the same shader
        # without silently rounding the projection weights to BF16.
        hi = (w.view(np.uint32) >> 16).astype(np.uint16)
        remainder = w - _bf16_to_f32(hi)
        mid = (remainder.view(np.uint32) >> 16).astype(np.uint16)
        lo = bf16_bits(remainder - _bf16_to_f32(mid))
        has_low = bool(np.any(lo & 0x7fff))
        return cls(_packed_bf16(hi), w.shape, precision, _packed_bf16(mid) if np.any(mid & 0x7fff) or has_low else None,
                   _packed_bf16(lo) if has_low else None)

    @property
    def in_features(self):
        return self.shape[1]

    @property
    def out_features(self):
        return self.shape[0]

    def rows(self, ids):
        def unpack(words):
            selected = words[ids]
            out = np.empty((*selected.shape[:-1], selected.shape[-1] * 2), dtype=np.uint16)
            out[..., ::2] = selected
            out[..., 1::2] = selected >> 16
            return _bf16_to_f32(out[..., :self.in_features])

        x = unpack(self.words)
        if self.residual is not None:
            tail = unpack(self.residual)
            if self.low is not None:
                tail += unpack(self.low)
            x += tail
        return x

    def project(self, backend, x):
        y = backend.gemv_bf16(x, self.words)
        if self.residual is not None:
            tail = backend.gemv_bf16(x, self.residual)
            if self.low is not None:
                tail += backend.gemv_bf16(x, self.low)
            y += tail
        return y


@dataclass(frozen=True)
class AffineLinear:
    w_q: np.ndarray
    scales: np.ndarray
    biases: np.ndarray
    bits: int
    group_size: int
    metadata_dtype: str = "float16"

    @property
    def in_features(self):
        return self.scales.shape[-1] * self.group_size

    @property
    def out_features(self):
        return self.w_q.shape[0]

    def rows(self, ids):
        packed = self.w_q[ids]
        start = np.arange(self.in_features, dtype=np.uint32) * self.bits
        word, shift = start // 32, start % 32
        values = (packed[..., word] >> shift) | (
            packed[..., np.minimum(word + 1, packed.shape[-1] - 1)] << (32 - shift)
        )
        groups = np.arange(self.in_features) // self.group_size
        scales, biases = self.scales[ids], self.biases[ids]
        if self.metadata_dtype == "bfloat16":
            scales, biases = _bf16_to_f32(scales), _bf16_to_f32(biases)
        rows = (values & ((1 << self.bits) - 1)).astype(np.float32) * scales[..., groups] + biases[..., groups]
        return round_precision(rows, dtype_name(self.scales) if self.metadata_dtype != "bfloat16" else "bfloat16")

    def project(self, backend, x):
        if self.bits in (2, 3) and self.metadata_dtype == "float16" and self.scales.dtype != np.uint16:
            # The legacy low-bitrate HERO shader remains a fallback on builds
            # without resident projections. Any BF16 metadata needs dense QMM.
            return backend.qmm_affine(x, self.w_q, self.scales, self.biases, self.group_size, self.bits)
        return backend.qmm_dense_affine(x, self.w_q, self.scales, self.biases, group_size=self.group_size,
                                        bits=self.bits, metadata_dtype=self.metadata_dtype)


def pack_affine_pair(a, b):
    """Pack equal affine gate and up matrices without converting metadata."""
    if not isinstance(a, AffineLinear) or not isinstance(b, AffineLinear):
        return None
    attrs = ("bits", "group_size", "metadata_dtype", "in_features", "out_features")
    arrays = ("w_q", "scales", "biases")
    if (not 0 < a.out_features <= 2048 or any(getattr(a, k) != getattr(b, k) for k in attrs)
            or any(getattr(a, k).dtype != getattr(b, k).dtype for k in arrays)):
        return None
    return AffineLinear(*(np.concatenate((getattr(a, k), getattr(b, k))) for k in arrays),
                        a.bits, a.group_size, a.metadata_dtype)


@dataclass(frozen=True)
class EXL3Linear:
    trellis: np.ndarray
    suh: np.ndarray
    svh: np.ndarray
    out_scales: np.ndarray | None = None
    bias: np.ndarray | None = None

    @property
    def in_features(self):
        return self.trellis.shape[0] * 16

    @property
    def out_features(self):
        return self.trellis.shape[1] * 16

    def project(self, backend, x):
        y = backend.exl3_mul1_qmm(x, self.trellis, self.suh, self.svh, self.out_scales)
        return y if self.bias is None else y + self.bias


@dataclass(frozen=True)
class ProjectionSlice:
    linear: object
    start: int
    stop: int

    def project(self, backend, x):
        return linear(backend, x, self.linear)[..., self.start:self.stop]


def convert_linear(w):
    """Copy a dense, MLX affine, or EXL3 mul1 projection without keeping its provider."""
    if w is None or isinstance(w, (DenseLinear, AffineLinear, EXL3Linear, ProjectionSlice)):
        return w
    if all(hasattr(w, a) for a in ("w_q", "scales", "biases", "bits", "group_size")):
        if dtype_name(w.scales) == dtype_name(w.biases) == "bfloat16":
            return AffineLinear(_numpy(w.w_q, np.uint32), _bf16_words(w.scales).copy(),
                                _bf16_words(w.biases).copy(), w.bits, w.group_size, "bfloat16")
        scales = as_f32(w.scales) if dtype_name(w.scales) == "bfloat16" else _numpy(w.scales)
        biases = as_f32(w.biases) if dtype_name(w.biases) == "bfloat16" else _numpy(w.biases)
        return AffineLinear(_numpy(w.w_q, np.uint32), scales, biases, w.bits, w.group_size)
    if all(hasattr(w, a) for a in ("trellis", "suh", "svh")):
        if getattr(w, "codebook", "mul1") != "mul1":
            raise ValueError("Native Vulkan supports only the EXL3 mul1 codebook")
        return EXL3Linear(_numpy(w.trellis), as_f32(w.suh), as_f32(w.svh),
                          None if getattr(w, "out_scales", None) is None else as_f32(w.out_scales),
                          None if getattr(w, "bias", None) is None else as_f32(w.bias))
    if all(hasattr(w, a) for a in ("linear", "start", "stop")):
        return ProjectionSlice(convert_linear(w.linear), w.start, w.stop)
    if getattr(w, "ndim", None) == 2:
        return DenseLinear.from_array(w)
    raise TypeError(f"Unsupported native projection: {type(w).__name__}")


class _ResidentProjections:
    """Runtime-local handles, leaving loader-facing weight containers unchanged."""

    def __init__(self, backend, cleanup, hidden_size):
        self.backend = backend
        self._cleanup = cleanup
        self._hidden_size = hidden_size
        self._projectors = {}
        self._handles = {}
        self._hero = {}
        self._enabled = False
        self._raw_bf16_affine = False
        self._graph_projections = {}
        self.graph_scratch = None
        self.full_graph = False
        self.rms_projection = self.fused_moe = False
        self.lm_head_argmax = self.fused_exl3 = self.fused_exl3_split = self.exl3_epilogue = False
        self.indexed_moe = {"affine": False, "exl3": False}
        self._indexed_hero_weights = {}

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def _upload(self, array, *, cache=True):
        # Key reusable host weights by identity, not pointer (views may share
        # a pointer while describing different payloads). Don't pin staging
        # conversions on the host after their synchronous upload.
        key = id(array)
        if cache and key in self._handles:
            return self._handles[key][1]
        handle = self.backend.buf_create(array)
        self._cleanup.callback(self.backend.buf_destroy, handle)
        if cache:
            self._handles[key] = array, handle
        return handle

    def prepare(self, root, graph_weights=(), prepare_indexed=None):
        backend = self.backend
        self._enabled = all(callable(getattr(backend, f, None)) for f in ("buf_create", "buf_destroy"))
        probe = getattr(backend, "supports_resident_projections", None)
        if self._enabled and callable(probe):
            self._enabled = probe()
        if self._enabled and isinstance(backend, VulkanBackend):
            # The core resident contract accepts FP16/FP32 metadata. Newer
            # implementations can additionally use the original BF16 words.
            qmm = getattr(type(backend), "qmm_dense_affine_resident", None)
            if callable(qmm):
                self._raw_bf16_affine = "metadata_dtype" in signature(qmm).parameters
        if self._enabled and isinstance(backend, VulkanBackend) and backend.supports_batch_graph():
            self.graph_scratch = GraphScratch(backend)
            self.full_graph = backend.supports_full_graph()
            self.rms_projection, self.fused_moe = backend.supports_operation_groups()
            self.lm_head_argmax = backend.supports_lm_head_argmax()
            self.fused_exl3, self.fused_exl3_split = backend.supports_fused_moe_exl3()
            self.exl3_epilogue = backend.supports_exl3_epilogue()
            self.indexed_moe = dict(zip(self.indexed_moe, backend.supports_indexed_moe(), strict=True))
            self._cleanup.callback(self.graph_scratch.close)
            if prepare_indexed is not None:
                prepare_indexed()
            for weight in graph_weights:
                if weight is not None:
                    self._upload(weight)
        seen = {}

        def visit(w):
            if id(w) in seen:
                return
            seen[id(w)] = w
            if isinstance(w, (DenseLinear, AffineLinear, EXL3Linear)):
                self._prepare_linear(w)
            elif isinstance(w, HeroMoE):
                from .vulkan_backend import VulkanHadamardGPTQMoE
                hero = VulkanHadamardGPTQMoE(w.gate_up, w.down, self._hidden_size, backend=self.backend,
                                             _resident_views=self._indexed_hero_weights.get(id(w)))
                self._cleanup.callback(hero.close)
                self._hero[id(w)] = hero
            elif hasattr(w, "resident_weights"):
                visit(w.resident_weights())
            elif isinstance(w, dict):
                for value in w.values():
                    visit(value)
            elif isinstance(w, (list, tuple)):
                for value in w:
                    visit(value)
            elif is_dataclass(w):
                bias = getattr(w, "bias", None)
                if self.graph_scratch is not None and isinstance(bias, np.ndarray):
                    self._upload(bias)
                for f in fields(w):
                    visit(getattr(w, f.name))

        try:
            visit(root)
        finally:
            # The recursive visitor is a closure cycle. Do not retain borrowed
            # checkpoint arrays in that cycle until a future GC pass.
            seen.clear()

    def _prepare_linear(self, w):
        from ._vulkan_weight_shards import MAX_PROJECTION_BUFFER_BYTES, projection_parts

        if not self._enabled:
            return  # v1.6/duck-typed backends still have the host projection API.
        pieces = []
        for part in projection_parts(w, MAX_PROJECTION_BUFFER_BYTES):
            entry = self._prepare_linear_part(part)
            if entry is None:
                return
            pieces.append((part.out_features, *entry))
        if self.graph_scratch is not None:
            graph = pieces[0][2] if len(pieces) == 1 else (
                "sharded", tuple((n, recorder) for n, _, recorder in pieces), (), {},
            )
            self._graph_projections[id(w)] = w, graph
            if isinstance(w, EXL3Linear) and w.bias is not None:
                self._upload(w.bias)
        if len(pieces) == 1:
            _, project, _ = pieces[0]
        else:
            def project(x):
                out = np.empty((*x.shape[:-1], w.out_features), dtype=np.float32)
                start = 0
                for width, run, _ in pieces:
                    out[..., start:start + width] = run(x)
                    start += width
                return out
        self._projectors[id(w)] = w, project

    def _prepare_linear_part(self, w):
        backend = self.backend
        if isinstance(w, DenseLinear) and callable(getattr(backend, "gemv_bf16_resident", None)):
            handles = tuple(self._upload(a) for a in (w.words, w.residual, w.low) if a is not None)
            gemv = partial(backend.gemv_bf16_resident, N=w.out_features)
            graph = ("gemv_bf16", handles, (), {})

            def project(x):
                y = gemv(x, handles[0])
                if len(handles) > 1:
                    tail = gemv(x, handles[1])
                    if len(handles) > 2:
                        tail += gemv(x, handles[2])
                    y += tail
                return y

        elif isinstance(w, AffineLinear) and callable(getattr(backend, "qmm_dense_affine_resident", None)):
            bf16 = w.metadata_dtype == "bfloat16" and w.scales.dtype == w.biases.dtype == np.uint16
            kwargs = {}
            if bf16 and self._raw_bf16_affine:
                kwargs["metadata_dtype"] = "bfloat16"
            if bf16 and not kwargs:
                scales = self._upload(_bf16_to_f32(w.scales), cache=False)
                biases = self._upload(_bf16_to_f32(w.biases), cache=False)
            else:
                scales, biases = self._upload(w.scales), self._upload(w.biases)
            handles = (self._upload(w.w_q), scales, biases)
            qmm = partial(backend.qmm_dense_affine_resident, N=w.out_features, bits=w.bits, group_size=w.group_size,
                          **kwargs)
            graph = ("qmm_dense_affine", handles, (w.bits, w.group_size), kwargs)

            def project(x):
                return qmm(x, *handles)

        elif isinstance(w, EXL3Linear) and callable(getattr(backend, "exl3_mul1_qmm_resident", None)):
            handles = tuple(self._upload(a) for a in (w.trellis, w.suh, w.svh))
            out_scales = None if w.out_scales is None else self._upload(w.out_scales)
            rate_x2 = w.trellis.shape[-1] // 8
            qmm = partial(backend.exl3_mul1_qmm_resident, N=w.out_features, rate_x2=rate_x2)
            graph = ("exl3_mul1_qmm", (*handles, out_scales), (rate_x2,), {})

            def project(x):
                y = qmm(x, *handles, out_scales)
                return y if w.bias is None else y + w.bias

        else:
            return None
        return project, graph

    def graph_projection(self, w):
        entry = self._graph_projections.get(id(w))
        return None if entry is None else entry[1]

    def graph_weight(self, weight):
        entry = self._handles.get(id(weight))
        if entry is None:
            raise UnsupportedGraph
        return entry[1]

    def record_graph(self, rows, build):
        # Chunked prefill/verification retain existing tiled, shard-aware
        # handling. Decode has the highest CPU/GPU synchronization cost.
        if self.graph_scratch is None or rows.ndim != 2 or len(rows) != 1:
            return None
        try:
            graph = Graph(self)
            return graph.run(*build(graph, graph.input(rows)))
        except UnsupportedGraph:
            return None

    def routed_exl3(self, x, ids, weights, expert):
        if not self.full_graph or not (self.fused_exl3 or self.fused_exl3_split) or len(x) != 1:
            return None

        def build(graph, value):
            router = graph.input(weights)
            result = None
            for rank, e in enumerate(ids[0]):
                result = expert(graph, value, int(e), router=router, rank=rank, acc=result)
                if result is None:
                    raise UnsupportedGraph
            return (result,)

        result = self.record_graph(x, build)
        return None if result is None else result[0]

    def project(self, w, x):
        pair = self._projectors.get(id(w))
        if pair is not None:
            if x.shape[-1] != w.in_features:
                raise ValueError(f"Expected projection input with width {w.in_features}, got {x.shape}")
            return pair[1](x)
        return w.project(self, x)

    def clear(self):
        self._graph_projections.clear()
        self._projectors.clear()
        self._handles.clear()
        self._hero.clear()
        self._indexed_hero_weights.clear()


def linear(backend, x, w):
    w, x = convert_linear(w), as_f32(x)
    if isinstance(backend, _ResidentProjections):
        return backend.project(w, x)
    return w.project(backend, x)


def embedding(w, ids):
    table = convert_linear(w)
    if not isinstance(table, (DenseLinear, AffineLinear)):
        raise TypeError("Embedding tables must use dense or affine weights")
    return table.rows(ids)


def sigmoid(x):
    x = as_f32(x)
    decay = np.exp(-np.abs(x))
    return np.where(x < 0, decay, 1) / (1 + decay)


def route(scores, top_k, normalize=True):
    scores = as_f32(scores)
    if not 0 < top_k <= scores.shape[-1]:
        raise ValueError("top_k must be within the expert count")
    ids = np.argsort(-scores, axis=-1, kind="stable")[..., :top_k]
    weights = np.take_along_axis(scores, ids, axis=-1)
    if normalize:
        weights = weights / np.maximum(weights.sum(axis=-1, keepdims=True), np.finfo(np.float32).tiny)
    return ids, weights


class RoutedMoE:
    """Per-expert BF16/affine/EXL3 gate-up and down, or gate/up/down triples."""

    def __init__(self, experts):
        self.experts = {int(e): tuple(map(convert_linear, weights)) for e, weights in experts.items()}

    def resident_weights(self):
        return self.experts

    def __call__(self, backend, h, ids, weights):
        def expert_forward(expert, x):
            projections = self.experts[expert]
            if len(projections) == 2:
                gu, down = projections
                hidden = backend.fused_swiglu(linear(backend, x, gu))
            else:
                gate, up, down = projections
                g = linear(backend, x, gate)
                hidden = g * sigmoid(g) * linear(backend, x, up)
            return linear(backend, hidden, down)

        return grouped_experts(h, ids, weights, expert_forward)


@dataclass(frozen=True)
class HeroBucket:
    bits: int
    group_size: int
    expert_ids: np.ndarray
    w_q: np.ndarray
    scales: np.ndarray
    biases: np.ndarray

    @property
    def nbytes(self):
        return self.w_q.nbytes + self.scales.nbytes + self.biases.nbytes


class HeroProjection:
    def __init__(self, projection):
        self.num_experts = projection.num_experts
        self.use_hadamard = projection.use_hadamard
        self.use_fwht_kernel = projection.use_fwht_kernel
        self.signs_mx = None if projection.signs_mx is None else as_f32(projection.signs_mx)
        self.buckets = tuple(HeroBucket(b.bits, b.group_size, _numpy(b.expert_ids), _numpy(b.w_q),
                                        as_f32(b.scales).astype(np.float16),
                                        as_f32(b.biases).astype(np.float16)) for b in projection.buckets)

    @property
    def nbytes(self):
        return sum(b.nbytes for b in self.buckets)


class HeroMoE:
    """Use the resident five-dispatch HERO path and own its Vulkan buffers."""

    def __init__(self, gate_up, down):
        self.gate_up = HeroProjection(gate_up)
        self.down = HeroProjection(down)
        self._resident = None

    def __call__(self, backend, h, ids, weights):
        from .vulkan_backend import VulkanHadamardGPTQMoE

        h = as_f32(h)
        if isinstance(backend, _ResidentProjections):
            resident = backend._hero[id(self)]
        else:
            if self._resident is None:
                self._resident = VulkanHadamardGPTQMoE(self.gate_up, self.down, h.shape[-1], backend=backend)
            resident = self._resident
        rows = h.reshape(-1, h.shape[-1])
        return resident.forward_moe(rows, np.asarray(ids).reshape(len(rows), -1),
                                    as_f32(weights).reshape(len(rows), -1)).reshape(h.shape)

    def close(self):
        if self._resident is not None:
            self._resident.close()
            self._resident = None


class SlabMoE:
    """Read only the routed BF16 expert records from a disk-backed tiered bank."""

    def __init__(self, bank):
        self.path = bank.slab_path
        self.data_offset = bank.data_offset
        self.expert_bytes = bank.expert_bytes
        self.gate_up_bytes = bank.gate_up_bytes
        self.gate_up_shape = bank.gate_up_shape
        self.down_shape = bank.down_shape
        self.dtype = {"bfloat16": "<u2", "float16": "<f2", "float32": "<f4"}[bank.dtype_name]

    def __call__(self, backend, h, ids, weights):
        expert_ids = np.asarray(ids).ravel()
        experts = {}
        with open(self.path, "rb") as slab:
            if (zig := get_zig_io_backend()) is not None:
                records = zig.pread_batch(slab.fileno(), self.data_offset, self.expert_bytes, expert_ids)
            else:
                records = []
                for expert in expert_ids:
                    slab.seek(self.data_offset + int(expert) * self.expert_bytes)
                    records.append(slab.read(self.expert_bytes))
        for expert, record in zip(expert_ids, records, strict=True):
            if len(record) != self.expert_bytes:
                raise OSError(f"Truncated expert {expert} in {self.path}")
            experts[int(expert)] = (
                np.frombuffer(record[:self.gate_up_bytes], dtype=self.dtype).reshape(self.gate_up_shape),
                np.frombuffer(record[self.gate_up_bytes:], dtype=self.dtype).reshape(self.down_shape),
            )
        return RoutedMoE(experts)(backend, h, expert_ids, weights)


def convert_moe(gate_up, down=None):
    """Accept packed HERO projections, dense expert arrays, or Metal expert banks."""
    if down is None:
        bank = gate_up
        if bank is None or isinstance(bank, (HeroMoE, RoutedMoE, SlabMoE)):
            return bank
        if hasattr(bank, "experts"):
            return RoutedMoE(bank.experts)
        if hasattr(bank, "slab_path"):
            return SlabMoE(bank)
        if hasattr(bank, "gate_up") and hasattr(bank, "down"):
            gate_up, down = bank.gate_up, bank.down
        else:
            raise TypeError(f"Unsupported native MoE bank: {type(bank).__name__}")
    if hasattr(gate_up, "buckets") and hasattr(down, "buckets"):
        return HeroMoE(gate_up, down)
    if len(gate_up) != len(down):
        raise ValueError("Gate/up and down projection stacks must have the same expert count")
    return RoutedMoE(dict(enumerate(zip(gate_up, down, strict=True))))


def grouped_experts(x, ids, weights, forward):
    """Batch each selected expert across tokens, keeping per-token sum order."""
    x = as_f32(x)
    rows = x.reshape(-1, x.shape[-1])
    ids = np.asarray(ids).reshape(len(rows), -1)
    weights = as_f32(weights).reshape(ids.shape)
    terms = np.empty((*ids.shape, x.shape[-1]), dtype=np.float32)
    for expert in np.unique(ids):
        row, rank = np.where(ids == expert)
        terms[row, rank] = forward(int(expert), rows[row]) * weights[row, rank, None]
    result = np.zeros_like(rows)
    for rank in range(ids.shape[-1]):
        result += terms[:, rank]
    return result.reshape(x.shape)


def batch_moe(moe, backend, h, ids, weights):
    if isinstance(moe, (HeroMoE, RoutedMoE)):
        return moe(backend, h, ids, weights)
    # Disk-backed and legacy user-provided banks still receive one route at a time.
    raw = backend.backend if isinstance(backend, _ResidentProjections) else backend
    return np.stack([moe(raw, x, i, w) for x, i, w in zip(h, ids, weights, strict=True)])


class PLETable(HayatePLETable):
    """File-backed lookup that always uses the standalone Zig decoder."""

    def gather(self, ids):
        return self.decode_rows(ids, backend="zig")


def validate_kv_bits(bits):
    if bits is None:
        return None
    n = index(bits)
    if n not in (4, 8, 16):
        raise ValueError("kv_bits must be None, 16, 8 or 4")
    return None if n == 16 else n


# Decode only a tile of packed KV at a time; no persistent expanded K/V copy.
KV_TILE = 256


class KVRows:
    """One tensor of time-major KV rows, with optional per-vector affine packing."""

    _group = 32

    def __init__(self, bits, shape):
        self.bits, self.shape = bits, shape
        width = shape[-1]
        if bits is None:
            self.arrays = (np.empty((0, *shape), dtype=np.float32),)
        else:
            groups = (width + self._group - 1) // self._group
            # Pack the final partial group without padding its stored codes.
            packed = (width + 1) // 2 if bits == 4 else width
            self.arrays = (np.empty((0, *shape[:-1], packed), dtype=np.uint8),
                           np.empty((0, *shape[:-1], groups, 2), dtype=np.float32))

    def append(self, start, x):
        end = start + len(x)
        if end > len(self.arrays[0]):
            grown = []
            for arr in self.arrays:
                data = np.empty((max(4, end, len(arr) * 2), *arr.shape[1:]), dtype=arr.dtype)
                data[:start] = arr[:start]
                grown.append(data)
            self.arrays = tuple(grown)
        if self.bits is None:
            self.arrays[0][start:end] = x
            return
        payload, meta = (a[start:end] for a in self.arrays)
        codes = np.empty(x.shape, dtype=np.uint8)
        qmax = (1 << self.bits) - 1
        for i, lo in enumerate(range(0, x.shape[-1], self._group)):
            group = x[..., lo:lo + self._group]
            bias = group.min(axis=-1, keepdims=True)
            scale = (group.max(axis=-1, keepdims=True) - bias) / qmax
            q = (group - bias) / np.where(scale > 0, scale, 1)
            codes[..., lo:lo + self._group] = np.clip(np.rint(q), 0, qmax).astype(np.uint8)
            meta[..., i, 0], meta[..., i, 1] = scale[..., 0], bias[..., 0]
        if self.bits == 8:
            payload[...] = codes
        else:
            payload[...] = codes[..., ::2]
            payload[..., :x.shape[-1] // 2] |= codes[..., 1::2] << 4

    def tile(self, start, end):
        payload = self.arrays[0][start:end]
        if self.bits is None:
            return payload
        width = self.shape[-1]
        if self.bits == 4:
            codes = np.empty((*payload.shape[:-1], width), dtype=np.uint8)
            codes[..., ::2] = payload & 15
            codes[..., 1::2] = payload[..., :width // 2] >> 4
        else:
            codes = payload
        scales, biases = np.moveaxis(self.arrays[1][start:end], -1, 0)
        group_ids = np.arange(width) // self._group
        return codes * scales[..., group_ids] + biases[..., group_ids]

    def fork(self, length):
        other = KVRows(self.bits, self.shape)
        other.arrays = tuple(a[:length].copy() for a in self.arrays)
        return other

    def memory_bytes(self, length):
        return sum(a[:length].nbytes for a in self.arrays)


class NativeKVPair:
    """Logical tail is independent of the allocation; rollback touches no payload."""

    def __init__(self, bits=None, shapes=None):
        self.bits = validate_kv_bits(bits)
        self.seq_len = 0
        self.rows = None if shapes is None else tuple(KVRows(self.bits, shape) for shape in shapes)
        self.device = None

    def ensure_device(self, storage, shapes, needed, limit=None, *, graph=None):
        if self.bits is not None:
            raise UnsupportedGraph
        if self.rows is None:
            self.rows = tuple(KVRows(self.bits, shape) for shape in shapes)
        if tuple(r.shape for r in self.rows) != tuple(shapes):
            raise ValueError("Resident KV row shape changed")
        pending = None if graph is None else graph.pending_kv
        old = self.device if pending is None else pending.get(self, self.device)
        capacity = 0 if old is None else old[0].shape[0]
        if old is not None and old[0].storage is not storage:
            raise ValueError("KV buffer belongs to a different Vulkan runtime")
        if needed <= capacity:
            return old
        # 128 MiB is the Vulkan minimum maxStorageBufferRange. Bound growth
        # before allocation; never round a capacity up beyond the ABI limit.
        hard_limit = min((128 * 2**20) // (4 * prod(shape)) for shape in shapes)
        limit = hard_limit if limit is None else min(hard_limit, limit)
        if needed > limit:
            raise UnsupportedGraph
        cap = min(limit, max(32, 1 << (needed - 1).bit_length(), 2 * capacity))
        fresh = tuple(storage.allocate((cap, *shape)) for shape in shapes)
        if self.seq_len:
            if old is None:
                for handle, row in zip(fresh, self.rows, strict=True):
                    handle.write(row.tile(0, self.seq_len))
            elif pending is not None:
                for src, dst in zip(old, fresh, strict=True):
                    words = self.seq_len * prod(src.shape[1:])
                    graph.copy(graph.device(src, 1, words), graph.device(dst, 1, words), 1, words)
            else:
                with storage.backend.batch() as rec:
                    for src, dst in zip(old, fresh, strict=True):
                        rec.tensor_copy(src.handle, dst.handle, 1, self.seq_len * prod(src.shape[1:]))
        if pending is None:
            self.commit_device(fresh)
        else:
            pending[self] = fresh
        return fresh

    def commit_device(self, buffers):
        if self.device is None:
            self.rows = tuple(KVRows(self.bits, buf.shape[1:]) for buf in buffers)
        self.device = buffers

    def materialize(self):
        if self.device is not None:
            for row, buf in zip(self.rows, self.device, strict=True):
                row.arrays = (buf.read_rows(0, self.seq_len),)
            self.device = None

    def close(self):
        self.device = None
        self.rows = None
        self.seq_len = 0

    def append_batch(self, a, b):
        if len(a) != len(b):
            raise ValueError("Key and value blocks must have equal length")
        self.materialize()
        if self.rows is None:
            self.rows = (KVRows(self.bits, a.shape[1:]), KVRows(self.bits, b.shape[1:]))
        for rows, block in zip(self.rows, (a, b), strict=True):
            rows.append(self.seq_len, block)
        self.seq_len += len(a)

    def append(self, a, b):
        self.append_batch(a[None], b[None])

    def tile(self, start, end):
        if self.rows is None or not 0 <= start <= end <= self.seq_len:
            raise ValueError("KV tile is outside the cached sequence")
        if self.device is not None:
            return tuple(buf.read_rows(start, end) for buf in self.device)
        return tuple(a.tile(start, end) for a in self.rows)

    def truncate(self, length):
        length = index(length)
        if not 0 <= length <= self.seq_len:
            raise ValueError("KV truncation is outside the cached sequence")
        self.seq_len = length

    def fork(self, *, copies=None, length=None):
        length = self.seq_len if length is None else index(length)
        if not 0 <= length <= self.seq_len:
            raise ValueError("KV fork is outside the cached sequence")
        other = type(self).__new__(type(self))
        other.bits, other.seq_len = self.bits, length
        other.rows = None if self.rows is None else tuple(a.fork(length) for a in self.rows)
        other.device = None
        if self.device is not None and length:
            storage = self.device[0].storage
            other.device = tuple(storage.allocate((length, *buf.shape[1:])) for buf in self.device)
            if copies is not None:
                copies.extend(zip(self.device, other.device, strict=True))
            else:
                with storage.backend.batch() as rec:
                    for src, dst in zip(self.device, other.device, strict=True):
                        rec.tensor_copy(src.handle, dst.handle, 1, dst.nbytes // 4)
        return other

    def memory_bytes(self):
        if self.device is not None:
            return self.seq_len * 4 * sum(prod(buf.shape[1:]) for buf in self.device)
        return 0 if self.rows is None else sum(a.memory_bytes(self.seq_len) for a in self.rows)

    def bf16_equivalent_bytes(self):
        return 0 if self.rows is None else self.seq_len * 2 * sum(int(np.prod(a.shape)) for a in self.rows)


def ngram_hashes(ids, history, size, eos, multipliers):
    """Hash the causal tail without copying history outside the n-gram window."""
    tail = history[-(size - 1):]
    sequence = [*tail, *map(int, ids)]
    context = np.full((len(ids), size), eos, dtype=np.int64)
    for i, pos in enumerate(range(len(tail), len(sequence))):
        context[i, 0] = sequence[pos]
        for j in range(1, min(size, pos + 1)):
            token = sequence[pos - j]
            if token == eos:
                break
            context[i, j] = token
    return np.bitwise_xor.accumulate(context * multipliers, axis=-1)[:, 1:]


def causal_conv(x, previous, taps, dilation=1):
    """Depthwise causal convolution; `taps` is [kernel, channels]."""
    width = (len(taps) - 1) * dilation
    if not width:
        return x * taps[0], None
    if previous is None:
        previous = np.zeros((width, x.shape[-1]), dtype=np.float32)
    padded = np.concatenate((previous, x))
    out = np.stack([np.sum(padded[i:i + width + 1:dilation] * taps, axis=0) for i in range(len(x))])
    return out, padded


def conv_tail(padded, total, retained):
    return padded[retained:retained + len(padded) - total].copy()


def tiled_sdpa(q, length, scale, get_tile):
    """One causal query, using an online softmax over bounded native KV tiles."""
    peak = total = weighted = None
    for start in range(0, length, KV_TILE):
        k, v = get_tile(start, min(start + KV_TILE, length))
        group = q.reshape(k.shape[0], -1, q.shape[-1])
        scores = (group @ k.swapaxes(-1, -2)) * np.float32(scale)
        cur_peak = scores.max(axis=-1, keepdims=True)
        if peak is not None:
            cur_peak = np.maximum(peak, cur_peak)
        probs = np.exp(scores - cur_peak)
        cur_total = probs.sum(axis=-1, keepdims=True)
        cur_weighted = probs @ v
        if peak is not None:
            fade = np.exp(peak - cur_peak)
            cur_total += total * fade
            cur_weighted += weighted * fade
        peak, total, weighted = cur_peak, cur_total, cur_weighted
    return (weighted / total).reshape(q.shape[0], -1)


def head_mode(last_only, return_hidden):
    if return_hidden:
        return "hidden_last" if last_only else "hidden_all"
    return "last" if last_only else "all"


class NativeRuntime:
    """Synchronous NumPy/Vulkan inference with layer-major causal blocks."""

    def __init__(self, cfg, backend=None, *, prefill_chunk_size=None, kv_bits=None):
        self.config = self.cfg = cfg
        self.backend = VulkanBackend() if backend is None else backend
        self._lock = RLock()
        self._cleanup = ExitStack()
        self._closed = False
        self.prefill_chunk_size = None if prefill_chunk_size is None else index(prefill_chunk_size)
        if self.prefill_chunk_size is not None and self.prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be positive")
        self.kv_bits = validate_kv_bits(kv_bits)
        self._ops = _ResidentProjections(self.backend, self._cleanup, cfg.hidden_size)
        self._cleanup.callback(self._ops.clear)
        self._state_storage = DeviceStorage(self.backend)
        self._cleanup.callback(self._state_storage.close)
        self._verification = None
        self._prefix_namespace = object()
        self.speculative_drafted = self.speculative_accepted = 0
        self.speculative_steps = self.speculative_tokens_emitted = 0
        self.speculative_target_forward_calls = self.speculative_target_tokens_committed = 0
        self.speculative_target_tokens_processed = 0
        self._prefill_tokens = self._decode_tokens = 0
        self._prefill_seconds = self._decode_seconds = 0.0
        self._last_kv_bytes = self._last_kv_bf16_bytes = 0

    @property
    def model_name(self):
        return self.cfg.model_name

    @property
    def vocab_size(self):
        return self.cfg.vocab_size

    @property
    def eos_token_id(self):
        return self.cfg.eos_token_id

    def _require_open(self):
        if self._closed:
            raise RuntimeError("Native Vulkan runtime is closed")

    def _check_ids(self, input_ids):
        ids = np.asarray(input_ids).reshape(-1)
        if not ids.size or ids.dtype.kind not in "iu":
            raise ValueError("input_ids must be non-empty integers")
        if ids.min() < 0 or ids.max() >= self.vocab_size:
            raise ValueError("Token id is outside the vocabulary")
        return ids

    def _prepare_weights(self, projections, *, graph_weights=(), prepare_indexed=None):
        try:
            self._ops.prepare(projections, graph_weights, prepare_indexed)
        except BaseException:
            self.close()
            raise

    def _check_capacity(self, state, count):
        limit = getattr(self, "max_seq_len", None)
        if limit is not None and state.position + count > limit:
            raise ValueError("DeepSeek state has reached max_seq_len")

    def _mark(self, state):
        return (state.position, len(state.token_history),
                tuple((c, c.seq_len) for c in state._caches()), state._aux())

    def _restore(self, state, baseline, count=0, aux=None):
        position, length, caches, saved = baseline
        for cache, size in caches:
            cache.truncate(size + count)
        state.position = position + count
        del state.token_history[length + count:]
        state._set_aux(saved if aux is None else aux)
        self._update_kv_metrics(state)

    def _consume(self, ids, state, *, logits_mode, **kwargs):
        self._require_open()
        state._check_open()
        if state._device_storage is None:
            state._device_storage = self._state_storage
        elif state._device_storage is not self._state_storage:
            raise ValueError("Vulkan decode state belongs to a different runtime")
        self._check_capacity(state, len(ids))
        check = self._verification
        if check is not None and (check[0] is not state or check[1] is not None or logits_mode != "all"):
            raise RuntimeError("A speculative checkpoint permits exactly one all-logits step on its state")
        baseline = self._mark(state)
        try:
            device = False
            if (self._ops.full_graph and self.kv_bits is None and len(ids) <= 9 and self._can_record_decode(state, len(ids))
                    and (kwargs.get("graph_decode", False) or state._device_active)):
                try:
                    logits, trace = self._device_block(ids, state, logits_mode, check is not None, **kwargs)
                    device = True
                except UnsupportedGraph:
                    # No committed prefix bytes were overwritten. Never
                    # translate a Vulkan execution/submission error into fallback.
                    self._restore(state, baseline)
                    state._materialize_device()
            if not device:
                if state._device_active:
                    state._materialize_device()
                logits, trace = self._forward(ids, state, logits_mode, trace=check is not None, **kwargs)
            state.token_history.extend(map(int, ids))
            state.position += len(ids)
            self._update_kv_metrics(state)
        except BaseException:
            self._restore(state, baseline)
            raise
        if check is not None:
            check[1] = trace
        return logits

    def _prepare_speculative_state(self, state):
        # Ordinary host-prefilled step() callers retain the layer-major CPU
        # state path. PromptLookup generation opts into the resident verifier.
        if self._ops.full_graph and self.kv_bits is None and self._can_record_decode(state, 1):
            state._device_active = True

    def _device_block(self, ids, state, logits_mode, trace, *, position_ids=None, inputs_embeds=None,
                      graph_decode=False):
        state._device_active = True
        return self._record_decode_block(ids, state, logits_mode, trace=trace,
                                         position_ids=position_ids, inputs_embeds=inputs_embeds)

    @contextmanager
    def speculative_checkpoint(self, state):
        """Commit an anchor plus its accepted draft prefix, or restore on exit.

        Only the new block has recurrent snapshots. Trimming deletes only new
        history entries and rewinds each KV tail without reading cached rows.
        """
        with self._lock:
            self._require_open()
            state._check_open()
            if state._device_storage is not None and state._device_storage is not self._state_storage:
                raise ValueError("Vulkan decode state belongs to a different runtime")
            if self._verification is not None:
                raise RuntimeError("Runtime already has a speculative checkpoint")
            baseline = self._mark(state)
            check = [state, None]
            self._verification = check
            trimmed = False

            def trim(retained_token_count):
                nonlocal trimmed
                if self._verification is not check or trimmed or check[1] is None:
                    raise RuntimeError("trim requires one completed, untrimmed speculative step")
                retained = index(retained_token_count)
                if not 0 <= retained <= len(check[1]):
                    raise ValueError(f"retained_token_count must be in [0, {len(check[1])}]")
                if retained < len(check[1]):
                    self._restore(state, baseline, retained, check[1][retained - 1] if retained else None)
                trimmed = True

            try:
                yield trim
            except BaseException:
                self._restore(state, baseline)
                raise
            else:
                if not trimmed:
                    self._restore(state, baseline)
            finally:
                self._verification = None
                check.clear()
                baseline = None

    def _update_kv_metrics(self, state):
        self._last_kv_bytes = state.kv_nbytes
        self._last_kv_bf16_bytes = state.kv_bf16_nbytes

    def embed_text(self, token_ids) -> np.ndarray:
        """Return the normalized last-token state before the LM head."""
        from ._embeddings import normalize_embedding

        state = self.new_state()
        try:
            return normalize_embedding(self._prefill_head(token_ids, state, "hidden_last"))
        finally:
            state.close()

    def prefill(self, input_ids, state):
        return self._prefill_head(input_ids, state, "last")

    def _prefill_head(self, input_ids, state, mode):
        ids = self._check_ids(input_ids)
        with self._lock:
            self._require_open()
            self._check_capacity(state, len(ids))
            start = time.perf_counter()
            # No LM head on intermediate chunks or discarded token positions.
            chunk = self.prefill_chunk_size or 64
            for i in range(0, len(ids), chunk):
                end = min(i + chunk, len(ids))
                logits = self._consume(ids[i:end], state, logits_mode=mode if end == len(ids) else "none")
            self._prefill_tokens += len(ids)
            self._prefill_seconds += time.perf_counter() - start
        return logits[-1]

    def _record_decode(self, count, seconds):
        with self._lock:
            self._decode_tokens += count
            self._decode_seconds += seconds

    def _record_speculative(self, stats):
        with self._lock:
            self.speculative_drafted += stats.drafted
            self.speculative_accepted += stats.accepted
            self.speculative_steps += stats.steps
            self.speculative_tokens_emitted += stats.tokens_emitted
            self.speculative_target_forward_calls += stats.target_forward_calls
            self.speculative_target_tokens_committed += stats.target_tokens_committed
            self.speculative_target_tokens_processed += stats.target_tokens_processed

    def decode_token(self, token_id, state):
        return self._decode_head(token_id, state, "last")

    def decode_batch(self, token_ids: Sequence[int], states: Sequence[VulkanDecodeState]) -> np.ndarray:
        """Compatible fallback: the resident Vulkan graph still owns one decode lane."""
        ids, states = batch_inputs(token_ids, states, self.vocab_size)
        if not ids:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        with self._lock:
            return np.asarray([self.decode_token(token, state) for token, state in zip(ids, states)], dtype=np.float32)

    def decode_batch_tokens(self, token_ids, states, *, temperatures, top_ps, rngs) -> list[int]:
        ids, states = batch_inputs(token_ids, states, self.vocab_size)
        temperatures, top_ps, rngs = sampling_inputs(len(ids), temperatures, top_ps, rngs)
        with self._lock:
            return [int(self._decode_head(token, state, "argmax").item()) if t <= 0 else
                    sample_numpy(self.decode_token(token, state), t, p, rng)
                    for token, state, t, p, rng in zip(ids, states, temperatures, top_ps, rngs)]

    def _decode_head(self, token_id, state, mode):
        ids = self._check_ids([index(token_id)])
        with self._lock:
            start = time.perf_counter()
            logits = self._consume(ids, state, logits_mode=mode, graph_decode=self._ops.graph_scratch is not None)
            self._record_decode(1, time.perf_counter() - start)
        return logits[-1]

    def step(self, input_ids, state, *, last_only=False, return_hidden=False):
        ids = self._check_ids(input_ids)
        with self._lock:
            return self._consume(ids, state, logits_mode=head_mode(last_only, return_hidden))[None, ...]

    def prefill_with_prefix_cache(self, prompt_ids, prefix_cache=None, *,
                                  cache_split_prefix_len=None, state_kwargs=None):
        ids = self._check_ids(prompt_ids)
        with self._lock:
            self._require_open()
            if prefix_cache is None or state_kwargs:
                state = self.new_state(**(state_kwargs or {}))
                return state, self.prefill(ids, state), 0
            # A shared cache must not mix different model instances or KV bitrates.
            scope = ({"namespace": (self._prefix_namespace, self.kv_bits, self.prefill_chunk_size)}
                     if isinstance(prefix_cache, PrefixStateCache) else {})
            state, logits, matched = prefix_cache.match(ids, **scope)
            if state is not None and logits is not None:
                self._update_kv_metrics(state)
                return state, logits, matched
            if state is None:
                state = self.new_state()
            self._check_capacity(state, len(ids) - matched)
            if isinstance(prefix_cache, PrefixStateCache):
                logits = prefix_cache.prefill_suffix(ids, state, matched, self.prefill,
                                                     split=cache_split_prefix_len, **scope)
                return state, logits, matched
            start = matched
            if cache_split_prefix_len is not None and start < cache_split_prefix_len < len(ids):
                end = index(cache_split_prefix_len)
                logits = self.prefill(ids[start:end], state)
                prefix_cache.insert(ids[:end], state, logits, **scope)
                start = end
            logits = self.prefill(ids[start:], state)
            prefix_cache.insert(ids, state, logits, **scope)
            return state, logits, matched

    def generate(self, prompt_ids, *, max_new_tokens=32, temperature=0.0, top_p=1.0, seed=42,
                 prefix_cache=None, cache_split_prefix_len=None):
        if max_new_tokens <= 0:
            return
        greedy = temperature <= 0
        state = None
        try:
            if greedy and prefix_cache is None:
                state = self.new_state()
                logits = self._prefill_head(prompt_ids, state, "argmax")
            else:
                state, logits, _ = self.prefill_with_prefix_cache(
                    prompt_ids, prefix_cache, cache_split_prefix_len=cache_split_prefix_len)
                if greedy:
                    logits = np.array([np.argmax(logits)], dtype=np.int32)
            rng = np.random.default_rng(seed)
            for i in range(max_new_tokens):
                if greedy:
                    token = int(logits.item())
                else:
                    scores = np.asarray(logits, dtype=np.float64)
                    order = np.argsort(-scores, kind="stable")
                    probs = np.exp((scores[order] - scores[order[0]]) / temperature)
                    probs /= probs.sum()
                    if 0 < top_p < 1:
                        keep = np.searchsorted(np.cumsum(probs), top_p) + 1
                        order, probs = order[:keep], probs[:keep]
                        probs /= probs.sum()
                    token = int(rng.choice(order, p=probs))
                yield token
                if token == self.eos_token_id or i + 1 == max_new_tokens:
                    break
                logits = self._decode_head(token, state, "argmax") if greedy else self.decode_token(token, state)
        finally:
            if state is not None:
                state.close()

    def get_metrics(self):
        with self._lock:
            return {
                "model": self.model_name,
                "backend": "vulkan-native",
                "batching": batching_metrics(self),
                "total_prefill_tokens": self._prefill_tokens,
                "total_decode_tokens": self._decode_tokens,
                "prefill_tok_per_sec": self._prefill_tokens / max(self._prefill_seconds, 1e-9),
                "decode_tok_per_sec": self._decode_tokens / max(self._decode_seconds, 1e-9),
                "ram_rss_mb": get_process_rss_mb(),
                "kv_cache": {"compressed_bytes": self._last_kv_bytes,
                             "bf16_equivalent_bytes": self._last_kv_bf16_bytes,
                             "compression_ratio": self._last_kv_bf16_bytes / self._last_kv_bytes
                             if self._last_kv_bytes else 1.0},
                "speculative_drafted": self.speculative_drafted,
                "speculative_accepted": self.speculative_accepted,
                "speculative_steps": self.speculative_steps,
                "speculative_tokens_emitted": self.speculative_tokens_emitted,
                "speculative_target_forward_calls": self.speculative_target_forward_calls,
                "speculative_target_tokens_committed": self.speculative_target_tokens_committed,
                "speculative_target_tokens_processed": self.speculative_target_tokens_processed,
                "speculative": {
                    "speculative_accepted": self.speculative_accepted,
                    "speculative_drafted": self.speculative_drafted,
                    "acceptance_rate": self.speculative_accepted / max(1, self.speculative_drafted),
                    "avg_tokens_per_step": (self.speculative_tokens_emitted / self.speculative_steps
                                            if self.speculative_steps else 1.0),
                    "target_forward_calls": self.speculative_target_forward_calls,
                    "target_tokens_committed": self.speculative_target_tokens_committed,
                    "target_tokens_processed": self.speculative_target_tokens_processed,
                    "tokens_per_target_call": (self.speculative_target_tokens_committed
                                               / max(1, self.speculative_target_forward_calls)),
                },
            }

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._cleanup.close()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()
