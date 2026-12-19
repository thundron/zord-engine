"""Loader Adapter for `thundron/DeepSeek-V4.1-Flash-1214-MixedBit-EXL3` in `zord_engine`.

Supports the multi-shard Mixed-Bitrate EXL3 export layout (`mul1` codebook):
  - `quantization_config.json` (`quant_method: "exl3"`, `codebook: "mul1"`, `bits`, `head_bits`)
  - `model.safetensors.index.json` (optional; falls back to directory shard scanning)
  - `native.safetensors` (embeddings, RMSNorms, hyper-connections, routers, small native weights)
  - `dense-XX.safetensors` (EXL3 dense MLA / shared-expert projections + `dense-40.safetensors` 6-bit head)
  - `routed-XX.safetensors` (EXL3 mixed-bitrate routed MoE experts: `*.trellis`, `*.suh`, `*.svh`)
  - Optional `.hple` Engram table (`HayatePLETable`)

Executes `mul1` projections on native Metal or through the Zig/Vulkan backend.
"""
from __future__ import annotations

import json
import re
import struct
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .deepseek_runtime import (
    DeepSeekV4Config,
    DeepSeekV4LayerWeights,
    DeepSeekV4ModelWeights,
    DeepSeekV4Runtime,
    EngramWeights,
    MLAWeights,
    _ProjectionSlice,
)
from .hayate import HayatePLETable
from .metal_kernels import (
    _EXL3_FLOATS,
    _EXL3_RATES,
    _exl3_matrix_dims,
    _metal_ready,
    exl3_mul1_gather_decode_metal,
    exl3_mul1_gather_moe_metal,
    exl3_mul1_qmm_metal,
    exl3_mul1_qmm_multi_metal,
    exl3_mul1_shared_decode_metal,
    fused_swiglu_metal,
    get_active_backend,
)

if TYPE_CHECKING:
    from .vulkan_backend import VulkanBackend
from .qwen4_runtime import HyperConnectionWeights

try:
    from exl3_mlx.linear import EXL3Linear as _EXL3Linear

    EXL3_MLX_AVAILABLE = True
except (ImportError, OSError):
    _EXL3Linear = None
    EXL3_MLX_AVAILABLE = False


@dataclass
class EXL3ShardManifest:
    """Parsed metadata and shard inventory for an EXL3 DeepSeek-V4.1 checkpoint directory."""

    model_dir: Path
    quant_method: str
    codebook: str
    avg_bits: float
    head_bits: int
    native_shards: list[str] = field(default_factory=list)
    dense_shards: dict[int, str] = field(default_factory=dict)
    routed_shards: dict[int, str] = field(default_factory=dict)
    mtp_shards: list[str] = field(default_factory=list)
    head_shard: str | None = None
    weight_map: dict[str, str] = field(default_factory=dict)
    exl3_prefixes: dict[str, float] = field(default_factory=dict)  # prefix -> bpw
    quantization_config: dict[str, Any] = field(default_factory=dict)


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def inspect_exl3_directory(model_dir: str | Path) -> EXL3ShardManifest:
    """Parse `quantization_config.json`, index, and shard headers for an EXL3 checkpoint directory."""
    root = Path(model_dir)
    qcfg_path = root / "quantization_config.json"
    if not qcfg_path.exists():
        raise FileNotFoundError(f"Missing quantization_config.json in {root}")
    qcfg = json.loads(qcfg_path.read_text())

    quant_method = str(qcfg.get("quant_method", "exl3"))
    codebook = str(qcfg.get("codebook", "mul1"))
    avg_bits = float(qcfg.get("bits", 2.0))
    head_bits = int(qcfg.get("head_bits", 6))

    native_shards: list[str] = []
    dense_shards: dict[int, str] = {}
    routed_shards: dict[int, str] = {}
    mtp_shards: list[str] = []
    head_shard: str | None = None

    for p in sorted(root.glob("*.safetensors")):
        name = p.name
        if name == "native.safetensors":
            native_shards.append(name)
        elif name.startswith("mtp-"):
            mtp_shards.append(name)
        else:
            m_d = re.fullmatch(r"dense-(\d+)\.safetensors", name)
            m_r = re.fullmatch(r"routed-(\d+)\.safetensors", name)
            if m_d:
                idx = int(m_d.group(1))
                dense_shards[idx] = name
            elif m_r:
                idx = int(m_r.group(1))
                routed_shards[idx] = name

    # Build weight_map from index if present, else scan shard headers (zero weight reads!)
    idx_path = root / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    if idx_path.exists():
        weight_map = dict(json.loads(idx_path.read_text()).get("weight_map", {}))

    exl3_prefixes: dict[str, float] = {}
    for p in sorted(root.glob("*.safetensors")):
        hdr, _ = _read_safetensors_header(p)
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if k not in weight_map:
                weight_map[k] = p.name
            if k.endswith(".trellis"):
                prefix = k[: -len(".trellis")]
                shape = meta["shape"]
                bpw = float(shape[-1]) / 16.0
                exl3_prefixes[prefix] = bpw
                if prefix in ("head", "lm_head"):
                    head_shard = p.name

    return EXL3ShardManifest(
        model_dir=root,
        quant_method=quant_method,
        codebook=codebook,
        avg_bits=avg_bits,
        head_bits=head_bits,
        native_shards=native_shards,
        dense_shards=dense_shards,
        routed_shards=routed_shards,
        mtp_shards=mtp_shards,
        head_shard=head_shard,
        weight_map=weight_map,
        exl3_prefixes=exl3_prefixes,
        quantization_config=qcfg,
    )


class EXL3LinearAdapter:
    """Native mul1 inference, including fused Metal Had128 for up to eight rows."""

    def __init__(
        self,
        trellis: mx.array,
        suh: mx.array,
        svh: mx.array,
        *,
        codebook: str = "mul1",
        bias: mx.array | None = None,
        chunk_size: int = 512,
        out_scales: mx.array | None = None,
    ):
        self.trellis = trellis
        self.suh = suh
        self.svh = svh
        self.codebook = str(codebook)
        self.chunk_size = chunk_size
        self.bias = bias
        if trellis.ndim != 3:
            raise ValueError("EXL3 trellis must be a rank-3 array")
        self.in_features = int(trellis.shape[0]) * 16
        self.out_features = int(trellis.shape[1]) * 16
        self.bpw = float(trellis.shape[2]) / 16.0
        self.out_scales = out_scales
        for name, vec in (("bias", bias), ("out_scales", out_scales)):
            if vec is not None and (vec.shape != (self.out_features,)
                                    or not mx.issubdtype(vec.dtype, mx.floating)):
                raise ValueError(f"{name} must be a floating point vector of length {self.out_features}")
        self._native_mul1 = self.codebook == "mul1" and self.bpw in _EXL3_RATES
        if self._native_mul1:
            _exl3_matrix_dims(trellis, suh, svh)
        if not isinstance(chunk_size, int) or chunk_size < 128 or chunk_size % 128:
            raise ValueError("chunk_size must be a positive multiple of 128")
        self._impl = None if self._native_mul1 else self._upstream_impl()

    def _upstream_impl(self):
        if _EXL3Linear is None:
            return None
        return _EXL3Linear(self.trellis, self.suh, self.svh, codebook=self.codebook,
                           bias=self.bias if self.out_scales is None else None, chunk_size=self.chunk_size)

    @property
    def requires_host_dispatch(self) -> bool:
        return not (self._native_mul1 and _metal_ready())

    @property
    def nbytes(self) -> int:
        total = int(self.trellis.nbytes + self.suh.nbytes + self.svh.nbytes)
        return total + sum(int(a.nbytes) for a in (self.bias, self.out_scales) if a is not None)

    def __call__(self, x: mx.array) -> mx.array:
        if self._native_mul1 and _metal_ready():
            # Keep x in the original basis here. Native decode/verify fuses
            # both rotations, output scales and bias into the packed projection.
            return exl3_mul1_qmm_metal(x, self.trellis, self.suh, self.svh,
                                       out_scales=self.out_scales, bias=self.bias)
        if self._impl is None:
            self._impl = self._upstream_impl()
        if self._impl is None:
            raise ImportError(
                "exl3_mlx is required to execute EXL3LinearAdapter; install exl3_mlx in the active venv."
            )
        if self.out_scales is None:
            return self._impl(x)
        out = (self._impl(x.astype(mx.float32)) * self.out_scales.astype(mx.float32)).astype(x.dtype)
        return out if self.bias is None else out + self.bias.astype(x.dtype)


class _EXL3ProjectionPack:
    """Flat packed matrices and independent Had128 signs, in output order."""

    def __init__(self, projections):
        self.in_features = projections[0].in_features
        self.out_features = sum(w.out_features for w in projections)
        self.rate = int(2 * projections[0].bpw)
        self._packed = mx.concatenate([w.trellis.view(mx.uint32).reshape(-1) for w in projections])
        self._suh = mx.stack([w.suh.astype(mx.float32) for w in projections])
        self._svh = mx.concatenate([w.svh.astype(mx.float32) for w in projections])
        self._scale = mx.concatenate([mx.ones((w.out_features,)) if w.out_scales is None
                                      else w.out_scales.astype(mx.float32) for w in projections])
        self._bias = mx.concatenate([mx.zeros((w.out_features,)) if w.bias is None
                                     else w.bias.astype(mx.float32) for w in projections])
        layout, views = [], {}
        self._flags = tuple(int(w.out_scales is not None) | (int(w.bias is not None) << 1)
                            for w in projections)
        col = offset = 0
        for i, w in enumerate(projections):
            end = col + w.out_features
            flags = self._flags[i]
            layout.extend([(col, w.out_features, i, flags)] * (w.out_features // 128))
            count = w.trellis.size // 2
            views[col, end] = EXL3LinearAdapter(
                self._packed[offset:offset+count].view(w.trellis.dtype).reshape(w.trellis.shape),
                self._suh[i], self._svh[col:end], chunk_size=w.chunk_size,
                out_scales=self._scale[col:end] if flags & 1 else None,
                bias=self._bias[col:end] if flags & 2 else None,
            )
            col, offset = end, offset + count
        self._layout = mx.array(layout, dtype=mx.uint32)
        self._views = views
        # Load-time materialization makes the packed allocation and its row
        # views safe to use from another stream / from inside mx.compile.
        mx.eval(self._packed, self._suh, self._svh, self._scale, self._bias, self._layout,
                *(a for w in views.values() for a in (w.trellis, w.suh, w.svh, w.out_scales, w.bias)
                  if a is not None))

    def projection_view(self, start, stop):
        return self._views[start, stop]

    def __call__(self, x):
        if (x.ndim and x.shape[-1] == self.in_features and x.dtype in _EXL3_FLOATS
                and 0 < x.size <= 8 * self.in_features and _metal_ready()):
            return exl3_mul1_qmm_multi_metal(x, self._packed, self._suh, self._svh, self._scale, self._bias,
                                            self._layout, k=self.in_features, n=self.out_features, rate=self.rate)
        return mx.concatenate([w(x) for w in self._views.values()], axis=-1)

    def _shared_decode_metal(self, x, down, gate):
        """Optional Qwen4 shared decode; caller already selected single-token Metal."""
        k, i = self.in_features, self.out_features // 2
        if (x.shape != (1, k) or x.dtype not in _EXL3_FLOATS or not (1024 <= k <= 4096 and 128 <= i < 1024)
                or (0, i) not in self._views or (i, 2 * i) not in self._views
                or type(down) is not EXL3LinearAdapter or not down._native_mul1
                or (down.in_features, down.out_features) != (i, k)
                or not isinstance(gate, mx.array) or gate.shape != (1, k)
                or gate.dtype not in (mx.float16, mx.bfloat16)):
            return None
        return exl3_mul1_shared_decode_metal(x, self._packed, self._suh, self._svh, self._scale, self._bias,
                                             down, gate, k=k, i=i, rate=self.rate, flags=self._flags)


def fuse_exl3_projections(projections):
    """Return a Metal pack and split offsets, or None for incompatible weights."""
    if len(projections) < 2 or not all(type(w) is EXL3LinearAdapter and w._native_mul1 for w in projections):
        return None
    first = projections[0]
    if not all((w.in_features, w.bpw) == (first.in_features, first.bpw) for w in projections[1:]):
        return None
    pack = _EXL3ProjectionPack(projections)
    return pack, tuple(end for _, end in pack._views if end < pack.out_features)


@dataclass(frozen=True)
class _EXL3MetalExperts:
    rings: tuple[mx.array, ...]
    params: tuple[mx.array, ...]
    lut: mx.array
    buckets: mx.array
    intermediate: int

    @property
    def nbytes(self):
        arrays = {id(a): a for a in (*self.rings, *self.params, self.lut, self.buckets)}
        return sum(a.nbytes for a in arrays.values())


def _pack_exl3_metal_experts(experts, hidden, mid, split):
    """Bucket-major contiguous storage; retain expert views for reference/fallback."""
    dims = ((hidden, mid), (hidden, mid), (mid, hidden)) if split else ((hidden, 2 * mid), (mid, hidden))
    by_rate = {}
    for eid, parts in experts.items():
        by_rate.setdefault(tuple(p.trellis.shape[-1] // 8 for p in parts), []).append(eid)
    offsets = [0] * len(dims)
    lut = [None] * len(experts)
    buckets, ordered = [], []
    for bucket_id, (rates, ids) in enumerate(by_rate.items()):
        base = len(ordered)
        banks = (0, 1, 2) if split else (0, 0, 1)
        buckets.append([base, *(offsets[j] for j in banks), *(rates[j] for j in banks)])
        for slot, expert in enumerate(ids):
            ordered.append((expert, tuple(offsets)))
            lut[expert] = [bucket_id, slot]
            for j, p in enumerate(experts[expert]):
                offsets[j] += p.trellis.size // 2
    lut = mx.array(lut, dtype=mx.int32)
    buckets = mx.array(buckets, dtype=mx.int32)
    rings, params = [], []
    for j, (_, n) in enumerate(dims):
        one, zero = mx.ones((n,), dtype=mx.float32), mx.zeros((n,), dtype=mx.float32)
        parts = [experts[eid][j] for eid, _ in ordered]
        # Every bucket contains fixed-stride [expert, K/16, N/16, words]
        # blocks without padding to the highest rate in the bank.
        rings.append(mx.concatenate([p.trellis.view(mx.uint32).reshape(-1) for p in parts]))
        params.append(mx.stack([mx.concatenate([p.suh.astype(mx.float32), p.svh.astype(mx.float32),
                                                one if p.out_scales is None else p.out_scales.astype(mx.float32),
                                                zero if p.bias is None else p.bias.astype(mx.float32)]) for p in parts]))
    # One load-time materialization: release all source arrays and make the
    # packed weights safe to consume on a different serving thread's stream.
    mx.eval(*rings, *params)
    views = {}
    for pos, (eid, offsets) in enumerate(ordered):
        parts = []
        for j, p in enumerate(experts[eid]):
            k, n = dims[j]
            count = p.trellis.size // 2
            t = rings[j][offsets[j]:offsets[j] + count].view(p.trellis.dtype).reshape(p.trellis.shape)
            row = params[j][pos]
            parts.append(EXL3LinearAdapter(t, row[:k], row[k:k+n], chunk_size=p.chunk_size,
                                           out_scales=None if p.out_scales is None else row[k+n:k+2*n],
                                           bias=None if p.bias is None else row[k+2*n:]))
        views[eid] = tuple(parts)
    if not split:
        rings.insert(1, rings[0])
        params.insert(1, params[0])
    return _EXL3MetalExperts(tuple(rings), tuple(params), lut, buckets, mid), views


class EXL3MoEBank:
    """Resident or lazy-loaded EXL3 Mixed-Bitrate Routed MoE bank implementing `.forward_moe()`."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        *,
        experts: dict[int, tuple],
        intermediate_size: int | None = None,
    ):
        """Use separate gate/up/down triples, or fused gate-up/down pairs with an intermediate size."""
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = intermediate_size
        self.experts = experts
        self._closed = False
        if intermediate_size is not None:
            if not self.num_experts or experts.keys() != set(range(self.num_experts)):
                raise ValueError("An EXL3 fused MoE layer needs every configured expert")
            for expert, (gu, down) in experts.items():
                if ((gu.in_features, gu.out_features) != (hidden_size, 2 * intermediate_size)
                        or (down.in_features, down.out_features) != (intermediate_size, hidden_size)):
                    raise ValueError(f"EXL3 expert {expert} has incompatible projection dimensions")
        self._gpu_experts = None
        split = intermediate_size is None
        if experts and experts.keys() == set(range(self.num_experts)) and _metal_ready():
            first = experts[0]
            mid = getattr(first[-1], "in_features", 0) if split and first else intermediate_size
            if mid:
                dims = ((hidden_size, mid), (hidden_size, mid), (mid, hidden_size)) if split else (
                    (hidden_size, 2 * mid), (mid, hidden_size))
                if all(len(parts) == len(dims) and all(
                    type(p) is EXL3LinearAdapter and p._native_mul1 and (p.in_features, p.out_features) == dim
                    for p, dim in zip(parts, dims)
                ) for parts in experts.values()):
                    self._gpu_experts, self.experts = _pack_exl3_metal_experts(experts, hidden_size, mid, split)

    @property
    def requires_host_dispatch(self) -> bool:
        return self._gpu_experts is None or not _metal_ready()

    @property
    def nbytes(self) -> int:
        if self._gpu_experts is not None:
            return self._gpu_experts.nbytes
        return sum(proj.nbytes for expert in self.experts.values() for proj in expert)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._gpu_experts = None
        with ExitStack() as cleanup:
            for expert in self.experts.values():
                for projection in expert:
                    if hasattr(projection, "close"):
                        cleanup.callback(projection.close)
            self.experts = {}

    def _validate_routing(self, h_mid, top_idx, top_w):
        if self._closed:
            raise RuntimeError("EXL3 MoE bank is closed")
        if h_mid.ndim != 2 or h_mid.shape[1] != self.hidden_size:
            raise ValueError("EXL3 MoE inputs must have shape [tokens, hidden_size]")
        if top_idx.ndim != 2 or top_idx.shape != top_w.shape or top_idx.shape[0] != h_mid.shape[0]:
            raise ValueError("EXL3 MoE routing needs IDs and weights of shape [tokens, top_k]")
        if not mx.issubdtype(top_idx.dtype, mx.integer):
            raise ValueError("EXL3 MoE expert IDs must be integers")

    def forward_moe(self, h_mid: mx.array, top_idx: mx.array, top_w: mx.array) -> mx.array:
        self._validate_routing(h_mid, top_idx, top_w)
        if not top_idx.size:
            return mx.zeros(h_mid.shape, dtype=mx.float32)
        if not self.requires_host_dispatch:
            return self._forward_resident(h_mid, top_idx, top_w)
        return self._forward_grouped(h_mid, top_idx, top_w, resident=False)

    def _forward_resident(self, h_mid, top_idx, top_w):
        if h_mid.dtype not in _EXL3_FLOATS:
            raise ValueError("EXL3 MoE input must be float16, bfloat16, or float32")
        bank = self._gpu_experts
        return exl3_mul1_gather_moe_metal(
            h_mid, top_idx, top_w.astype(mx.float32), rings=bank.rings, params=bank.params,
            lut=bank.lut, buckets=bank.buckets, intermediate=bank.intermediate,
            split=self.intermediate_size is None,
        )

    def _forward_decode_metal(self, h_mid, top_idx, top_w, shared):
        """Qwen4's trusted one-token Metal call, without public routing validation.

        Runtime provides [1, H] and matching [1, top_k] arrays from its router.
        Keep forward_moe as the validated API and the oracle for this path.
        """
        bank = self._gpu_experts
        k = self.hidden_size
        if (bank is None or self.intermediate_size is None or k % 512 or not 1024 <= k <= 4096
                or bank.intermediate > 2048 or h_mid.shape != (1, k) or h_mid.dtype not in _EXL3_FLOATS
                or top_w.dtype != mx.float32 or not 1 <= top_idx.shape[1] <= 8):
            return None
        return exl3_mul1_gather_decode_metal(h_mid, top_idx, top_w, shared, rings=bank.rings, params=bank.params,
                                               lut=bank.lut, buckets=bank.buckets, intermediate=bank.intermediate)

    def forward_batch_moe(self, h_mid: mx.array, top_idx: mx.array, top_w: mx.array) -> mx.array:
        """One packed matmul per selected expert/projection, across all its lanes.

        Only the compact routing IDs cross to the host to build variable-size
        expert groups. The packed weights, activations and mixing stay on the
        device for resident Metal experts. The single-row route kernel avoids
        this synchronization when there are no weights to share.
        """
        self._validate_routing(h_mid, top_idx, top_w)
        if not top_idx.size:
            return mx.zeros(h_mid.shape, dtype=mx.float32)
        return self._forward_grouped(h_mid, top_idx, top_w, resident=not self.requires_host_dispatch)

    def _forward_grouped(self, h_mid, top_idx, top_w, *, resident):
        flat = np.asarray(top_idx).reshape(-1)
        if flat.min() < 0 or flat.max() >= self.num_experts:
            raise ValueError("EXL3 MoE routing contains an out-of-range expert ID")
        order = np.argsort(flat, kind="stable").astype(np.int32)
        sorted_ids = flat[order]
        splits = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
        if resident and len(splits) == len(flat) - 1:
            return self._forward_resident(h_mid, top_idx, top_w)
        flat_w = top_w.reshape(-1).astype(mx.float32)
        results, emitted, singletons = [], [], []
        for routes in np.split(order, splits):
            if resident and len(routes) == 1:
                singletons.append(routes[0])
                continue
            expert = self.experts[int(flat[routes[0]])]
            inputs = h_mid[mx.array(routes // top_w.shape[1])]
            if self.intermediate_size is None:
                gate, up, down = expert
                hid = (nn.silu(gate(inputs).astype(mx.float32)) * up(inputs).astype(mx.float32)).astype(h_mid.dtype)
            else:
                gu, down = expert
                hid = fused_swiglu_metal(gu(inputs))
            results.append(down(hid).astype(mx.float32) * flat_w[mx.array(routes), None])
            emitted.append(routes)
        if singletons:
            routes = np.asarray(singletons, dtype=np.int32)
            # Keep singleton experts in one indexed dispatch. Only experts
            # selected by multiple lanes use the independent packed GEMMs.
            results.append(self._forward_resident(h_mid[mx.array(routes // top_w.shape[1])],
                                                  mx.array(flat[routes, None]), flat_w[mx.array(routes), None]))
            emitted.append(routes)
        inverse = mx.array(np.argsort(np.concatenate(emitted)).astype(np.int32))
        routed = mx.concatenate(results, axis=0)[inverse]
        routed = routed.reshape(*top_w.shape, self.hidden_size)
        if self.intermediate_size is not None:
            return mx.sum(routed, axis=1)
        # Keep the canonical accumulation order of separate gate/up/down experts.
        out = mx.zeros(h_mid.shape, dtype=mx.float32)
        for i in range(top_w.shape[1]):
            out = out + routed[:, i]
        return out


class EXL3ShardReader:
    """Header-indexed reader for native + EXL3 (`*.trellis`, `*.suh`, `*.svh`) safetensors shards."""

    def __init__(self, model_dir: str | Path, *, vulkan: VulkanBackend | None = None):
        self.manifest = inspect_exl3_directory(model_dir)
        self.model_dir = self.manifest.model_dir
        self.vulkan = vulkan
        self._hdrs: dict[str, tuple[dict[str, Any], int]] = {}

    def _hdr(self, shard: str) -> tuple[dict[str, Any], int]:
        if shard not in self._hdrs:
            self._hdrs[shard] = _read_safetensors_header(self.model_dir / shard)
        return self._hdrs[shard]

    def has_key(self, key: str) -> bool:
        return key in self.manifest.weight_map

    def has_exl3(self, prefix: str) -> bool:
        return f"{prefix}.trellis" in self.manifest.weight_map

    def read_mx(self, key: str) -> mx.array:
        shard = self.manifest.weight_map[key]
        hdr, base = self._hdr(shard)
        meta = hdr[key]
        o0, o1 = meta["data_offsets"]
        with (self.model_dir / shard).open("rb") as f:
            f.seek(base + o0)
            raw = f.read(o1 - o0)
        dt = meta["dtype"]
        shape = meta["shape"]
        if dt == "BF16":
            value = mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()).view(mx.bfloat16)
            mx.eval(value)  # safe to consume on a server thread's MLX stream
            return value
        if dt == "F32":
            return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape).copy())
        if dt == "F16":
            return mx.array(np.frombuffer(raw, dtype=np.float16).reshape(shape).copy())
        if dt == "U16":
            return mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy())
        if dt == "I16":
            return mx.array(np.frombuffer(raw, dtype=np.int16).reshape(shape).copy())
        if dt == "I64":
            return mx.array(np.frombuffer(raw, dtype=np.int64).reshape(shape).copy())
        raise ValueError(f"Unsupported safetensors dtype {dt} for {key}")

    def _exl3_arrays(self, prefix):
        packed = tuple(self.read_mx(f"{prefix}.{suffix}") for suffix in ("trellis", "suh", "svh"))
        extras = {key: self.read_mx(f"{prefix}.{key}") if self.has_key(f"{prefix}.{key}") else None
                  for key in ("bias", "out_scales")}
        return packed, extras

    def _wrap_exl3(self, packed, extras, *, cleanup=None, resident=True, codebook=None, chunk_size=512):
        opts = dict(codebook=codebook or self.manifest.codebook, chunk_size=chunk_size, **extras)
        if self.vulkan is None:
            return EXL3LinearAdapter(*packed, **opts)
        from .vulkan_backend import VulkanEXL3Linear

        linear = VulkanEXL3Linear(*packed, backend=self.vulkan, resident=resident, **opts)
        if cleanup is not None:
            cleanup.callback(linear.close)
        return linear

    def read_exl3_linear(
        self, prefix: str, *, codebook: str | None = None, chunk_size: int = 512,
        resident: bool = True, cleanup: ExitStack | None = None,
    ):
        return self._wrap_exl3(*self._exl3_arrays(prefix), codebook=codebook, chunk_size=chunk_size,
                               resident=resident, cleanup=cleanup)

    def read_projection_pair(self, first: str, second: str, *, cleanup: ExitStack):
        if not (self.has_exl3(first) and self.has_exl3(second)):
            return tuple(self.read_linear_or_dense(p, cleanup=cleanup) for p in (first, second))
        (a, u, v), extras_a = self._exl3_arrays(first)
        (b, u2, v2), extras_b = self._exl3_arrays(second)
        # EXL3 concatenation is lossless only for whole Hadamard blocks, the
        # same bitrate and the same activation transform. Different suh vectors
        # cannot share a transformed input even when hidden sizes are equal.
        widths = a.shape[1] * 16, b.shape[1] * 16
        if (a.shape[0] == b.shape[0] and a.shape[2:] == b.shape[2:] and a.dtype == b.dtype
                and all(n % 128 == 0 for n in widths)
                and u.shape == u2.shape and bool(mx.array_equal(u, u2).item())
                and all((extras_a[k] is None) == (extras_b[k] is None) for k in extras_a)):
            extras = {k: mx.concatenate([value, extras_b[k]]) if value is not None else None
                      for k, value in extras_a.items()}
            packed = mx.concatenate([a, b], axis=1), u, mx.concatenate([v, v2])
            mx.eval(*packed, *(value for value in extras.values() if value is not None))
            fused = self._wrap_exl3(packed, extras, cleanup=cleanup)
            n, m = widths
            return _ProjectionSlice(fused, 0, n), _ProjectionSlice(fused, n, n + m)
        return (self._wrap_exl3((a, u, v), extras_a, cleanup=cleanup),
                self._wrap_exl3((b, u2, v2), extras_b, cleanup=cleanup))

    def read_linear_or_dense(self, prefix: str, *, cleanup: ExitStack | None = None):
        """Return a backend EXL3 projection when packed, else native `{prefix}.weight`."""
        if self.has_exl3(prefix):
            return self.read_exl3_linear(prefix, cleanup=cleanup)
        return self.read_mx(f"{prefix}.weight")


def load_deepseek_v4_config(model_dir: str | Path) -> DeepSeekV4Config:
    """Build `DeepSeekV4Config` from `config.json` in an EXL3 or native DeepSeek-V4 directory."""
    raw = json.loads((Path(model_dir) / "config.json").read_text())
    eos_raw = raw.get("eos_token_id", 1)
    eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
    return DeepSeekV4Config(
        model_name=str(raw.get("model_name", "thundron/DeepSeek-V4.1-Flash-1214-MixedBit-EXL3")),
        vocab_size=int(raw["vocab_size"]),
        hidden_size=int(raw["hidden_size"]),
        hc_count=int(raw.get("hc_count", 4)),
        hc_lowrank=int(raw.get("hc_lowrank", 256)),
        num_hidden_layers=int(raw["num_hidden_layers"]),
        rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
        num_attention_heads=int(raw["num_attention_heads"]),
        q_lora_rank=int(raw["q_lora_rank"]),
        kv_lora_rank=int(raw["kv_lora_rank"]),
        qk_nope_head_dim=int(raw["qk_nope_head_dim"]),
        qk_rope_head_dim=int(raw["qk_rope_head_dim"]),
        v_head_dim=int(raw["v_head_dim"]),
        rope_theta=float(raw.get("rope_theta", 10000.0)),
        num_experts=int(raw.get("num_experts", raw.get("n_routed_experts", 256))),
        num_experts_per_tok=int(raw.get("num_experts_per_tok", 8)),
        moe_intermediate_size=int(raw.get("moe_intermediate_size", 512)),
        shared_expert_intermediate_size=int(raw.get("shared_expert_intermediate_size", 1024)),
        norm_topk_prob=bool(raw.get("norm_topk_prob", True)),
        routing_func=str(raw.get("routing_func", "sigmoid")),
        engram_layer_indices=[int(x) for x in raw.get("engram_layer_indices", [])],
        ngram_size=int(raw.get("ngram_size", 3)),
        heads_per_ngram=int(raw.get("heads_per_ngram", 8)),
        ngram_vocab_size_base=int(raw.get("ngram_vocab_size_base", 10000000)),
        engram_row_dim=int(raw.get("engram_row_dim", 128)),
        engram_conv_kernel_size=int(raw.get("engram_conv_kernel_size", 4)),
        eos_token_id=eos_id,
        image_token_id=int(raw["image_token_id"]) if raw.get("image_token_id") is not None else None,
        dspark_target_layer_ids=tuple(map(int, raw.get("dspark_target_layer_ids", ()))),
        dspark_window_size=int(raw.get("dspark_window_size", raw.get("sliding_window", 128))),
    )


def _resolve_deepseek_exl3_backend(backend: str) -> VulkanBackend | None:
    if backend == "auto":
        try:
            get_active_backend("metal")
        except RuntimeError:
            backend = "vulkan"
        else:
            return None
    if backend == "vulkan":
        return get_active_backend("vulkan")
    if backend == "metal":
        get_active_backend("metal")
        return None
    raise ValueError("backend must be 'auto', 'metal', or 'vulkan'")


def load_deepseek_exl3_runtime(
    model_dir: str | Path,
    *,
    engram_hple_path: str | Path | None = None,
    mla_quant: tuple[float | None, float | None] = (4.0, 4.0),
    prefill_chunk_size: int | None = None,
    kv_bits: int | None = None,
    backend: str = "auto",
    load_vision: bool = True,
    vision_model_dir: str | Path | None = None,
    verbose: bool = True,
) -> DeepSeekV4Runtime:
    """Load mixed-bit EXL3 text shards and optional native vision weights.

    Use ``vision_model_dir`` when the export and the native vision tower are
    stored separately. Only the vision tensors are read from that directory.
    """
    with ExitStack() as cleanup:
        rt = _load_deepseek_exl3_runtime(
            model_dir, engram_hple_path=engram_hple_path, mla_quant=mla_quant,
            prefill_chunk_size=prefill_chunk_size, kv_bits=kv_bits, backend=backend, load_vision=load_vision, vision_model_dir=vision_model_dir,
            verbose=verbose, cleanup=cleanup,
        )
        cleanup.pop_all()  # runtime owns the projections, banks and tables now
    mx.clear_cache()
    return rt


def _load_deepseek_exl3_runtime(
    model_dir, *, engram_hple_path, mla_quant, prefill_chunk_size, kv_bits,
    backend, load_vision, vision_model_dir, verbose, cleanup,
) -> DeepSeekV4Runtime:
    t0 = time.perf_counter()
    vulkan = _resolve_deepseek_exl3_backend(backend)
    reader = EXL3ShardReader(model_dir, vulkan=vulkan)
    if reader.manifest.quant_method != "exl3" or reader.manifest.codebook != "mul1":
        raise ValueError("DeepSeek EXL3 requires quant_method='exl3' and the mul1 codebook")
    cfg = load_deepseek_v4_config(model_dir)
    vision_encoder = None
    if load_vision and (vision_model_dir is not None or any(k.startswith("vision.") for k in reader.manifest.weight_map)):
        from .deepseek_vision import load_deepseek_vision_encoder

        vision_root = Path(vision_model_dir or model_dir)
        raw = json.loads((vision_root / "config.json").read_text())
        image_id = int(raw["image_token_id"])
        if not 0 <= image_id < cfg.vocab_size or cfg.image_token_id not in (None, image_id):
            raise ValueError("Incompatible DeepSeek vision image token ID")
        cfg.image_token_id = image_id
        vision_encoder = load_deepseek_vision_encoder(vision_root)

    def projection(prefix):
        return reader.read_linear_or_dense(prefix, cleanup=cleanup)

    embed_tokens = reader.read_mx("model.embed_tokens.weight")
    lm_head = reader.read_exl3_linear("head", cleanup=cleanup) if reader.has_exl3("head") else projection("lm_head")
    # Each projection may require up to four Vulkan allocations. Stage
    # routed projections for large exports instead of exhausting device limits.
    resident_experts = 3 * cfg.num_hidden_layers * cfg.num_experts <= 512
    final_hc = HyperConnectionWeights(
        hc_norm=reader.read_mx("model.hyper_connection_mixer.hc_norm.weight"),
        w_down=reader.read_mx("model.hyper_connection_mixer.input_mix_weight_down.weight"),
        w_up=reader.read_mx("model.hyper_connection_mixer.input_mix_weight_up.weight"),
        w_inject=None,
    )

    layers: list[DeepSeekV4LayerWeights] = []
    for L in range(cfg.num_hidden_layers):
        pfx = f"model.layers.{L}"
        attn_hc = HyperConnectionWeights(
            hc_norm=reader.read_mx(f"{pfx}.attn_hc.hc_norm.weight"),
            w_down=reader.read_mx(f"{pfx}.attn_hc.w_down.weight"),
            w_up=reader.read_mx(f"{pfx}.attn_hc.w_up.weight"),
            w_inject=reader.read_mx(f"{pfx}.attn_hc.w_inject.weight"),
        )
        mlp_hc = HyperConnectionWeights(
            hc_norm=reader.read_mx(f"{pfx}.mlp_hc.hc_norm.weight"),
            w_down=reader.read_mx(f"{pfx}.mlp_hc.w_down.weight"),
            w_up=reader.read_mx(f"{pfx}.mlp_hc.w_up.weight"),
            w_inject=reader.read_mx(f"{pfx}.mlp_hc.w_inject.weight"),
        )
        q_a, kv_a = reader.read_projection_pair(f"{pfx}.self_attn.q_a_proj",
                                                  f"{pfx}.self_attn.kv_a_proj_with_mqa", cleanup=cleanup)
        mla = MLAWeights(
            w_q_a=q_a,
            q_a_norm=reader.read_mx(f"{pfx}.self_attn.q_a_layernorm.weight"),
            w_q_b=projection(f"{pfx}.self_attn.q_b_proj"),
            w_kv_a=kv_a,
            kv_a_norm=reader.read_mx(f"{pfx}.self_attn.kv_a_layernorm.weight"),
            w_kv_b=projection(f"{pfx}.self_attn.kv_b_proj"),
            w_o=projection(f"{pfx}.self_attn.o_proj"),
        )

        # Routed EXL3 MoE experts for layer L
        experts_map = {}
        for e in range(cfg.num_experts):
            epfx = f"{pfx}.mlp.experts.{e}"
            experts_map[e] = tuple(
                reader.read_exl3_linear(f"{epfx}.{p}_proj", resident=resident_experts,
                                        cleanup=cleanup if resident_experts else None)
                for p in ("gate", "up", "down")
            )
        moe_bank = EXL3MoEBank(cfg.num_experts, cfg.hidden_size, experts=experts_map)

        engram_w: EngramWeights | None = None
        if L in cfg.engram_layer_indices and engram_hple_path is not None:
            eg_table = cleanup.enter_context(HayatePLETable(engram_hple_path, preload_to_ram=False))
            engram_w = EngramWeights(
                multipliers=np.asarray(reader.read_mx(f"{pfx}.engram.layer_multipliers"), dtype=np.int64),
                table=eg_table,
                w_key=reader.read_mx(f"{pfx}.engram.key_proj.weight"),
                w_val=reader.read_mx(f"{pfx}.engram.value_proj.weight"),
                norm_key=reader.read_mx(f"{pfx}.engram.norm_key.weight"),
                norm_query=reader.read_mx(f"{pfx}.engram.norm_query.weight"),
                norm_conv=reader.read_mx(f"{pfx}.engram.norm_conv.weight"),
                conv_w=reader.read_mx(f"{pfx}.engram.conv1d.weight"),
            )

        router_bias = (
            reader.read_mx(f"{pfx}.mlp.gate.e_score_correction_bias").astype(mx.float32)
            if reader.has_key(f"{pfx}.mlp.gate.e_score_correction_bias")
            else None
        )
        sh_gate, sh_up = reader.read_projection_pair(f"{pfx}.mlp.shared_experts.gate_proj",
                                                     f"{pfx}.mlp.shared_experts.up_proj", cleanup=cleanup)
        layers.append(
            DeepSeekV4LayerWeights(
                layer_idx=L,
                attn_hc=attn_hc,
                mlp_hc=mlp_hc,
                mla=mla,
                g_w=reader.read_mx(f"{pfx}.mlp.gate.weight"),
                router_bias=router_bias,
                sh_g=sh_gate,
                sh_u=sh_up,
                sh_d=projection(f"{pfx}.mlp.shared_experts.down_proj"),
                engram=engram_w,
                moe_bank=moe_bank,  # type: ignore[arg-type]
            )
        )

    weights = DeepSeekV4ModelWeights(
        config=cfg,
        embed_tokens=embed_tokens,
        layers=layers,
        final_hc=final_hc,
        lm_head=lm_head,  # type: ignore[arg-type]
        dtype=mx.bfloat16,
    )
    rt = DeepSeekV4Runtime(
        weights,
        vision_encoder=vision_encoder,
        mla_quant=mla_quant,
        prefill_chunk_size=prefill_chunk_size,
        kv_bits=kv_bits,
        mla_block_size=min(128, cfg.kv_lora_rank, cfg.qk_rope_head_dim),
        cache_decoded=True,
        enable_prefetch=False,
        own_projection_weights=True,
    )
    if verbose:
        print(
            f"[ds-exl3-load] Loaded {cfg.model_name} ({'Vulkan' if vulkan else 'Metal'}, codebook={reader.manifest.codebook}, "
            f"avg_bits={reader.manifest.avg_bits:.2f}) in {time.perf_counter()-t0:.2f}s",
            flush=True,
        )
    return rt
