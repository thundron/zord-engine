"""Record buffer graphs with explicit host IO, device aliases and state mutations."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from threading import RLock

import numpy as np


class UnsupportedGraph(Exception):
    """The corresponding standalone kernels must be used instead."""


_MODES = {"float32": 0, "bfloat16": 1, "float16": 2}
_MAX_VALUE_BYTES = 16 * 1024**2
# Native descriptor-pool dispatch budget. Some recorded operations expand to
# several dispatches; account for those rather than cutting on Python op count.
_MAX_DISPATCHES = 8192


@dataclass(frozen=True, eq=False)
class _Value:
    rows: int
    cols: int
    dtype: object = np.float32
    handle: int | None = None
    base: _Value | None = None
    owner: object = None

    @property
    def nbytes(self):
        return self.rows * self.cols * 4

    @property
    def root(self):
        return self if self.base is None else self.base


class GraphScratch:
    """Runtime-owned reusable staging/activation IDs, independent of weights."""

    def __init__(self, backend):
        self.backend = backend
        self.lock = RLock()
        self.slots = []

    def get(self, slot, nbytes):
        if slot == len(self.slots):
            buf = self.backend.buf_create_empty(nbytes)
            self.slots.append((buf, nbytes))
            return buf
        buf, capacity = self.slots[slot]
        if capacity < nbytes:
            new = self.backend.buf_create_empty(nbytes)
            try:
                self.backend.buf_destroy(buf)
            except BaseException:
                self.backend.buf_destroy(new)
                raise
            self.slots[slot] = new, nbytes
            return new
        return buf

    def close(self):
        with self.lock, ExitStack() as cleanup:
            for handle, _ in self.slots:
                cleanup.callback(self.backend.buf_destroy, handle)
            self.slots.clear()


class Graph:
    def __init__(self, ops, *, fuse_kv_growth=False):
        self.ops = ops
        self.inputs = {}
        self.commands = []
        self.dispatch_budget = _MAX_DISPATCHES
        # Legacy cuts keep their established cache growth behavior. A fully
        # indexed graph can copy a grown cache before append in the same batch.
        self.pending_kv = {} if fuse_kv_growth else None

    def input(self, rows, dtype=np.float32):
        rows = np.ascontiguousarray(rows, dtype=dtype)
        value = _Value(*rows.shape, dtype=dtype)
        self.inputs[value] = rows
        return value

    @staticmethod
    def device(handle, rows, cols, dtype=np.float32):
        if isinstance(handle, (int, np.integer)):
            return _Value(rows, cols, dtype, handle=handle)
        return _Value(rows, cols, dtype, handle=handle.handle, owner=handle)

    @staticmethod
    def view(x, rows, cols):
        if rows * cols > x.rows * x.cols:
            raise UnsupportedGraph
        return _Value(rows, cols, x.dtype, base=x.root)

    def _emit(self, name, ins, outs, *params, mutates=(), dispatches=1, **kwargs):
        if dispatches > self.dispatch_budget or any(
            isinstance(v, _Value) and v.root.handle is None and v.root.nbytes > _MAX_VALUE_BYTES for v in outs
        ):
            raise UnsupportedGraph
        self.dispatch_budget -= dispatches
        self.commands.append((name, ins, outs, mutates, params, kwargs))

    def copy(self, src, dst, rows, width, **kwargs):
        self._emit("tensor_copy", (src,), (dst,), rows, width, **kwargs)

    def join(self, rows, *pieces):
        # Each piece is (source, row width, source stride, source offset).
        out = _Value(rows, sum(width for _, width, _, _ in pieces))
        start = 0
        for src, width, stride, offset in pieces:
            self.copy(src, out, rows, width, src_stride=stride, src_start=offset,
                      dst_stride=out.cols, dst_start=start)
            start += width
        return out

    def rows(self, x, start, end):
        if start == 0 and end == x.rows:
            return x
        out = _Value(end - start, x.cols)
        self.copy(x, out, end - start, x.cols, src_start=start * x.cols)
        return out

    def stack(self, rows):
        if len(rows) == 1:
            return rows[0]
        width = rows[0].cols
        out = _Value(len(rows), width)
        for i, row in enumerate(rows):
            self.copy(row, out, 1, width, dst_start=i * width)
        return out

    def cut(self, x, start, width):
        if start == 0 and width == x.cols:
            return x
        return self.pointwise(2, x, width=width, stride=x.cols, start=start)

    def vec(self, op, x, y=None, c=None, *, streams=1, modes=0, index=0, cols=None):
        out = _Value(x.rows, x.cols if cols is None else cols)
        self._emit("silu_mul_or_add", (x, y, c), (out,), op, out.rows, out.cols // streams,
                   streams=streams, modes=modes, index=index)
        return out

    def rope(self, x, phase, axes, rot_dim, *, offset=0):
        out = _Value(x.rows, x.cols)
        self._emit("rope_mrope", (x, phase, axes), (out,), x.rows, 1, x.cols, rot_dim, offset=offset)
        return out

    def kv_append(self, k, v, keys, values, pos):
        self._emit("kv_append", (k, v), (keys, values), k.rows, k.cols, v.cols, pos)

    def sdpa(self, q, keys, values, seq, kv_heads, value_width, scale, *, bf16=False):
        out = _Value(q.rows, value_width)
        self._emit("sdpa_decode", (q, keys, values), (out,), 1, q.rows, kv_heads, seq,
                   q.cols, value_width, scale, bf16=bf16)
        return out

    @staticmethod
    def sdpa_scratch(q, value_width):
        return _Value(q.rows, value_width), _Value(q.rows, value_width + 2)

    def sdpa_stream(self, q, keys, values, out, carry, seq, kv_heads, scale, *, bf16, first, last, value_pass):
        self._emit("sdpa_stream", (q, keys, values), (out, carry), q.rows, kv_heads, seq,
                   q.cols, out.cols, scale, bf16=bf16, first=first, last=last, value_pass=value_pass)

    def mla_pack(self, kv, rope, seq, heads, nope, rope_width, value_width):
        keys = _Value(seq * heads, nope + rope_width)
        values = _Value(seq * heads, value_width)
        self._emit("mla_pack", (kv, rope), (keys, values), seq, heads, nope, rope_width, value_width)
        return keys, values

    def router(self, logits, bias, top_k, *, mode=0, normalize=0):
        ids, weights = _Value(logits.rows, top_k, np.int32), _Value(logits.rows, top_k)
        self._emit("topk_router", (logits, bias), (ids, weights), logits.rows, logits.cols, top_k,
                   mode=mode, normalize=normalize)
        return ids, weights

    def gdn_conv(self, x, taps, previous, next_history, tap_count, dtype, dilation=1):
        out = _Value(1, x.cols)
        self._emit("gdn_conv", (x, taps, previous), (next_history, out), x.cols, tap_count, _MODES[dtype],
                   dilation=dilation)
        return out

    def feature_mix(self, k, q, v, *, signed_sqrt=False):
        out = _Value(k.rows, k.cols)
        self._emit("feature_mix", (k, q, v), (out,), k.rows, k.cols, signed_sqrt=signed_sqrt)
        return out

    def gdn(self, q, k, v, a, b, params, state, heads, rounding):
        hk, hv, dk, dv = heads
        out = _Value(hv, dv)
        self._emit("gdn_decode_step", (q, k, v, a, b, params, state), (out,), 1, hk, hv, dk, dv,
                   rounding=rounding, mutates=(state,))
        return out

    def gated_norm(self, x, gate, w, eps):
        out = _Value(x.rows, x.cols)
        self._emit("fused_rmsnorm_gated_sigmoid", (x, gate, self.ops.graph_weight(w)), (out,),
                   x.rows, x.cols, eps)
        return out

    def pointwise(self, op, x, other=None, *, width=None, stride=0, start=0, modes=0):
        y = _Value(x.rows, x.cols if width is None else width)
        self._emit("pointwise", (x, other), (y,), op, y.rows, y.cols, stride=stride, start=start, modes=modes)
        return y

    def cast(self, x, precision):
        mode = _MODES[precision]
        return self.pointwise(1, x, modes=mode) if mode else x

    def rmsnorm(self, x, weight, eps, *, add_one, per_row=False):
        y = _Value(x.rows, x.cols)
        self._emit("rmsnorm", (x, self.ops.graph_weight(weight)), (y,), x.rows, x.cols, eps,
                   add_one=add_one, per_row=per_row)
        return y

    def rms_project(self, x, norm, weight, eps, *, add_one, rounding):
        """Return a raw FP32 dot product, or None without recording anything."""
        if not self.ops.rms_projection or x.rows != 1 or not 0 < x.cols <= 4096 or x.cols != weight.in_features:
            return None
        entry = self.ops.graph_projection(weight)
        if entry is None:
            return None
        # Validate shards before emitting commands, so unsupported leaves the
        # caller free to choose the unfused path without doing extra work.
        kind, handles, _, _ = entry
        pieces = handles if kind == "sharded" else ((weight.out_features, entry),)
        if any(p[0] != "gemv_bf16" and not (p[0] == "qmm_dense_affine" and p[2][0] in (4, 6, 8))
               for _, p in pieces):
            return None
        norm_handle = self.ops.graph_weight(norm)
        outputs = []
        for n, (kind, handles, params, kwargs) in pieces:
            if kind == "gemv_bf16":
                limbs = []
                for handle in handles:
                    out = _Value(x.rows, n)
                    self._emit("rmsnorm_gemv_bf16", (x, norm_handle, handle), (out,), x.rows, x.cols, n, eps,
                               add_one=add_one, rounding=rounding)
                    limbs.append(out)
                if len(limbs) > 1:
                    tail = limbs[1] if len(limbs) == 2 else self.pointwise(0, limbs[1], limbs[2])
                    out = self.pointwise(0, limbs[0], tail)
            else:
                out = _Value(x.rows, n)
                self._emit("rmsnorm_qmm_affine", (x, norm_handle, *handles), (out,), x.rows, x.cols, n, eps,
                           add_one=add_one, rounding=rounding, bits=params[0], group_size=params[1], **kwargs)
            outputs.append((out, n, n, 0))
        return outputs[0][0] if len(outputs) == 1 else self.join(x.rows, *outputs)

    def indexed_moe(self, x, bank, ids, weights):
        if x.rows != 1 or x.cols != bank.width or ids.rows != 1 or ids.cols != weights.cols:
            raise UnsupportedGraph
        if bank.input_signs is not None:
            x = self.cast(self.fwht(x, bank.input_signs), bank.input_dtype)
        out = _Value(1, bank.output)
        self._emit("fused_moe_indexed_" + bank.kind, (x, *bank.slabs, bank.lut, ids, weights, bank.signs), (out,),
                   x.cols, bank.intermediate, bank.output, bank.experts, ids.cols, modes=bank.modes,
                   dispatches=ids.cols * (2 if bank.kind == "exl3" else 1))
        return out

    def affine_pair(self, x, gu, dn, rounding, *, signs=None, router=None, rank=0, acc=None):
        mid = dn.in_features
        if gu.in_features != x.cols or gu.out_features != 2 * mid:
            return None
        return self.affine_expert(x, self.ops.graph_projection(gu), self.ops.graph_projection(dn),
                                  mid, dn.out_features, rounding=rounding, down_signs=signs, router=router,
                                  rank=rank, acc=acc)

    def affine_expert(self, x, gu, dn, mid, n, *, rounding, down_signs=None, router=None, rank=0, acc=None):
        if (not self.ops.fused_moe or x.rows != 1 or not 0 < mid <= 2048 or
                gu is None or dn is None or gu[0] != "qmm_dense_affine" or dn[0] != "qmm_dense_affine" or
                (down_signs is not None and mid % 64)):
            return None
        out = _Value(1, n) if acc is None else acc
        self._emit("fused_moe_in_sram", (x, *gu[1], *dn[1], down_signs, router), (out,), x.cols, mid, n,
                   mutates=() if acc is None else (acc,), gu_bits=gu[2][0], gu_group=gu[2][1],
                   gu_metadata=gu[3].get("metadata_dtype"), dn_bits=dn[2][0], dn_group=dn[2][1],
                   dn_metadata=dn[3].get("metadata_dtype"), rank=rank, accumulate=acc is not None, rounding=rounding)
        return out

    def exl3_expert(self, x, gu, dn, rounding, *, up=None, router=None, rank=0, acc=None):
        if x.rows != 1 or not (self.ops.fused_exl3 if up is None else self.ops.fused_exl3_split):
            return None
        mid = dn.in_features
        if (not 0 < mid <= 2048 or mid % 128 or gu.in_features != x.cols or
                gu.out_features != (2 * mid if up is None else mid) or
                (up is not None and (up.in_features != x.cols or up.out_features != mid))):
            return None
        parts = (gu, dn) if up is None else (gu, dn, up)
        entries = [self.ops.graph_projection(p) for p in parts]
        if any(e is None or e[0] != "exl3_mul1_qmm" or getattr(p, "bias", None) is not None
               for e, p in zip(entries, parts, strict=True)):
            return None
        (g, d), u = entries[:2], entries[2] if up is not None else None
        n = dn.out_features
        out = _Value(1, n) if acc is None else acc
        self._emit("fused_moe_in_sram_exl3", (x, *g[1], *d[1], router, *(u[1] if u else (None,) * 4)),
                   (out,), x.cols, mid, n, mutates=() if acc is None else (acc,),
                   gu_rate_x2=g[2][0], dn_rate_x2=d[2][0], up_rate_x2=None if u is None else u[2][0],
                   rank=rank, accumulate=acc is not None, rounding=rounding, dispatches=2 if u is None else 3)
        return out

    def lm_head_argmax(self, x, weight, *, cast_input=None, rounding="float32"):
        if not self.ops.lm_head_argmax or x.rows != 1 or x.cols != weight.in_features:
            return None
        entry = self.ops.graph_projection(weight)
        if entry is None:
            return None
        parts = entry[1] if entry[0] == "sharded" else ((weight.out_features, entry),)
        shards = []
        for n, (kind, handles, params, kwargs) in parts:
            if kind == "gemv_bf16" and len(handles) == 1:
                shards.append((n, handles[0], None, None, 0, 0, None))
            elif kind == "qmm_dense_affine" and params[0] in (4, 6, 8):
                shards.append((n, *handles, *params, kwargs.get("metadata_dtype")))
            else:
                return None
        if cast_input is not None:
            x = self.cast(x, cast_input)
        out = _Value(1, 1, np.int32)
        self._emit("lm_head_argmax_shards", (x,), (out,), x.cols, shards=tuple(shards), rounding=rounding,
                   dispatches=len(shards) + 1)
        return out

    def hc(self, h, norm, down, up, inject, hidden, eps, rounding, *, concat=False):
        weights = (norm, down, up) if concat else (norm, down, up, inject)
        handles = tuple(None if w is None else self.ops.graph_weight(w) for w in weights)
        x = _Value(h.rows, hidden)
        gates = _Value(h.rows, 4) if concat or inject is not None else None
        if concat:
            self._emit("hc_gated_residual_concat", (h, *handles), (x, None, gates), h.rows, hidden, eps,
                       rounding=rounding)
        else:
            self._emit("hc_gated_residual", (h, *handles), (x, None, gates), h.rows, 4, hidden, eps,
                       rounding=rounding)
        return x, gates

    def fwht(self, x, signs):
        out = _Value(x.rows, x.cols)
        self._emit("fwht64_signed", (x, signs), (out,), x.rows * x.cols)
        return out

    def _projection_entry(self, x, weight):
        entry = self.ops.graph_projection(weight)
        if entry is None or x.cols != weight.in_features:
            raise UnsupportedGraph
        return entry

    def linear(self, x, weight):
        return self.linear_entry(x, weight.out_features, self._projection_entry(x, weight))

    def linear_entry(self, x, n, entry):
        kind, handles, params, kwargs = entry
        rows, k = x.rows, x.cols
        if kind == "sharded":
            pieces = [(self.linear_entry(x, width, part), width, width, 0) for width, part in handles]
            return self.join(rows, *pieces)
        if kind == "gemv_bf16":
            limbs = []
            for handle in handles:
                out = _Value(rows, n)
                self._emit(kind, (x, handle), (out,), rows, k, n)
                limbs.append(out)
            # Keep the standalone FP32 limbs' precise addition order.
            if len(limbs) == 1:
                return limbs[0]
            tail = limbs[1] if len(limbs) == 2 else self.pointwise(0, limbs[1], limbs[2])
            return self.pointwise(0, limbs[0], tail)
        out = _Value(rows, n)
        self._emit(kind, (x, *handles), (out,), rows, k, n, *params,
                   dispatches=2 if kind == "exl3_mul1_qmm" else 1, **kwargs)
        return out

    def project(self, x, weight, *, cast_input=None, output_dtype="float32", output_slice=None,
                bias=None, bias_after_cast=False):
        if cast_input is not None:
            x = self.cast(x, cast_input)
        mode = _MODES[output_dtype]
        entry = self._projection_entry(x, weight)
        # Only the cast-then-bias contract (or an ordinary FP32 addition)
        # matches this epilogue. Leave sliced/sharded and low-precision
        # bias-before-cast projections on the existing graph path.
        if (entry[0] == "exl3_mul1_qmm" and getattr(self.ops, "exl3_epilogue", False)
                and output_slice is None and (bias_after_cast or mode == 0)
                and isinstance(bias, np.ndarray) and bias.shape == (weight.out_features,)
                and bias.dtype == np.float32):
            _, handles, params, kwargs = entry
            out = _Value(x.rows, weight.out_features)
            # Reserve the worst case: Had128, QMM, then bias on five-binding devices.
            self._emit("exl3_mul1_qmm_epilogue", (x, *handles, self.ops.graph_weight(bias)), (out,),
                       x.rows, x.cols, out.cols, *params, rounding=output_dtype, dispatches=3, **kwargs)
            return out
        y = self.linear_entry(x, weight.out_features, entry)
        if bias is not None:
            if bias_after_cast:
                y = self.cast(y, output_dtype)
            y = self.pointwise(4, y, self.ops.graph_weight(bias), modes=mode if bias_after_cast else 0)
        if output_slice is not None:
            start, end, step = output_slice.indices(y.cols)
            if step != 1 or end <= start:
                raise UnsupportedGraph
            return self.pointwise(2, y, width=end - start, stride=y.cols, start=start, modes=mode)
        return y if bias_after_cast else self.cast(y, output_dtype)

    def swiglu(self, gate, up, gate_dtype, dtype):
        if gate.cols != up.cols:
            raise UnsupportedGraph
        if dtype == gate_dtype == "float32":
            out = _Value(gate.rows, gate.cols)
            self._emit("fused_swiglu", (gate, up), (out,), gate.rows * gate.cols)
            return out
        return self.pointwise(3, gate, up, modes=_MODES[gate_dtype] | (_MODES[dtype] << 2))

    def run(self, *outputs, pins=None):
        backend, scratch = self.ops.backend, self.ops.graph_scratch
        if not self.commands:
            raise UnsupportedGraph
        # A view and its base have the same physical lifetime. Accesses from
        # partial writes and read/modify/write state also count as uses.
        pins = {} if pins is None else {v.root: h for v, h in pins.items()}

        def temporary(v):
            return isinstance(v, _Value) and v.root.handle is None and v.root not in pins

        uses = Counter(v.root for _, ins, outs, mutates, _, _ in self.commands
                       for v in (*ins, *outs, *mutates) if temporary(v))
        uses.update(v.root for v in outputs if temporary(v))
        slots, capacities, free = {}, [], []

        def acquire(v):
            if free:
                slot = min(free, key=lambda s: (capacities[s] < v.nbytes, abs(capacities[s] - v.nbytes)))
                free.remove(slot)
                capacities[slot] = max(capacities[slot], v.nbytes)
            else:
                slot = len(capacities)
                capacities.append(v.nbytes)
            slots[v] = slot

        for v in self.inputs:
            if temporary(v):
                acquire(v)
        for _, ins, outs, mutates, _, _ in self.commands:
            for v in outs:
                if temporary(v) and v.root not in slots:
                    acquire(v.root)
            for v in (*ins, *outs, *mutates):
                if temporary(v):
                    uses[v.root] -= 1
                    if not uses[v.root]:
                        free.append(slots[v.root])

        with scratch.lock:
            handles = [scratch.get(i, nbytes) for i, nbytes in enumerate(capacities)]

            def handle(v):
                if not isinstance(v, _Value):
                    return v
                key = v.root
                if key.handle is not None:
                    return key.handle
                if key in pins:
                    return pins[key]
                return handles[slots[key]]

            for v, data in self.inputs.items():
                backend.buf_write(handle(v), data)
            reads, writes = set(), set()
            with backend.batch() as recorder:
                for name, ins, outs, mutates, params, kwargs in self.commands:
                    src, dst = tuple(map(handle, ins)), tuple(map(handle, outs))
                    read, write = set(src) - {None}, (set(dst) | set(map(handle, mutates))) - {None}
                    if read & writes or write & (reads | writes):
                        recorder.barrier()
                        reads.clear()
                        writes.clear()
                    getattr(recorder, name)(*src, *dst, *params, **kwargs)
                    reads.update(read)
                    writes.update(write)
            result = []
            for v in outputs:
                out = None
                if v is not None:
                    out = np.empty((v.rows, v.cols), dtype=v.dtype)
                    backend.buf_read_into(handle(v), out)
                result.append(out)
            if self.pending_kv is not None:
                for cache, buffers in self.pending_kv.items():
                    cache.commit_device(buffers)
                self.pending_kv.clear()
            return tuple(result)
