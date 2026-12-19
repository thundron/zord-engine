"""Immutable expert slabs and LUTs for single-token Vulkan routing.

The router ID is already the LUT row. An expert's three typed records point
into gate, down and optional up slabs, including per-expert rates/metadata.
The ordinary resident projection handles are aligned views of the same slab
bytes so the legacy (prefill/verification/unsupported tier) path still works.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from ._vulkan_common import AffineLinear, DenseLinear, EXL3Linear, HeroMoE, RoutedMoE
from ._vulkan_graph import _MODES


@dataclass(frozen=True)
class IndexedMoe:
    kind: str
    slabs: tuple
    lut: int
    experts: int
    width: int
    intermediate: int
    output: int
    modes: int
    signs: int | None = None
    input_signs: int | None = None
    input_dtype: str = "float32"


def _modes(gate="float32", mid="float32", down_input="float32", down="float32", silu="float32", *,
           up=None, gate_input="float32", up_input=None):
    ordered = (gate, mid, down_input, down, silu, gate if up is None else up,
               gate_input, gate_input if up_input is None else up_input)
    return sum(_MODES[t] << (2*i) for i, t in enumerate(ordered))


def _qwen_experts(moe, precision):
    from ._vulkan_qwen4 import _RoutedProjections, _TypedRoutedHero

    if isinstance(moe, _RoutedProjections):
        if len(moe.gu) != len(moe.dn):
            raise _Unsupported
        for g, d in zip(moe.gu, moe.dn, strict=True):
            if g.output_slice is not None or d.output_slice is not None:
                raise _Unsupported
            gd = g.output_dtype(precision)
            dd = d.output_dtype(gd)
            gi = g.dtype if g.kind == "dense" else precision
            di = d.dtype if d.kind == "dense" else gd
            yield (g.value, d.value), (g.bias, d.bias), _modes(gd, gd, di, dd, gate_input=gi)
    elif isinstance(moe, _TypedRoutedHero):
        for i in range(len(moe.gu)):
            g, d = moe.gu[i], moe.dn[i]
            gd = moe._projection_dtype(g, moe.dtype, moe.gu_cast)
            dd = moe._projection_dtype(d, gd, moe.dn_cast)
            yield (g, d), (None, None), _modes(gd, gd, gd, dd)
    else:
        yield from _generic_experts(moe)


def _deepseek_experts(moe, precision):
    from ._vulkan_deepseek import _RoutedExperts

    if not isinstance(moe, _RoutedExperts):
        yield from _generic_experts(moe)
        return
    for parts in moe.projections:
        if len(parts) not in (2, 3):
            raise _Unsupported
        g, d = parts[0], parts[-1]
        u = parts[1] if len(parts) == 3 else None
        if u is not None and g.weight is u.weight:
            mid = getattr(d.weight, "in_features", 0)
            if (mid and g.output_slice == slice(0, mid) and u.output_slice == slice(mid, 2*mid)
                    and g.dtype(precision) == u.dtype(precision) and g.precision == u.precision
                    and getattr(g, "bias", None) is None and getattr(u, "bias", None) is None):
                u = None  # canonical slices of one fused gate/up projection
                parts = (g, d)
            elif any(p.output_slice is not None for p in parts):
                raise _Unsupported
        elif any(p.output_slice is not None for p in parts):
            raise _Unsupported
        if d.output_slice is not None:
            raise _Unsupported
        gi = g.dtype(precision) if g.precision is not None else precision
        ui = u.dtype(precision) if u is not None and u.precision is not None else precision
        dd = d.dtype(precision)
        yield (tuple(p.weight for p in parts), tuple(getattr(p, "bias", None) for p in parts),
               _modes(g.dtype(precision), precision, dd if d.precision is not None else precision, dd,
                      up=g.dtype(precision) if u is None else u.dtype(precision),
                      gate_input=gi, up_input=gi if u is None else ui))


def _generic_experts(moe):
    if isinstance(moe, RoutedMoE) and moe.experts.keys() == set(range(len(moe.experts))):
        for i in range(len(moe.experts)):
            parts = moe.experts[i]
            yield parts, (None,) * len(parts), 0
    elif isinstance(moe, HeroMoE):
        from .vulkan_backend import _expert_sources
        gu, dn = moe.gate_up, moe.down
        if not gu.buckets or not dn.buckets:
            raise _Unsupported
        h = dn.buckets[0].w_q.shape[1]
        mid = gu.buckets[0].w_q.shape[1] // 2
        sources = (_expert_sources(gu, 2*mid, h), _expert_sources(dn, h, mid))
        for i in range(gu.num_experts):
            out = []
            for source in sources:
                b, j = source[i]
                out.append(AffineLinear(b.w_q[j], b.scales[j], b.biases[j], b.bits, b.group_size))
            yield out, (None, None), 0
    else:
        raise _Unsupported


class _Unsupported(Exception):
    pass


def _projection(weight, bias):
    """Projection data and format words; EXL3 can also carry activations' biases."""
    if bias is not None and not isinstance(weight, EXL3Linear):
        raise _Unsupported
    if isinstance(weight, DenseLinear):
        arrays = weight.words, weight.residual, weight.low, None
        shape = (weight.out_features, (weight.in_features + 1)//2)
        if any(a.dtype != np.uint32 or a.shape != shape for a in arrays if a is not None):
            raise _Unsupported
        if weight.low is not None and weight.residual is None:
            raise _Unsupported
        return "affine", arrays, (0, sum(a is not None for a in arrays), 0, 0)
    if isinstance(weight, AffineLinear):
        bits, group = weight.bits, weight.group_size
        if bits not in (2, 3, 4, 6, 8) or group not in (32, 64) or weight.in_features % group:
            raise _Unsupported
        n, k = weight.out_features, weight.in_features
        if weight.w_q.dtype != np.uint32 or weight.w_q.shape != (n, k*bits//32):
            raise _Unsupported
        mode = {np.dtype(np.float16): 0, np.dtype(np.float32): 2}
        if weight.metadata_dtype == "bfloat16":
            mode[np.dtype(np.uint16)] = 1
        if any(a.dtype not in mode or a.shape != (n, k//group) for a in (weight.scales, weight.biases)):
            raise _Unsupported
        return "affine", (weight.w_q, weight.scales, weight.biases, None), (bits, group, mode[weight.scales.dtype], mode[weight.biases.dtype])
    if isinstance(weight, EXL3Linear):
        n, k = weight.out_features, weight.in_features
        rate = weight.trellis.shape[-1] // 8
        if (rate not in (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16) or n % 128 or k % 128
                or weight.trellis.shape != (k//16, n//16, 8*rate) or weight.trellis.dtype.itemsize != 2
                or weight.suh.shape != (k,) or weight.suh.dtype != np.float32 or weight.svh.shape != (n,)
                or weight.svh.dtype != np.float32 or (weight.out_scales is not None and
                    (weight.out_scales.shape != (n,) or weight.out_scales.dtype != np.float32))):
            raise _Unsupported
        if any(a.dtype != np.float32 or a.shape != (n,) for a in (weight.bias, bias) if a is not None):
            raise _Unsupported
        return "exl3", (weight.trellis, weight.suh, weight.svh, weight.out_scales, weight.bias, bias), (rate, -1, -1, 0)
    raise _Unsupported


def _padded(data):
    # Align a final half-word without passing unaligned partial transfers to
    # the backend on discrete GPUs. Preserve native endian array bytes.
    raw = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
    return np.pad(raw, (0, -raw.size % 4)) if raw.size % 4 else raw


def prepare_indexed_moe(ops, moe, counts, hidden, precision, family, limits):
    """Return None for nonresident/mixed families or out-of-range slabs."""
    from ._vulkan_qwen4 import _TypedRoutedHero

    experts, top_k = counts
    if not 0 < top_k <= min(64, experts) or not 0 < experts <= 65536:
        return None
    maximum, alignment = limits
    alignment = max(4, alignment)
    signed = isinstance(moe, (HeroMoE, _TypedRoutedHero))
    table = np.full((experts, 3, 8), 0xffffffff, dtype=np.uint32)
    lengths = [0, 0, 0]
    fields = [{}, {}, {}]
    shape = None
    hero_fields = []
    try:
        source = (_qwen_experts if family == "qwen" else _deepseek_experts)(moe, precision)
        for i, (parts, biases, modes) in enumerate(source):
            if i >= experts or len(parts) not in (2, 3):
                raise _Unsupported
            g, d = parts[0], parts[-1]
            u = parts[1] if len(parts) == 3 else None
            gform = _projection(g, biases[0])
            forms = (gform, _projection(d, biases[-1])) + (() if u is None else (_projection(u, biases[1]),))
            mid, n, k = d.in_features, d.out_features, g.in_features
            kshape = (gform[0], k, mid, n, modes, u is not None)
            if shape is None:
                shape = kshape
            if (shape != kshape or n != hidden or k != hidden or not 0 < k <= 65536 or not 0 < mid <= 2048
                or g.out_features != (mid if u is not None else 2*mid)
                or (u is not None and (u.in_features != k or u.out_features != mid))
                or (signed and (k % 64 or mid % 64)) or not ops.indexed_moe[gform[0]]):
                raise _Unsupported
            if isinstance(moe, HeroMoE):
                hero_fields.append((forms[0][1][:3], forms[1][1][:3]))
            for slot, (kind, arrays, params) in enumerate(forms):
                if kind != shape[0]:
                    raise _Unsupported
                table[i, slot, 4:] = tuple(0xffffffff if p < 0 else p for p in params)
                for field, a in enumerate(arrays):
                    if a is None:
                        continue
                    if id(a) not in fields[slot]:
                        off = (lengths[slot] + alignment - 1) // alignment * alignment
                        lengths[slot] = off + (a.nbytes + 3)//4*4
                        if lengths[slot] > maximum:
                            raise _Unsupported
                        fields[slot][id(a)] = (a, off, field < 4)
                    elif field < 4:
                        # Bias tensors remain ordinary resident buffers for
                        # graph pointwise ops, unless also used as weights.
                        fields[slot][id(a)] = (*fields[slot][id(a)][:2], True)
                    table[i, slot, field if field < 4 else field + 1] = fields[slot][id(a)][1] // 4
        if shape is None or i + 1 != experts or table.nbytes > maximum:
            return None
    except _Unsupported:
        return None

    backend = ops.backend
    # Publish only a fully built bank. Register slab cleanup before view
    # cleanup so aliases are always destroyed while their parent is alive.
    with ExitStack() as cleanup:
        slabs = []
        views = {}
        for size, field in zip(lengths, fields, strict=True):
            if not size:
                slabs.append(None)
                continue
            slab = backend.buf_create_empty(size)
            cleanup.callback(backend.buf_destroy, slab)
            slabs.append(slab)
            for data, offset, _ in field.values():
                backend.buf_write(slab, _padded(data), offset=offset)
            for key, (data, offset, alias) in field.items():
                if alias and key not in views and key not in ops._handles:
                    view = backend.buf_weight_view(slab, data.nbytes, offset=offset)
                    cleanup.callback(backend.buf_destroy, view)
                    views[key] = data, view
        lut = backend.buf_create(table)
        cleanup.callback(backend.buf_destroy, lut)
        kind, k, mid, n, modes, _ = shape
        if isinstance(moe, HeroMoE):
            raw_signs = moe.gate_up.signs_mx
            signs = input_signs = ops._upload(raw_signs)
            all_views = ops._handles | views
            ops._indexed_hero_weights[id(moe)] = (signs, [tuple(all_views[id(a)][1] for a in (*g, *d)) for g, d in hero_fields])
        elif signed:
            signs, input_signs = ops._upload(moe.dn_signs), ops._upload(moe.gu_signs)
        else:
            signs = input_signs = None
        ops._handles.update(views)
        ops._cleanup.callback(cleanup.pop_all().close)
    return IndexedMoe(kind, tuple(slabs), lut, experts, k, mid, n, modes, signs, input_signs,
                      moe.dtype if isinstance(moe, _TypedRoutedHero) else "float32")


def prepare_indexed_layers(runtime, family):
    ops, cfg = runtime._ops, runtime.cfg
    if not any(ops.indexed_moe.values()) or runtime.kv_bits is not None or cfg.hc_count != 4:
        return
    limits = ops.backend.storage_buffer_limits()
    seen = {}
    for layer in runtime.weights.layers:
        moe = layer.moe if family == "qwen" else layer.experts
        key = id(moe)
        if key not in seen:
            seen[key] = prepare_indexed_moe(ops, moe, (cfg.num_experts, cfg.num_experts_per_tok), cfg.hidden_size,
                                             runtime.weights.dtype, family, limits)
        bank = seen[key]
        if bank is not None:
            runtime._decode_indexed_experts[layer.layer_idx] = bank
