"""Compute-only graph cuts for the two native decoders."""
from __future__ import annotations

from ._vulkan_graph import UnsupportedGraph, _MODES


def _promote(a, b):
    return a if a == b else "float32"


def _qwen_linear(graph, x, projection, dtype, *, unsliced=False):
    return graph.project(
        x, projection.value, cast_input=(projection.dtype if projection.kind == "dense" and projection.dtype != dtype
                                         else None), output_dtype=projection.output_dtype(dtype),
        bias=projection.bias, bias_after_cast=projection.bias is not None,
        output_slice=None if unsliced else projection.output_slice,
    )


def qwen_greedy_head(graph, x, projection, dtype):
    if getattr(projection, "kind", None) not in ("dense", "affine"):
        return None
    if projection.bias is not None or projection.output_slice is not None:
        return None
    return graph.lm_head_argmax(x, projection.value,
                                cast_input=projection.dtype if projection.kind == "dense" and projection.dtype != dtype else None,
                                rounding=projection.output_dtype(dtype))


def qwen_exl3_expert(graph, x, gu, dn, dtype, **routing):
    if not (gu.kind == dn.kind == "exl3" and gu.bias is dn.bias is None and gu.output_slice is dn.output_slice is None):
        return None
    gd = gu.output_dtype(dtype)
    return graph.exl3_expert(x, gu.value, dn.value, (gd, gd, dn.output_dtype(gd), gd), **routing)


def _qwen_pair(graph, x, g, u, dtype):
    if g.output_slice is not None and u.output_slice is not None and g.value is u.value:
        y = _qwen_linear(graph, x, g, dtype, unsliced=True)
        return tuple(graph.cut(y, p.output_slice.start, p.output_slice.stop-p.output_slice.start) for p in (g, u))
    return _qwen_linear(graph, x, g, dtype), _qwen_linear(graph, x, u, dtype)


def _qwen_shared(graph, x, layer, dtype, *, single):
    g, u, d = layer.sh_g, layer.sh_u, layer.sh_d
    gd = g.output_dtype(dtype)
    shd = _promote(gd, u.output_dtype(dtype))
    down = None
    if single and g.output_slice is not None and u.output_slice is not None and g.value is u.value and d.kind == "affine":
        down = graph.affine_pair(x, g.value, d.value, (gd, shd, shd, d.output_dtype(shd), gd))
    if down is None:
        gate, up = _qwen_pair(graph, x, g, u, dtype)
        down = _qwen_linear(graph, graph.swiglu(gate, up, gd, shd), d, shd)
    gate = _qwen_linear(graph, x, layer.sh_gate, dtype)
    return graph.vec(1, down, gate, modes=_MODES[layer.sh_gate.output_dtype(dtype)] << 2, index=1)


def _qwen_hc(graph, h, hc, cfg, dtype):
    if cfg.hc_count != 4 or hc.w_down.shape[0] > 1024:
        raise UnsupportedGraph
    return graph.hc(h, *hc.graph_weights(), cfg.hidden_size, cfg.rms_norm_eps,
                    (dtype, _promote(dtype, hc.down_dtype), _promote(dtype, hc.inject_dtype)),
                    concat=hc.w_down_inject is not None)


def qwen_attention(runtime, h, hc, projections):
    cfg, dtype = runtime.cfg, runtime.weights.dtype

    def record(graph, value):
        x, inject = _qwen_hc(graph, value, hc, cfg, dtype)
        return inject, *(_qwen_linear(graph, x, p, dtype) for p in projections)

    return runtime._ops.record_graph(h, record)


def qwen_mlp(runtime, h, layer):
    cfg, dtype = runtime.cfg, runtime.weights.dtype

    def record(graph, value):
        x, inject = _qwen_hc(graph, value, layer.mlp_hc, cfg, dtype)
        # Routing still needs x on the host. Keep Qwen4's existing host
        # sigmoid rounding as well so prefill and decode remain identical.
        return x, inject, *_qwen_pair(graph, x, layer.sh_g, layer.sh_u, dtype), _qwen_linear(graph, x, layer.sh_gate, dtype)

    return runtime._ops.record_graph(h, record)


def _deepseek_linear(graph, x, projection, precision, *, unsliced=False, promote=False):
    dtype = projection.dtype(precision, promote=promote)
    cast_input = dtype if projection.precision is not None and precision != dtype else None
    output_slice = None if unsliced else projection.output_slice
    weight_bias = getattr(projection.weight, "bias", None)
    bias = getattr(projection, "bias", None)
    # Loader-level EXL3 biases follow the output's activation cast. Without
    # an inner bias or a slice, Graph.project can record the fused epilogue.
    if bias is not None and weight_bias is None and output_slice is None:
        graph.ops._upload(bias)
        return graph.project(x, projection.weight, cast_input=cast_input, output_dtype=dtype,
                             bias=bias, bias_after_cast=True)
    output = graph.project(x, projection.weight, cast_input=cast_input, output_dtype=dtype,
                           output_slice=output_slice, bias=weight_bias)
    if bias is not None:
        output = graph.pointwise(4, output, graph.ops._upload(bias), modes=_MODES[dtype])
    return output


def deepseek_greedy_head(graph, x, projection, precision):
    weight = getattr(projection, "weight", None)
    if (not hasattr(weight, "in_features") or projection.output_slice is not None or
            getattr(projection, "bias", None) is not None or getattr(weight, "bias", None) is not None):
        return None
    dtype = projection.dtype(precision)
    return graph.lm_head_argmax(x, weight,
                                cast_input=dtype if projection.precision is not None and precision != dtype else None,
                                rounding=dtype)


def deepseek_exl3_expert(graph, x, parts, precision, **routing):
    if any(p.output_slice is not None or p.precision is not None or getattr(p, "bias", None) is not None
           or not hasattr(p.weight, "trellis") for p in parts):
        return None
    gate, down = parts[0], parts[-1]
    up = parts[1] if len(parts) == 3 else None
    rounding = (gate.dtype(precision), precision, down.dtype(precision), (up or gate).dtype(precision))
    return graph.exl3_expert(x, gate.weight, down.weight, rounding, up=None if up is None else up.weight,
                             **routing)


def _deepseek_norm_linear(graph, x, norm, projection, eps, precision):
    dtype = projection.dtype(precision)
    rounding = dtype if projection.precision is not None and dtype != precision else precision
    # A two-step BF16↔FP16 conversion cannot be folded into one rounding.
    if (rounding == precision or precision == "float32" or rounding == "float32") and (
            projection.output_slice is None and getattr(projection, "bias", None) is None
            and getattr(projection.weight, "bias", None) is None):
        y = graph.rms_project(x, norm, projection.weight, eps, add_one=True,
                              rounding=precision if rounding == "float32" else rounding)
        if y is not None:
            return graph.cast(y, dtype)
    x = graph.cast(graph.rmsnorm(x, norm, eps, add_one=True), precision)
    return _deepseek_linear(graph, x, projection, precision)


def _deepseek_pair(graph, x, a, b, precision):
    if (a.output_slice is not None and b.output_slice is not None and a.weight is b.weight
            and a.dtype(precision) == b.dtype(precision)
            and getattr(a, "bias", None) is None and getattr(b, "bias", None) is None):
        combined = _deepseek_linear(graph, x, a, precision, unsliced=True)

        def cut(p):
            lo, hi, step = p.output_slice.indices(combined.cols)
            if step != 1 or hi <= lo:
                raise UnsupportedGraph
            return graph.pointwise(2, combined, width=hi - lo, stride=combined.cols, start=lo)

        return cut(a), cut(b)
    return tuple(_deepseek_linear(graph, x, p, precision) for p in (a, b))


def _deepseek_shared(graph, x, layer, precision, *, single):
    g, u, d = layer.sh_g, layer.sh_u, layer.sh_d
    gd = g.dtype(precision)
    shd = _promote(gd, u.dtype(precision))
    if (single and g.output_slice is not None and d.output_slice is None and d.precision is None
            and g.output_slice == slice(0, d.weight.in_features) and g.weight is u.weight
            and u.output_slice == slice(d.weight.in_features, 2*d.weight.in_features)
            and all(getattr(p, "bias", None) is None for p in (g, u, d))):
        down = graph.affine_pair(x, g.weight, d.weight, (gd, shd, shd, d.dtype(shd), gd))
        if down is not None:
            return down
    gate, up = _deepseek_pair(graph, x, g, u, precision)
    return _deepseek_linear(graph, graph.swiglu(gate, up, gd, shd), d, shd)


def deepseek_shared(runtime, x, layer):
    result = runtime._ops.record_graph(x, lambda graph, value: (
        _deepseek_shared(graph, value, layer, runtime._precision, single=True),
    ))
    return None if result is None else result[0]


def deepseek_mla(runtime, x, attention):
    precision = runtime._precision
    qa_dtype = attention.q_a.dtype(precision)

    def record(graph, value):
        q_a, kv_a = _deepseek_pair(graph, value, attention.q_a, attention.kv_a, precision)
        q = _deepseek_norm_linear(graph, q_a, attention.q_norm, attention.q_b, runtime.cfg.rms_norm_eps, qa_dtype)
        return q, kv_a

    return runtime._ops.record_graph(x, record)