"""Resident decode blocks; only unsupported expert banks cut at host routing."""
from __future__ import annotations

from math import prod

import numpy as np

from ._vulkan_common import DenseLinear, HeroMoE, RoutedMoE, embedding, ngram_hashes, round_precision
from ._vulkan_graph import Graph, UnsupportedGraph, _MAX_VALUE_BYTES, _MODES
from ._vulkan_model_graphs import (
    _deepseek_linear, _deepseek_norm_linear, _deepseek_pair, _deepseek_shared, _promote,
    _qwen_hc, _qwen_linear, _qwen_shared, deepseek_exl3_expert, deepseek_greedy_head,
    qwen_exl3_expert, qwen_greedy_head,
)
from ._vulkan_state import DeviceTensor


def _matrix(graph, value, width):
    if isinstance(value, DeviceTensor):
        return graph.device(value, value.nbytes // (4 * width), width)
    return graph.input(np.asarray(value).reshape(-1, width))


def _norm(graph, x, weight, eps, *, per_row=False):
    graph.ops._upload(weight)
    return graph.rmsnorm(x, weight, eps, add_one=True, per_row=per_row)


def _stream_norm(graph, x, weight, cfg, dtype):
    grouped = graph.view(x, cfg.hc_count, cfg.hidden_size)
    normed = _norm(graph, grouped, weight, cfg.rms_norm_eps, per_row=weight.size != cfg.hidden_size)
    return graph.cast(graph.view(normed, 1, x.cols), dtype)


def _conv(graph, storage, x, taps, previous, dtype, dilation=1):
    count, width = taps.shape
    delay = (count - 1) * dilation
    next_history = storage.allocate((delay, width)) if delay else None
    out = graph.gdn_conv(x, graph.ops._upload(taps), None if previous is None else _matrix(graph, previous, width),
                         None if next_history is None else _matrix(graph, next_history, width), count, dtype, dilation)
    return out, next_history


def _feature(graph, storage, h, key, value, feature, taps, cfg, dtype, key_dtype, previous, *, signed_sqrt):
    kn = _stream_norm(graph, key, feature.norm_key, cfg, key_dtype)
    qn = _stream_norm(graph, h, feature.norm_query, cfg, dtype)
    kc = graph.view(kn, cfg.hc_count, cfg.hidden_size)
    qc = graph.view(qn, cfg.hc_count, cfg.hidden_size)
    mixed = graph.feature_mix(kc, qc, value, signed_sqrt=signed_sqrt)
    gv = graph.cast(graph.view(mixed, 1, h.cols), dtype)
    nv = _stream_norm(graph, gv, feature.norm_conv, cfg, dtype)
    added, next_history = _conv(graph, storage, nv, taps, previous, dtype, cfg.ngram_size)
    return graph.vec(0, graph.vec(0, h, gv, modes=_MODES[dtype]), added, modes=_MODES[dtype]), next_history


def _feature_rows(runtime, feature, ids, history, *, qwen):
    cfg = runtime.cfg
    hashes = ngram_hashes(ids, history, cfg.ngram_size, cfg.eos_token_id, feature.multipliers)
    rows = np.repeat(hashes, cfg.heads_per_ngram, axis=-1) % runtime._ple_sizes + runtime._ple_offsets
    table = feature.table
    if qwen and hasattr(table, "gather"):
        raw = table.gather(rows.ravel())
    elif isinstance(table, np.ndarray):
        raw = table[rows]
    elif getattr(table, "block_size", 128) != 128:
        raw = table.decode_rows(rows.ravel(), backend="numpy")
    else:
        raw = table.gather(rows.ravel())
    return round_precision(np.asarray(raw).reshape(len(ids), -1), runtime.weights.dtype)


def _cache(graph, cache, storage, k, v, shapes, pos, needed, *, limit=None):
    # Reserve the whole block before any append is recorded: a growth copy
    # must never see a partially recorded tail or move a bound buffer.
    keys, values = cache.ensure_device(storage, shapes, needed, limit, graph=graph)
    keys = graph.device(keys, needed, prod(shapes[0]))
    values = graph.device(values, needed, prod(shapes[1]))
    graph.kv_append(k, v, keys, values, pos)
    return keys, values


def _cut_router(graph, storage, logits, bias, cfg, mode, normalize, boundaries):
    ids, weights = graph.router(graph.stack(logits), bias, cfg.num_experts_per_tok, mode=mode, normalize=normalize)
    # The host binds the selected expert handles. Only IDs cross this cut;
    # weights and the prior block's activations are live on device.
    exports = [(v, storage.allocate((v.rows, v.cols))) for row in boundaries for v in row]
    mixtures = storage.allocate((weights.rows, weights.cols))
    pins = {v: buf.handle for v, buf in exports}
    pins[weights] = mixtures.handle
    (selected,) = graph.run(ids, pins=pins)
    following = Graph(graph.ops)
    values = [following.device(buf, v.rows, v.cols) for v, buf in exports]
    width = len(boundaries[0])
    frames = [values[i:i + width] for i in range(0, len(values), width)]
    return following, selected, following.device(mixtures, weights.rows, weights.cols), frames


def _indexed_merge(graph, bank, logits, bias, cfg, dtype, mode, normalize, frame):
    residual, x, inj, shared = frame
    ids, weights = graph.router(logits, bias, cfg.num_experts_per_tok, mode=mode, normalize=normalize)
    routed = graph.indexed_moe(x, bank, ids, weights)
    out = graph.vec(0, routed, shared, modes=_MODES[dtype])
    return [graph.vec(2, residual, out, inj, streams=cfg.hc_count, modes=_MODES[dtype])]


_FP32_EXPERT = ("float32",) * 5


def _merge_experts(graph, selected, weights, shared, precision, forward, row, *, in_sram=None):
    routed = None
    for rank, expert in enumerate(selected, start=row * weights.cols):
        fused = None if in_sram is None else in_sram(int(expert), rank, routed)
        if fused is not None:
            routed = fused
            continue
        out = forward(int(expert))
        routed = (graph.vec(5, out, c=weights, index=rank) if routed is None
                  else graph.vec(4, routed, out, weights, index=rank))
    return graph.vec(0, routed, shared, modes=_MODES[precision])


def _swiglu(graph, gate_up):
    mid = gate_up.cols // 2
    return graph.swiglu(graph.cut(gate_up, 0, mid), graph.cut(gate_up, mid, mid), "float32", "float32")


def _generic_expert(graph, moe, x, expert):
    parts = moe.experts[expert]
    if len(parts) == 2:
        gu, down = parts
        mid = _swiglu(graph, graph.project(x, gu, bias=getattr(gu, "bias", None)))
    else:
        gate, up, down = parts
        g = graph.project(x, gate, bias=getattr(gate, "bias", None))
        u = graph.project(x, up, bias=getattr(up, "bias", None))
        mid = graph.vec(3, graph.vec(6, g), u)
    return graph.project(mid, down, bias=getattr(down, "bias", None))


def _hero_forward(graph, moe, x):
    resident = graph.ops._hero[id(moe)]
    mid = resident.intermediate_size
    signs = resident._experts[0].handles[-1]
    rotated = graph.fwht(x, signs)

    def entries(e):
        expert = resident._experts[e]
        return (("qmm_dense_affine", expert.handles[:3], (expert.gu_bits, expert.group_size), {}),
                ("qmm_dense_affine", expert.handles[3:6], (expert.dn_bits, expert.group_size), {}))

    def forward(e):
        gu, dn = entries(e)
        hidden = _swiglu(graph, graph.linear_entry(rotated, 2 * mid, gu))
        return graph.linear_entry(graph.fwht(hidden, signs), resident.hidden_size, dn)

    def fused(e, router, rank, acc):
        return graph.affine_expert(rotated, *entries(e), mid, resident.hidden_size, rounding=_FP32_EXPERT,
                                   down_signs=signs, router=router, rank=rank, acc=acc)

    return forward, fused


def _typed_hero_forward(graph, moe, x):
    rotated = graph.cast(graph.fwht(x, graph.ops.graph_weight(moe.gu_signs)), moe.dtype)
    signs = graph.ops.graph_weight(moe.dn_signs)

    def forward(e):
        gu, dn = moe.gu[e], moe.dn[e]
        gd = moe._projection_dtype(gu, moe.dtype, moe.gu_cast)
        dd = moe._projection_dtype(dn, gd, moe.dn_cast)
        mid = graph.cast(_swiglu(graph, graph.cast(graph.linear(rotated, gu), gd)), gd)
        return graph.cast(graph.linear(graph.cast(graph.fwht(mid, signs), gd), dn), dd)

    def fused(e, router, rank, acc):
        gu, dn = moe.gu[e], moe.dn[e]
        gd = moe._projection_dtype(gu, moe.dtype, moe.gu_cast)
        dd = moe._projection_dtype(dn, gd, moe.dn_cast)
        return graph.affine_pair(rotated, gu, dn, (gd, gd, gd, dd, "float32"),
                                 signs=signs, router=router, rank=rank, acc=acc)

    return forward, fused


def prepare_qwen(runtime):
    cfg, ops = runtime.cfg, runtime._ops
    runtime._decode_routers = {}
    runtime._decode_gdn = {}
    runtime._decode_ple = {}
    if not ops.full_graph or runtime.kv_bits is not None or cfg.hc_count != 4:
        return
    from ._vulkan_qwen4 import _GDN, _TypedRoutedHero

    if runtime._rot_dim:
        ops._upload(runtime._axes)
    for layer in runtime.weights.layers:
        router = DenseLinear.from_array(layer.g_w)
        ops._prepare_linear(router)
        runtime._decode_routers[layer.layer_idx] = router
        attn = layer.attention
        if isinstance(attn, _GDN):
            taps = np.ascontiguousarray(attn.w_conv[:, 0, :].T)
            params = np.concatenate((attn.A_log, attn.dt_bias))
            runtime._decode_gdn[layer.layer_idx] = taps, params
            for weight in (taps, params, attn.norm_w):
                ops._upload(weight)
        else:
            for weight in (attn.q_norm, attn.k_norm):
                ops._upload(weight)
        if layer.ple is not None:
            ple = layer.ple
            taps = np.ascontiguousarray(ple.conv_w[:, 0, :].T)
            runtime._decode_ple[layer.layer_idx] = taps
            for weight in (taps, ple.norm_key, ple.norm_query, ple.norm_conv):
                ops._upload(weight)
        if isinstance(layer.moe, _TypedRoutedHero):
            ops._upload(layer.moe.gu_signs)
            ops._upload(layer.moe.dn_signs)
    hc = runtime.weights.final_hc
    if hc.w_down.shape[0] <= 1024:
        for weight in (hc.hc_norm, hc.w_down, hc.w_up, hc.w_inject):
            if weight is not None:
                ops._upload(weight)


def _qwen_gdn(rt, graph, x, attn, i, history, previous):
    cfg, dtype = rt.cfg, rt.weights.dtype
    nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    qkv, z, b, a = (_qwen_linear(graph, x, p, dtype) for p in (attn.w_qkv, attn.w_z, attn.w_b, attn.w_a))
    taps, params = rt._decode_gdn[i]
    c, next_history = _conv(graph, rt._state_storage, qkv, taps, history, dtype)
    q, k, v = (graph.cut(c, 0, nk * dk), graph.cut(c, nk * dk, nk * dk), graph.cut(c, 2 * nk * dk, nv * dv))
    next_rec = rt._state_storage.allocate((1, nv, dv, dk))
    rec = _matrix(graph, next_rec, nv * dv * dk)
    graph.copy(None if previous is None else _matrix(graph, previous, rec.cols), rec, 1, rec.cols)
    rounding = (dtype, _promote(attn.w_a.output_dtype(dtype), attn.dt_dtype), attn.w_b.output_dtype(dtype))
    y = graph.gdn(q, k, v, a, b, graph.ops._upload(params), rec, (nk, nv, dk, dv), rounding)
    graph.ops._upload(attn.norm_w)
    norm = graph.gated_norm(graph.cast(y, dtype), graph.view(z, nv, dv), attn.norm_w, cfg.rms_norm_eps)
    out = _qwen_linear(graph, graph.cast(graph.view(norm, 1, nv * dv), dtype), attn.w_out, dtype)
    return out, next_history, next_rec


def _qwen_qsa(rt, graph, x, attn, cache, pos, end, phase, axes):
    cfg, dtype = rt.cfg, rt.weights.dtype
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    qg, k, v = (_qwen_linear(graph, x, p, dtype) for p in (attn.w_q, attn.w_k, attn.w_v))
    qg, k, v = graph.view(qg, nh, 2 * hd), graph.view(k, nkv, hd), graph.view(v, nkv, hd)
    q_dt, k_dt = attn.w_q.output_dtype(dtype), attn.w_k.output_dtype(dtype)
    q = graph.cast(_norm(graph, graph.cut(qg, 0, hd), attn.q_norm, cfg.rms_norm_eps), q_dt)
    k = graph.cast(_norm(graph, k, attn.k_norm, cfg.rms_norm_eps), k_dt)
    if rt._rot_dim:
        q = graph.cast(graph.rope(q, phase, axes, rt._rot_dim), q_dt)
        k = graph.cast(graph.rope(k, phase, axes, rt._rot_dim), k_dt)
    keys, values = _cache(graph, cache, rt._state_storage, k, v, ((nkv, hd), (nkv, hd)), pos, end)
    out = graph.cast(graph.sdpa(q, keys, values, pos + 1, nkv, hd, hd ** -0.5), q_dt)
    gated = graph.vec(1, out, graph.cut(qg, hd, hd), modes=_MODES[dtype])
    return _qwen_linear(graph, graph.view(gated, 1, nh * hd), attn.w_o, dtype)


def qwen_decode(rt, ids, state, logits_mode, *, trace, position_ids, inputs_embeds):
    from ._vulkan_qwen4 import _GDN, _RoutedProjections, _TypedRoutedHero

    cfg, dtype, storage, size = rt.cfg, rt.weights.dtype, rt._state_storage, len(ids)
    indexed = rt._decode_indexed_experts if size == 1 else {}
    graph = Graph(rt._ops, fuse_kv_growth=len(indexed) == len(rt.weights.layers))
    embed = embedding(rt.weights.embed_tokens, ids) if inputs_embeds is None else inputs_embeds
    h = [graph.input(row[None, :]) for row in round_precision(np.tile(embed, (1, cfg.hc_count)), dtype)]
    pos = state.position + np.arange(size)
    if position_ids is None:
        phase = (pos + state.rope_delta).astype(np.float32)[:, None] * rt._inv_freq
        axes = None
        deltas = [state.rope_delta] * size
    else:
        phase = (position_ids.T[..., None].astype(np.float32) * rt._inv_freq).reshape(size, -1)
        axes = graph.ops._upload(rt._axes) if rt._rot_dim else None
        deltas = np.maximum.accumulate(np.maximum(position_ids.max(axis=0), state.position + state.rope_delta - 1)) - pos
    recurrent = [state.gdn_recurrent_states.copy() for _ in ids]
    gdn_history = [state.gdn_conv_states.copy() for _ in ids]
    ple_history = [state.ple_conv_states.copy() for _ in ids]

    for layer in rt.weights.layers:
        i, attn, ple = layer.layer_idx, layer.attention, layer.ple
        features = None if ple is None else _feature_rows(rt, ple, ids, state.token_history, qwen=True)
        prev_rec = state.gdn_recurrent_states.get(i)
        prev_gdn = state.gdn_conv_states.get(i)
        prev_ple = state.ple_conv_states.get(i)
        boundaries, router_logits = [], []
        for t, residual in enumerate(h):
            if ple is not None:
                emb = graph.input(features[t:t + 1])
                kn = _qwen_linear(graph, emb, ple.w_key, dtype)
                value = _qwen_linear(graph, emb, ple.w_val, dtype)
                residual, prev_ple = _feature(graph, storage, residual, kn, value, ple, rt._decode_ple[i],
                                               cfg, dtype, dtype, prev_ple, signed_sqrt=True)
                if prev_ple is not None:
                    ple_history[t][i] = prev_ple
            x, inj = _qwen_hc(graph, residual, layer.attn_hc, cfg, dtype)
            if inj is None:
                raise UnsupportedGraph
            if isinstance(attn, _GDN):
                out, prev_gdn, prev_rec = _qwen_gdn(rt, graph, x, attn, i, prev_gdn, prev_rec)
                recurrent[t][i] = prev_rec
                if prev_gdn is not None:
                    gdn_history[t][i] = prev_gdn
            else:
                angles = graph.input(phase[t:t + 1]) if rt._rot_dim else None
                cache = state.kv_caches[i]
                out = _qwen_qsa(rt, graph, x, attn, cache, cache.seq_len + t, cache.seq_len + size, angles, axes)
            residual = graph.vec(2, residual, out, inj, streams=cfg.hc_count, modes=_MODES[dtype])
            x, inj = _qwen_hc(graph, residual, layer.mlp_hc, cfg, dtype)
            if inj is None:
                raise UnsupportedGraph
            shared = _qwen_shared(graph, x, layer, dtype, single=size == 1)
            router_logits.append(graph.linear(x, rt._decode_routers[i]))
            boundaries.append((residual, x, inj, shared))
        bank = indexed.get(i)
        if bank is not None:
            h = _indexed_merge(graph, bank, router_logits[0], None, cfg, dtype, 0, int(cfg.norm_topk_prob), boundaries[0])
            continue
        graph, selected, weights, frames = _cut_router(
            graph, storage, router_logits, None, cfg, 0, int(cfg.norm_topk_prob), boundaries,
        )
        h = []
        for t, (residual, x, inj, shared) in enumerate(frames):
            moe = layer.moe
            hero = (_hero_forward(graph, moe, x) if isinstance(moe, HeroMoE) else
                    _typed_hero_forward(graph, moe, x) if isinstance(moe, _TypedRoutedHero) else None)

            def forward(e):
                if hero is not None:
                    return hero[0](e)
                if isinstance(layer.moe, _RoutedProjections):
                    gu = layer.moe.gu[e]
                    gu_dt = gu.output_dtype(dtype)
                    mid = graph.cast(_swiglu(graph, _qwen_linear(graph, x, gu, dtype)), gu_dt)
                    return _qwen_linear(graph, mid, layer.moe.dn[e], gu_dt)
                if isinstance(layer.moe, RoutedMoE):
                    return _generic_expert(graph, layer.moe, x, e)
                raise UnsupportedGraph

            def fused(e, rank, acc):
                if hero is not None:
                    return hero[1](e, weights, rank, acc)
                if isinstance(moe, _RoutedProjections):
                    gu, dn = moe.gu[e], moe.dn[e]
                    if gu.kind == dn.kind == "exl3":
                        return qwen_exl3_expert(graph, x, gu, dn, dtype, router=weights, rank=rank, acc=acc)
                    if gu.kind == dn.kind == "affine" and gu.bias is dn.bias is None:
                        gd = gu.output_dtype(dtype)
                        return graph.affine_pair(x, gu.value, dn.value,
                                                 (gd, gd, gd, dn.output_dtype(gd), "float32"),
                                            router=weights, rank=rank, acc=acc)
                if isinstance(moe, RoutedMoE):
                    parts = moe.experts[e]
                    if len(parts) == 2:
                        result = graph.exl3_expert(x, *parts, ("float32",) * 4, router=weights, rank=rank, acc=acc)
                        return result if result is not None else graph.affine_pair(
                            x, *parts, _FP32_EXPERT, router=weights, rank=rank, acc=acc)
                return None

            out = _merge_experts(graph, selected[t], weights, shared, dtype, forward, t,
                                 in_sram=fused if size == 1 and (graph.ops.fused_moe or graph.ops.fused_exl3) else None)
            h.append(graph.vec(2, residual, out, inj, streams=cfg.hc_count, modes=_MODES[dtype]))
    logits = None
    if logits_mode != "none":
        collapsed = [_qwen_hc(graph, row, rt.weights.final_hc, cfg, dtype)[0]
                     for row in (h if logits_mode in ("all", "hidden_all") else h[-1:])]
        if logits_mode.startswith("hidden_"):
            logits = graph.stack(collapsed)
        elif logits_mode == "argmax":
            logits = qwen_greedy_head(graph, collapsed[0], rt.weights.lm_head, dtype)
        if logits is None:
            # Preserve single-row projection arithmetic for each output, including EXL3.
            logits = graph.stack([_qwen_linear(graph, x, rt.weights.lm_head, dtype) for x in collapsed])
    logits, hidden = graph.run(logits, graph.stack(h) if trace else h[-1])
    if logits_mode == "argmax" and logits.dtype != np.int32:
        logits = np.array([[np.argmax(logits)]], dtype=np.int32)
    for cache in state.kv_caches.values():
        cache.seq_len += size

    def aux(t):
        return (gdn_history[t], recurrent[t], ple_history[t], int(deltas[t]), hidden[t if trace else -1].copy(),
                None if logits_mode not in ("all", "last") else logits[t if logits_mode == "all" else -1].copy())

    checkpoints = [aux(t) for t in range(size)] if trace else None
    state._set_aux(checkpoints[-1] if trace else aux(size - 1))
    return logits, checkpoints


def _deepseek_hc(rt, graph, h, hc):
    cfg, dtype = rt.cfg, rt.weights.dtype
    normed = _stream_norm(graph, h, hc.norm, cfg, dtype)
    down = _deepseek_linear(graph, normed, hc.down, dtype, promote=True)
    mid = graph.vec(6, down, index=cfg.hc_count)
    up = _deepseek_linear(graph, mid, hc.up, "float32", promote=True)
    collapsed = graph.vec(8, normed, up, modes=_MODES[dtype], index=cfg.hc_count, cols=cfg.hidden_size)
    if hc.inject is None:
        return collapsed, None
    logit = _deepseek_linear(graph, normed, hc.inject, dtype, promote=True)
    return collapsed, graph.vec(7, logit, index=cfg.hc_count)


def _deepseek_mla_append(rt, graph, x, attn, cache, pos, end, phase):
    cfg, dtype = rt.cfg, rt.weights.dtype
    heads, dn, dr, rank = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.kv_lora_rank)
    qa_dt, kv_dt = attn.q_a.dtype(dtype), attn.kv_a.dtype(dtype)
    q_dt = attn.q_b.dtype(qa_dt)
    qa, kva = _deepseek_pair(graph, x, attn.q_a, attn.kv_a, dtype)
    q = graph.view(_deepseek_norm_linear(graph, qa, attn.q_norm, attn.q_b, cfg.rms_norm_eps, qa_dt), heads, dn + dr)
    q = graph.cast(graph.rope(q, phase, None, dr, offset=dn), q_dt)
    latent = graph.cast(_norm(graph, graph.cut(kva, 0, rank), attn.kv_norm, cfg.rms_norm_eps), kv_dt)
    rope = graph.cast(graph.rope(graph.cut(kva, rank, dr), phase, None, dr), kv_dt)
    keys, values = _cache(graph, cache, rt._state_storage, latent, rope, ((rank,), (dr,)), pos, end, limit=rt.max_seq_len)
    return q, keys, values


def _deepseek_mla_attention(rt, graph, queries, attn, latent, rope, start):
    from ._vulkan_deepseek import KV_TILE

    cfg, dtype = rt.cfg, rt.weights.dtype
    heads, dn, dr, dv = cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
    qa_dt, kv_dt = attn.q_a.dtype(dtype), attn.kv_a.dtype(dtype)
    at_dt = _promote(_promote(attn.q_b.dtype(qa_dt), attn.kv_b.dtype(kv_dt)), kv_dt)
    bf16, scale = at_dt == "bfloat16" and dn + dr != dv, (dn + dr) ** -0.5
    end = start + len(queries)
    tile = min(KV_TILE, _MAX_VALUE_BYTES // (4 * max(heads * (dn + dr), heads * (dn + dv), latent.cols)))
    if tile == 0:
        raise UnsupportedGraph

    def expand(lo, hi):
        kv = _deepseek_linear(graph, graph.rows(latent, lo, hi), attn.kv_b, kv_dt)
        return graph.mla_pack(kv, graph.rows(rope, lo, hi), hi - lo, heads, dn, dr, dv)

    if end <= tile:
        k, v = expand(0, end)
        results = [graph.sdpa(q, k, v, start + t + 1, heads, dv, scale, bf16=bf16) for t, q in enumerate(queries)]
    else:
        scratch = [graph.sdpa_scratch(q, dv) for q in queries]
        # The expanded tiles exist only in recording scratch, not in the
        # persistent compressed MLA cache. FP32 uses one online pass; BF16
        # runs a second pass so probability rounding uses the global sum.
        for value_pass in range(1 + int(bf16)):
            for lo in range(0, end, tile):
                hi = min(end, lo + tile)
                k, v = expand(lo, hi)
                for t, (q, (out, carry)) in enumerate(zip(queries, scratch, strict=True)):
                    length = start + t + 1
                    if length > lo:
                        graph.sdpa_stream(q, k, v, out, carry, min(length, hi) - lo, heads, scale, bf16=bf16,
                                          first=lo == 0, last=length <= hi, value_pass=bool(value_pass))
        results = [out for out, _ in scratch]
    for result in results:
        yield _deepseek_linear(graph, graph.cast(graph.view(result, 1, heads * dv), at_dt), attn.out, at_dt)


def prepare_deepseek(runtime):
    runtime._decode_engram = {}
    ops = runtime._ops
    if not ops.full_graph or runtime.kv_bits is not None:
        return
    ops._upload(runtime.weights.final_hc.norm)
    for layer in runtime.weights.layers:
        for weight in (layer.attn_hc.norm, layer.mlp_hc.norm, layer.mla.kv_norm, layer.router_bias):
            if weight is not None:
                ops._upload(weight)
        if layer.engram is not None:
            eg = layer.engram
            taps = np.ascontiguousarray(eg.conv.T)
            runtime._decode_engram[layer.layer_idx] = taps
            for weight in (taps, eg.norm_key, eg.norm_query, eg.norm_conv):
                ops._upload(weight)


def deepseek_decode(rt, ids, state, logits_mode, *, trace, position_ids, inputs_embeds):
    from ._vulkan_deepseek import _Projection, _RoutedExperts

    cfg, dtype, storage, size = rt.cfg, rt.weights.dtype, rt._state_storage, len(ids)
    indexed = rt._decode_indexed_experts if size == 1 else {}
    graph = Graph(rt._ops, fuse_kv_growth=len(indexed) == len(rt.weights.layers))
    embed = rt.weights.embed_tokens[ids] if inputs_embeds is None else round_precision(inputs_embeds, dtype)
    h = [graph.input(row[None, :]) for row in np.tile(embed, (1, cfg.hc_count))]
    phase = rt._rope_freq * (state.position + np.arange(size, dtype=np.float32))[:, None]
    histories = [state.engram_conv_states.copy() for _ in ids]
    for layer in rt.weights.layers:
        i, eg = layer.layer_idx, layer.engram
        features = None if eg is None else _feature_rows(rt, eg, ids, state.token_history, qwen=False)
        history = state.engram_conv_states.get(i)
        queries, mha = [], []
        cache = state.mla_caches[i]
        start = cache.seq_len
        for t, residual in enumerate(h):
            if eg is not None:
                emb = graph.input(features[t:t + 1])
                key = _deepseek_linear(graph, emb, eg.key, dtype, promote=True)
                value = _deepseek_linear(graph, emb, eg.val, dtype, promote=True)
                residual, history = _feature(graph, storage, residual, key, value, eg, rt._decode_engram[i], cfg,
                                               dtype, eg.key.dtype(dtype, promote=True), history, signed_sqrt=False)
                if history is not None:
                    histories[t][i] = history
            x, inj = _deepseek_hc(rt, graph, residual, layer.attn_hc)
            if inj is None:
                raise UnsupportedGraph
            query, latent, rope = _deepseek_mla_append(rt, graph, x, layer.mla, cache, start + t, start + size,
                                                      graph.input(phase[t:t + 1]))
            queries.append(query)
            mha.append((residual, inj))
        attention = _deepseek_mla_attention(rt, graph, queries, layer.mla, latent, rope, start)
        boundaries, router_logits = [], []
        for (residual, inj), out in zip(mha, attention, strict=True):
            residual = graph.vec(2, residual, out, inj, streams=cfg.hc_count, modes=_MODES[dtype])
            x, inj = _deepseek_hc(rt, graph, residual, layer.mlp_hc)
            if inj is None or not isinstance(layer.router, _Projection):
                raise UnsupportedGraph
            shared = _deepseek_shared(graph, x, layer, dtype, single=size == 1)
            router_logits.append(_deepseek_linear(graph, x, layer.router, "float32"))
            boundaries.append((residual, x, inj, shared))
        bias = None
        if cfg.routing_func == "sigmoid" and layer.router_bias is not None:
            bias = graph.ops._upload(layer.router_bias)
        mode = 2 if bias is not None else int(cfg.routing_func == "sigmoid")
        bank = indexed.get(i)
        if bank is not None:
            h = _indexed_merge(graph, bank, router_logits[0], bias, cfg, dtype, mode, 2 * int(cfg.norm_topk_prob), boundaries[0])
            continue
        graph, selected, weights, frames = _cut_router(
            graph, storage, router_logits, bias, cfg, mode, 2 * int(cfg.norm_topk_prob), boundaries,
        )
        h = []
        for t, (residual, x, inj, shared) in enumerate(frames):
            hero = _hero_forward(graph, layer.experts, x) if isinstance(layer.experts, HeroMoE) else None

            def forward(e):
                if hero is not None:
                    return hero[0](e)
                if isinstance(layer.experts, _RoutedExperts):
                    parts = layer.experts.projections[e]
                    if len(parts) == 2:
                        gu, down = parts
                        mid = _swiglu(graph, _deepseek_linear(graph, x, gu, dtype))
                    else:
                        gate, up, down = parts
                        g, u = _deepseek_pair(graph, x, gate, up, dtype)
                        mid = graph.swiglu(g, u, "float32", "float32")
                    return _deepseek_linear(graph, graph.cast(mid, dtype), down, dtype)
                if isinstance(layer.experts, RoutedMoE):
                    return _generic_expert(graph, layer.experts, x, e)
                raise UnsupportedGraph

            def fused(e, rank, acc):
                if hero is not None:
                    return hero[1](e, weights, rank, acc)
                if isinstance(layer.experts, _RoutedExperts):
                    parts = layer.experts.projections[e]
                    result = deepseek_exl3_expert(graph, x, parts, dtype, router=weights, rank=rank, acc=acc)
                    if result is not None:
                        return result
                    if len(parts) == 2:
                        gu, dn = parts
                        if gu.output_slice is dn.output_slice is None and not any(getattr(p, "bias", None) is not None for p in parts):
                            return graph.affine_pair(x, gu.weight, dn.weight,
                                                     (gu.dtype(dtype), dtype, dtype, dn.dtype(dtype), "float32"),
                                                router=weights, rank=rank, acc=acc)
                if isinstance(layer.experts, RoutedMoE):
                    parts = layer.experts.experts[e]
                    if len(parts) == 2:
                        result = graph.exl3_expert(x, *parts, ("float32",) * 4, router=weights, rank=rank, acc=acc)
                        return result if result is not None else graph.affine_pair(
                            x, *parts, _FP32_EXPERT, router=weights, rank=rank, acc=acc)
                return None

            fused_enabled = graph.ops.fused_moe or graph.ops.fused_exl3 or graph.ops.fused_exl3_split
            out = _merge_experts(graph, selected[t], weights, shared, dtype, forward, t,
                                 in_sram=fused if size == 1 and fused_enabled else None)
            h.append(graph.vec(2, residual, out, inj, streams=cfg.hc_count, modes=_MODES[dtype]))
    logits = None
    if logits_mode != "none":
        collapsed = [_deepseek_hc(rt, graph, row, rt.weights.final_hc)[0]
                     for row in (h if logits_mode in ("all", "hidden_all") else h[-1:])]
        if logits_mode.startswith("hidden_"):
            logits = graph.stack(collapsed)
        elif logits_mode == "argmax":
            logits = deepseek_greedy_head(graph, collapsed[0], rt.weights.lm_head, dtype)
        if logits is None:
            logits = graph.stack([_deepseek_linear(graph, x, rt.weights.lm_head, dtype) for x in collapsed])
    (logits,) = graph.run(logits)
    if logits_mode == "argmax" and logits.dtype != np.int32:
        logits = np.array([[np.argmax(logits)]], dtype=np.int32)
    for cache in state.mla_caches.values():
        cache.seq_len += size

    def aux(t):
        return histories[t], None if logits_mode not in ("all", "last") else logits[t if logits_mode == "all" else -1].copy()

    checkpoints = [aux(t) for t in range(size)] if trace else None
    state._set_aux(checkpoints[-1] if trace else aux(size - 1))
    return logits, checkpoints
