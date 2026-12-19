"""Opt-in release checks for real Nano-EXL3 on an otherwise idle Apple GPU.

Usage: PYTHONPATH=. python tests/live_v120_nano.py MODEL HPLE TOKENIZER --only oracle
Component timings replay each group's captured real activations and weights with a
single fence per group. Graph construction is timed separately. These are elapsed
host timings (including MLX encoding), not hardware timestamps or additive slices
of the end-to-end decode time.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np

import zord_engine.qwen4_runtime as qwen
from zord_engine import __version__
from zord_engine.bench import run_batch_benchmark, run_benchmark
from zord_engine.deepseek_loader import EXL3LinearAdapter, EXL3MoEBank
from zord_engine.metal_kernels import fused_swiglu_metal
from zord_engine.qwen4_loader import load_qwen4_exl3_runtime
from zord_engine.server import _make_speculative_decoder


CODING = ('Refactor this Python function to add type hints and preserve exact behavior:\n'
          'def fibonacci_cache(n):\n    memo = {0: 0, 1: 1}\n    for i in range(2, n + 1):\n'
          '        memo[i] = memo[i - 1] + memo[i - 2]\n    return memo[n]\n')


def _reference_topk(logits, k, renorm):
    p = mx.softmax(logits, axis=-1)
    i = mx.argpartition(-p, kth=k - 1, axis=-1)[:, :k].astype(mx.int32)
    w = mx.take_along_axis(p, i, axis=-1)
    return i, w / mx.maximum(mx.sum(w, axis=-1, keepdims=True), 1e-12) if renorm else w


def _arrays(value):
    if isinstance(value, mx.array):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _arrays(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _arrays(item)
    elif isinstance(value, getattr(qwen, '_HCAttentionResidual', ())):
        yield value.prev
        yield value.delta
        yield value.gate


def _time_group(calls, repetitions=9):
    def run():
        return [v for call in calls for v in _arrays(call())]

    mx.eval(*run())
    build, submit = [], []
    for _ in range(repetitions):
        t = perf_counter()
        rows = run()
        built = perf_counter()
        mx.eval(*rows)
        done = perf_counter()
        build.append(built - t)
        submit.append(done - built)
    return dict(calls=len(calls), graph_ms=1e3 * median(build), eval_ms=1e3 * median(submit))


def capture(rt, ids):
    """Record one steady-state single-row pass without per-layer synchronization."""
    state = rt.new_state()
    rt.step(ids[:32], state, last_only=True)
    rt.step(ids[32:33], state)
    calls = defaultdict(list)
    layer_inputs = {}
    stage = None
    old_compile = rt.compile_decode
    rt.compile_decode = False
    try:
        with ExitStack() as stack:
            def tap(obj, name, wrap):
                orig = getattr(obj, name)
                stack.enter_context(patch.object(obj, name, wrap(orig)))

            def stage_tap(key, fn):
                def run(layer, *a, **kw):
                    nonlocal stage
                    stage = (key, layer)
                    try:
                        if key != 'mlp':
                            layer_inputs[layer.layer_idx] = (key, fn, layer, a, kw)
                        return fn(layer, *a, **kw)
                    finally:
                        stage = None
                return run

            def hc_tap(fn):
                def run(*a, **kw):
                    out = fn(*a, **kw)
                    if stage is not None:
                        calls[f'{stage[0]}_hc'].append((fn, a, kw))
                        if stage[0] == 'mlp':
                            xf = out[0].reshape(-1, rt.cfg.hidden_size)
                            calls['moe_inputs'].append((None, (stage[1], xf), {}))
                    return out
                return run

            def init_attn(fn):
                def run(layer, *a, **kw):
                    val = fn(layer, *a, **kw)
                    calls['attn_input'].append((None, (layer.layer_idx, val), {}))
                    return val
                return run

            def inject_tap(fn):
                def run(*a, **kw):
                    if stage is not None:
                        calls[f'{stage[0]}_inject'].append((fn, a, kw))
                    return fn(*a, **kw)
                return run

            def routed_tap(key, fn):
                def run(bank, *a, **kw):
                    val = fn(bank, *a, **kw)
                    if val is not None:
                        calls[key].append((fn, (bank, *a), kw))
                    return val
                return run

            def project_tap(fn):
                def run(x, w):
                    if w is rt.weights.lm_head:
                        calls['head'].append((fn, (x, w), {}))
                    return fn(x, w)
                return run

            tap(rt, '_gdn_single', partial(stage_tap, 'gdn'))
            tap(rt, '_qsa_single', partial(stage_tap, 'qsa'))
            tap(rt, '_run_moe', partial(stage_tap, 'mlp'))
            tap(rt, '_attention_input', init_attn)
            if hasattr(rt, '_apply_hc'):
                tap(rt, '_apply_hc', hc_tap)
            else:
                tap(qwen, 'qwen4_gated_residual', hc_tap)
            tap(qwen, '_inject_residual', inject_tap)
            tap(EXL3MoEBank, 'forward_moe', partial(routed_tap, 'routed_reference'))
            if hasattr(EXL3MoEBank, '_forward_decode_metal'):
                tap(EXL3MoEBank, '_forward_decode_metal', partial(routed_tap, 'routed_fused'))
            tap(rt, '_project', project_tap)
            rt.step(ids[33:34], state)
    finally:
        rt.compile_decode = old_compile
    # Materialize inputs to all the independent replay calls, including any
    # shape views or lazily allocated cache inputs the original token needed.
    mx.eval(*[v for group in calls.values() for _, a, kw in group for v in _arrays((a, kw))],
            *[v for _, _, _, a, kw in layer_inputs.values() for v in _arrays((a, kw))])
    return state, calls, layer_inputs


def _shared_reference(rt, layer, xf):
    # The real Nano checkpoint has homogeneous packed EXL3 shared projections.
    ((gu, _),) = rt._pack_projections(layer, 'shared', (layer.sh_g, layer.sh_u))
    sh_hid = fused_swiglu_metal(rt._project(xf, gu), round_silu=True)
    shared = rt._project(sh_hid, layer.sh_d)
    return mx.sigmoid(rt._project(xf, layer.sh_gate)).astype(mx.float32) * shared.astype(mx.float32)


def profile(rt, ids, *, router_study=False, moe_study=False):
    state, calls, attention_calls = capture(rt, ids)
    mlp_inputs = [a for _, a, _ in calls['moe_inputs']]
    attn_inputs = dict(a for _, a, _ in calls['attn_input'])
    k, norm = rt.cfg.num_experts_per_tok, rt.cfg.norm_topk_prob

    def route(x, w):
        method = getattr(rt, '_route_moe', None)
        return method(x, w) if method is not None else _reference_topk(x.astype(mx.float32) @ w.astype(mx.float32).T, k, norm)

    if router_study:
        from zord_engine.metal_kernels import fused_moe_router_topk_metal, softmax_topk_renorm_metal

        samples = [(xf, layer.g_w) for layer, xf in mlp_inputs]
        native_f32 = [(xf.astype(mx.float32), w.astype(mx.float32)) for xf, w in samples]
        mx.eval(*_arrays(native_f32))
        ref = [_reference_topk(x @ w.T, k, norm) for x, w in native_f32]
        mx.eval(*_arrays(ref))
        options = {
            'reference': [lambda x=x, w=w: _reference_topk(x.astype(mx.float32) @ w.astype(mx.float32).T, k, norm)
                          for x, w in samples],
            'distributed_bf16_fp32_dot': [partial(fused_moe_router_topk_metal, x, w, k, renormalize=norm) for x, w in samples],
            'native_bf16_dot': [lambda x=x, w=w: softmax_topk_renorm_metal((x @ w.T).astype(mx.float32), k, renormalize=norm)
                                for x, w in samples],
            'native_fp32_dot_precast': [lambda x=x, w=w: softmax_topk_renorm_metal(x @ w.T, k, renormalize=norm)
                                        for x, w in native_f32],
        }
        scores = {}
        for name, fns in options.items():
            results = [fn() for fn in fns]
            mx.eval(*_arrays(results))
            scores[name] = {**_time_group(fns),
                            'same_index_rows': sum(mx.array_equal(i, j).item() for (i, _), (j, _) in zip(results, ref)),
                            'max_aligned_weight_diff': max(mx.max(mx.abs(w - v)).item() for (_, w), (_, v) in zip(results, ref))}
        return scores

    shared = getattr(rt, '_shared_expert', None) or partial(_shared_reference, rt)
    if moe_study:
        from zord_engine.metal_kernels import fused_moe_in_sram_exl3_metal

        def shared_sram(layer, xf):
            weight = mx.sigmoid(rt._project(xf, layer.sh_gate)).astype(mx.float32)
            return fused_moe_in_sram_exl3_metal(xf, layer.sh_g, layer.sh_d, up=layer.sh_u, router_weight=weight)

        shared_ref = [_shared_reference(rt, layer, xf) for layer, xf in mlp_inputs]
        mx.eval(*shared_ref)
        result = {}
        for name, mode in (('shared_legacy', partial(_shared_reference, rt)), ('shared_selected', shared),
                           ('shared_sram_existing', shared_sram)):
            fns = [partial(mode, layer, xf) for layer, xf in mlp_inputs]
            out = [fn() for fn in fns]
            mx.eval(*out)
            result[name] = {**_time_group(fns), 'same_rows': sum(mx.array_equal(a, b).item() for a, b in zip(out, shared_ref)),
                            'max_abs_error': max(mx.max(mx.abs(a - b)).item() for a, b in zip(out, shared_ref))}
        routed_inputs = calls['routed_fused'] or calls['routed_reference']
        result['routed_legacy'] = _time_group([partial(bank.forward_moe, x, i, w) for _, (bank, x, i, w, *_), _ in routed_inputs])
        result['routed_legacy_resident'] = _time_group([partial(bank._forward_resident, x, i, w)
                                                       for _, (bank, x, i, w, *_), _ in routed_inputs])
        if calls['routed_fused']:
            result['routed_fused_including_merge'] = _time_group([partial(fn, *a, **kw) for fn, a, kw in calls['routed_fused']])
        return result

    result = {}
    for key in ('mlp_hc', 'gdn_hc', 'qsa_hc', 'mlp_inject', 'gdn_inject', 'qsa_inject', 'head'):
        if calls[key]:
            result[key] = _time_group([partial(fn, *a, **kw) for fn, a, kw in calls[key]])
    routed = calls['routed_fused'] or calls['routed_reference']
    result['routed'] = _time_group([partial(fn, *a, **kw) for fn, a, kw in routed])
    hc_calls = [partial(fn, *a, **kw) for key in ('mlp_hc', 'mlp_inject', 'gdn_hc', 'gdn_inject', 'qsa_hc', 'qsa_inject')
                for fn, a, kw in calls[key]]
    result['all_hc_including_inject'] = _time_group(hc_calls)
    result['router'] = _time_group([partial(route, xf, layer.g_w) for layer, xf in mlp_inputs])
    result['shared'] = _time_group([partial(shared, layer, xf) for layer, xf in mlp_inputs])
    for key in ('gdn', 'qsa'):
        # Feed the captured HC results and return the projected branch output,
        # without HC input computation or residual injection in this workload.
        with ExitStack() as stack:
            stack.enter_context(patch.object(rt, '_attention_input', lambda layer, *_a, **_kw: attn_inputs[layer.layer_idx]))
            stack.enter_context(patch.object(qwen, '_inject_residual', lambda _prev, out, _iw: out))
            if hasattr(rt, '_attention_residual'):
                stack.enter_context(patch.object(rt, '_attention_residual', lambda _l, _p, out, _g, _d: out))
            result[f'{key}_no_hc'] = _time_group([partial(fn, layer, *a, **kw) for stage, fn, layer, a, kw
                                                   in attention_calls.values() if key == stage])
    steps = []
    for token in ids[34:44]:
        t0 = perf_counter()
        logits = rt.step([token], state, evaluate=False)
        t1 = perf_counter()
        mx.eval(logits, state.last_hidden)
        t2 = perf_counter()
        steps.append((t1 - t0, t2 - t1))
    result['complete_step'] = dict(graph_ms=1e3 * median(x for x, _ in steps[2:]),
                                   eval_ms=1e3 * median(y for _, y in steps[2:]))
    return result


def oracle(rt, model_dir, ids, n):
    def upstream(self, x):
        if self._impl is None:
            self._impl = self._upstream_impl()
        if self.out_scales is None:
            return self._impl(x)
        y = (self._impl(x.astype(mx.float32)) * self.out_scales.astype(mx.float32)).astype(x.dtype)
        return y if self.bias is None else y + self.bias.astype(x.dtype)

    def greedy():
        state = rt.new_state()
        logits = rt.step(ids, state, last_only=True)
        result = []
        for i in range(n):
            token = int(mx.argmax(logits.reshape(-1)).item())
            result.append(token)
            if i + 1 < n:
                logits = rt.step([token], state)
        return result

    results = {'actual': greedy(),
               'generate': list(rt.generate(ids, max_new_tokens=n, temperature=0.0))}
    for mode in ('cascade', 'tree'):
        decoder = _make_speculative_decoder(rt, mode, num_tokens=4, model_dir=model_dir, dense_bits=None)
        results[mode] = list(decoder.generate(ids, max_new_tokens=n, temperature=0.0))
    with ExitStack() as stack:
        for flag in ('compile_decode', '_fuse_projections', '_fuse_moe_router', 'use_hc_megakernel'):
            if hasattr(rt, flag):
                stack.enter_context(patch.object(rt, flag, False))
        if hasattr(qwen, '_QWEN4_EXL3_MOE_REFERENCE'):
            stack.enter_context(patch.object(qwen, '_QWEN4_EXL3_MOE_REFERENCE', True))
        stack.enter_context(patch.object(EXL3LinearAdapter, '__call__', upstream))
        for layer in rt.weights.layers:
            if isinstance(layer.moe_bank, EXL3MoEBank):
                stack.enter_context(patch.object(layer.moe_bank, '_gpu_experts', None))
        results['upstream'] = greedy()
    expected = results['upstream']
    results['match'] = all(tokens == expected for tokens in results.values())
    return results


def throughput(rt, args, ids):
    one = partial(run_benchmark, rt, backend='metal', prompt_tokens=64, decode_tokens=64, warmup=1, runs=2)
    batch = partial(run_batch_benchmark, rt, backend='metal', batch_size=4, prompt_tokens=32,
                    decode_tokens=32, warmup=1, runs=1)
    print(json.dumps({'b1': one()}), flush=True)
    if args.lm_head_bits is not None:
        return
    print(json.dumps({'b4': batch()}), flush=True)
    for mode in ('cascade', 'tree'):
        sd = _make_speculative_decoder(rt, mode, num_tokens=4,
                                        model_dir=str(Path(args.tokenizer).parent), dense_bits=None)
        list(sd.generate(ids[:16], max_new_tokens=8, temperature=0.0))
        rates = []
        for i in range(4):
            t = perf_counter()
            emitted = list(sd.generate(ids, max_new_tokens=64, temperature=0.0))
            if i:
                rates.append(len(emitted) / (perf_counter() - t))
        print(json.dumps({mode: {'tps': median(rates), 'samples': rates, 'tokens': emitted}}), flush=True)


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('hple')
    p.add_argument('tokenizer')
    p.add_argument('--lm-head-bits', type=int, choices=(6, 8))
    p.add_argument('--only', choices=('profile', 'router', 'moe', 'throughput', 'oracle', 'async'), required=True)
    p.add_argument('--oracle-tokens', type=int, default=64)
    args = p.parse_args()
    print(json.dumps({'version': __version__, 'head_bits': args.lm_head_bits, 'mode': args.only}), flush=True)
    ids = AutoTokenizer.from_pretrained(args.tokenizer).encode(CODING)
    kw = {} if args.lm_head_bits is None else {'lm_head_bits': args.lm_head_bits}
    rt = load_qwen4_exl3_runtime(args.model, ple_hple_path=args.hple, kv_hayate=None, load_vision=False, **kw)
    try:
        if args.only == 'oracle':
            result = oracle(rt, str(Path(args.tokenizer).parent), ids, args.oracle_tokens)
            print(json.dumps(result), flush=True)
            if not result['match']:
                raise SystemExit(1)
        elif args.only in ('profile', 'router', 'moe'):
            print(json.dumps(profile(rt, ids, router_study=args.only == 'router', moe_study=args.only == 'moe'),
                             indent=2), flush=True)
        elif args.only == 'throughput':
            throughput(rt, args, ids)
        else:
            samples = defaultdict(list)
            for queue in (False, True, True, False, False, True):
                with patch.object(rt, '_queue_host_embeddings', queue):
                    one = run_benchmark(rt, backend='metal', prompt_tokens=64, decode_tokens=96)
                    four = run_batch_benchmark(rt, backend='metal', batch_size=4, prompt_tokens=32, decode_tokens=64)
                    samples[str(queue)].append([one['decode_tok_per_sec'], four['aggregate_tok_per_sec']])
            print(json.dumps({'samples_B1_B4': samples,
                              'medians_B1_B4': {q: np.median(r, axis=0).tolist() for q, r in samples.items()}}), flush=True)
    finally:
        rt.close()


if __name__ == '__main__':
    main()
