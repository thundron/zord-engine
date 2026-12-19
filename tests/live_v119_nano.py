"""Opt-in release benchmark; not collected by pytest (requires real Nano weights).

Run from the workspace with PYTHONPATH=. python tests/live_v119_nano.py MODEL HPLE
TOKENIZER. Timings are synchronized wall time; bandwidth uses packed payload bytes,
not DRAM counters. Isolated component times include their own fences and do not
sum to the unfenced end-to-end decode time.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np


def measure_matrix(proj, x, count=64):
    mx.eval(proj(x))
    sync, bulk = [], []
    for _ in range(5):
        for _ in range(9):
            t = perf_counter()
            mx.eval(proj(x))
            sync.append(perf_counter() - t)
        ys = [proj(x) for _ in range(count)]
        t = perf_counter()
        mx.eval(*ys)
        bulk.append((perf_counter() - t) / count)
    t, enc = median(sync), median(bulk)
    return {"sync_ms": 1e3*t, "GB/s": proj.trellis.nbytes/t/1e9,
            "queued_ms": 1e3*enc, "queued_GB/s": proj.trellis.nbytes/enc/1e9}


def profile(rt, ids):
    state = rt.new_state()
    mx.eval(rt.step(ids[:16], state, last_only=True))
    rt.compile_decode = False
    sums = []
    for tid in ids[16:23]:
        times = defaultdict(float)
        def watch(obj, name, key, predicate=lambda *a, **k: True, fence_inputs=False):
            fn = getattr(obj, name)
            def measured(*a, **k):
                if not predicate(*a, **k):
                    return fn(*a, **k)
                if fence_inputs:
                    mx.eval(*(v for v in a if isinstance(v, mx.array)))
                t = perf_counter()
                y = fn(*a, **k)
                for item in (y if isinstance(y, tuple) else (y,)):
                    if isinstance(item, mx.array):
                        mx.eval(item)
                times[key] += (perf_counter() - t) * 1e3
                return y
            stack.enter_context(patch.object(obj, name, measured))
        with ExitStack() as stack:
            for name in ('_gdn_single', '_run_gdn', '_qsa_single', '_run_qsa', '_run_ple', '_run_moe'):
                watch(rt, name, name.split('_')[-2] if name.endswith('_single') else name.split('_')[-1])
            if hasattr(rt, '_prepare_ple'):
                watch(rt, '_prepare_ple', 'ple_lookup')
            watch(rt, '_project', 'head', lambda x, w: w is rt.weights.lm_head, fence_inputs=True)
            from zord_engine.deepseek_loader import EXL3MoEBank
            watch(EXL3MoEBank, '_forward_resident', 'routed', fence_inputs=True)
            rt.step([tid], state)
        sums.append(times)
    return {k: median(s[k] for s in sums[2:]) for k in sums[-1]}


def matrix_profile(model):
    from zord_engine.deepseek_loader import EXL3LinearAdapter, _read_safetensors_header

    dense = Path(model) / 'dense.safetensors'
    header, _ = _read_safetensors_header(dense)
    key = next(name[:-8] for name, info in header.items() if name.endswith('.trellis')
               and info['shape'] == [128, 256, 64])
    all_dense = mx.load(str(dense))
    w, suh, svh = (all_dense[key + s] for s in ('.trellis', '.suh', '.svh'))
    del all_dense
    mx.random.seed(119)
    x = mx.random.normal((1, 2048), dtype=mx.bfloat16)
    for n in (2048, 4096):
        proj = EXL3LinearAdapter(mx.contiguous(w[:, :n//16]), suh, svh[:n])
        mx.eval(x, proj.trellis, proj.suh, proj.svh)
        print(json.dumps({f'matrix_2048x{n}': measure_matrix(proj, x), 'weight': key}), flush=True)
    mx.clear_cache()


def main():
    from transformers import AutoTokenizer
    from zord_engine import __version__
    from zord_engine.bench import run_batch_benchmark, run_benchmark
    from zord_engine.deepseek_loader import EXL3LinearAdapter, EXL3MoEBank
    from zord_engine.qwen4_loader import load_qwen4_exl3_runtime
    from zord_engine.server import _make_speculative_decoder

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('hple')
    p.add_argument('tokenizer')
    p.add_argument('--lm-head-bits', type=int, choices=(6, 8))
    p.add_argument('--only', choices=('matrix', 'profile', 'throughput', 'oracle'))
    p.add_argument('--oracle-tokens', type=int, default=8)
    args = p.parse_args()
    print(json.dumps({'version': __version__, 'head_bits': args.lm_head_bits}), flush=True)
    if args.only in (None, 'matrix') and args.lm_head_bits is None:
        matrix_profile(args.model)
    if args.only == 'matrix':
        return
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ids = tok.encode('Refactor this Python function to add type hints and preserve exact behavior:\n'
                     'def fibonacci_cache(n):\n    memo = {0: 0, 1: 1}\n    for i in range(2, n + 1):\n'
                     '        memo[i] = memo[i - 1] + memo[i - 2]\n    return memo[n]\n')
    kw = {} if args.lm_head_bits is None else {'lm_head_bits': args.lm_head_bits}
    rt = load_qwen4_exl3_runtime(args.model, ple_hple_path=args.hple, kv_hayate=None, load_vision=False, **kw)
    try:
        from zord_engine.zig_io_backend import get_zig_io_backend
        io = get_zig_io_backend()
        print(json.dumps({'ple_zig_library': str(io.library_path) if io is not None else None,
                          'metal_projection_groups': sum(type(p).__name__ == '_EXL3ProjectionPack'
                                                         for _, groups in rt._projection_packs.values()
                                                         for p, _ in groups)}), flush=True)
        if args.only in (None, 'throughput'):
            print(json.dumps({'b1': run_benchmark(rt, backend='metal', prompt_tokens=64, decode_tokens=64,
                                                  warmup=1, runs=2)}), flush=True)
            if args.lm_head_bits is None:
                print(json.dumps({'b4': run_batch_benchmark(rt, backend='metal', batch_size=4, prompt_tokens=32,
                                                           decode_tokens=32, warmup=1, runs=1)}), flush=True)
                for mode in ('cascade', 'tree'):
                    sd = _make_speculative_decoder(rt, mode, num_tokens=4,
                                                    model_dir=str(Path(args.tokenizer).parent), dense_bits=None)
                    list(sd.generate(ids[:16], max_new_tokens=8, temperature=0.0))
                    rates = []
                    for i in range(4):
                        t = perf_counter()
                        emitted = list(sd.generate(ids, max_new_tokens=64, temperature=0.0))
                        if i:
                            rates.append(len(emitted) / (perf_counter()-t))
                    print(json.dumps({mode: {'tps': median(rates), 'samples': rates, 'tokens': emitted}}), flush=True)
        if args.only in (None, 'profile'):
            print(json.dumps({'component_ms': profile(rt, ids)}), flush=True)
        if args.only == 'oracle':
            # Use upstream decode/Had128 for every EXL3 projection; routed experts
            # use the bank's independent per-expert path rather than Metal gather.
            def upstream(self, x):
                if self._impl is None:
                    self._impl = self._upstream_impl()
                if self.out_scales is None:
                    return self._impl(x)
                out = (self._impl(x.astype(mx.float32)) * self.out_scales.astype(mx.float32)).astype(x.dtype)
                return out if self.bias is None else out + self.bias.astype(x.dtype)
            def greedy(n):
                state = rt.new_state()
                logits = rt.step(ids, state, last_only=True)
                result = []
                for _ in range(n):
                    token = int(mx.argmax(logits.reshape(-1)).item())
                    result.append(token)
                    logits = rt.step([token], state)
                return result
            actual = greedy(args.oracle_tokens)
            rt.compile_decode = rt._fuse_projections = False
            saved = [(l.moe_bank, l.moe_bank._gpu_experts) for l in rt.weights.layers if isinstance(l.moe_bank, EXL3MoEBank)]
            with patch.object(EXL3LinearAdapter, '__call__', upstream):
                for bank, _ in saved:
                    bank._gpu_experts = None
                try:
                    expected = greedy(len(actual))
                finally:
                    for bank, gpu in saved:
                        bank._gpu_experts = gpu
            print(json.dumps({'actual': actual, 'upstream': expected, 'match': actual == expected}), flush=True)
            if actual != expected:
                raise SystemExit(1)
    finally:
        rt.close()


if __name__ == '__main__':
    main()
