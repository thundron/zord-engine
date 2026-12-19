"""Built-in Benchmark CLI for `zord_engine`.

Usage:
  python -m zord_engine.bench --synthetic --speculative-tree
  python -m zord_engine.bench --synthetic --batch-size 4
  python -m zord_engine.bench --synthetic-deepseek
  python -m zord_engine.bench --synthetic --backend vulkan-native
  python -m zord_engine.bench --megazord-dir <dir> --hple <path.hple>
  python -m zord_engine.bench --qwen4-exl3-dir <dir> --hple <path.hple> --backend vulkan
  python -m zord_engine.bench --model-dir <dir> --slabs-dir <dir> --hple <path.hple> --f-nocache
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import __version__
from .batch_scheduler import MAX_BATCH_SIZE
from .prefix_cache import PrefixStateCache
from .server import (
    _add_backend_argument, _add_context_arguments, _add_lm_head_argument, _add_speculative_arguments,
    _build_native_cli_runtime, _context_options, _make_speculative_decoder, _validate_cli_backend,
    load_qwen4_exl3_runtime,
)

if TYPE_CHECKING:
    from ._vulkan_common import NativeRuntime
    from .qwen4_runtime import BaseHybridMoERuntime
    from .speculative import SpeculativeDecoder


def run_benchmark(
    runtime: BaseHybridMoERuntime | NativeRuntime,
    *,
    backend: str = "custom",
    prompt_tokens: int = 32,
    decode_tokens: int = 16,
    warmup: int = 1,
    runs: int = 1,
    use_prefix_cache: bool = False,
    speculative_decoder: SpeculativeDecoder | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run timed prefill + decode benchmark and collect full engine telemetry."""
    rng = np.random.default_rng(seed)
    vocab = max(8, runtime.vocab_size)
    eos = runtime.eos_token_id
    # Avoid EOS in synthetic prompt tokens
    prompt_ids = [int((t % (vocab - 1)) + 1) if (t % vocab) == eos else int(t % vocab) for t in rng.integers(1, vocab, size=prompt_tokens)]

    # The MLX hybrid uses its device-logit path; native runtimes use the public NumPy API.
    on_device = hasattr(runtime, "_generation_embedding")
    cached_prefill = getattr(runtime, "prefill_with_prefix_cache", None)
    if use_prefix_cache and not (on_device or callable(cached_prefill)):
        raise ValueError("This runtime does not support benchmark prefix caching")
    prefix_cache = PrefixStateCache(max_entries=4) if use_prefix_cache else None

    # Warmup passes (excluded from main latency aggregates)
    for _ in range(max(0, int(warmup))):
        ids = prompt_ids[:8]
        if on_device:
            st, lg = runtime._prefill_generation(ids)
            list(runtime._generate_from_logits(st, lg, max_new_tokens=2, stop_on_eos=False))
        else:
            st = runtime.new_state()
            lg = runtime.prefill(np.asarray(ids, dtype=np.int64), st)
            runtime.decode_token(int(np.argmax(lg)), st)

    # Reset per-layer MoE telemetry before measured runs
    if hasattr(runtime, "weights") and hasattr(runtime.weights, "layers"):
        for layer in runtime.weights.layers:
            if getattr(layer, "moe_bank", None) is not None and hasattr(layer.moe_bank, "reset_telemetry"):
                layer.moe_bank.reset_telemetry()

    ttft_ms_list: list[float] = []
    prefill_tps_list: list[float] = []
    decode_tps_list: list[float] = []

    for _ in range(max(1, int(runs))):
        if speculative_decoder is not None:
            t0 = time.perf_counter()
            gen = speculative_decoder.generate(
                prompt_ids,
                max_new_tokens=max(1, int(decode_tokens)),
                temperature=0.0,
                prefix_cache=prefix_cache,
            )
            first_tok = next(gen, None)
            t_prefill = time.perf_counter() - t0
            ttft_ms_list.append(t_prefill * 1000.0)
            prefill_tps_list.append(len(prompt_ids) / max(t_prefill, 1e-9))

            t_dec0 = time.perf_counter()
            rest = list(gen)
            decoded = (1 if first_tok is not None else 0) + len(rest)
            t_dec = time.perf_counter() - t_dec0
            decode_tps_list.append(max(decoded, 1) / max(t_dec + t_prefill, 1e-9))
        else:
            t0 = time.perf_counter()
            if on_device:
                state, logits = runtime._prefill_generation(prompt_ids, prefix_cache=prefix_cache)
            elif prefix_cache is not None:
                state, logits, _ = cached_prefill(prompt_ids, prefix_cache=prefix_cache)
            else:
                state = runtime.new_state()
                logits = runtime.prefill(np.asarray(prompt_ids, dtype=np.int64), state)
            t_prefill = time.perf_counter() - t0
            ttft_ms_list.append(t_prefill * 1000.0)
            prefill_tps_list.append(len(prompt_ids) / max(t_prefill, 1e-9))

            t_dec0 = time.perf_counter()
            n_decode = max(1, int(decode_tokens))
            if on_device:
                # The initial sampled ID comes from prefill; time n_decode actual forwards.
                decoded = sum(1 for _ in runtime._generate_from_logits(
                    state, logits, max_new_tokens=n_decode + 1, stop_on_eos=False,
                )) - 1
            else:
                for _step in range(n_decode):
                    logits = runtime.decode_token(int(np.argmax(logits)), state)
                decoded = n_decode
            t_dec = time.perf_counter() - t_dec0
            decode_tps_list.append(decoded / max(t_dec, 1e-9))

    if on_device:
        from .qwen4_runtime import get_process_rss_mb
    else:
        from ._vulkan_common import get_process_rss_mb

    m = runtime.get_metrics()
    moe = m.get("moe", {})
    kv = m.get("kv_cache", {})
    spec_m = m.get("speculative", {})

    result: dict[str, Any] = {
        "model": runtime.model_name,
        "backend": backend,
        "prompt_tokens": int(prompt_tokens),
        "decode_tokens": int(decode_tokens),
        "runs": int(runs),
        "prefill_tok_per_sec": round(float(np.mean(prefill_tps_list)), 2),
        "decode_tok_per_sec": round(float(np.mean(decode_tps_list)), 2),
        "ttft_ms": round(float(np.mean(ttft_ms_list)), 3),
        "peak_rss_mb": round(get_process_rss_mb(), 2),
        "hot_hit_pct": round(100.0 * float(moe.get("hot_hit_rate", 0.0)), 2),
        "lru_hit_pct": round(100.0 * float(moe.get("lru_hit_rate", 0.0)), 2),
        "prefetch_hit_pct": round(100.0 * float(moe.get("prefetch_hit_rate", 0.0)), 2),
        "cold_miss_pct": round(100.0 * float(moe.get("cold_miss_rate", 0.0)), 2),
        "avg_ssd_read_ms": round(float(moe.get("avg_ssd_read_ms", 0.0)), 4),
        "avg_prefetch_overlap_ms": round(float(moe.get("avg_prefetch_overlap_ms", 0.0)), 4),
        "prefetch_skipped_adaptive": int(moe.get("prefetch_skipped_adaptive", 0)),
        "kv_compression_ratio": round(float(kv.get("compression_ratio", 1.0)), 3),
        "kv_compressed_bytes": int(kv.get("compressed_bytes", 0)),
        "kv_bf16_equivalent_bytes": int(kv.get("bf16_equivalent_bytes", 0)),
        "prefix_cache_hits": prefix_cache.hits if prefix_cache is not None else 0,
        "prefix_tokens_saved": prefix_cache.tokens_saved if prefix_cache is not None else 0,
        "speculative_acceptance_rate": float(spec_m.get("acceptance_rate", 0.0)),
        "speculative_avg_tokens_per_step": float(spec_m.get("avg_tokens_per_step", 1.0)),
        "speculative_target_forward_calls": int(spec_m.get("target_forward_calls", 0)),
        "speculative_tokens_per_target_call": float(spec_m.get("tokens_per_target_call", 0.0)),
    }
    if speculative_decoder is not None:
        result["last_speculative_request"] = speculative_decoder.stats.to_dict()
    return result


def run_batch_benchmark(
    runtime: BaseHybridMoERuntime | NativeRuntime, *, batch_size: int, backend: str = "custom",
    prompt_tokens: int = 32, decode_tokens: int = 16, warmup: int = 1, runs: int = 1,
    use_prefix_cache: bool = False, seed: int = 42,
) -> dict[str, Any]:
    """Measure steady-state aggregate decode separately from request prefill.

    Use fixed-length decode (even if a lane samples EOS) so every timed step
    has exactly B live rows. Iterate --batch-size 1,2,4,8 to compare widths.
    """
    if not 1 <= batch_size <= MAX_BATCH_SIZE or min(prompt_tokens, decode_tokens, runs) < 1:
        raise ValueError("Invalid batch size, prompt length, decode length, or run count")
    rng = np.random.default_rng(seed)
    prompts = rng.integers(0, runtime.vocab_size, size=(batch_size, prompt_tokens))
    cache = PrefixStateCache(max_entries=batch_size) if use_prefix_cache else None
    fast = getattr(runtime, "decode_batch_tokens", None)
    greedy_loop = getattr(runtime, "_decode_batch_greedy_loop", None)
    options = dict(temperatures=[0.0] * batch_size, top_ps=[1.0] * batch_size, rngs=[None] * batch_size)
    prefill_seconds = decode_seconds = 0.0
    try:
        for run in range(-max(0, warmup), runs):
            with ExitStack() as cleanup:
                t0 = time.perf_counter()
                states, tokens = [], []
                for prompt in prompts:
                    if cache is not None:
                        state, logits, _ = runtime.prefill_with_prefix_cache(prompt, cache)
                    else:
                        state = runtime.new_state()
                        close = getattr(state, "close", None)
                        if close is not None:
                            cleanup.callback(close)
                        logits = runtime.prefill(prompt, state)
                    if cache is not None and (close := getattr(state, "close", None)) is not None:
                        cleanup.callback(close)
                    states.append(state)
                    tokens.append(int(np.argmax(logits)))
                t1 = time.perf_counter()
                steps = decode_tokens if run >= 0 else min(3, decode_tokens)
                if callable(greedy_loop):
                    greedy_loop(tokens, states, steps)
                else:
                    for _ in range(steps):
                        tokens = (fast(tokens, states, **options) if callable(fast) else
                                  np.argmax(runtime.decode_batch(tokens, states), axis=1).tolist())
                if run >= 0:
                    decode_seconds += time.perf_counter() - t1
                    prefill_seconds += t1 - t0
    finally:
        if cache is not None:
            cache.clear()
    count = runs * decode_tokens * batch_size
    throughput = count / max(decode_seconds, 1e-9)
    from ._vulkan_common import get_process_rss_mb

    return dict(model=runtime.model_name, backend=backend, batch_size=batch_size, prompt_tokens=prompt_tokens,
                decode_tokens=decode_tokens, runs=runs, total_batched_tokens=count,
                aggregate_tok_per_sec=round(throughput, 2), decode_tok_per_sec=round(throughput, 2),
                per_request_tok_per_sec=round(throughput / batch_size, 2),
                prefill_tok_per_sec=round(runs * batch_size * prompt_tokens / max(prefill_seconds, 1e-9), 2),
                peak_rss_mb=round(get_process_rss_mb(), 2))


def format_benchmark_markdown(res: dict[str, Any]) -> str:
    """Format benchmark result dict into a crisp GitHub-flavored Markdown summary table."""
    if "batch_size" in res:
        return "\n".join([
            f"### `zord_engine` Batch Benchmark — {res['model']} ({res['backend']})", "",
            "| Batch size | Aggregate decode | Per request | Peak RSS |", "| ---: | ---: | ---: | ---: |",
            f"| {res['batch_size']} | {res['aggregate_tok_per_sec']:.2f} tok/s | "
            f"{res['per_request_tok_per_sec']:.2f} tok/s | {res['peak_rss_mb']:.1f} MiB |",
        ])
    lines = [
        f"### `zord_engine` Benchmark — {res['model']} ({res['backend']})",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Prefill Throughput | {res['prefill_tok_per_sec']:.2f} tok/s |",
        f"| Decode Throughput | {res['decode_tok_per_sec']:.2f} tok/s |",
        f"| Time to First Token (TTFT) | {res['ttft_ms']:.2f} ms |",
        f"| Peak RSS | {res['peak_rss_mb']:.1f} MB |",
        f"| MoE Hot / LRU / Prefetch / Cold-Miss | "
        f"{res['hot_hit_pct']:.1f}% / {res['lru_hit_pct']:.1f}% / {res['prefetch_hit_pct']:.1f}% / {res['cold_miss_pct']:.1f}% |",
        f"| Avg SSD Read Latency | {res['avg_ssd_read_ms']:.4f} ms |",
        f"| KV Compression Ratio | {res['kv_compression_ratio']:.2f}x ({res['kv_compressed_bytes']} B) |",
    ]
    if res.get("speculative_target_forward_calls", 0) > 0:
        lines.append(
            f"| Speculative target calls / useful tokens per call | {res['speculative_target_forward_calls']} / "
            f"{res['speculative_tokens_per_target_call']:.3f} |"
        )
    spec = res.get("last_speculative_request", {})
    if spec.get("tree_forward_calls", 0) or spec.get("tree_fallbacks", 0):
        lines.append(
            f"| Last tree request: target calls / verified nodes / committed nodes / fallbacks | "
            f"{spec['tree_forward_calls']} / {spec['tree_nodes_verified']} / "
            f"{spec['tree_nodes_committed']} / {spec['tree_fallbacks']} |"
        )
    if res.get("prefix_cache_hits", 0) > 0:
        lines.append(
            f"| Prefix Cache Hits / Saved Tokens | {res['prefix_cache_hits']} / {res['prefix_tokens_saved']} |"
        )
    return "\n".join(lines)


def build_bench_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"zord_engine v{__version__} built-in benchmark CLI")
    _add_backend_argument(p)
    p.add_argument("--synthetic", action="store_true", help="Benchmark synthetic 2-layer Qwen4")
    p.add_argument("--synthetic-deepseek", action="store_true", help="Benchmark synthetic 2-layer DeepSeek-V4")
    p.add_argument("--model-dir", default=None, help="Real Qwen4-35B-A3B model directory")
    p.add_argument("--slabs-dir", default=None, help="Packed .zmoe expert slabs directory")
    p.add_argument("--megazord-dir", default=None, help="Exported Megazord-Qwen4 MLX directory")
    p.add_argument("--qwen4-exl3-dir", default=None, help="Sharded EXL3 Megazord-Qwen4 directory")
    p.add_argument("--deepseek-exl3-dir", default=None, help="DeepSeek-V4.1 MixedBit-EXL3 directory")
    p.add_argument("--hple", default=None, help="Packed .hple HayateQuant PLE/Engram table")
    p.add_argument("--k-hot", type=int, default=64)
    p.add_argument("--cold-lru", type=int, default=16)
    p.add_argument("--f-nocache", action="store_true")
    p.add_argument("--adaptive-prefetch", action="store_true")
    p.add_argument(
        "--prerouter",
        default="l0_hc",
        choices=["l0_hc", "hybrid", "level1", "level0", "none"],
    )
    p.add_argument("--prerouter-npz", default=None)
    _add_context_arguments(p)
    p.add_argument("--prompt-tokens", type=int, default=32)
    p.add_argument("--decode-tokens", type=int, default=16)
    p.add_argument("--batch-size", type=int, choices=range(1, MAX_BATCH_SIZE + 1), metavar="1..16",
                   help="Measure fixed-width batched decode instead of the legacy benchmark")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--prefix-cache", action="store_true", help="Enable PrefixStateCache across runs")
    p.add_argument(
        "--dense-bits", type=int, choices=(4, 6, 8),
        help="Quantize dense BF16 projections in Megazord or Qwen4 EXL3 exports",
    )
    _add_lm_head_argument(p)
    _add_speculative_arguments(p)
    p.add_argument("--format", default="markdown", choices=["markdown", "json", "both"])
    p.add_argument("--json-out", default=None, help="Optional path to write JSON benchmark output")
    return p


def _build_bench_spec(
    rt: BaseHybridMoERuntime | NativeRuntime, args: argparse.Namespace, synthetic: bool,
) -> SpeculativeDecoder | None:
    return _make_speculative_decoder(
        rt, args.speculative, num_tokens=args.speculative_tokens, model_dir=args.model_dir,
        dense_bits=args.dense_bits, synthetic=synthetic, adaptive_k=args.adaptive_k,
        batched_verify=not args.speculative_strict_single_token,
        min_primary_tokens=args.cascade_min_primary_tokens, dspark_weights=args.dspark_weights,
    )


def _benchmark_runtime(
    rt: BaseHybridMoERuntime | NativeRuntime, args: argparse.Namespace, backend: str, *, synthetic: bool,
) -> dict[str, Any]:
    try:
        if args.batch_size is not None:
            return run_batch_benchmark(rt, backend=backend, batch_size=args.batch_size,
                                       prompt_tokens=args.prompt_tokens, decode_tokens=args.decode_tokens,
                                       warmup=args.warmup, runs=args.runs, use_prefix_cache=args.prefix_cache)
        spec = _build_bench_spec(rt, args, synthetic=synthetic)
        return run_benchmark(
            rt,
            backend=backend,
            prompt_tokens=args.prompt_tokens,
            decode_tokens=args.decode_tokens,
            warmup=args.warmup,
            runs=args.runs,
            use_prefix_cache=args.prefix_cache,
            speculative_decoder=spec,
        )
    finally:
        rt.close()


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_bench_parser()
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.speculative != "none":
        parser.error("--batch-size cannot be combined with speculative decoding")
    _validate_cli_backend(parser, args)
    backend_suffix = "" if args.backend == "auto" else f"-{args.backend}"

    if args.backend == "vulkan-native":
        rt, tokenizer_dir = _build_native_cli_runtime(args)
        res = _benchmark_runtime(rt, args, "vulkan-native", synthetic=tokenizer_dir is None)
    else:
        qwen_context, deepseek_context = _context_options(parser, args)
        res = _run_legacy_bench(args, backend_suffix, qwen_context, deepseek_context)

    if args.format in ("markdown", "both"):
        print(format_benchmark_markdown(res))
    if args.format in ("json", "both"):
        print(json.dumps(res, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n")
    return res


def _run_legacy_bench(
    args: argparse.Namespace, backend_suffix: str, qwen_context: dict, deepseek_context: dict,
) -> dict[str, Any]:
    head = {} if args.lm_head_bits is None else {"lm_head_bits": args.lm_head_bits}
    if args.synthetic or args.synthetic_deepseek:
        with tempfile.TemporaryDirectory(prefix="zord_bench_") as tmp:
            if args.synthetic_deepseek:
                from .deepseek_runtime import build_synthetic_deepseek_v4

                rt = build_synthetic_deepseek_v4(tmp, backend=args.backend, **deepseek_context)
                backend = "synthetic-deepseek-v4"
            else:
                from .qwen4_runtime import build_synthetic_qwen4

                rt = build_synthetic_qwen4(
                    tmp, **qwen_context, backend=args.backend, use_hadamard_moe=args.backend != "auto",
                )
                backend = "synthetic-qwen4" if args.backend == "auto" else "synthetic-qwen4-hadamard-gptq"
            return _benchmark_runtime(rt, args, f"{backend}{backend_suffix}", synthetic=True)
    elif args.megazord_dir:
        from .qwen4_loader import load_megazord_qwen4

        rt = load_megazord_qwen4(
            args.megazord_dir,
            ple_hple_path=args.hple,
            fallback_model_dir=args.model_dir,
            **qwen_context,
            quantize_dense_bits=args.dense_bits,
            backend=args.backend,
            **head,
        )
        dense_suffix = f"-q{args.dense_bits}" if args.dense_bits else ""
        return _benchmark_runtime(rt, args, f"megazord-hadamard-gptq{dense_suffix}{backend_suffix}", synthetic=False)
    elif args.qwen4_exl3_dir:
        dense = {} if args.dense_bits is None else {"quantize_dense_bits": args.dense_bits}
        rt = load_qwen4_exl3_runtime(
            args.qwen4_exl3_dir, ple_hple_path=args.hple, backend=args.backend, **qwen_context, **dense, **head,
        )
        return _benchmark_runtime(rt, args, f"qwen4-exl3{backend_suffix}", synthetic=False)
    elif args.deepseek_exl3_dir:
        from .deepseek_loader import load_deepseek_exl3_runtime

        rt = load_deepseek_exl3_runtime(args.deepseek_exl3_dir, engram_hple_path=args.hple,
                                       backend=args.backend, load_vision=False, **deepseek_context)
        return _benchmark_runtime(rt, args, f"deepseek-v4-exl3{backend_suffix}", synthetic=False)
    elif args.model_dir:
        if not args.slabs_dir:
            raise SystemExit("--model-dir requires --slabs-dir")
        from .qwen4_loader import load_real_qwen4_runtime

        rt = load_real_qwen4_runtime(
            args.model_dir,
            args.slabs_dir,
            k_hot=args.k_hot,
            prerouter_npz=args.prerouter_npz,
            prerouter_mode=args.prerouter,
            ple_hple_path=args.hple,
            **qwen_context,
            enable_prefetch=(args.prerouter != "none"),
            cold_lru_capacity=args.cold_lru,
            f_nocache=args.f_nocache,
            adaptive_prefetch=args.adaptive_prefetch,
            backend=args.backend,
        )
        tag = f"tiered-bf16-k{args.k_hot}{'-nocache' if args.f_nocache else ''}{backend_suffix}"
        return _benchmark_runtime(rt, args, tag, synthetic=False)
    raise SystemExit(
        "Specify one of: --synthetic, --synthetic-deepseek, --megazord-dir, --qwen4-exl3-dir, "
        "--deepseek-exl3-dir, or --model-dir + --slabs-dir"
    )


if __name__ == "__main__":
    main()
