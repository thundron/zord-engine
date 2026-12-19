# zord-engine 1.21.1 — native Metal tuning

Measured on the same Apple M4 Max (128 GiB) with the real `Qwen4-35B-A3B-Megazord-Nano-EXL3` checkpoint, its `layer_1_ple_3.0bpw.hple`, macOS 27.0.1, Xcode 27.1, and Zig 0.17.1. The native measurements run entirely in the standalone Zig executable. The MLX columns reuse recorded measurements; no numbers are extrapolated for missing cells.

**Result:** 1.21.1 beats the measured 1.20.0 MLX end-to-end decode, prefill, and B=4 throughput. BF16 generation is **64/64 exact** against the pinned `v1.20.0`/`exl3_mlx` oracle in B=1 and **64/64 in each of four B=4 lanes**. The stricter B=1 subsystem roofline is not reached for every stage.

## Throughput (wall tok/s)

| Workload | 1.20.0 MLX | 1.21.0 Zig | 1.21.1 Zig |
| --- | ---: | ---: | ---: |
| B=1 BF16 decode, 64 prompt + 64 steps | 61.46 | 55.33 | **73.20** |
| B=1 Q8 decode, 64 + 64 | 66.91 | 58.27 | **79.07** |
| B=1 Q6 decode, 64 + 64 | 70.13 | 57.55 | **80.70** |
| B=4 BF16 decode, 32 + 32 per lane | 78.77 | — | **134.46** |
| B=4 Q8 decode, 32 + 32 per lane | — | — | **136.03** |
| B=4 BF16 decode, 64 + 64 per lane | — | — | **128.02** |
| B=4 Q8 decode, 64 + 64 per lane | — | — | **130.80** |
| 64-token prefill, BF16 | 286.79 | 78.33 | **486.93** |
| 64-token prefill, Q8 | 318.91 | 78.53 | **489.03** |
| 64-token prefill, Q6 | 318.63 | 78.26 | **488.37** |
| 256-token prefill, BF16 | 323.40 | 76.26 | **482.54** |
| 256-token prefill, Q8 | 309.32 | 75.80 | **488.19** |
| 256-token prefill, Q6 | 358.86 | 76.26 | **488.64** |

B=1 uses the same archived seed-42 IDs, one warmup on eight prompt IDs plus two decode steps, and the mean of three measured runs. Decode excludes prefill; prefill includes the first GPU argmax. B=4 reports aggregate throughput over four independent prompts (same lengths, deterministic lane-specific variants of the fixture), without timed prefill. The historic B=4 MLX run used the same 32+32 shape but different prompt IDs and one measured run. Native B=4 with 64+64 took **31.246 ms/step wall, 30.915 ms GPU** (BF16) and **30.582 / 30.178 ms** (Q8).

## Model ready, RSS, and head replay

| 64 + 64, B=1 | 1.20.0 ready (s) | 1.21.0 ready (s) | 1.21.1 ready (s) | 1.20.0 RSS (GB) | 1.21.0 RSS (GB) | 1.21.1 RSS (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 4.9688 | 0.1412 | 0.1283 | 4.785 | 0.832 | 0.835 |
| Q8 | 5.2422 | 0.3902 | 0.3920 | 3.768 | 0.761 | 0.761 |
| Q6 | 5.3911 | 0.3949 | 0.3952 | 3.772 | 0.759 | 0.761 |

The 1.21.1 BF16 fresh-process, no-warmup measurement was **0.1310 s** ready (load **0.1186 s**), versus **0.1281 s** in 1.21.0. File-system and driver caches were not purged. The first one-token prefill took about **0.76 s wall / 21.531 ms GPU**; model-ready does not imply weights have been faulted in. RSS is CPU-visible process RSS, not unified GPU residency. The MLX historical RSS is after its two workloads; native B=4 64+64 RSS was **1.024 GB BF16 / 0.761 GB Q8**.

| B=1, 64 + 64 | 1.21.0 decode GPU ms/token | 1.21.1 decode wall / GPU / outside ms/token | 1.21.0 head GPU replay | 1.21.1 head GPU replay |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 17.464 | 13.662 / 13.421 / 0.241 | 2.122 ms / 479.4 GB/s | **2.094 ms / 485.7 GB/s** |
| Q8 | 16.496 | 12.647 / 12.399 / 0.248 | 1.204 ms / 448.8 GB/s | **1.205 ms / 448.3 GB/s** |
| Q6 | 16.759 | 12.392 / 12.151 / 0.241 | 1.392 ms / 296.8 GB/s | **0.888 ms / 465.4 GB/s** |

The head replay is eight repeats on a warm activation in a single buffer, including argmax. Logical bandwidth divides weight bytes (including affine metadata) by hardware GPU time; it is not a DRAM traffic counter.

## `--profile`: real per-stage GPU ms/decode step

Each stage instance has its own command buffer and is timed from `MTLCommandBuffer.GPUEndTime - GPUStartTime` after successful completion. The identical prefix and first three greedy steps are replayed from reset, three times, for **9/9** paired split-vs-unsplit output matches per head. These are averages of per-step totals across all calls in the row, not fitted estimates. The v1.21.0 baseline below was measured with the profiler added **before any kernel changes**.

| Stage | Calls/step | 1.21.0 BF16 | 1.21.1 BF16 | 1.21.1 logical GB/s |
| --- | ---: | ---: | ---: | ---: |
| Embed | 1 | 0.003 | 0.003 | — |
| HC residual / norm | 80 | 1.642 | 0.355 | — |
| HC down / injection | 80 | 1.927 | 0.942 | 361.9 |
| HC up / collapse | 80 | 1.178 | 0.971 | — |
| HC post-MoE residual | 40 | 0.121 | 0.123 | — |
| GDN EXL3 QKVZ | 30 | 1.673 | 1.620 | 234.1 |
| GDN `w_ba` | 30 | 0.236 | 0.220 | 35.7 |
| GDN conv | 30 | 0.124 | 0.124 | — |
| GDN recurrent step / gate | 30 | 0.714 | 0.481 | — |
| GDN EXL3 `w_out` | 30 | 1.447 | 0.931 | 135.7 |
| QSA EXL3 QKV | 10 | 0.552 | 0.535 | 177.4 |
| QSA prepare | 10 | 0.106 | 0.104 | — |
| QSA scores + attend | 10 | 0.329 | 0.338 | — |
| QSA EXL3 `w_o` | 10 | 0.466 | 0.283 | 148.9 |
| Router dot + top-k | 40 | 0.601 | 0.594 | 70.6 |
| Shared EXL3, two passes + gate | 40 | 1.153 | 1.221 | 52.4 |
| Routed EXL3, gate/up/down/merge | 40 | 3.517 | 3.450 | 67.3 |
| PLE GPU (including projections, conv, gate) | 1 | 0.256 | 0.248 | — |
| Final HC | 1 | 0.060 | 0.025 | — |
| BF16 `lm_head` + argmax | 1 | 2.105 | 2.099 | 484.6 |
| **Split GPU sum, BF16** | | **18.209** | **14.668** | |
| **Paired single command buffer GPU, BF16** | 1 | **17.515** | **13.792** | |
| HPLE lookup (host ms; not included in GPU sums) | 1 | 0.027 | 0.025 | |

| Other heads | 1.21.0 head / split sum / paired single (GPU ms) | 1.21.1 head / split sum / paired single (GPU ms) |
| --- | ---: | ---: |
| Q8 | 1.198 / 17.571 / 17.070 | 1.197 / 13.788 / 12.890 |
| Q6 | 1.466 / 17.676 / 16.975 | 0.903 / 13.598 / 12.412 |

The split sum is not a decomposition of the unsplit command buffer: cache state, per-buffer scheduling, and concurrency differ. The v1.20.0 MLX [operation-group replays](V120_BENCHMARK.md#operation-group-replays-ms) bundled all calls in a group into one evaluation and timed from the host. For reference, they reported **2.3117 ms GDN**, **1.2667 ms QSA**, **0.5198 ms shared**, and **1.6994 ms routed**. On the requested comparison, the native BF16 profile still exceeds the MLX GDN, shared, and routed figures (native GDN projections alone: **2.551 ms**). HC down improved from **176.9 to 361.9 GB/s**, but **0.942 ms** misses the **0.76 ms** target. Shared B=1 did not improve in the split measurements; its weight-reuse change is for multiple rows. BF16 and Q8 B=1 decode remain below 80 tok/s.

## Measured decisions and verification

- **Concurrent B=1 encoder:** a separate serial/concurrent A/B measured **70.27 → 73.13 BF16 tok/s** with lookahead. Both matched **64/64** against the archived oracle. The concurrent path overlaps GDN QKVZ with B/A and router with shared expert work, using buffer barriers at dependency boundaries. The same concurrent path measured **69.54 → 73.13 tok/s** with lookahead off/on and **0.549 → 0.239 ms/token** outside GPU. B=4 uses serial GPU dispatch with host lookahead. Encoder bindings are cached per command; Zig does not allocate per-token inference scratch, and ObjC command objects are scoped with autorelease pools.
- **Single-dispatch router:** `--fused-router` is available for A/B, not default. In its A/B it took **1.908 ms** across 40 layers versus **0.635 ms** for the split router, with **360/360** layer instances matching expert IDs and FP32 weight bits. A final `--profile --verify-router` run also matched **360/360** layer instances. A single threadgroup for global top-k was less efficient than distributing the dot products.
- **Multi-row graph:** prefill uses slabs up to 64 rows. It batches dense EXL3, HC, PLE projections, short-prefix QSA, GDN recurrence, shared, and routed work. HC uses BF16 MSL SIMD matrices on full tiles with a vector fallback for other shapes; `--vector-prefill` selects the exact-order vector HC route. Shared EXL3 reuses decoded weights across rows; routed EXL3 groups matching GPU-selected experts and restores original slot order for merge. B=4 advances four independently replaceable streams with one command buffer per step and weight-reusing BF16/Q8 heads. Fixed-width benchmark mode is not a serving scheduler.
- **Verification:** ReleaseFast built without warnings; **33/33 tests passed** with the real assets. The tests cover the pinned BF16 sequence in B=1 and each B=4 lane, different simultaneous prompt lengths and continuous lane replacement, split timestamp counts, bitwise router verification, and shader kernels. The CLI's B=1 output in both encoders was separately compared to the archived v1.20.0 upstream JSON oracle. `otool -L` lists only **Foundation, Metal, libSystem, libobjc**.

### Reproduce 1.21.1 without Python

```bash
cd /Users/thundron/Documents/development/zord-engine
T=/Users/thundron/Documents/development/experiments/training-ground-llms
MODEL="$T/work/qwen4_megazord/exports/Qwen4-35B-A3B-Megazord-Nano-EXL3"
HPLE="$MODEL/layer_1_ple_3.0bpw.hple"
TOKENIZER="$T/models/Qwen4-35B-A3B/tokenizer-compat"
BIN=./zig-out/bin/zord-engine
zig build -Doptimize=ReleaseFast
ZORD_QWEN4_CHECKPOINT="$MODEL" ZORD_QWEN4_TOKENIZER="$TOKENIZER" \
  ZORD_NANO_HPLE="$HPLE" zig build test --summary all
otool -L "$BIN"

for n in 64 256; do
  for bits in 16 8 6; do
    flags=(); [[ "$n" == 64 ]] && flags+=(--profile)
    "$BIN" bench --model "$MODEL" --hple "$HPLE" \
      --prompt-ids "$(cut -d, -f1-"$n" bench/nano-seed42.csv)" \
      --decode-tokens 64 --runs 3 --lm-head-bits "$bits" "${flags[@]}"
  done
done
for n in 32 64; do
  for bits in 16 8; do
    "$BIN" bench --model "$MODEL" --hple "$HPLE" --batch-size 4 \
      --prompt-ids "$(cut -d, -f1-"$n" bench/nano-seed42.csv)" \
      --decode-tokens "$n" --runs 3 --lm-head-bits "$bits"
  done
done
"$BIN" bench --model "$MODEL" --hple "$HPLE" \
  --prompt-tokens 1 --decode-tokens 1 --warmup 0 --runs 1
```

---

# Archived: zord-engine 1.21.0 — native Metal Phase 1

Measured on Apple M4 Max (128 GiB), macOS 27.0.1 (26A434), Xcode 27.1, Zig 0.17.1, with the real `Qwen4-35B-A3B-Megazord-Nano-EXL3` and its `layer_1_ple_3.0bpw.hple`. Python comparisons used the unmodified `v1.20.0` source and MLX 0.32.4. No framework outside macOS is loaded by the native binary.

**Result:** The native engine matched **64/64** greedy IDs, cut BF16 model readiness to **0.141 s**, and achieved **55.33 BF16 tok/s** with default settings. It is faster to start and uses less CPU-visible memory, but it does **not** beat the v1.20.0 MLX engine in warmed decode or prefill.

## B=1 greedy decode (tok/s)

| Head | v1.18.0 historical | v1.19.0 rerun in V120 | v1.20.0 recorded | v1.20.0 live rerun | v1.21.0 native |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 32.55 | 44.41 | 61.45 | 61.46 | **55.33** |
| Q8 | — | 48.30 | 69.01 | 66.91 | **58.27** |
| Q6 | — | 48.84 | 69.78 | 70.13 | **57.55** |

The new measurements use 64 prompt tokens, then 64 timed forwards, and the mean of three runs. One untimed warmup uses the first eight prompt IDs then two decode steps. The new native and MLX runs use the same NumPy-seed-42 prompt IDs, skip EOS stopping, and exclude prefill from decode timing. The recorded v1.20.0 column used two measured runs. No historical load, exact GPU timestamp, or 64/256 prefill numbers are available for the older releases in the V120 report.

## Native timing and memory

| 64 prompt + 64 decode | Model load (s) | Ready (s) | Peak RSS (GB) | Decode wall, ms/token | GPU, ms/token | Outside GPU, ms/token | Head+argmax replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 0.1307 | 0.1412 | 0.832 | 18.072 | 17.464 | 0.608 | 2.122 ms / 479.4 GB/s |
| Q8 | 0.3830 | 0.3902 | 0.761 | 17.162 | 16.496 | 0.666 | 1.204 ms / 448.8 GB/s |
| Q6 | 0.3876 | 0.3949 | 0.759 | 17.377 | 16.759 | 0.618 | 1.392 ms / 296.8 GB/s |

The three native 64-token decode rates were `55.49 / 55.49 / 55.02` (BF16), `58.27 / 57.93 / 58.61` (Q8), and `57.66 / 57.73 / 57.25` (Q6). Metal `GPUEndTime - GPUStartTime` covers the one full decode command buffer, including the final GPU argmax. Wall time includes HPLE lookup, encoding, submission, and completion. GPU timestamps and wall times are averaged independently. The head bandwidth is logical weight bytes divided by GPU time for a separate warm replay (eight calls in one buffer, including argmax). Affine byte counts include BF16 scales and biases. It is not a hardware DRAM traffic counter.

A separate fresh BF16 process with **no application warmup** reached model-ready at **0.1281 s** (load **0.1164 s**); its first one-token prefill took about **0.79 s** wall (**28.097 ms** on the GPU timeline). The complete process, including that prefill, a decode, head replay and teardown, took **0.98 s**. File-system and driver caches were not purged; this is a fresh-process measurement, **not** a cold-disk measurement. Mapping a model is not the same as faulting in the pages required by the first command.

| v1.20.0 live rerun | Loader only (s) | Imports + load (s) | Peak RSS after both workloads (GB) |
| --- | ---: | ---: | ---: |
| BF16 | 4.3152 | 4.9688 | 4.785 |
| Q8 | 4.5768 | 5.2422 | 3.768 |
| Q6 | 4.6695 | 5.3911 | 3.772 |

RSS is macOS `getrusage` process RSS, not unified GPU residency or checkpoint size. In particular, CPU RSS does not account for all GPU reads of the mapped shards. The native 256-token runs measured 0.831/0.761/0.760 GB RSS (BF16/Q8/Q6).

### Prefill (tok/s, includes first argmax)

| Head | MLX 64 | Native 64 | MLX 256 | Native 256 | Native decode after 256 (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 286.79 | 78.33 | 323.40 | 76.26 | 53.14 |
| Q8 | 318.91 | 78.53 | 309.32 | 75.80 | 55.81 |
| Q6 | 318.63 | 78.26 | 358.86 | 76.26 | 55.10 |

The native path uses eight-row layer-major prefill chunks and paired-row input EXL3 projections. The rest of the attention and MoE work advances causally one row at a time; it does not yet have MLX-style batched GEMMs and grouped prompt routing across the entire graph.

### Lookahead A/B

`--lookahead` encodes the next-position command while the current GPU buffer is executing. It does not submit until the current result is known and the next token's ID/HPLE buffers have been populated. On the BF16 64+64 protocol, the three-run mean was **55.33 → 56.70 tok/s** (18.072 → 17.635 ms/token wall, 0.608 → 0.299 ms/token outside GPU). Both modes matched 64/64 coding tokens. This small, one-session comparison is not a sustained speed guarantee; the option is off by default. No extra command buffer is committed per decode step.

## Implementation and verification

- Zig owns the Metal driver through typed `objc_msgSend` calls. MSL is precompiled by `xcrun`, linked into one `metallib` and embedded in the binary. `otool -L` lists only Metal, Foundation, `libobjc.A.dylib`, and `libSystem.B.dylib`.
- Dense and all 40 routed shards are mapped and bound as shared Metal buffers. Routed descriptors use byte offsets, including unaligned offsets, without copying the shard payload. The model loader packs HC down/injection and GDN B/A; grouped EXL3 descriptors fuse attention inputs without copying trellises. Q6/Q8 use a GPU load-time affine pack, with a CPU reference packer used in byte-for-byte tests.
- One serial compute encoder in one command buffer handles all 40 layers, final HC collapse and greedy head. With the greedy head, only the four-byte winning ID is read after completion. Sampling explicitly uses the completed logits. HPLE uses the original Zig SIMD decoder and runs before encoding.
- Attention uses fused GDN convolution/SiLU/tail and recurrent/gated-RMS stages, and QSA has a tiled online-softmax decode pass for short contexts. The router uses separate dot and top-k/renormalization dispatches, not a single fused router dispatch. Shared EXL3 uses two passes; routed experts use GPU-selected IDs with no CPU sync. This is native text inference for the tested Nano export, not a replacement for Python multimodal, speculative, or continuous-batch APIs.
- Fresh ReleaseFast build completed with zero warnings. **27/27** native unit and live tests passed with the asset variables set. The native coding prompt's complete 76 IDs matched the Hugging Face tokenizer (terminal newline included). Additional HF cross-checks matched 1,853 encoding cases and 1,504 decoding cases across code, JSON, prose, Unicode, and special tokens. The direct CLI and the native test both checked all **64/64** greedy output IDs against the archived v1.20.0 oracle; the oracle independently agreed with `exl3_mlx`.
- Untouched Python `tests/`: **486 passed, 4 skipped, 124 deselected, 40 subtests passed** (`-k 'not slow and not live'`). The separate `zord_engine/tests/` directory mentioned in V120 is not in this checkout.

## Reproduction

Run in `/Users/thundron/Documents/development/zord-engine`. Python below runs **only** for the v1.20.0 reference comparisons and to generate the same seeded benchmark input. Nothing calls Python from `zig-out/bin/zord-engine`.

```bash
REPO=$PWD
T=/Users/thundron/Documents/development/experiments/training-ground-llms
export MODEL="$T/work/qwen4_megazord/exports/Qwen4-35B-A3B-Megazord-Nano-EXL3"
export HPLE="$MODEL/layer_1_ple_3.0bpw.hple"
TOKENIZER="$T/models/Qwen4-35B-A3B/tokenizer-compat"
PY="$T/repos/mlx-stq-trainer/.venv/bin/python"
BIN="$REPO/zig-out/bin/zord-engine"
OUT=$(mktemp -d /tmp/zord-v121-repro.XXXXXX)

zig build -Doptimize=ReleaseFast
ZORD_QWEN4_CHECKPOINT="$MODEL" ZORD_QWEN4_TOKENIZER="$TOKENIZER" \
  ZORD_NANO_HPLE="$HPLE" zig build test --summary all
otool -L "$BIN"
"$BIN" --version
"$BIN" info

mkdir "$OUT/v120"
git archive v1.20.0 | tar -xf - -C "$OUT/v120"
(
  cd "$OUT/v120"
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 "$PY" -u tests/live_v120_nano.py \
    "$MODEL" "$HPLE" "$TOKENIZER" --only oracle --oracle-tokens 64 > "$OUT/oracle.jsonl"
)
PROMPT=$'Refactor this Python function to add type hints and preserve exact behavior:\ndef fibonacci_cache(n):\n    memo = {0: 0, 1: 1}\n    for i in range(2, n + 1):\n        memo[i] = memo[i - 1] + memo[i - 2]\n    return memo[n]\n'
"$BIN" tokenize --tokenizer "$TOKENIZER" --prompt "$PROMPT"
"$BIN" run --model "$MODEL" --hple "$HPLE" --tokenizer "$TOKENIZER" \
  --prompt "$PROMPT" --lm-head-bits 16 --max-tokens 64 --print-ids > "$OUT/native.json"
# Compare the JSON arrays (jq is only a verifier).
jq -e --slurpfile native "$OUT/native.json" \
  'select(has("upstream")) | (.upstream | length == 64) and (.upstream == $native[0])' "$OUT/oracle.jsonl"

for n in 64 256; do
  IDS=$("$PY" -c 'import numpy as np,sys; v,e=248320,248044; print(",".join(str(int(t%(v-1)+1 if t==e else t)) for t in np.random.default_rng(42).integers(1,v,size=int(sys.argv[1]))))' "$n")
  for bits in 16 8 6; do
    /usr/bin/time -l "$BIN" bench --model "$MODEL" --hple "$HPLE" \
      --prompt-ids "$IDS" --decode-tokens 64 --warmup 1 --runs 3 --lm-head-bits "$bits"
  done
  if [[ $n == 64 ]]; then
    "$BIN" bench --model "$MODEL" --hple "$HPLE" --prompt-ids "$IDS" \
      --decode-tokens 64 --warmup 1 --runs 3 --lookahead
  fi
done
/usr/bin/time -l "$BIN" bench --model "$MODEL" --hple "$HPLE" \
  --prompt-tokens 1 --decode-tokens 1 --warmup 0 --runs 1
```

Fresh v1.20.0 three-run MLX comparison with the same prompt generator and timing protocol:

```bash
cd "$OUT/v120"
for bits in 16 8 6; do
  BITS=$bits PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -l "$PY" -u - <<'PY'
import json, os, resource, time
start = time.perf_counter()
from zord_engine.bench import run_benchmark
from zord_engine.qwen4_loader import load_qwen4_exl3_runtime
import mlx.core as mx
bits = int(os.environ['BITS'])
loading = time.perf_counter()
rt = load_qwen4_exl3_runtime(
    os.environ['MODEL'], ple_hple_path=os.environ['HPLE'], kv_hayate=None,
    load_vision=False, **({} if bits == 16 else dict(lm_head_bits=bits)),
)
finish = time.perf_counter()
print(json.dumps(dict(bits=bits, load_s=finish-loading,
                      imports_and_load_s=finish-start, mlx=mx.__version__)))
try:
    for n in (64, 256):
        bench = run_benchmark(rt, backend='metal', prompt_tokens=n, decode_tokens=64,
                              warmup=1, runs=3)
        print(json.dumps({k: bench[k] for k in ('prompt_tokens', 'prefill_tok_per_sec',
                                              'decode_tok_per_sec', 'ttft_ms')} |
                         dict(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
finally:
    rt.close()
PY
done
```

The 64 expected IDs are pinned in [`src/tests.zig`](src/tests.zig), so repeating native verification does not require the Python oracle. The source and details of the prior releases are in [`V120_BENCHMARK.md`](V120_BENCHMARK.md).
