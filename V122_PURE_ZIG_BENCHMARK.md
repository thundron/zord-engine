# zord-engine 1.22.0 — native verification

Apple M4 Max (128 GiB), macOS 27.0.1 (26A434), Xcode 27.1, Zig 0.17.1. Text measurements use the real `Qwen4-35B-A3B-Megazord-Nano-EXL3` and its `layer_1_ple_3.0bpw.hple`. The binaries ran directly; Python/MLX were used only to generate external reference results. A dash means not available for comparison, not zero.

## Metal throughput

The 1.21.1 column reruns the released binary on the same host and checkpoint. The 1.22.0 column was measured in a separate serial session on the same host. Use [`bench/native-metal.sh`](bench/native-metal.sh) to repeat the matrix. Each cell is the mean of three wall-clock rates after one warmup. Decode excludes prefill; prefill includes the first GPU argmax. B=4 is aggregate throughput across four independently advancing lanes. Seeded IDs and lengths are held constant.

| Workload | 1.21.1 tok/s | 1.22.0 tok/s |
| --- | ---: | ---: |
| B=1 BF16, 64 prompt + 64 decode | 73.44 | **76.68** |
| B=1 Q8, 64 + 64 | 78.41 | **81.96** |
| B=1 Q6, 64 + 64 | 80.22 | **84.45** |
| B=1 BF16, 256 + 64 | 68.53 | **72.05** |
| B=1 Q8, 256 + 64 | 73.81 | **77.30** |
| B=1 Q6, 256 + 64 | 75.16 | **79.25** |
| B=4 BF16, 32 + 32/lane | 135.16 | **136.71** |
| B=4 Q8, 32 + 32/lane | 136.63 | **137.16** |
| B=4 BF16, 64 + 64/lane | 128.42 | **130.42** |
| B=4 Q8, 64 + 64/lane | 130.98 | **132.58** |
| Prefill 64 BF16 | 485.55 | **492.12** |
| Prefill 64 Q8 | 488.40 | **491.44** |
| Prefill 64 Q6 | 489.99 | **496.13** |
| Prefill 256 BF16 | 488.59 | **494.82** |
| Prefill 256 Q8 | 489.37 | **494.62** |
| Prefill 256 Q6 | 491.22 | **494.67** |

### B=1 roofline stages, real GPU ms/decode step

Each split stage replays in its own command buffer. The unsplit result is timed independently on the same first three greedy steps (three repetitions). Split sums are **not** a decomposition of the unsplit command buffer: cache, scheduling and launch costs change. The historical [1.20.0 MLX operation-group replays](V120_BENCHMARK.md) used a different, host-timed protocol, not the table below.

| Head | 40× Routed EXL3, 1.21.1 → 1.22.0 | 40× Shared EXL3 | split sum | single command buffer |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 3.378 → **2.974** | 1.211 → **1.155** | 14.624 → **14.360** | 13.588 → **12.981** |
| Q8 | 3.353 → **2.950** | 1.231 → **1.127** | 13.706 → **13.324** | 12.804 → **12.110** |
| Q6 | 3.427 → **2.970** | 1.161 → **1.116** | 13.374 → **13.128** | 12.306 → **12.151** |

BF16 logical bandwidth improved from 68.8 to 78.1 GB/s routed and from 52.8 to 55.4 GB/s shared. The kernels specialize routed trellis strides/unpacking and FP16 metadata loads for aligned and unaligned shards. The B=1 routed gate retains four K slices with 128 threads; routed down reserves 2.5 KiB rather than 8.5 KiB of threadgroup scratch. The shared path reuses exact BF16 sigmoid values and overlaps shared down with routed gate/up in the unsplit concurrent encoder. The requested **≤2.0 ms routed, ≤0.65 ms shared, and 85–95+ tok/s greedy B=1 were not reached** by these runs.

## Speculative decoding and exact tokens

The 76-token raw [coding prompt](bench/nano-coding-prompt.txt) includes the terminal newline. These runs used BF16, `K=4`, and 64 output tokens. Rates exclude prefill and are the mean of three warmed runs. The speculative warmup runs the complete coding workload to populate its verifier scratch. Acceptance excludes the pending greedy anchor; the last column divides accepted drafts by **all** target submissions, including ordinary advances on draft misses.

| Mode | 1.21.1 native | 1.22.0 tok/s | Match vs v1.20 upstream | Accepted / drafted | Accepted / verification | Accepted / target submission |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Greedy B=1 | 72.66 | **75.91** | **64/64** | — | — | — |
| SAM | — | **110.42** | **64/64** | 132/159 (83.02%) | 3.143 | 2.200 |
| Tree | — | **105.46** | **64/64** | 132/195 (67.69%) | 3.143 | 2.200 |

Both speculative modes made **42 verification + 18 single submissions** across three runs. SAM processed 219 rows and tree 255, each committing 192 tokens. The verifier records its nodes in one Metal command buffer, batching dense EXL3, routed/shared MoE, HC and the output head. GDN writes child state directly and PLE retains separate state per candidate. Linear QSA writes contiguous cache slots and discards unaccepted suffixes by logical length; a branching tree restores the accepted path. The native tests also compare accepted-prefix state and continuation bit for bit with ordinary steps.

The upstream token oracle was rerun from an unmodified `git archive v1.20.0` and matched all 64 IDs with `exl3_mlx`. [`bench/native-coding.sh`](bench/native-coding.sh) checks the direct CLI outputs. The native suite uses the same pinned IDs for **64/64 BF16 in each of four B=4 lanes** as well as B=1.

## Platform, vision, and quantizer checks

- **Linkage and cross-builds:** macOS ReleaseFast completed without warnings. `otool -L` lists only Foundation, Metal, libSystem and libobjc. Vulkan is runtime-loaded; no Vulkan ICD, Python, MLX, or C++ library is linked into the executable. GNU/Linux x86-64 ELF and GNU/Windows x86-64 PE32+ built without warnings, and both test suites cross-compiled; their runtime was not exercised here. The native Debug suite passed **85/85** with the real Nano, tokenizer, HPLE and both vision asset directories.
- **Vulkan on MoltenVK:** `info --backend vulkan` found the Apple M4 Max. The synthetic **QSA subgraph** (norm, rotary, KV append, attention and gate; 7 positions × 4,096 outputs) measured maximum absolute Metal–Vulkan error **0** on this fixture, below `1e-4`. The real Vulkan Nano smoke generated `[79, 12]` after `[12, 34]`, matching the native Metal CLI. A separate cold-process 2+2 benchmark (`--warmup 0 --runs 1`) measured **1.8045 s ready**, **0.54 prefill tok/s** and **0.59 decode tok/s**. This verifies the resident graph, not competitive throughput or full-model numerical parity.
- **Qwen4 vision:** both supplied `vision.safetensors` paths exist and point to the same 893,179,579-byte file. With the actual mapped weights, the standalone feature outputs agreed with the pinned `qwen4_vision.py` NumPy reference within **8.82e-6 max absolute** on an RGB still (64 × 2,048 features) and **3.11e-5** on a three-frame clip (98 × 2,048). With those features fed to the respective language runtimes, the clip matched **8/8** greedy IDs and the still matched **5/8**, not exact. The tower intentionally computes FP32 features; this is not a BF16 MLX tower parity claim. Video inputs are sampled frame files.
- **DeepSeek:** synthetic tests cover compressed-latent MLA (including a native Metal attention kernel), 4-stream HC, HPLE Engram, 384-expert/top-8 packed `mul1` routing, and the DSpark feature/partial-acceptance hook. The published Flash-1214 config is instead `deepseek_v41`/`deepseek_v41_text` with shared compressed/indexed KV, grouped output, and top-6 sqrt-softplus routing. The CLI identifies it but rejects text inference before initialization; a full DeepSeek text graph and neural DSpark/MTP execution are **not implemented**. A standalone extracted Flash vision shard passed the 32-block tower checks (synthetic and live reference) and produced **184 × 5,120** features for the CLI still-image smoke test.
- **EXL3 quantizer:** the same 17 raw FP32 ring-order tiles at 2.5 bpw produced byte-identical `ZEXL3T01` artifacts with Zig CPU, Metal and Vulkan, **13.037 dB SQNR**. The calibrated 128×128 projection CLI smoke at 3.0 bpw wrote byte-identical safetensors on all three backends, **13.392 dB SQNR**. Unit tests cover CPU/Metal/Vulkan trellis packing across all supported rates, rate and shape checks, native dequantization, and calibrated LDLQ matrix round-trips. The GPU backends run the trellis search; LDLQ and scaling run on CPU. The output is a tile archive or a single projection, not a complete quantized checkpoint.

## Reproduction

```bash
T=/Users/thundron/Documents/development/experiments/training-ground-llms
MODEL="$T/work/qwen4_megazord/exports/Qwen4-35B-A3B-Megazord-Nano-EXL3"
HPLE="$MODEL/layer_1_ple_3.0bpw.hple"
TOKENIZER="$T/models/Qwen4-35B-A3B/tokenizer-compat"
BIN=./zig-out/bin/zord-engine
OUT=$(mktemp -d)
zig build -Doptimize=ReleaseFast
zig build --prefix "$OUT/linux" -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast
zig build --prefix "$OUT/windows" -Dtarget=x86_64-windows-gnu -Doptimize=ReleaseFast
otool -L "$BIN"
ZORD_QWEN4_CHECKPOINT="$MODEL" ZORD_QWEN4_TOKENIZER="$TOKENIZER" ZORD_NANO_HPLE="$HPLE" \
  ZORD_QWEN4_VISION_DIR="$MODEL" zig build test --summary all
ZORD_VULKAN_QWEN4_CHECKPOINT="$MODEL" ZORD_NANO_HPLE="$HPLE" zig build test-vulkan -Doptimize=ReleaseFast
zig build test-gpu-parity -Doptimize=ReleaseFast '-Dtest-filter=synthetic Qwen4 QSA'
zig build test-vulkan-quantize -Doptimize=ReleaseFast '-Dtest-filter=Vulkan native EXL3'
bash bench/native-metal.sh "$BIN" "$MODEL" "$HPLE" "$OUT/metal"
```

Generate the external v1.20.0 oracle using the environment holding MLX and `exl3_mlx` (this is not a native runtime dependency):

```bash
PY="$T/repos/mlx-stq-trainer/.venv/bin/python"
mkdir "$OUT/v120"
git archive v1.20.0 | tar -xf - -C "$OUT/v120"
(cd "$OUT/v120" && PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 "$PY" -u tests/live_v120_nano.py \
  "$MODEL" "$HPLE" "$TOKENIZER" --only oracle --oracle-tokens 64) > "$OUT/oracle.jsonl"
bash bench/native-coding.sh "$BIN" "$MODEL" "$HPLE" "$TOKENIZER" "$OUT/coding" "$OUT/oracle.jsonl"
REPO=$PWD
(cd "$OUT/v120" && PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 "$PY" "$REPO/bench/compare_native_vision.py" \
  "$REPO/zig-out/bin/zord-engine" "$MODEL" "$HPLE" "$TOKENIZER")
```
