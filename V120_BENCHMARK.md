# zord-engine 1.20.0: live Nano-EXL3 verification

Apple M4 Max (128 GB), `Qwen4-35B-A3B-Megazord-Nano-EXL3`, with the model's `layer_1_ple_3.0bpw.hple`. The v1.18.0 column is the historical comparison reported with v1.19.0, not a new run. The v1.19.0 source was rerun on this host for the middle column. A dash means not measured.

## Throughput (tokens/s)

| Workload | 1.18.0 historical | 1.19.0 rerun | 1.20.0 |
| --- | ---: | ---: | ---: |
| B=1 greedy, BF16 head | 32.55 | 44.41 | 61.45 |
| B=1 greedy, Q8 head | — | 48.30 | 69.01 |
| B=1 greedy, Q6 head | — | 48.84 | 69.78 |
| B=4 continuous, BF16 head, aggregate | 47.43 | 73.64 | 78.77 |
| Cascade, coding prompt | 69.07 | 79.59 | 86.09 |
| Tree, coding prompt | 33.42 | 53.16 | 55.27 |

B=1 is the mean of two 64-token decode runs after a 64-token prompt; prefill is excluded. B=4 uses four independent 32-token prompts and 32 timed decode steps. Cascade and Tree rates include prefill, use 64 new tokens, and report the median of three warmed runs. The upstream `exl3_mlx` projection oracle with independent experts matched **64/64** coding tokens in each of regular Qwen4 decode, generation, Cascade and Tree.

## Operation-group replays (ms)

One evaluation for all the captured real-weight calls in each row, **no per-layer fences**. Times include MLX command encoding and completion wait; they are not hardware timestamps. Inputs are materialized before the timed replays and calls in different rows have different dependency chains. The rows do not sum to end-to-end time, and this is not the earlier per-subsystem Metal micro-profile. No v1.18.0 replays are available.

| Real operation group | 1.19.0 | 1.20.0 |
| --- | ---: | ---: |
| 80 HC, including residual injections | 7.4757 | 1.8073 |
| 40 MLP HC input calls | 4.1949 | 1.0255 |
| 40 router calls | 0.7602 | 0.3218 |
| 40 shared experts | 1.9421 | 0.5198 |
| 40 routed experts | 1.8614 | 1.6994 |
| 30 GDN calls without HC | 2.8519 | 2.3117 |
| 10 QSA calls without HC | 1.2796 | 1.2667 |
| BF16 head | 2.1830 | 2.1903 |
| Q8 head | 1.2063 | 1.2125 |
| Q6 head | 0.9943 | 0.9812 |
| Complete step, graph construction | 1.3733 | 1.1964 |
| Complete step, evaluation | 20.3078 | 14.0481 |

The 1.20.0 MLP HC includes the preceding attention's residual injection. The 1.20.0 routed replay also includes the shared-output merge, taking an already materialized shared output. The GDN B/A weight packing was already present in 1.19.0; the new GDN launch replaces the single-row convolution and activation, updating the convolution tail in the same pass.

## Decisions from A/B tests

- **Multi-row HC:** on this Metal/MLX configuration, fusing up and collapse without changing the separate native BF16 down/injection GEMMs moved B=4 from **69.12 to 79.15 tok/s**, Cascade from **74.92 to 83.46 tok/s**, and Tree from **50.12 to 54.74 tok/s** in a separate three-run median A/B. It matched 128/128 B=4 tokens and both 64-token speculative sequences against the unfused multi-row path. The default enables this only on the tested GPU architecture and MLX version. A packed down/injection GEMM was rejected for multi-row use because it changed rounding.
- **Router:** over 40 captured layers the distributed BF16-load/FP32-dot path took **0.3166 ms**, with identical IDs and weights in all 40 rows. Native BF16-output GEMV plus the same top-k took **0.3285 ms** and matched the ordered IDs in only 17/40 rows. Native FP32 GEMV with precast weights plus fused top-k took **0.4099 ms** and matched all 40. The selected path did not reach the 0.25 ms goal.
- **Shared expert:** the two-pass kernel took **0.5338 ms** vs **1.9613 ms** for the legacy path on the same captured activations, with all 40 output rows bit-exact. The existing EXL3 SRAM core with scalar gating took **12.4537 ms** and was not bit-exact, so it remains off this path. This was not a new single-dispatch scalar-gated SRAM kernel.
- **Routed expert:** the same-input A/B measured **1.8524 ms** through `forward_moe`, **1.8472 ms** through `_forward_resident`, and **1.6947 ms** with fused rotation and the new merge. The previous resident kernel already fused SwiGLU into its down pass. The bypass did not reproduce the earlier 1.07 ms validation/dispatch gap under this replay protocol. An experimental B=4 all-GPU routed path hit **113.26 tok/s** on a separate 48-step test, but matched only 88 of 128 greedy tokens against the existing grouped path, so it was not enabled.
- **Lookahead:** bundling the next embedding with sampling changed medians from **60.96 → 60.43 tok/s** at B=1 and **79.16 → 79.09 tok/s** at B=4 (three runs per mode, 96 and 64 decode steps respectively). The bundled path is opt-in (`ZORD_ASYNC_HOST_EMBEDDINGS=1`), not a demonstrated speedup. File-backed PLE still requires the sampled token ID on the host. The B=4 lookahead is for fixed lanes; the continuous scheduler still handles admissions and cancellations at token boundaries.

## Release checks

- `PYTHONPATH=. repos/mlx-stq-trainer/.venv/bin/pytest tests/ -k 'not slow and not live'`: **442 passed**, 103 deselected.
- Applying the same filter to `zord_engine/tests/`: **48 passed**, 21 deselected.
- Zig 0.17.1 clean `ReleaseFast` builds of `libzord_vk.dylib` and `libzord_io.dylib` completed without warnings. Native Vulkan CPU and MoltenVK GPU tests, Zig I/O tests, and `spirv-val` on the updated HC and router shaders passed.

## Reproduction

```sh
MODEL=work/qwen4_megazord/exports/Qwen4-35B-A3B-Megazord-Nano-EXL3
HPLE="$MODEL/layer_1_ple_3.0bpw.hple"
TOKENIZER=models/Qwen4-35B-A3B/tokenizer-compat
PY=repos/mlx-stq-trainer/.venv/bin/python
for mode in oracle profile router moe throughput async; do
  PYTHONPATH=. "$PY" tests/live_v120_nano.py "$MODEL" "$HPLE" "$TOKENIZER" --only "$mode"
done
for bits in 8 6; do
  for mode in profile throughput; do
    PYTHONPATH=. "$PY" tests/live_v120_nano.py "$MODEL" "$HPLE" "$TOKENIZER" --only "$mode" --lm-head-bits "$bits"
  done
done
```
