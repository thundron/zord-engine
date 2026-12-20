# zord-engine

A zero-dependency, cross-platform LLM inference and quantization engine written in **Zig 0.17.1**. Runs natively on **Apple Silicon Metal** and **Vulkan** (macOS, Linux, Windows) with no Python, MLX, or C++ runtime dependencies.

## Features

- **Architectures:**
  - **Qwen4-35B-A3B (`qwen4_moe`):** Hybrid GDN + QSA attention, four-stream hyper-connections, file-backed `.hple` Layer-1 PLE, 256-expert EXL3 `mul1` MoE, still images and multi-frame video (3D M-RoPE ViT).
  - **DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`):** Shared compressed/indexed KV attention, four-stream mHC, 384-expert top-6 MoE, `.hple` Engram tables, SAM → DSpark speculative cascade, and still-image vision tower.
- **GPU Backends (`--backend auto|metal|vulkan`):**
  - **Metal (Apple Silicon):** Single-command-buffer concurrent decode, zero-copy `mmap` unified-memory loading, BF16/Q8/Q6 vocabulary heads, grow-on-demand paged KV cache up to 1M context (`--kv-bits 16|8|4`), Split-K FlashDecoding for long-context decode, batched `simdgroup_matrix` + causal Flash QSA long-context prefill, continuous batching (`B=1..16`), and configurable prefix KV snapshots (`--prefix-cache-mb`, 4 GiB default).
  - **Vulkan (macOS / Linux / Windows):** Runtime-loaded Vulkan 1.1 ICD with embedded SPIR-V. The Nano-EXL3 text graph supports reusable decode commands, fused attention and hyper-connections, GPU-routed EXL3, BF16/Q8/Q6 heads, eight-row prompt slabs, multi-lane serving, and SAM/tree verification. DeepSeek currently uses Vulkan for attention, not full-model offload.
- **Speculative Decoding:** Native Suffix Automaton (`--speculative sam`), tree verification (`--speculative tree`), and SAM → DSpark cascade (`--speculative cascade`).
- **Native EXL3 Quantizer (`zord-engine quantize`):** Rate-specialized `mul1` Viterbi trellis + LDLQ quantizer (`1.0–6.0 bpw`) across CPU, Metal, and Vulkan.
- **Serving & CLI:** Multi-threaded HTTP/1.1 server exposing OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`), Anthropic (`/v1/messages`), `/health`, and Prometheus `/metrics` with streaming tool calls, prefill keepalives, `reasoning_content`, peer-disconnect cancellation, persistent `~/.config/zord-engine/config.json` / `ZORD_*` configuration, and interactive multimodal `zord-chat`.

## Build

Requires **Zig 0.17.1**. Metal builds use the Xcode Metal toolchain; Vulkan builds use Vulkan headers and `glslangValidator` (pass `-Dvulkan=false` to build without Vulkan).

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/zord-engine --version
```

The install produces both `zig-out/bin/zord-engine` and `zig-out/bin/zord-chat`.

### Cross-compilation

```sh
zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast --prefix /tmp/zord-linux
zig build -Dtarget=x86_64-windows-gnu -Doptimize=ReleaseFast --prefix /tmp/zord-windows
```

## ZordIR v2

The v2 executable is separate from the default `zord-engine` build. It emits Metal source and Vulkan SPIR-V at runtime; building `v2` does not require the v1 shader compiler or Vulkan SDK. Running Vulkan requires a compatible runtime/ICD. The v2 test suite also uses `spirv-val` and, on macOS, the Xcode Metal compiler.

```sh
zig build v2 -Doptimize=ReleaseFast --cache-dir /tmp/zord-cache-v2-e2e -p /tmp/zord-out-v2-e2e
zig build check-invariants --cache-dir /tmp/zord-cache-v2-e2e
zig build test-v2 --cache-dir /tmp/zord-cache-v2-e2e --summary all

ZORD=/tmp/zord-out-v2-e2e/bin/zord-v2
"$ZORD" probe --backend auto
"$ZORD" inspect "$ONNX_MODEL"
"$ZORD" plan "$ONNX_MODEL" --backend metal
"$ZORD" run-onnx "$ONNX_MODEL" --backend metal --input-seed 42 --logits-out /tmp/onnx-metal.f32
"$ZORD" run-gguf "$GGUF_MODEL" --backend vulkan --prompt-ids 1,15043 \
  --context 130 --max-tokens 65 --cache /tmp/vulkan-verdicts.zvc --budget-s 60
"$ZORD" run-gguf "$GGUF_MODEL" --backend vulkan --prompt-ids 1,15043 \
  --context 130 --max-tokens 129 --cache /tmp/vulkan-verdicts.zvc --budget-s 0
```

Set `ZORD_ONNX_FP32`, `ZORD_ONNX_FP16`, `ZORD_ONNX_INT8`, `ZORD_GGUF_SMALL`, and/or `ZORD_GGUF_LARGE` for the optional test fixtures. No model is downloaded. `--logits-out` writes the final flat little-endian `f32` logits, for comparing backends. GGUF prefill supports streaming and tiled execution; it produces the first generated ID, so 65 generated IDs measure 64 decode steps. `setup_ns` includes device allocation, weights and JIT; `cache_load_ns` times only snapshot loading. A zero tuning budget can still use cache hits. Tuning reports classes verified and timed, not just compiled.

The executor handles a single-device, static-shape kernel subset with `f32` activations, packed linear weights, and explicit token-position KV state. Unsupported operations and representations are rejected during lowering rather than silently offloaded. A `.zgraph` directory can bind raw `shard-0.bin`, `shard-1.bin`, and so on to `model.zgraph`; a directory of just safetensors provides weight descriptors, not an executable topology. GGUF generation takes token IDs and does not apply tokenization, chat templates, or EOS stopping.

### GGUF optional attention and output features

Pass the primary `.gguf` file directly, especially in directories with projector or draft models. The separate-Q/K/V frontend uses projection shapes and validates explicit `attention.key_length` and `attention.value_length`. A nonzero `attention.sliding_window` includes the current token; absent a pattern it applies to every block. A boolean `attention.sliding_window_pattern` selects individual blocks (`true` = windowed), or a period marks the last block of each period as full attention. `rope.freq_base_swa` overrides the base on windowed blocks only.

Optional Q/K RMSNorm runs separately on each head before RoPE, an elementwise sigmoid `attn_gate.weight` gates the context before the output projection, and `post_attention_norm.weight` / `post_ffw_norm.weight` normalize sublayer outputs before their residual adds. `logit_scale` multiplies the logits before `final_logit_softcapping`. These features are selected by metadata and tensors, not architecture labels. This is support for the documented tensor layout and math, not every architecture that reuses those names.

Some exporters omit embedding normalization, the separate post-norm epsilon, or where/how RoPE is applied. Supply those explicitly when required: `--gguf-embedding-norm rms`, `--gguf-post-norm-epsilon 1e-8`, `--gguf-rope swa-only`, `--gguf-rope-layout split-half`. Defaults are no embedding norm, the model's RMS epsilon for post-norms, and adjacent-pair RoPE on all attention layers.

See the [v2.3 live GGUF verification](docs/v2.3-gguf-verification.md) for greedy parity and M4 Max benchmarks.

## Quick Start

```sh
BIN=./zig-out/bin/zord-engine
MODEL=/path/to/Qwen4-35B-A3B-Megazord-Nano-EXL3
TOKENIZER=/path/to/tokenizer-compat
HPLE="$MODEL/layer_1_ple_3.0bpw.hple"

# Inspect hardware and model metadata
"$BIN" info --model "$MODEL"

# Interactive chat (supports /image, /video, /think, /max-tokens, /stats, /reset, /quit, Ctrl-C cancel)
"$BIN" chat --model "$MODEL" --tokenizer "$TOKENIZER" --vision

# Single-shot generation and benchmarking
"$BIN" run --model "$MODEL" --hple "$HPLE" --tokenizer "$TOKENIZER" --prompt 'Write a haiku.'
"$BIN" bench --backend vulkan --model "$MODEL" --hple "$HPLE" \
  --prompt-tokens 64 --decode-tokens 64 --lm-head-bits 8 --profile

# Native EXL3 quantization
"$BIN" quantize --input weights.f32le --output weight.exl3 --rate 3 --backend auto
```

### HTTP Server

```sh
"$BIN" serve --model "$MODEL" --tokenizer "$TOKENIZER" \
  --host 127.0.0.1 --port 8000 \
  --max-batch-size 4 --kv-bits 16 --prefix-cache-size 8 --prefix-cache-mb 4096 --max-queue-depth 32
```

Supports OpenAI Chat Completions (JSON & SSE with streaming `tools`, `reasoning_effort`/`reasoning_content`, `json_object`, prefill keepalives, peer-disconnect cancellation, auto-clamped `max_tokens`, and inline image/video data URLs), OpenAI Responses, OpenAI Embeddings, Anthropic Messages (JSON & SSE), `/health`, and `/metrics`. Defaults can be stored in `$XDG_CONFIG_HOME/zord-engine/config.json` (`~/.config/zord-engine/config.json`) or `ZORD_*` environment variables. Overload returns `503` with `Retry-After`.

Since v1.25.5, omitted HTTP sampling parameters inherit server defaults, then the model's `generation_config.json`. `do_sample: true` enables sampling; missing config or `do_sample: false` defaults to greedy. All three generation endpoints accept `temperature` (0–100), `top_p` (0–1, exclusive of zero), `top_k` (0–vocabulary size), `min_p` (0–1), `presence_penalty` and `frequency_penalty` (−2–2), and `repetition_penalty` (0–2, exclusive of zero). The matching `serve` flags use hyphens (e.g. `--presence-penalty`), environment variables use uppercase (`ZORD_PRESENCE_PENALTY`), and config keys use snake_case. Precedence is request > CLI > env > server config > model config. An explicit `temperature: 0` selects argmax; penalties, if enabled, adjust only previously generated tokens. Small top-k requests normalize only the retained logits. `run` and single-lane `bench` remain greedy unless `--temperature` is supplied.

With `--vision` on Qwen4 Metal, a request can contain up to 32 ordered images or videos across user turns and tool results. The server caches visual embeddings by media content (up to 64 entries or 128 MiB); `--prefix-cache-size` also enables KV reuse across multimodal turns. Request logs show `visual_cache_hits`, `visual_cache_misses`, and `prefix_matched_tokens`. DeepSeek Flash supports one still image per request.

For multi-turn tool use, replay the assistant's `reasoning_content` alongside its text and tool calls (or replay Anthropic `thinking` blocks). Qwen4 native efforts are `xhigh`, `high`, `low`, and `off`; `medium` maps to `high`, `minimal` to `low`, and `none` is an alias for `off`. Chat Completions reports the model-tokenized reasoning count in `usage.completion_tokens_details.reasoning_tokens`. Set `stream_options.include_usage` to receive it in the final SSE usage chunk.

When `</think>` is a single model token, thinking requests briefly mask it and end-of-sequence tokens at the start. If thought tokens fall into a sustained repetition loop, the server injects `</think>` and continues answering, logging `think_loop_broken: true`. Repetitions in the final answer are not affected. For greedy requests with speculation enabled, verification resumes after `</think>` so the loop breaker can check each thought token before the next one is committed.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":32,"stream":true}'

curl http://127.0.0.1:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":32}'
```

## Apple M4 Max Benchmarks

Apple M4 Max (128 GiB), `Qwen4-35B-A3B-Megazord-Nano-EXL3` and its `3.0 bpw` HPLE, Zig `ReleaseFast`, one warmup, mean of three runs. Throughput is wall-clock tokens/s; Vulkan uses MoltenVK 1.4.2.

| Workload | Metal | Vulkan (MoltenVK) |
| --- | ---: | ---: |
| B=1 decode, BF16, 64 prompt + 64 decode | 78.56 | 58.34 |
| B=1 decode, Q8, 64 + 64 | 83.48 | 61.87 |
| B=1 decode, Q6, 64 + 64 | 87.13 | 60.86 |
| B=4 aggregate decode, BF16, 32 + 64 per lane | 146.36 | 143.92 |
| B=4 aggregate decode, Q8, 32 + 64 per lane | 147.61 | 142.43 |
| SAM, BF16, 76-token coding prompt + 64 decode | 112.75 | 110.00 |
| Tree, BF16, 76 + 64 | 106.54 | 99.26 |
| Prefill, 64 tokens, BF16 | 493.49 | 384.56 |
| Prefill, 256 tokens, BF16 | 499.01 | 384.23 |
| Prefill, 4,096 / 8,192 / 13,000 tokens, BF16 (Metal Flash QSA) | 458 / 429 / 399 | — |
| Long-context decode, 4,096 / 8,192 / 14,611 prompt tokens, BF16 (Split-K FlashDecoding) | 77.01 / 70.88 / 66.65 | — |
| BF16 ready time / peak process RSS (64 + 64) | 0.123 s / 0.836 GB | 1.81 s / 19.15 GB |
| 1M-context startup RSS / initial BF16 KV (4 slots, grow-on-demand) | 1.06 GB / 15 MiB | — |

Both backends use weight-sharing multi-row kernels for continuous batching, SAM/Tree verification, and prefill slabs up to 64 rows, accept 83.02% of SAM drafts and 67.69% of tree drafts on the pinned coding prompt, and match 64/64 exact greedy tokens in B=1, on each of four concurrent lanes, and with SAM and Tree. All six Qwen4-35B-A3B EXL3 configurations (including 5.0 bpw dense/shared Ultra, Mini, and Nano variants) are supported natively.

On the same Metal Nano-EXL3 checkpoint, HTTP sampling (`temperature: 1`, `top_k: 20`, `top_p: 0.95`, `presence_penalty: 0.5`) decoded at 72.92 tok/s with a 64-token prompt and 73.64 tok/s with a 4,096-token prompt (B=1, BF16, 192 generated tokens, mean of three runs without prefix caching or speculation).

`bench --backend vulkan --profile` replays greedy steps with GPU timestamp queries when the device and queue support them. It reports per-stage GPU timings separately from host input, encoding, descriptor handling, submission, and readback. The GPU timing run isolates some normally overlapping stages. On this model, the profiled B=1 decode uses one queue submission per token and no descriptor allocations or updates.

## Testing

```sh
zig build test
zig build test-vulkan
zig build test-gpu-parity
```

To enable live checkpoint integration tests, export `ZORD_QWEN4_CHECKPOINT`, `ZORD_QWEN4_TOKENIZER`, and `ZORD_NANO_HPLE`. For the Vulkan pinned oracle, also set `ZORD_VULKAN_QWEN4_CHECKPOINT` to the Nano-EXL3 directory. The oracle checks all 64 generated tokens against the same reference for BF16 B=1, every B=4 lane, SAM, and tree.

## License

[Apache-2.0](LICENSE)
