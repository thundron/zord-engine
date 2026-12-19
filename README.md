# zord-engine

A zero-dependency, cross-platform LLM inference and quantization engine written in **Zig 0.17.1**. Runs natively on **Apple Silicon Metal** and **Vulkan** (macOS, Linux, Windows) with no Python, MLX, or C++ runtime dependencies.

## Features

- **Architectures:**
  - **Qwen4-35B-A3B (`qwen4_moe`):** Hybrid GDN + QSA attention, four-stream hyper-connections, file-backed `.hple` Layer-1 PLE, 256-expert EXL3 `mul1` MoE, still images and multi-frame video (3D M-RoPE ViT).
  - **DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`):** Shared compressed/indexed KV attention, four-stream mHC, 384-expert top-6 MoE, `.hple` Engram tables, SAM → DSpark speculative cascade, and still-image vision tower.
- **GPU Backends (`--backend auto|metal|vulkan`):**
  - **Metal (Apple Silicon):** Single-command-buffer concurrent decode, zero-copy `mmap` unified-memory loading, BF16/Q8/Q6 vocabulary heads, batched `simdgroup_matrix` prefill, continuous batching (`B=1..16`), and prefix KV snapshots.
  - **Vulkan (macOS / Linux / Windows):** Runtime-loaded Vulkan 1.1 ICD with embedded SPIR-V. The Nano-EXL3 text graph supports reusable decode commands, fused attention and hyper-connections, GPU-routed EXL3, BF16/Q8/Q6 heads, eight-row prompt slabs, multi-lane serving, and SAM/tree verification. DeepSeek currently uses Vulkan for attention, not full-model offload.
- **Speculative Decoding:** Native Suffix Automaton (`--speculative sam`), tree verification (`--speculative tree`), and SAM → DSpark cascade (`--speculative cascade`).
- **Native EXL3 Quantizer (`zord-engine quantize`):** Rate-specialized `mul1` Viterbi trellis + LDLQ quantizer (`1.0–6.0 bpw`) across CPU, Metal, and Vulkan.
- **Serving & CLI:** Multi-threaded HTTP/1.1 server exposing OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`), Anthropic (`/v1/messages`), `/health`, and Prometheus `/metrics`, plus interactive multimodal `zord-chat`.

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

## Quick Start

```sh
BIN=./zig-out/bin/zord-engine
MODEL=/path/to/Qwen4-35B-A3B-Megazord-Nano-EXL3
TOKENIZER=/path/to/tokenizer-compat
HPLE="$MODEL/layer_1_ple_3.0bpw.hple"

# Inspect hardware and model metadata
"$BIN" info --model "$MODEL"

# Interactive chat (supports /image, /video, /stats, /reset, /quit, --thinking)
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
  --max-batch-size 16 --max-queue-depth 32
```

Supports OpenAI Chat Completions (JSON & SSE, `tools`, `json_object`, inline image/video data URLs), OpenAI Responses, OpenAI Embeddings, Anthropic Messages (JSON & SSE), `/health`, and `/metrics`. Overload returns `503` with `Retry-After`.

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
| B=1 decode, BF16, 64 prompt + 64 decode | 78.56 | 29.02–36.25 |
| B=1 decode, Q8, 64 + 64 | 83.48 | 37.80 |
| B=1 decode, Q6, 64 + 64 | 87.13 | 37.78 |
| B=4 aggregate decode, BF16, 32 + 64 per lane | 146.36 | 32.21 |
| B=4 aggregate decode, Q8, 32 + 64 per lane | 147.61 | 29.51 |
| SAM, BF16, 76-token coding prompt + 64 decode | 112.75 | 27.35 |
| Tree, BF16, 76 + 64 | 106.54 | 23.52 |
| Prefill, 64 tokens, BF16 / Q8 / Q6 | 493.49 / 497.06 / 497.16 | 41.99–55.43 / 53.40 / 53.87 |
| Prefill, 256 tokens, BF16 | 499.01 | 46.44 |
| BF16 ready time / peak process RSS (64 + 64) | 0.123 s / 0.836 GB | 1.812–2.536 s / 19.149–19.154 GB |

Ranges show two independent BF16 Vulkan runs with the same settings.

Both backends accepted 83.02% of SAM drafts and 67.69% of tree drafts on the pinned coding prompt. The BF16 Vulkan oracle matched 64/64 tokens in B=1, on each of four concurrent lanes, and with SAM and tree. The Vulkan verifier submits one command buffer per candidate tree, but evaluates nodes in order with resident prefix copies; neither it nor the multi-lane decode path uses Metal's batched target kernels.

`bench --backend vulkan --profile` replays greedy steps with GPU timestamp queries when the device and queue support them. It reports per-stage GPU timings separately from host input, encoding, descriptor handling, submission, and readback. The GPU timing run isolates some normally overlapping stages. On this model, the profiled B=1 decode uses one queue submission per token and no descriptor allocations or updates.

## Testing

```sh
zig build test
zig build test-vulkan
zig build test-gpu-parity
```

To enable live checkpoint integration tests, export `ZORD_QWEN4_CHECKPOINT`, `ZORD_QWEN4_TOKENIZER`, and `ZORD_NANO_HPLE`. For the Vulkan pinned oracle, also set `ZORD_VULKAN_QWEN4_CHECKPOINT` to the Nano-EXL3 directory. The oracle checks all 64 generated tokens against the same reference for BF16 B=1, every B=4 lane, SAM, and tree.

## License

[MIT](LICENSE)
