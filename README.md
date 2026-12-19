# zord-engine

A zero-dependency, cross-platform LLM inference and quantization engine written in **Zig 0.17.1**. Runs natively on **Apple Silicon Metal** and **Vulkan** (macOS, Linux, Windows) with no Python, MLX, or C++ runtime dependencies.

## Features

- **Architectures:**
  - **Qwen4-35B-A3B (`qwen4_moe`):** Hybrid GDN + QSA attention, four-stream hyper-connections, file-backed `.hple` Layer-1 PLE, 256-expert EXL3 `mul1` MoE, still images and multi-frame video (3D M-RoPE ViT).
  - **DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`):** Shared compressed/indexed KV attention, four-stream mHC, 384-expert top-6 MoE, `.hple` Engram tables, SAM → DSpark speculative cascade, and still-image vision tower.
- **GPU Backends (`--backend auto|metal|vulkan`):**
  - **Metal (Apple Silicon):** Single-command-buffer concurrent decode, zero-copy `mmap` unified-memory loading, BF16/Q8/Q6 vocabulary heads, batched `simdgroup_matrix` prefill, continuous batching (`B=1..16`), and prefix KV snapshots.
  - **Vulkan (macOS / Linux / Windows):** Runtime-loaded Vulkan ICD with embedded SPIR-V compute shaders (compiled via `glslangValidator`).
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

# Inspect hardware and model metadata
"$BIN" info --model "$MODEL"

# Interactive chat (supports /image, /video, /stats, /reset, /quit, --thinking)
"$BIN" chat --model "$MODEL" --tokenizer "$TOKENIZER" --vision

# Single-shot generation and benchmarking
"$BIN" run --model "$MODEL" --tokenizer "$TOKENIZER" --prompt 'Write a haiku.'
"$BIN" bench --model "$MODEL" --prompt-tokens 64 --decode-tokens 64 --lm-head-bits 8

# Native EXL3 quantization
"$BIN" quantize --input weights.f32le --output weight.exl3 --rate 3 --backend auto
```

### HTTP Server

```sh
"$BIN" serve --model "$MODEL" --tokenizer "$TOKENIZER" \
  --host 127.0.0.1 --port 8000 \
  --max-batch-size 16 --max-queue-depth 32 --prefix-cache-size 8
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

Measured on Apple M4 Max (128 GiB) with `Qwen4-35B-A3B-Megazord-Nano-EXL3` (`11.0 GB` active) and its `3.0 bpw` `.hple` table (mean of three warmed runs, Metal `ReleaseFast`):

| Workload | Throughput |
| --- | ---: |
| `B=1` Greedy (BF16 / Q8 / Q6 `lm_head`, 64 + 64) | **77.78 / 82.50 / 85.58 tok/s** |
| `B=1` Speculative SAM / Tree (coding prompt, 64/64 exact) | **111.62 / 105.73 tok/s** |
| `B=4` Continuous Batch Aggregate (Q8, 32 + 32/lane) | **146.24 tok/s** |
| Prefill (64 tokens, Q6) | **496.16 tok/s** |
| Fresh-process BF16 model ready / Peak CPU RSS | **0.13 s / 0.76–0.84 GB** |

## Testing

```sh
zig build test
zig build test-vulkan
zig build test-gpu-parity
```

To enable live checkpoint integration tests, export `ZORD_QWEN4_CHECKPOINT`, `ZORD_QWEN4_TOKENIZER`, and `ZORD_NANO_HPLE`.

## License

[MIT](LICENSE)
