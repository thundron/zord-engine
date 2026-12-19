# zord-engine 1.22.0

## Standalone Zig executable

The repository-root build produces `zig-out/bin/zord-engine` with Zig 0.17.1. It embeds its Metal and SPIR-V shaders and does not require Python, MLX, or C++ at runtime. Apple Silicon needs Xcode's Metal tools at build time. Building Vulkan needs the Vulkan headers and `glslangValidator`; the executable loads the Vulkan driver at runtime. Use `-Dvulkan=false` for a Metal-only build without those build tools.

```sh
zig build -Doptimize=ReleaseFast
zig build test
./zig-out/bin/zord-engine --version
./zig-out/bin/zord-engine info --backend auto
./zig-out/bin/zord-engine info --backend vulkan
./zig-out/bin/zord-engine run --model "$MODEL" --hple "$MODEL/layer_1_ple_3.0bpw.hple" \
  --tokenizer "$TOKENIZER" --prompt 'Write a Fibonacci function in Zig.' --max-tokens 64
./zig-out/bin/zord-engine bench --model "$MODEL" --hple "$MODEL/layer_1_ple_3.0bpw.hple" \
  --prompt-tokens 64 --decode-tokens 64 --warmup 1 --runs 3 --lm-head-bits 16 --profile
./zig-out/bin/zord-engine bench --model "$MODEL" --hple "$MODEL/layer_1_ple_3.0bpw.hple" \
  --prompt-tokens 64 --decode-tokens 64 --batch-size 4 --lm-head-bits 8
```

- **Metal:** Qwen4 Nano-EXL3 greedy and sampled generation, BF16/Q8/Q6 heads, B=1 concurrent dispatch and lookahead, and a B=4 greedy benchmark with independent stream state. `--serial` and `--no-lookahead` disable the B=1 optimizations. `--profile` measures stage timestamps with split submissions plus a paired unsplit decode.
- **Speculation:** `run` and `bench` accept `--speculative sam|tree` and optional `--draft-tokens` (default 4). Verification and prefix commit are greedy, Metal-only, B=1, with BF16 or Q8 heads. `bench` reports real accepted drafts and target submissions, including ordinary advances when no draft exists.
- **Vulkan:** `--backend auto` selects Metal on macOS and Vulkan on Linux/Windows. Explicit backends do not fall back. The Vulkan text graph supports the Nano export, B=1 serial inference, and the BF16 head. It does not support Metal profiling or speculative options. See [the Vulkan build notes](zord_engine/vulkan/NATIVE.md).
- **Vision:** `run --image image.png` or `run --video frame1.jpg,frame2.jpg,...` prepends one visual attachment to the raw prompt on Metal/Qwen4. The video input is already sampled frames, not a container. `vision` runs the Qwen4 or DeepSeek tower without loading the text model and writes a `features` F32 safetensors matrix. Supported inputs include noninterlaced 8-bit PNG, baseline JPEG, and PPM. The **DeepSeek text forward is not available**; `info --model DIR` distinguishes its checkpoint layouts without treating them as Qwen4.
- **Quantization:** `quantize --input F32LE --output FILE --rate 2.5 [--backend auto|cpu|metal|vulkan]` encodes ring-order EXL3 tiles. With `--in-features K --out-features N`, it writes a single input-major projection as safetensors. Optional `--hessian F32LE` supplies the K×K input Gram matrix for LDLQ. GPU backends run the trellis search; LDLQ and scaling run in Zig on the CPU. Tile and projection artifacts are not complete checkpoints.

See [the 1.22.0 verification report](V122_PURE_ZIG_BENCHMARK.md) and [the 1.21.1 baseline](V121_PURE_ZIG_BENCHMARK.md).

## Existing Python package (1.20.0)

The existing Python package and its APIs remain unchanged. It is a hybrid MoE inference engine with native Zig/Vulkan and optional MLX/Metal for **Qwen4-35B-A3B** (`qwen4_moe`) and **DeepSeek-V4.1-Flash-1214** (`deepseek_v4`). Qwen4 combines gated delta networks (GDN), QSA, per-layer embeddings (PLE) and routed experts. DeepSeek combines compressed latent attention (MLA), Engram embeddings and routed experts. Both use multi-stream hyper-connections and expose Anthropic Messages, OpenAI Responses, chat completions, and embeddings.

## 1.20.0 feature matrix

| Feature | MLX / Metal Turbo | Native Vulkan |
| --- | --- | --- |
| Qwen4 GDN/QSA/PLE and DeepSeek MLA/Engram | Compiled single-row decode, operation-group megakernels (fused HC, fused router top-k, 2-pass EXL3 shared/routed MoE, fused GDN conv), and batched shared projections | Pure Zig 0.17.1 runtime; compatible 40-layer resident decode in one submission |
| EXL3 `mul1` inference and quantizer | Rate-specialized packed inference (matching native Q4 chain latency); reduced-state Metal tile quantizer | Rate-specialized packed inference (`1.0–6.0 bpw`); Vulkan tile quantizer through Zig |
| HayateQuant `.hple` | Pre-Layer-0 file-backed PLE/Engram (`0.14 ms` lookup) | File-backed PLE/Engram via Zig I/O |
| Optional quantized `lm_head` | `--lm-head-bits 8` or `6` (`1.21 ms` / `0.98 ms` on 248K vocab) | Supported |
| Vision and video | Qwen4 images and sampled frames; DeepSeek still images | Supported Qwen4 images and sampled frames; DeepSeek still images |
| SAM, Cascade and Tree speculative decode | SAM, neural Cascade (MTP/DSpark) and tree verification on compatible KV | SAM and Cascade with target fallback; native tree mode falls back to linear verification |
| Chunked prefill, Q4/Q8 KV, prefix cache | Supported | Supported; packed KV uses host-managed cache |
| Continuous batching | 1–16 independent text streams share dense, fused HC, shared-expert and routed projection work | Same scheduling API; per-state Vulkan decode fallback |
| OpenAI and Anthropic APIs, `zord-chat` | Supported | Supported |

### Verified Apple M4 Max throughput (`Qwen4-35B-A3B-Megazord-Nano-EXL3`, `11.0 GB` active)

| Workload | v1.18.0 | v1.19.0 | **v1.20.0** |
| --- | ---: | ---: | ---: |
| `B=1` greedy (BF16 `lm_head`) | `32.55 tok/s` | `44.41 tok/s` | **`61.45 tok/s`** |
| `B=1` greedy (`--lm-head-bits 8`) | — | `48.30 tok/s` | **`69.01 tok/s`** |
| `B=1` greedy (`--lm-head-bits 6`) | — | `48.84 tok/s` | **`69.78 tok/s`** |
| `B=4` Continuous Batch (aggregate) | `47.43 tok/s` | `73.64 tok/s` | **`78.77 tok/s`** |
| `Cascade` Speculative (coding) | `69.07 tok/s` | `79.59 tok/s` | **`86.09 tok/s`** |
| `Tree` Speculative (coding) | `33.42 tok/s` | `53.16 tok/s` | **`55.27 tok/s`** |

All modes verified **64/64 exact greedy token parity** against upstream `exl3_mlx`. See [V120_BENCHMARK.md](V120_BENCHMARK.md) for un-fenced subsystem replays (`80× HC`: `7.48 ms → 1.81 ms`, `40× shared`: `1.94 ms → 0.52 ms`, `40× router`: `0.76 ms → 0.32 ms`, `40× routed`: `1.70 ms`) and reproduction commands.

Released under the [MIT License](LICENSE).

## Install and run

From the repository root, on an MLX-capable host:

```sh
python -m pip install './zord_engine[metal,vision]'
zord-engine --version
zord-engine info
zord-engine bench --synthetic --prefill-chunk 5 --kv-bits 8 --prompt-tokens 19
zord-engine serve --synthetic-deepseek --prefill-chunk 512 --kv-bits 4 --speculative cascade
```

The `chat`, `serve`, `bench`, and `quantize` subcommands have aliases `zord-chat`, `zord-serve`, `zord-bench`, and `zord-quantize`. `python -m zord_engine.cli` also works. The base install needs NumPy, not MLX. Install `[metal]` for the legacy MLX/Metal runtime and checkpoint loaders, `[vision]` for Pillow media preprocessing, and `[dev]` for pytest and packaging tools. Native Metal and Vulkan `mul1` inference do not require `exl3_mlx`. No checkpoints or compiled libraries are bundled.

Model selectors include `--qwen4-exl3-dir`, `--deepseek-exl3-dir`, `--megazord-dir` (resident Hadamard-GPTQ Qwen4), and `--model-dir` + `--slabs-dir` (tiered BF16 Qwen4). Use `--hple` for the matching packed PLE/Engram table. `--backend vulkan` supports the EXL3, resident and synthetic modes, not tiered BF16 Qwen4. The model still uses MLX for operations not offloaded to Vulkan. With `--megazord-dir`, `--dense-bits 4|6|8` selects MLX-format affine dense weights; `--backend vulkan` runs their projections on Vulkan while embedding lookups remain on MLX.

### Local multimodal chat

```sh
zord-chat --synthetic --prompt 'hello' --max-tokens 8
printf 'hello\n/stats\n/reset\n/quit\n' | zord-engine chat --synthetic --backend vulkan-native
zord-chat --qwen4-exl3-dir <completed-export> --backend metal --kv-bits 8 --thinking
```

Without `--prompt`, chat reads one message per line and retains conversation history. Use `/image PATH` or `/video FRAME1,FRAME2,...` (or `/video DIR`) to attach local media to the next prompt. Directory frames are read in lexical order; video containers are not decoded. Qwen4 supports images and sampled frames when a vision tower is loaded; DeepSeek supports still images only. Synthetic models are text-only. Use `/stats` for last-turn throughput, time to first token, KV compression, speculative acceptance and peak RSS; `/reset` clears the conversation and queued attachments; `/quit` or EOF exits. Media turns replay their attachments and bypass speculative decoding. `--speculative` by itself enables legacy prompt lookup; use `--speculative sam` for the incremental suffix matcher or `--speculative cascade` to also use a supported neural draft head.

### Native Vulkan inference (no MLX)

Install the base package (`python -m pip install ./zord_engine`) and build `libzord_vk` as described below. For real-checkpoint serving, install `./zord_engine[tokenizer]` to read the exported Hugging Face tokenizer. `vulkan-native` runs Qwen4 GDN/QSA, DeepSeek MLA, and dense or packed routed experts using the Zig/Vulkan compute library. Chunked prefill uses host-managed state; compatible unquantized decode promotes the causal state to resident Vulkan buffers. No MLX runtime or Metal kernels are involved.

```sh
python -m zord_engine.cli info --vulkan-probe
python -m zord_engine.bench --synthetic --backend vulkan-native --prompt-tokens 4 --decode-tokens 2
python -m zord_engine.bench --synthetic-deepseek --backend vulkan-native --prompt-tokens 4 --decode-tokens 2
python -m zord_engine.server --synthetic --backend vulkan-native
```

Both `server` and `bench` accept `--backend vulkan-native` with `--megazord-dir`, `--qwen4-exl3-dir`, or `--deepseek-exl3-dir`. For example:

```sh
python -m zord_engine.server --backend vulkan-native --megazord-dir <export> \
  --prefill-chunk 128 --kv-bits 16 --prefix-cache-size 4 --speculative sam
python -m zord_engine.bench --backend vulkan-native --deepseek-exl3-dir <export> --kv-bits 16
```

The Megazord loader reads `dense.safetensors`, `routed_L*.safetensors`, `config.json`, and `quantization_config.json`. EXL3 loaders consume sharded `mul1` weights in the existing Zord export layouts (DeepSeek uses the MLA/HC export, not the raw Flash checkpoint). The corresponding Python functions are `load_vulkan_megazord_qwen4`, `load_vulkan_qwen4_exl3`, and `load_vulkan_deepseek_exl3` in `zord_engine.vulkan_loader`. File-backed PLE (`--hple` for Qwen4) requires `libzord_io`. Python callers can also convert existing weight containers via `zord_engine.vulkan_runtime.from_qwen4_weights` or `from_deepseek_weights`. Call `state.close()` for an individual request when finished, or close the runtime to release its weights, scratch, and any remaining request buffers.

Native inference supports chunked prefill, Q4/Q8 KV, prefix snapshots, and batched greedy verification with `--speculative sam`, `cascade`, or `prompt_lookup`. Prefix snapshots are off by default for the native CLI server; use `--prefix-cache-size` to opt in, or `--prefix-cache` in the benchmark. Cascade uses SAM and falls back to ordinary target decoding on native Vulkan; neural drafters (MTP/DSpark) and legacy Hayate KV compression remain on MLX paths. Real checkpoints require enough memory for their weights: persistent buffers avoid repeated uploads but do not make a checkpoint smaller.

### Qwen4 Nano-EXL3 quick-start

Use a **completed** `Qwen4-35B-A3B-Megazord-Nano-EXL3` export with its tokenizer, `dense.safetensors`, all 40 routed shards, and a matching packed `.hple` table. An export still being quantized is not serveable. After installing Zig/Vulkan and the tokenizer extra, start the MLX-free server:

```sh
export NANO=work/qwen4_megazord/exports/Qwen4-35B-A3B-Megazord-Nano-EXL3
export HPLE=/path/to/layer_1_ple_table.hple
python -m zord_engine.server --backend vulkan-native --qwen4-exl3-dir "$NANO" \
  --hple "$HPLE" --prefill-chunk 128 --max-queue-depth 16
```

On an Apple Silicon host with MLX installed, use `--backend metal` for the same export. Metal decodes packed `mul1` weights directly in registers for both single-token and batched inference. Single-request routed inference uses a GPU-resident bitrate index without reading back expert IDs. Continuous batching can instead read the compact route list to group shared experts. Larger experts split work across Hadamard blocks and pass only the rotated down-input between the gate/up and down kernels. File-backed PLE/Engram and compressed MLA caches can still impose host dependencies. Use `--vision-model-dir` to add a separate vision tower. To exercise the API without checkpoint or tokenizer files, use `--synthetic` (or `--synthetic-deepseek`) instead.

The native safetensors loader validates headers before mapping payloads, then uses read-only `mmap` views for tensors that need no conversion. This avoids copying each tensor into a temporary Python byte buffer. It applies `F_NOCACHE` on macOS and `MADV_SEQUENTIAL` while loading, then `MADV_DONTNEED` and, where available, `POSIX_FADV_DONTNEED` after initial upload. These are best-effort OS hints, not a guarantee of zero page-cache residency. GPU upload and format conversion still take time and memory. Close the runtime when finished; callers holding borrowed NumPy views can keep their individual mappings alive longer. Do not modify shard files in place while they are mapped. For a header-only check of a partial Nano export, call `zord_engine.vulkan_loader.inspect_vulkan_qwen4_exl3(path, routed_layers=(0,))`; this reads `dense.safetensors` and `routed_L00.safetensors` headers without requiring the HPLE file or initializing Vulkan.

## Embeddings, request queue, and metrics

`POST /v1/embeddings` accepts `input` as a non-empty string or a batch of non-empty strings. It returns one indexed L2-normalized vector per input, in input order, from the final token's hidden state **before** the vocabulary projection. Both model families support embeddings on Metal and native Vulkan. These are language-model hidden states, not embeddings from a separately trained retrieval head. The default `encoding_format` is `float`; `base64` returns little-endian FP32 bytes. `usage.prompt_tokens` and `usage.total_tokens` count the tokens across the batch.

```sh
curl -s http://127.0.0.1:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B","input":["First document","Second document"]}'
curl -s http://127.0.0.1:8000/metrics
```

### Continuous text batching

```sh
zord-serve --synthetic --max-batch-size 8 --max-queue-depth 16
for b in 1 2 4 8; do python -m zord_engine.bench --synthetic --batch-size "$b"; done
```

OpenAI Chat Completions, Anthropic Messages and OpenAI Responses text requests share the same 1–16 decode slots (default **8**). The scheduler admits FIFO requests at token boundaries, reuses prefix snapshots, streams each lane as it generates, and immediately makes room for requests waiting behind an EOS or token limit. A disconnected client is cancelled at the next scheduler boundary; in-flight model work is not interrupted. `--max-queue-depth` defaults to 16 *waiting* requests (`0` allows immediate admissions only); a full queue returns HTTP 503. Vision requests and embeddings use the same FIFO but run exclusively. A server configured for speculative decoding uses the existing single-request path. Responses include `X-Request-Id` and `X-Powered-By: zord-engine/1.18.0`.

Python: `runtime.decode_batch(token_ids, states)` consumes one token per **distinct** state and returns `[B, vocab_size]` FP32 logits. `decode_batch_tokens(..., temperatures=..., top_ps=..., rngs=...)` returns just the sampled IDs on MLX; use a NumPy generator per sampled row or `None` for greedy rows. KV lengths, rotary positions, recurrence and n-gram history are independent. Shared projections use one batch of activation rows, and routed weights are grouped by expert. The grouped packed EXL3 path reads the compact routing IDs for dispatch; full activations and vocabulary logits stay on the device on the sampled Metal path. Native Vulkan exposes the same API with a per-state fallback, not a shared-weight multi-state graph. `ContinuousBatchScheduler` can also be used as a context manager outside HTTP; cancel or close abandoned request iterators.

`--batch-size` in the benchmark measures fixed-width aggregate decode, excluding prefill. Sharing weights can improve throughput when single-stream decode is bandwidth bound, but actual scaling depends on cache lengths, routing overlap, the backend, and the checkpoint. Tiny synthetic throughput does not establish a full-model DRAM-roofline speedup.

`GET /v1/metrics` returns JSON. `GET /metrics` returns Prometheus text with the `zord_engine_` prefix. Alongside request, queue, prefill, decode, KV, speculative and RSS metrics, both expose `active_batch_size`, `max_batch_size_seen`, `avg_batch_size`, `batched_decode_steps`, `total_batched_tokens`, and `aggregate_tok_per_sec` (positions per second of batch decode, excluding prefill). Batch and queue metrics are live; other runtime metrics are refreshed between model operations. `kv_cache_bytes` reports the last measured state, not the process-wide cache allocator size.

## Native Messages and Responses APIs

```sh
curl -s http://127.0.0.1:8000/v1/messages -H 'Content-Type: application/json' \
  -d '{"model":"local","system":"Be concise.","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
curl -Ns http://127.0.0.1:8000/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"local","instructions":"Be concise.","input":"Hello","max_output_tokens":32,"stream":true}'
```

- **`/v1/messages`** accepts text, inline base64 images on vision-capable models, and custom tools with `input_schema`. To continue a tool turn, include the assistant's `tool_use` block in history and send a user `tool_result` with the matching `tool_use_id`. Tools run on the client, not the server. Streaming uses Anthropic's named message and content-block events, including `input_json_delta` for tool arguments. Extended thinking, hosted tools, and custom stop sequences are not implemented.
- **`/v1/responses`** accepts a text string or a message array, optional `instructions`, and text-generation options. It is stateless: replay prior messages in `input`. The endpoint does not store responses or implement tools. SSE includes `response.output_text.delta` plus `response.completed` on a normal stop or `response.incomplete` when `max_output_tokens` is reached.

Neither endpoint sends a `[DONE]` sentinel. Structured generation is buffered for tool validation; plain text streams incrementally when the tokenizer supports streaming decode, otherwise it is decoded as a whole to avoid corrupting split UTF-8 characters.

## Chat tools and JSON mode

`POST /v1/chat/completions` accepts OpenAI `tools` (type `function`) and `tool_choice` (`auto`, `none`, `required`, or a named function object). The server advertises the active definitions in the system prompt and recognizes Qwen4 `<tool_call>` blocks and DeepSeek DSML, legacy tool delimiters, and JSON tool envelopes. It returns `message.tool_calls` with JSON-string `function.arguments` and `finish_reason: "tool_calls"`; with SSE, calls arrive in indexed `delta.tool_calls` chunks. To continue, append the returned assistant message and a `{"role":"tool","tool_call_id":"call_…","content":"…"}` result for each call. The server never executes tools.

Use `response_format: {"type":"json_object"}` for a validated JSON object in `message.content` (or its SSE delta). This is prompt-based, not constrained decoding or JSON Schema enforcement. Structured requests buffer the generation before sending a response so invalid output can return HTTP 502; ordinary chat still streams token by token.

## Long-context prefill and KV cache

- **`--prefill-chunk TOKENS`** evaluates contiguous prompt blocks and carries KV, recurrent, convolution and draft-feature state across them. Only the final token reaches the LM head. Attention streams fixed-size key tiles with online softmax, so temporary language-model activation workspace for a fixed chunk size does not grow with the prefix. KV, token history, and media features still grow with their inputs; chunking does not change model context limits or the quadratic work of dense attention over a full prompt. The 128K–1M use case is a memory strategy, not a measured throughput or capacity guarantee.
- **`--kv-bits 16|8|4`** selects uncompressed storage (the default) or affine Q8/Q4. GPU-native KV is the default in `bench` and `serve`, including Megazord and Qwen4 EXL3 runs with `--dense-bits 6`. On native Vulkan, use `16` to enable resident decode. Its shader interface uses FP32 storage, including when model arithmetic emulates BF16 or FP16. Q4/Q8 still use the host-managed cache path. With 16-bit scales and biases, group size 64 uses **1.88× (Q8)** or **3.56× (Q4)** less active storage than BF16; group size 32 and padding for tiny/unaligned dimensions have more overhead. This is not a GGML `Q8_0`/`Q4_0` serialization format.
- Qwen4 appends K/V by physical token position, independently of mRoPE coordinates. DeepSeek stores only the normalized MLA latent and shared rotary key. Standard Metal caches reserve 256 rows at a time and grow geometrically. Decode updates a slice at the device position and masks unused capacity; rollback changes the logical length without copying the prefix. Compressed caches retain their existing layouts and kernels. Native Vulkan's resident KV grows on device without downloading the prefix.
- Prefix cache entries retain one terminal KV snapshot plus bounded causal checkpoints (four positions and 1 MiB of auxiliary state per entry by default). A divergent prompt can rewind to a retained position without re-prefilling those tokens. This restores GDN/PLE/Engram state and draft features along with the KV length; it never tries to rewind recurrence from KV alone. For older positions, reuse stops at the longest saved boundary (e.g. the system prompt). `PrefixStateCache` exposes `rewind_tokens` and `rewind_bytes` for Python callers. The exact greedy continuation is tested against cold prefill on both backends; FP32 logits can differ slightly when the kernel schedule changes.
- Native KV metrics use active payload bytes (including metadata for packed storage). The DeepSeek BF16 comparison uses expanded MHA, not the allocator capacity of its latent cache. The numbers exclude scratch, spare capacity, and storage invalidated by rollback. On MLX paths, use `--kv-hayate K,V` to opt in to the legacy CPU codec. This option is mutually exclusive with `--kv-bits`. When memory is tight, consider disabling retained prefix snapshots (`zord-serve --prefix-cache-size 0`).

## Inference paths

**Packed projections (v1.17).** For up to eight rows, Metal and compatible Vulkan devices decode `mul1` directly from 128-bit trellis loads. Each workgroup produces a full 128-column block and applies the signed input and output Had128 transforms without a device-global rotation buffer or separate transform dispatch. Larger batches keep the existing prefill path. Vulkan BF16 GEMV and 4/6/8-bit affine QMM use aligned 128-bit loads and subgroup reductions; scalar paths cover short or unaligned inputs, tails, and 2/3-bit affine weights.

**Compiled Metal decode (v1.16).** `Qwen4Runtime` and `DeepSeekV4Runtime` default to `compile_decode=True`: supported single-token layers trace attention and MoE together with `mx.compile`, with the cache position passed as a device scalar. A capacity or dtype change can produce a new trace. Host-backed PLE/Engram, tiered weight dispatch, and unsupported cache formats bypass the compiled path. Set `compile_decode=False` for the eager path.

**Operation groups (v1.10).** RMSNorm → BF16 GEMV or Q4/Q6/Q8 affine projection uses one RMS reduction per output tile and never materializes the normalized vector in device memory. DeepSeek uses it for the MLA `q_a_norm` → `q_b` prologue on Metal and compatible Vulkan projections. The affine expert group computes gate/up → SwiGLU → down in one dispatch with up to 8 KiB of threadgroup storage. Native single-token decode uses it for compatible affine shared and selected routed experts, including the HERO down-side signed FWHT. Metal also uses the affine group for compatible shared experts. Unsupported shapes and multi-token expert blocks keep their existing paths.

**Greedy LM head (v1.11).** Qwen4 and DeepSeek text generation can compare final projection scores on the GPU and return a single `int32` token ID. Metal supports BF16 heads; Vulkan supports BF16 and 4/6/8-bit affine heads, including output-axis shards. Each group reduces up to 128 vocabulary rows to one score/ID pair; 248,320 rows need about 15 KiB of pair scratch, not a 970 KiB FP32 logits buffer. Ties choose the lowest ID after the model's output rounding. Sampling, public logits APIs, prefix-cache snapshots, and unsupported heads still use the ordinary projection.

**EXL3 SRAM experts (Vulkan v1.11, Metal v1.13).** For one token, both backends support packed Qwen4 gate/up and separate DeepSeek gate and up `mul1` weights. The fused expert decodes the trellises, applies SwiGLU, rotates the intermediate with signed Had128, and performs the down projection and router weighting. The SwiGLU and its rotation stay in workgroup memory (`I ≤ 2048`). Supported rates include 1/1.5/2/2.5/3/3.5/4/5/6 bpw. Prefill, larger experts and unsupported formats retain the unfused path. Fused and unfused projections use different FP32 reduction orders, so a near-tie after BF16 rounding can change the greedy winner.

**Dense-weight memory.** `load_megazord_qwen4(..., quantize_dense_bits=6|8)` reads the dense shard one tensor at a time, evaluates each affine conversion before releasing the source, and clears the MLX allocator cache. `load_qwen4_exl3_runtime` accepts the same option for its native dense fallbacks. Loader-owned fused projections reuse one packed allocation and expose row views of it rather than keeping independent unfused tensors. For eligible BF16 matrices at group size 64, packed payload including scales and biases is 40.625% (Q6) or 53.125% (Q8) of BF16. These ratios are parameter bytes, not a full-checkpoint RSS claim.

**Metal Turbo** uses MLX GPU projections and device-side token sampling, with fused Metal FWHT, SwiGLU, gated RMSNorm, single-token GDN and four-stream single-token HC (RMSNorm, then sigmoid/collapse and optional injection around MLX projections). Resident Hadamard-GPTQ experts use device-side selected `gather_qmm`; the tiered bank supports pinned hot experts, a cold LRU and asynchronous NVMe prefetch. Optional Zig CPU I/O decodes folded-rotation HayateQuant `.hple` rows with a SIMD Hadamard transform and batches cold `.zmoe` reads. `HayatePLETable` supports 2, 2.5, 3 and 4 bpw. To build the I/O library:

```sh
(cd zord_engine/zig_io && /opt/homebrew/bin/zig build -Doptimize=ReleaseFast)
```

Set `ZORD_IO_LIBRARY` to point at a custom build. Otherwise the source tree discovers `zig_io/zig-out/lib/`; legacy `HayatePLETable` callers can fall back to NumPy if unavailable. The native runtime's file-backed PLE/Engram path uses Zig explicitly.

**Suffix-automaton drafting (v1.14).** `--speculative sam` proposes up to `k` tokens after the most recent earlier occurrence of the longest repeated suffix, including overlapping matches. The Zig SAM supports up to 1,048,576 tokens by default. Draft lookup costs O(1) plus copying the output; exact recency maintenance uses amortized O(log n) per appended token. If `libzord_io` or its SAM symbols are unavailable, the Python fallback has the same matching semantics but scans the history. Legacy `--speculative prompt_lookup` retains its bounded n-gram policy.

**Batched speculative cascade** tries SAM before Qwen4 MTP or DeepSeek DSpark. The verifier runs the anchor and draft in one causal target pass, then commits the accepted prefix and restores GDN, Engram, MLA, QSA and feature state as appropriate. The native resident verifier records the block layer-by-layer, sharing each routing submission across the anchor and draft. Rollback changes the logical KV lengths and selects a GPU recurrent/convolution snapshot for the retained token. It neither downloads the state nor copies or requantizes the cached prefix. For canonical single-token numerical ordering use `--speculative-strict-single-token`. Draft-supported checkpoints need Qwen4 `mtp.*` tensors (`--model-dir`) or a prepared DeepSeek `--dspark-weights` bundle. Sampled requests use ordinary decode.

**Tree speculative verification (v1.16).** Use `--speculative tree` (or `--speculative-tree`) with `serve` or `bench`. `CandidateTree` represents branching candidates from SAM and available neural drafters. The MLX verifier uses one target pass with ancestor-only attention, depth-relative RoPE, and branch-local recurrence/convolutions. `SpeculativeDecoder.verify_tree` commits the longest greedy-matching path and leaves siblings out of the live state. Unsupported verification paths and sampled requests fall back to ordinary decode.

**Vision and video:** On `vulkan-native`, install `./zord_engine[vision]` for Pillow preprocessing; no MLX is required. The vision towers use NumPy for preprocessing and attention and Zig/Vulkan BF16 GEMV for projections. Qwen4 supports images and lists of preselected video frames with interleaved 3D mRoPE; DeepSeek supports still images with its learned image-block sentinels. Both models support these inputs on the HTTP endpoint. Image parts use `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`; Qwen4 also accepts `video_url` parts with `frames` and optional `fps`. Local file paths are enabled by default only on loopback; use `--no-local-media` behind an untrusted proxy. The server does not fetch remote URLs or decode video containers. Multimodal requests bypass text prefix caching and speculation. Use `--vision-model-dir` for a separate tower when the text export does not include vision weights.

**EXL3 `mul1`** inference uses signed-Hadamard packed trellises. Metal dispatches single-token routes without host-side sorting or activation gathers; weights are decoded in registers and expert outputs are accumulated in router-slot order. Vulkan supports resident EXL3 buffers, fused SRAM decode, and batched compatible verifier rows. The matrix quantizer uses GPU tail-biting trellis search, optional calibration Gram/LDLQ feedback and a per-output FP16 scale refit. Vulkan tile quantization uses 256 lanes and 16 KiB of workgroup scratch, with up to 127 tiles per dispatch and less than 64 MiB of trace storage. It takes `[In, Out]` NumPy matrices with both dimensions multiples of 128 and writes a reusable `.npz` archive; it is not a model checkpoint converter.

```sh
zord-quantize --input weights.npy --output layer.npz --bpw 2.5 --backend vulkan
```

## Build and use Vulkan

Install **Zig 0.17.1**, `glslangValidator`, Vulkan headers and loader, and a Vulkan 1.1+ compute driver with subgroup arithmetic and shuffle. On Apple Silicon install Homebrew `glslang`, `vulkan-headers`, `vulkan-loader`, and `molten-vk`. On Windows use the Vulkan SDK (`VULKAN_SDK` points to the SDK root); on Linux install the Vulkan loader development package or use the Vulkan SDK. The build uses Zig and GLSL 4.50, with Vulkan C-header bindings; it does not use C++ or CMake. From `zord_engine/vulkan/` run:

```sh
zig build -Doptimize=ReleaseFast
```

Deploy `zig-out/lib/libzord_vk.dylib` (`libzord_vk.so` on Linux, `zord_vk.dll` on Windows) together with `zig-out/spv/`. Set `ZORD_VK_LIBRARY` and `ZORD_VK_SPV_DIR` for an installed wheel or custom build; use `VK_DRIVER_FILES` if the loader needs an explicit MoltenVK ICD manifest. Alternate SDK layouts can use `-Dvulkan-include=...`, `-Dvulkan-lib=...`, and `-Dglslang=...`. `info --vulkan-probe` checks two tiny live kernels, reports warmed dispatch latency and effective payload throughput (including transfers, not peak memory bandwidth), and prints the device's workgroup, subgroup, shared-memory, and device-local heap limits.

`VulkanBackend` exposes synchronous NumPy/MLX bridges (MLX data uses host staging). Standalone kernels include:

| Method | Contract |
| --- | --- |
| `gemv_bf16(x, weights)` | FP32 activations by BF16 `[N,K]` weights, returning FP32 `[...,N]`. Raw `uint16` BF16 and `uint32` pairs (low half first) are accepted. |
| `qmm_dense_affine(x, weights, scales, biases, group_size=64, bits=8)` | MLX `uint32` affine layout, 2/3/4/6/8 bits and groups of 32/64, with FP16, BF16, or FP32 metadata. Accumulates in FP32. |
| `hc_gated_residual(x, norm, down, up, inject=None, ...)` | Single-dispatch four-stream RMSNorm, low-rank projection, sigmoid collapse and optional injection gates. `h_prev` is the input, as in Qwen4. |
| `rmsnorm(x, w, eps, add_one=False)` | Last-axis RMSNorm with shared weights; optional Qwen4 `1+w`. |
| `rmsnorm_gemv_bf16` / `rmsnorm_qmm_affine` | Normalize and project in one dispatch, with optional `1+w` and explicit normalized-activation rounding. K ≤ 4096. |
| `fused_moe_in_sram` | One selected affine expert with optional router scaling and signed FWHT of the down input. Record rank-ordered experts into one output to accumulate top-k. |
| `rope_mrope(x, frequencies, rot_dim, axis_map=None)` | Split-half RoPE on `[H,S,D]`, preserving the nonrotary tail. Radian phases are `[S,R/2]` or `[3,S,R/2]` (T/H/W), selected per channel. |
| `sdpa_decode(q, k, v, scale=None)` | Single-token GQA/MHA with tiled online softmax. Pass only the active KV prefix. An optional leading batch dimension is supported. |

**GPU-indexed Vulkan experts (v1.16).** Compatible resident single-token layers read the Top-K IDs and weights directly in the same recorded command buffer. The selected dense or packed expert rows are addressed through device slabs; neither IDs nor mixture weights return to the host between layers. With resident state, compatible 2-layer and 40-layer graphs on MoltenVK record all layers and the head in one submission rather than 3 and 41, respectively. KV growth copies are recorded in the same submission. These are submit counts, not full-checkpoint speedups. Transfers on devices without host-visible storage can add submits. Packed caches, unsupported expert banks or shapes, and oversized recordings retain the fallback. Use `VulkanBackend(enable_indexed_moe=False)` to compare against v1.9 routing cuts, `enable_full_graph=False` for the v1.8 graph path, or `enable_batch_graph=False` for the standalone path.

See the [Vulkan batch ABI](vulkan/BATCH_ABI.md) for tensor layouts, precision flags, aliasing and barriers. For C callers, `zord_vk_create(spv_dir)` returns a token for the library's active context. `zord_vk_buf_create(context, data, bytes)` uploads an immutable weight buffer; destroy it with `zord_vk_buf_destroy(context, id)` or destroy all remaining buffers with `zord_vk_destroy(context)`. The three host-activation resident projection functions take the context token first. The v1.8 API adds `zord_vk_buf_create_empty`, `zord_vk_buf_write`, and `zord_vk_buf_read` (byte offsets), plus `zord_vk_batch_begin`, buffer-only dispatch functions, `zord_vk_batch_barrier`, `zord_vk_batch_submit`, and `zord_vk_batch_abort`. `zord_vk_stats` reports context-wide submission and batched-dispatch counters; compare deltas over a measured region. In Python, `with backend.batch() as recorder:` submits on success and aborts on exception. Insert a barrier between dependent dispatches and do host transfers outside the batch. The old all-device EXL3 C entry point is now named `zord_vk_exl3_mul1_qmm_device`; the Python calling convention remains supported.

## Verification

```sh
(cd zord_engine/zig_io && zig build && zig build test)
(cd zord_engine/vulkan && zig build test)
repos/mlx-stq-trainer/.venv/bin/python -m pytest -q tests/ zord_engine/tests/ -k 'not exl3_quant'
ZORD_VK_REQUIRE_LIVE=1 repos/mlx-stq-trainer/.venv/bin/python -m pytest -qs \
  tests/test_zord_v116_compile_1submit_tree_spec.py tests/test_zord_v117_coalesced_fused_had128.py
```

The v1.17 tests compare both backends with upstream EXL3 at nine bitrates (one and eight rows), check the Vulkan vectorized BF16/affine kernels and resident submit counts, and time a single synthetic 2048 × 2048 Metal matrix. The reported effective GB/s divides packed weight bytes by end-to-end kernel-call latency; it is not measured DRAM traffic or a full-model throughput claim.

The v1.14 tests exercise native and Python SAM matching, 100,000-token incremental latency, both native HTTP formats, and partial-prefix reuse with tiny Metal and MLX-free Vulkan models. The Zig allocator test checks normal cleanup and allocation failures.

The v1.16 tests cover static cache growth/rollback, warm compiled versus eager 2-/8-layer decode, single-submit 2-/40-layer MoltenVK greedy parity with MLX blocked, and tree sibling recovery on both MLX runtimes. The operation-group tests also check four-byte greedy head readbacks and zero expert-intermediate buffer allocations. The v1.12 tests cover top-8 Metal EXL3 parity, native mmap lifetime, embeddings on both backends, queue backpressure and disconnects, and Prometheus exposition. If the local Nano export is present, the tests inspect only `dense.safetensors` and `routed_L00.safetensors` headers; no full-size checkpoint weights are read.
