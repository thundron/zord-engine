# Native Vulkan batch ABI (v1.16)

All names below have the `zord_vk_` prefix. `handle` and buffer IDs are `uint64_t`; host transfer sizes and offsets are `size_t`; dimensions and return statuses are `int32_t`; the new mode bitfields are `uint32_t`; epsilon and attention scale are `float`. Status zero means success. Handle-returning calls return zero on failure. `zord_vk_last_error()` supplies a thread-local error string.

## Buffers and recording

- The library still has **one active context generation**. `create(spv_dir)` returns its token (the same token if the same directory is already active). `destroy(handle)` and replacement invalidate all old IDs. Foreign or stale context tokens or buffer IDs are rejected; an old ID is never recycled.
- `buf_create_empty(handle, size)` allocates uninitialized storage, without a queue submission. `buf_create(handle, ptr, size)` still uploads initial bytes. Both call `buf_destroy(handle, id)` to free storage. Zero capacity is invalid.
- `buf_write(handle, id, ptr, size, offset)` and `buf_read(handle, id, ptr, size, offset)` transfer a byte range of the **logical** size, with arbitrary alignment. A zero-byte range may use a null pointer and must still name a live buffer and an in-bounds offset. Host-visible memory is mapped directly; device-local memory may need staging submissions.
- `batch_begin(handle)` starts recording. Op helpers do not submit, wait, or transfer. Insert `batch_barrier(handle)` between dispatches that read a prior output, reuse a prior input as output, or overwrite a prior output. Disjoint ops need no barrier. A batch supports at most 8,192 Vulkan dispatches.
- `batch_submit(handle)` submits once and waits for completion. An empty batch succeeds without a submission. `batch_abort(handle)` discards a recording without executing it; it is a no-op if no batch is active. During recording, allocating empty scratch is permitted, but host transfers, freeing buffers, and legacy dispatches are rejected. The caller must serialize use of the shared recording, e.g. by holding an application lock from begin through submit or abort.
- `stats(handle, &total_submits, &total_batched_dispatches)` counts successful queue submissions across all native paths and the number of GPU dispatch commands in successfully queued explicit batches. Small aligned EXL3 projections can contribute one dispatch; the EXL3 fallback contributes two, and standalone calls contribute no batched dispatches. Recorded but unsubmitted or aborted commands do not change either counter.

## Ops

Unless noted, activations and results are tightly packed row-major FP32 buffers starting at byte offset zero. Activation and result capacities can exceed the requested shape. Weights must have their exact logical byte size.

| Call after `handle` | Layout and constraints |
| --- | --- |
| `batch_gemv(x,w,y,B,K,N)` | FP32 `[B,K]` to `[B,N]`; packed BF16 weights `[N,ceil(K/2)]` in `uint32` words, low half first. `batch_gemv_bf16` is an alias. |
| `batch_qmm(x,w,sc,bi,y,B,K,N,bits,group_size)` | FP32 `[B,K]` to `[B,N]`; packed row-major `uint32` affine weights, `bits ∈ {2,3,4,6,8}`, `group_size ∈ {32,64}` dividing K. FP32 scales and biases are `[N,K/group_size]`, dequantization is `q*scale+bias`. `_bf16` and `_fp16` suffixes select packed 16-bit metadata. `batch_qmm_dense_affine` instead infers FP16 or FP32 independently per metadata buffer by size (as does the legacy resident op); `batch_qmm_dense_affine_bf16` explicitly uses BF16. |
| `batch_rmsnorm(x,w,y,rows,cols,eps,add_one)` | FP32 `[rows,cols]`, FP32 `[cols]` weights, `add_one ∈ {0,1}`, finite nonnegative epsilon. `y` may alias `x`, but not `w`. |
| `batch_hc_gated_residual(h,norm,down,up,inj,xout,hprev,injout,B,hc_count,hidden,eps,has_inj)` | Four streams (`hc_count=4`), `h: [B,4,hidden]`; norm size selects shared `[hidden]` or stream-specific `[4,hidden]`. Down is `[rank,4*hidden]`, up is `[4*hidden,rank]`, and rank is inferred from down's exact size (1–1024). Outputs: `xout: [B,hidden]`, `hprev: [B,4,hidden]` (optional zero or alias of `h` to skip copying), and `injout: [B,4]` when `has_inj=1`. Injection weights are `[4,4*hidden]`; use zero IDs for `inj` and `injout` when `has_inj=0`. All storage is FP32. `_typed` appends `input_mode,down_mode,inject_mode` (`0=FP32`, `1=BF16`, `2=FP16`) for emulated rounding at the same boundaries as the legacy kernel. Batch HC requires eight storage bindings. |
| `batch_hc_gated_residual_concat(h,norm,down_inject,up,xout,hprev,injout,B,hidden,eps,input_mode,down_mode,inject_mode)` | Optional four-stream HC with mandatory injection and the same output layout and rounding as `_typed`. `down_inject` contains the `rank` down rows followed by the four injection rows, all with stride `4*hidden`. `up` has exactly `4*hidden*rank` FP32 elements. Requires seven bindings and `hc_gated_residual_concat.spv`; use the split `_typed` entry if the concat entry or shader is missing or the combined matrix cannot fit a storage binding. |
| `batch_exl3(x,trellis,suh,svh,outsc,y,B,K,N,rate_x2)` | Same mul1 layout as legacy EXL3. K and N are multiples of 128, trellis is `uint16[K/16,N/16,8*rate_x2]`, `suh: [K]`, `svh: [N]`. `outsc` can be zero or an FP32 `[N]` vector. For B ≤ 8 with a 16-byte-aligned trellis and sufficient device limits, records one fused dispatch with workgroup-local Had128. Otherwise records two dispatches with an internal scratch dependency. `batch_exl3_mul1_qmm` is an alias. |
| `batch_exl3_mul1_qmm_epilogue(x,trellis,suh,svh,outsc,bias,y,B,K,N,rate_x2,rounding)` | Adds optional FP32 `bias[N]` (zero handle omits it) and typed rounding (`0=FP32`, `1=BF16`, `2=FP16`) without changing storage. Rounds the scaled projection, adds separately rounded bias, then rounds the sum. Compatible devices apply it in the projection shader; a descriptor-limited device can add a pointwise dispatch. |
| `batch_fused_swiglu(gate,up,out,count)` | Two dense FP32 input vectors, one dense output, `(gate / (1 + exp(-gate))) * up`. Output may alias an input. |
| `batch_round_bf16(x,y,count)` | FP32 → BF16-rounded FP32, not compressed storage. Bitwise identical to `_vulkan_common.bf16_bits` plus expansion, including tie-to-even and its handling of NaN payloads. Safe in-place. |
| `batch_add(x,y,out,count)` | Dense FP32 addition, safe in-place. |

Contractions (GEMV, QMM, EXL3 and HC) reject output/input aliasing except the HC `hprev` exception above.

### Graph pointwise extension

`batch_pointwise(handle,x,other,out,op,rows,width,stride,start,modes)` uses `[rows,width]` outputs and FP32 storage. Mode 0 is FP32, 1 BF16 (preserves NaNs here), 2 FP16. Use zero for arguments not needed by an op.

| `op` | Meaning |
| --- | --- |
| 0 | Add two `[rows,width]` arrays, then apply `modes`. |
| 1 | Round `x` according to `modes`. `other=0`. |
| 2 | Copy columns `[start,start+width)` of `x: [rows,stride]`, then apply `modes`. `other=0`. Cannot compact in-place. |
| 3 | Stable typed SwiGLU. `modes & 3` rounds sigmoid/SILU intermediates, `modes >> 2` rounds the output. |
| 4 | Add a broadcast bias `other: [width]`, rounding both the bias and result according to `modes`. The output cannot alias a bias reused across rows. |

### Resident decode

The following record-only calls take the context handle first, like the existing ops. Format flags emulate arithmetic in FP32 buffers; they do not enable compressed storage.

| Call after `handle` | Layout and constraints |
| --- | --- |
| `batch_gdn_decode_step(q,k,v,a,b,params,state,out,B,Hk,Hv,Dk,Dv,modes)` | `q,k: [B,Hk,Dk]`, `v,out: [B,Hv,Dv]`, `a,b: [B,Hv]`, `params: [A_log(Hv),dt_bias(Hv)]`. Updates the caller-initialized FP32 `state: [B,Hv,Dv,Dk]` in place. `Hv` divisible by `Hk`, `Dk ≤ 1024`. `modes` packs two bits each for Q/K, A + dt_bias, and B, from least to most significant (0 FP32, 1 BF16, 2 FP16). |
| `batch_fused_rmsnorm_gated_sigmoid(x,gate,w,out,rows,width,eps)` | FP32 input, gate, and output `[rows,width]`, weight `[width]`. Computes `(rms(x)*w)*sigmoid(gate)`, without `1+w`. |
| `batch_rope_mrope(x,phase,axes,out,heads,seq,width,rot,offset)` | `[heads,seq,width]`. Rotates the even-sized span `[offset,offset+rot)`. `phase: [seq,rot/2]` with `axes=0`, or `[3,seq,rot/2]` with `uint32[rot/2]` axis IDs. Output may alias `x`. |
| `batch_kv_append(k,v,keys,values,Hkv,D,Dv,pos)` | Append one token `[Hkv,D]` and `[Hkv,Dv]` to distinct flat buffers `[capacity,Hkv,D]` and `[capacity,Hkv,Dv]` at zero-based `pos`. The kernel does not wrap or update a logical length. An out-of-capacity position is an error. |
| `batch_sdpa_decode(q,keys,values,out,B,H,Hkv,T,D,Dv,scale,token_major,bf16)` | Reads just `T` active tokens. `q: [B,H,D]`, `out: [B,H,Dv]`, `H` divisible by `Hkv`, `Dv ≤ 1024`. Use `token_major=1` for the layout written by append (`B=1`), or `0` for compact head-major caches. `bf16=1` rounds scaled Q, scores and globally normalized probabilities for the unequal-width BF16 attention path. |
| `batch_topk_router(logits,bias,ids,weights,rows,experts,top_k,mode,normalize)` | FP32 logits `[rows,experts]`; writes `int32` IDs and FP32 weights `[rows,top_k]`. `mode=0` softmax, `1` sigmoid, `2` sigmoid with `[experts]` correction bias used for **selection only**. Pass `bias=0` outside mode 2. Descending score, ties by ascending ID. `normalize=0` off, `1` divide by selected-weight sum with FP32-tiny floor, `2` use a `1e-12` floor. |
| `batch_tensor_copy(src,dst,rows,width,src_stride,dst_stride,src_start,dst_start)` | Copies 32-bit words. Offsets and strides are in words, not bytes. A zero source handle clears the destination span; a zero source stride broadcasts one row. Source and destination may not alias. |
| `batch_fwht64_signed(x,signs,out,count)` | Signed normalized FWHT for whole blocks of 64 elements, with 64 shared signs and distinct output. |
| `batch_sdpa_stream(q,k,v,out,carry,H,Hkv,T,D,Dv,scale,bf16,first,last,value_pass)` | One packed token-major tile, `B=1`. Carry is FP32 `[H,Dv+2]` (running max, sum, and accumulated values). For FP32 record one pass with `value_pass=0`; for BF16 record all tiles with `value_pass=0`, then revisit them with `value_pass=1` for globally normalized weights. Mark each pass's first and last tile, insert barriers, and consume `out` only after the final value-producing tile. |

`batch_silu_mul_or_add(a,b,c,out,op,rows,width,streams,modes,index)` writes FP32 `[rows,streams,width]`. `modes & 3` rounds the result; `modes >> 2` optionally rounds sigmoid/SiLU intermediates. Pass zero for unused IDs and indices.

| `op` | Meaning |
| --- | --- |
| 0 | Residual add `a+b`. |
| 1 | `a * sigmoid(b)`; `index=1` broadcasts one gate per token, otherwise `b` has the full output shape. |
| 2 | Hyper-residual `a + b[:,None,:] * c[:,:,None]`, with `b: [rows,width]`, `c: [rows,streams]`. |
| 3 | Elementwise `a*b`. |
| 4, 5 | `a + b*c[index]` and `a*c[index]`, respectively, for the weighted expert sum. |
| 6, 7 | SiLU and twice the sigmoid of `a / max(1,index)`, respectively. |
| 8 | HC collapse: average `a * sigmoid(b)` over `index` streams per output vector. |

Outputs must not alias a broadcast operand that multiple invocations read. Insert a barrier between writes and subsequent reads of KV, GDN state, SDPA carry, or any activation reused within a batch. Callers own state lengths and rollback; the recorder does not modify host state.

### Operation groups (v1.10)

| Record-only call after `handle` | Layout and constraints |
| --- | --- |
| `batch_rmsnorm_gemv_bf16(x,norm,w,y,B,K,N,eps,add_one,round)` | `x: [B,K]`, `norm: [K]`, `y: [B,N]`; packed BF16 `[N,ceil(K/2)]` as for GEMV. K in 1–4096. FP32 inverse RMS and dot product; `round` controls normalized-activation rounding (`0=FP32`, `1=BF16`, `2=FP16`). |
| `batch_rmsnorm_qmm_affine(x,norm,w,sc,bi,y,B,K,N,eps,add_one,round,bits,group,sm,bm)` | Same activation layout with 4/6/8-bit affine weights. `sm` and `bm` are metadata modes (`0=FP16`, `1=BF16`, `2=FP32`, `3=infer FP16/FP32 from byte size`). |
| `batch_fused_moe_in_sram(x,gw,gs,gb,dw,ds,db,signs,router,y,config)` | One token `x: [K]`, one selected expert `gate_up: [2I,K]` (gate rows first), `down: [N,I]`, `I ≤ 2048`; each packed affine projection supports independent 2/3/4/6/8 bits and groups 32/64. `y: [N]`. Handles for `signs` and `router` can be zero when disabled. |

The standalone `rmsnorm_gemv_bf16`, `rmsnorm_qmm_affine`, and `fused_moe_in_sram` use the same argument order without `handle`, replacing buffer IDs with host pointers. Standalone metadata formats must be explicit, and the standalone expert cannot accumulate into its output.

`config` points to 14 consecutive `uint32_t` fields: `K,I,N,gu_bits,gu_group,gu_scale_mode,gu_bias_mode,dn_bits,dn_group,dn_scale_mode,dn_bias_mode,flags,modes,rank`. `flags` bit 0 enables signed block-64 FWHT of the down input (`signs: [64]`, `I % 64 == 0`; `x` must already be rotated). Bit 1 multiplies the output by `router[rank]`; bit 2 adds the weighted result to the prior `y` rather than initializing it. Record the first expert without bit 2, then insert a barrier before each additional contribution in router order. `modes` packs two bits each, least to most significant, for gate/up output, SwiGLU output, post-FWHT, down output, and SiLU intermediates (`0=FP32`, `1=BF16`, `2=FP16`). None of these ops allows its output to alias an input handle.

`device_caps` bits 3 and 4 indicate support for fused RMS projections and the SRAM expert, respectively. The latter requires ten storage bindings, a 128-invocation workgroup, and 8 KiB of workgroup memory. Older devices can still record supported v1.9 operations.

### Operation groups (v1.11)

- `lm_head_argmax_bf16(x,w,y,K,N,round)` projects one FP32 row against packed BF16 weights. `lm_head_argmax_affine(x,w,sc,bi,y,K,N,round,bits,group,sm,bm)` uses the dense affine layouts with 4/6/8 bits and explicit metadata modes. Dimensions and flags here are `uint32_t`; `y` points to one `int32_t`. Both kernels reduce on device; the lowest vocabulary index wins a tie (a NaN wins over a number, consistent with NumPy argmax). Apply optional output rounding (`0=FP32`, `1=BF16`, `2=FP16`) before comparison.
- `batch_lm_head_argmax_bf16(handle,x,y,K,round,shards,count)` takes ordered row shards as an array of C structs. A struct has `uint64_t {weights,scales,biases}` followed by `uint32_t {N,bits,group,scale_mode,bias_mode}` (natural alignment, including end padding). Use `bits=0` for BF16, ignoring metadata; use 4/6/8 for affine, which also accepts mode 3 to infer FP16/FP32 metadata. `x` and `y` are resident IDs. Each shard emits one pair per 128 rows, followed by one reduction for the entire vocabulary. Only `y` (four bytes) is downloaded by the caller.
- `batch_fused_moe_in_sram_exl3(handle,ids,config)` takes 15 `uint64_t` IDs: `x, (gu_trellis,gu_suh,gu_svh,gu_scales), (dn_trellis,dn_suh,dn_svh,dn_scales), router,y, (up_trellis,up_suh,up_svh,up_scales)`. The last four are zero for packed gate/up. It records Had128 for each distinct input rotation, followed by the fused expert. `config` is nine `uint32_t` fields: `K,I,N,gu_rate_x2,up_rate_x2,dn_rate_x2,flags,modes,rank`. Flags, from bit 0: gate/packed scales, down scales, split up projection, split up scales, router weighting, accumulation. `modes` packs two bits each, least to most significant, for gate, SwiGLU, down, and up output rounding. Dimensions are positive multiples of 128, `I ≤ 2048`. Optional disabled IDs may be zero. `y` cannot alias inputs; initialize with the first routed expert before accumulating. No device buffer holds the SwiGLU or its rotation.
- `fused_moe_in_sram_exl3(inputs,y,config)` uses the same config without accumulation; `inputs` is an array of 13 host pointers: `x_rot,gu_trellis,gu_svh,gu_scales,dn_trellis,dn_suh,dn_svh,dn_scales,router,x_up_rot,up_trellis,up_svh,up_scales`. The already-rotated inputs are FP32. Device capability bits 5 and 6 indicate support for packed and split SRAM experts respectively.

### GPU-indexed routed experts (v1.16)

- `storage_buffer_limits(handle,&range,&alignment)` returns the `uint32_t` maximum descriptor byte range and the `size_t` minimum storage-buffer offset alignment. `buf_weight_view(handle,base,size,offset)` returns a read-only weight descriptor over an aligned byte span of a slab. Destroy the views before the base. Neither the view nor a slab with live views may be used as a writable tensor; views are not host-transfer handles. A view's padded size must fit the base's logical size.
- `batch_fused_moe_indexed_affine(handle,ids,config)` and `batch_fused_moe_indexed_exl3(handle,ids,config)` take nine `uint64_t` IDs: `x,gate_slab,down_slab,up_slab,lut,topk_ids,topk_weights,y,signs`. Use zero for omitted up/signs. `x: [K]`, `y: [N]` and `topk_weights: [top_k]` are FP32, `topk_ids: [top_k]` is int32. IDs/weights are device tensors produced in the same recording by `batch_topk_router` (or supplied by the caller). There is no host read of the IDs or weights. The recorder dispatches each rank in order with memory dependencies and initializes `y` with rank zero. `y` cannot alias any input. EXL3 records a Had128 stage ahead of each expert, with device scratch for rotated inputs but not for SwiGLU.
- `config` is eight `uint32_t` fields: `K,I,N,experts,top_k,flags,modes,reserved`. The last field must be zero; bit 0 of `flags` selects a separate up projection; bit 1 enables a signed block-64 down transform in the affine kernel only, with pre-rotated `x` and FP32 `signs: [64]`. `K,N ≤ 65536`, `I ≤ 2048`, `1 ≤ top_k ≤ min(experts,64)` (at most 65536 experts). EXL3 dimensions must be multiples of 128. `modes` packs two bits each, least to most significant, for gate output, SwiGLU output, down input, down output, typed SiLU, up output, gate input, up input (`0=FP32`, `1=BF16`, `2=FP16`). EXL3 uses FP32 SiLU as in the v1.11 fused kernel.
- `lut` is `uint32_t[experts][3][8]`: rows indexed by GPU expert ID, with gate (or fused gate/up), down, and optional up records. Fused gate/up stores `[2I,K]` with gate rows first; a split layer stores separate `[I,K]` projections. The first four words are offsets (in 32-bit words) into the corresponding slab. For affine these select packed weights, scales, biases, unused; the last four words are `bits,group,scale_mode,bias_mode` (modes 0/1/2 denote FP16/BF16/FP32). With `bits=0`, use one to three packed BF16 limbs at the first three offsets; the group word is the limb count. For EXL3 the first four offsets select mul1 trellis, input signs, output signs, optional output scales; the last four words are `rate_x2,pre_round_bias_offset,post_round_bias_offset,unused`. Use `UINT32_MAX` for absent EXL3 scales or bias. Per-expert bitrates may differ. A GPU expert ID/LUT entry outside the declared bounds contributes zero instead of indexing outside its slab.
- `device_caps` bits 7 and 8 advertise indexed affine/BF16 and EXL3 capability. The NumPy runtime keeps host routing for unsupported or unrepresentable banks and for multi-token verification/prefill blocks. `VulkanBackend(enable_indexed_moe=False)` forces the old host-bound route cuts while preserving all other batch optimizations. On host-visible devices, a wholly indexed single-token graph can submit once even when growing resident KV; on device-local-only allocations, input/output staging may need additional copy submissions.

Build from this directory with `/opt/homebrew/bin/zig build`. `zig build test` runs CPU-side validation/allocator tests; `zig build test-gpu` runs tiny ABI tests against the native Vulkan library and compiled shaders on an available device.
