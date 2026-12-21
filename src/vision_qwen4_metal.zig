//! Apple Silicon Metal GPU accelerator for Qwen4 2D-axial ViT + spatial merger.
//! Uses zero-copy mmap of vision.safetensors with alignment-safe loads (handles
//! odd-byte safetensors headers) and FP32 simdgroup_float8x8 GEMM + FlashAttention.
const std = @import("std");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");
const c = @import("vision_common.zig");
const qwen4 = @import("vision_qwen4.zig");
const Allocator = std.mem.Allocator;

const shader_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\inline uint load_u32_le(device const uchar* base, ulong off, ulong total_bytes) {
    \\    if (off + 4ul > total_bytes) return 0u;
    \\    uint rem = uint(off & 3ul);
    \\    if (rem == 0u) return *(device const uint*)(base + off);
    \\    ulong aligned = off & ~3ul;
    \\    if (aligned + 8ul <= total_bytes) {
    \\        uint w0 = *(device const uint*)(base + aligned);
    \\        uint w1 = *(device const uint*)(base + aligned + 4ul);
    \\        return (w0 >> (rem * 8u)) | (w1 << ((4u - rem) * 8u));
    \\    }
    \\    return uint(base[off]) | (uint(base[off + 1ul]) << 8u) |
    \\           (uint(base[off + 2ul]) << 16u) | (uint(base[off + 3ul]) << 24u);
    \\}
    \\
    \\inline ushort load_u16_le(device const uchar* base, ulong off) {
    \\    return ushort(base[off]) | (ushort(base[off + 1ul]) << 8u);
    \\}
    \\
    \\inline float load_scalar(device const uchar* shard, ulong base_off, uint idx, uint dtype, ulong total_bytes) {
    \\    if (dtype == 0u) {
    \\        ushort b = load_u16_le(shard, base_off + ulong(idx) * 2ul);
    \\        return as_type<float>(uint(b) << 16u);
    \\    } else if (dtype == 1u) {
    \\        ushort b = load_u16_le(shard, base_off + ulong(idx) * 2ul);
    \\        return float(as_type<half>(b));
    \\    } else {
    \\        return as_type<float>(load_u32_le(shard, base_off + ulong(idx) * 4ul, total_bytes));
    \\    }
    \\}
    \\
    \\inline float gelu_tanh(float x) {
    \\    float a = 0.7978845608028654f * x * (1.0f + 0.044715f * x * x);
    \\    float e = exp(-2.0f * fabs(a));
    \\    return x * (a < 0.0f ? e : 1.0f) / (1.0f + e);
    \\}
    \\
    \\inline float gelu_erf(float x) {
    \\    float a = fabs(x) * 0.7071067811865476f;
    \\    float t = 1.0f / (1.0f + 0.3275911f * a);
    \\    float erfc_v = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * exp(-a * a);
    \\    return x * (x < 0.0f ? 0.5f * erfc_v : 1.0f - 0.5f * erfc_v);
    \\}
    \\
    \\struct PosAddParams {
    \\    ulong pos_off;
    \\    ulong total_bytes;
    \\    uint pos_dtype;
    \\    uint d;
    \\    uint side;
    \\    uint grid_t;
    \\    uint grid_h;
    \\    uint grid_w;
    \\    uint merge;
    \\    uint row_offset;
    \\};
    \\
    \\kernel void vit_pos_add(
    \\    device const uchar* shard [[buffer(0)]],
    \\    device float* x [[buffer(1)]],
    \\    constant PosAddParams& p [[buffer(2)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    uint j = gid.x;
    \\    uint i = gid.y;
    \\    uint hw = p.grid_h * p.grid_w;
    \\    if (j >= p.d || i >= hw) return;
    \\    uint mm = p.merge * p.merge;
    \\    uint block = i / mm;
    \\    uint inner = i % mm;
    \\    uint wm = p.grid_w / p.merge;
    \\    uint row = (block / wm) * p.merge + inner / p.merge;
    \\    uint col = (block % wm) * p.merge + inner % p.merge;
    \\    float a = float(row) * float(p.side - 1u) / float(max(1u, p.grid_h - 1u));
    \\    float b = float(col) * float(p.side - 1u) / float(max(1u, p.grid_w - 1u));
    \\    uint y0 = uint(a);
    \\    uint x0 = uint(b);
    \\    uint y1 = min(y0 + 1u, p.side - 1u);
    \\    uint x1 = min(x0 + 1u, p.side - 1u);
    \\    float fy = a - float(y0);
    \\    float fx = b - float(x0);
    \\    float v = load_scalar(shard, p.pos_off, (y0 * p.side + x0) * p.d + j, p.pos_dtype, p.total_bytes) * ((1.0f - fy) * (1.0f - fx))
    \\            + load_scalar(shard, p.pos_off, (y0 * p.side + x1) * p.d + j, p.pos_dtype, p.total_bytes) * ((1.0f - fy) * fx)
    \\            + load_scalar(shard, p.pos_off, (y1 * p.side + x0) * p.d + j, p.pos_dtype, p.total_bytes) * (fy * (1.0f - fx))
    \\            + load_scalar(shard, p.pos_off, (y1 * p.side + x1) * p.d + j, p.pos_dtype, p.total_bytes) * (fy * fx);
    \\    for (uint t = 0u; t < p.grid_t; ++t) {
    \\        x[(p.row_offset + t * hw + i) * p.d + j] += v;
    \\    }
    \\}
    \\
    \\struct NormParams {
    \\    ulong w_off;
    \\    ulong b_off;
    \\    ulong total_bytes;
    \\    uint w_dtype;
    \\    uint b_dtype;
    \\    uint has_bias;
    \\    uint rows;
    \\    uint width;
    \\    float eps;
    \\};
    \\
    \\kernel void vit_layernorm(
    \\    device const uchar* shard [[buffer(0)]],
    \\    device const float* src [[buffer(1)]],
    \\    device float* dst [[buffer(2)]],
    \\    constant NormParams& p [[buffer(3)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tg_size [[threads_per_threadgroup]],
    \\    uint simd_lane [[thread_index_in_simdgroup]],
    \\    uint simd_id [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    if (row >= p.rows) return;
    \\    device const float* x = src + ulong(row) * p.width;
    \\    device float* y = dst + ulong(row) * p.width;
    \\    threadgroup float partial[32];
    \\
    \\    float mean = 0.0f;
    \\    if (p.has_bias != 0u) {
    \\        float s = 0.0f;
    \\        for (uint j = tid; j < p.width; j += tg_size) s += x[j];
    \\        s = simd_sum(s);
    \\        if (simd_lane == 0u) partial[simd_id] = s;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        uint n_sg = (tg_size + 31u) / 32u;
    \\        if (simd_id == 0u) {
    \\            float tot = (simd_lane < n_sg) ? partial[simd_lane] : 0.0f;
    \\            tot = simd_sum(tot);
    \\            if (simd_lane == 0u) partial[0] = tot / float(p.width);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        mean = partial[0];
    \\    }
    \\
    \\    float sq = 0.0f;
    \\    for (uint j = tid; j < p.width; j += tg_size) {
    \\        float d = x[j] - mean;
    \\        sq = fma(d, d, sq);
    \\    }
    \\    sq = simd_sum(sq);
    \\    if (simd_lane == 0u) partial[simd_id] = sq;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    uint n_sg = (tg_size + 31u) / 32u;
    \\    if (simd_id == 0u) {
    \\        float tot = (simd_lane < n_sg) ? partial[simd_lane] : 0.0f;
    \\        tot = simd_sum(tot);
    \\        if (simd_lane == 0u) partial[0] = rsqrt(tot / float(p.width) + p.eps);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float inv = partial[0];
    \\
    \\    for (uint j = tid; j < p.width; j += tg_size) {
    \\        float w = load_scalar(shard, p.w_off, j, p.w_dtype, p.total_bytes);
    \\        float b = (p.has_bias != 0u) ? load_scalar(shard, p.b_off, j, p.b_dtype, p.total_bytes) : 0.0f;
    \\        y[j] = (x[j] - mean) * inv * w + b;
    \\    }
    \\}
    \\
    \\struct LinearParams {
    \\    ulong w_off;
    \\    ulong b_off;
    \\    ulong total_bytes;
    \\    uint w_dtype;
    \\    uint b_dtype;
    \\    uint has_bias;
    \\    uint M;
    \\    uint N;
    \\    uint K;
    \\    uint act;      // 0=none, 1=gelu_tanh, 2=gelu_erf
    \\    uint add_res;  // 0=overwrite dst, 1=dst += result
    \\};
    \\
    \\// 32x32 output tile, 4 SIMDgroups (128 threads), K-tile = 32, FP32 simdgroup_float8x8 MMA.
    \\kernel void vit_linear_gemm(
    \\    device const uchar* shard [[buffer(0)]],
    \\    device const float* A [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant LinearParams& p [[buffer(3)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    const uint m0 = tg_pos.y * 32u;
    \\    const uint n0 = tg_pos.x * 32u;
    \\    if (m0 >= p.M || n0 >= p.N) return;
    \\
    \\    threadgroup float As[32][33];
    \\    threadgroup float Bs[32][33]; // stored as [k_local][n_local]
    \\
    \\    simdgroup_float8x8 acc[2][2];
    \\    for (uint r = 0u; r < 2u; ++r)
    \\        for (uint c = 0u; c < 2u; ++c)
    \\            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    const uint sg_row = (sg_id >> 1u) * 16u;
    \\    const uint sg_col = (sg_id & 1u) * 16u;
    \\
    \\    // 128 threads load 32x32 = 1024 floats => 8 elements per thread.
    \\    const uint load_row = tid >> 2u;       // 0..31
    \\    const uint load_col = (tid & 3u) * 8u; // 0, 8, 16, 24
    \\    const ulong w_elem_bytes = (p.w_dtype == 2u) ? 4ul : 2ul;
    \\    const ulong w_row_bytes = ulong(p.K) * w_elem_bytes;
    \\
    \\    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
    \\        // Load A tile [m0 + load_row, k0 + load_col .. +7]
    \\        uint gr = m0 + load_row;
    \\        if (gr < p.M) {
    \\            device const float* a_row = A + ulong(gr) * p.K + k0 + load_col;
    \\            uint rem_k = (k0 + load_col < p.K) ? min(8u, p.K - (k0 + load_col)) : 0u;
    \\            if (rem_k == 8u && ((p.K & 3u) == 0u)) {
    \\                float4 v0 = *(device const float4*)(a_row);
    \\                float4 v1 = *(device const float4*)(a_row + 4);
    \\                As[load_row][load_col + 0u] = v0.x; As[load_row][load_col + 1u] = v0.y;
    \\                As[load_row][load_col + 2u] = v0.z; As[load_row][load_col + 3u] = v0.w;
    \\                As[load_row][load_col + 4u] = v1.x; As[load_row][load_col + 5u] = v1.y;
    \\                As[load_row][load_col + 6u] = v1.z; As[load_row][load_col + 7u] = v1.w;
    \\            } else {
    \\                for (uint i = 0u; i < 8u; ++i)
    \\                    As[load_row][load_col + i] = (i < rem_k) ? a_row[i] : 0.0f;
    \\            }
    \\        } else {
    \\            for (uint i = 0u; i < 8u; ++i) As[load_row][load_col + i] = 0.0f;
    \\        }
    \\
    \\        // Load B tile [n0 + load_row, k0 + load_col .. +7] -> transpose into Bs[k_local][n_local]
    \\        uint gn = n0 + load_row;
    \\        if (gn < p.N) {
    \\            ulong row_off = p.w_off + ulong(gn) * w_row_bytes + ulong(k0 + load_col) * w_elem_bytes;
    \\            uint rem_k = (k0 + load_col < p.K) ? min(8u, p.K - (k0 + load_col)) : 0u;
    \\            if (rem_k == 8u && p.w_dtype == 0u) {
    \\                for (uint pair = 0u; pair < 4u; ++pair) {
    \\                    uint packed = load_u32_le(shard, row_off + ulong(pair) * 4ul, p.total_bytes);
    \\                    Bs[load_col + pair * 2u + 0u][load_row] = as_type<float>((packed & 0xffffu) << 16u);
    \\                    Bs[load_col + pair * 2u + 1u][load_row] = as_type<float>(packed & 0xffff0000u);
    \\                }
    \\            } else if (rem_k == 8u && p.w_dtype == 1u) {
    \\                for (uint pair = 0u; pair < 4u; ++pair) {
    \\                    uint packed = load_u32_le(shard, row_off + ulong(pair) * 4ul, p.total_bytes);
    \\                    half2 hv = as_type<half2>(packed);
    \\                    Bs[load_col + pair * 2u + 0u][load_row] = float(hv.x);
    \\                    Bs[load_col + pair * 2u + 1u][load_row] = float(hv.y);
    \\                }
    \\            } else {
    \\                for (uint i = 0u; i < 8u; ++i) {
    \\                    Bs[load_col + i][load_row] = (i < rem_k)
    \\                        ? load_scalar(shard, p.w_off + ulong(gn) * w_row_bytes, k0 + load_col + i, p.w_dtype, p.total_bytes)
    \\                        : 0.0f;
    \\                }
    \\            }
    \\        } else {
    \\            for (uint i = 0u; i < 8u; ++i) Bs[load_col + i][load_row] = 0.0f;
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0u; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 a0, a1, b0, b1;
    \\            simdgroup_load(a0, &As[sg_row + 0u][kk], 33);
    \\            simdgroup_load(a1, &As[sg_row + 8u][kk], 33);
    \\            simdgroup_load(b0, &Bs[kk][sg_col + 0u], 33);
    \\            simdgroup_load(b1, &Bs[kk][sg_col + 8u], 33);
    \\            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
    \\            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
    \\            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
    \\            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
    \\        }
    \\
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    // Store accumulated 32x32 tile into As (reused as scratch) then apply epilogue.
    \\    simdgroup_store(acc[0][0], &As[sg_row + 0u][sg_col + 0u], 33);
    \\    simdgroup_store(acc[0][1], &As[sg_row + 0u][sg_col + 8u], 33);
    \\    simdgroup_store(acc[1][0], &As[sg_row + 8u][sg_col + 0u], 33);
    \\    simdgroup_store(acc[1][1], &As[sg_row + 8u][sg_col + 8u], 33);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    uint out_r = m0 + load_row;
    \\    if (out_r < p.M) {
    \\        device float* c_row = C + ulong(out_r) * p.N;
    \\        for (uint i = 0u; i < 8u; ++i) {
    \\            uint out_c = n0 + load_col + i;
    \\            if (out_c >= p.N) break;
    \\            float v = As[load_row][load_col + i];
    \\            if (p.has_bias != 0u) v += load_scalar(shard, p.b_off, out_c, p.b_dtype, p.total_bytes);
    \\            if (p.act == 1u) v = gelu_tanh(v);
    \\            else if (p.act == 2u) v = gelu_erf(v);
    \\            if (p.add_res != 0u) c_row[out_c] += v;
    \\            else c_row[out_c] = v;
    \\        }
    \\    }
    \\}
    \\
    \\struct RopeParams {
    \\    uint span;
    \\    uint heads;
    \\    uint head_dim;
    \\    uint row_offset;
    \\};
    \\
    \\kernel void vit_rope_qk(
    \\    device float* qkv [[buffer(0)]],
    \\    device const float2* phases [[buffer(1)]],
    \\    constant RopeParams& p [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]]
    \\) {
    \\    uint j = gid.x;
    \\    uint h = gid.y; // 0 .. 2*heads - 1 (Q then K)
    \\    uint r = gid.z; // 0 .. span - 1
    \\    uint half_d = p.head_dim >> 1u;
    \\    if (j >= half_d || h >= 2u * p.heads || r >= p.span) return;
    \\    uint d = p.heads * p.head_dim;
    \\    float2 ph = phases[ulong(p.row_offset + r) * half_d + j];
    \\    ulong base = ulong(p.row_offset + r) * 3ul * d + ulong(h) * p.head_dim;
    \\    float a = qkv[base + j];
    \\    float b = qkv[base + j + half_d];
    \\    qkv[base + j] = a * ph.x - b * ph.y;
    \\    qkv[base + j + half_d] = b * ph.x + a * ph.y;
    \\}
    \\
    \\struct AttnParams {
    \\    uint span;
    \\    uint heads;
    \\    uint head_dim;
    \\    uint row_offset;
    \\    float scale;
    \\};
    \\
    \\// Non-causal FlashAttention: 4 SIMDgroups (128 threads) = 4 queries per TG,
    \\// cooperatively staging Bk=16 K/V rows into dynamic threadgroup memory.
    \\kernel void vit_flash_attn(
    \\    device const float* qkv [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant AttnParams& p [[buffer(2)]],
    \\    threadgroup float* kv_scratch [[threadgroup(0)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    const uint BK = 16u;
    \\    const uint hd = p.head_dim;
    \\    const uint d = p.heads * hd;
    \\    const uint h = tg_pos.y;
    \\    if (h >= p.heads) return;
    \\    const uint q_row = tg_pos.x * 4u + sg_id;
    \\    const bool active = (q_row < p.span);
    \\    const uint n_elems = (hd + 31u) >> 5u; // <= 8 for head_dim <= 256
    \\
    \\    float q_reg[8];
    \\    float acc[8];
    \\    for (uint e = 0u; e < 8u; ++e) { q_reg[e] = 0.0f; acc[e] = 0.0f; }
    \\    if (active) {
    \\        device const float* q_ptr = qkv + ulong(p.row_offset + q_row) * 3ul * d + ulong(h) * hd;
    \\        for (uint e = 0u; e < n_elems; ++e) {
    \\            uint di = lane + e * 32u;
    \\            if (di < hd) q_reg[e] = q_ptr[di];
    \\        }
    \\    }
    \\
    \\    threadgroup float* Ks = kv_scratch;
    \\    threadgroup float* Vs = kv_scratch + BK * hd;
    \\    float m_i = -INFINITY;
    \\    float l_i = 0.0f;
    \\
    \\    for (uint k0 = 0u; k0 < p.span; k0 += BK) {
    \\        uint tile_len = min(BK, p.span - k0);
    \\        uint total = tile_len * hd;
    \\        for (uint idx = tid; idx < total; idx += 128u) {
    \\            uint tr = idx / hd;
    \\            uint tc = idx % hd;
    \\            ulong kv_base = ulong(p.row_offset + k0 + tr) * 3ul * d + ulong(h) * hd + tc;
    \\            Ks[idx] = qkv[kv_base + d];
    \\            Vs[idx] = qkv[kv_base + 2ul * d];
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        if (active) {
    \\            for (uint tk = 0u; tk < tile_len; ++tk) {
    \\                float dot = 0.0f;
    \\                threadgroup const float* kp = Ks + tk * hd;
    \\                for (uint e = 0u; e < n_elems; ++e) {
    \\                    uint di = lane + e * 32u;
    \\                    if (di < hd) dot = fma(q_reg[e], kp[di], dot);
    \\                }
    \\                float s = simd_sum(dot) * p.scale;
    \\                float m_new = max(m_i, s);
    \\                float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
    \\                float w = exp(s - m_new);
    \\                l_i = l_i * alpha + w;
    \\                threadgroup const float* vp = Vs + tk * hd;
    \\                for (uint e = 0u; e < n_elems; ++e) {
    \\                    uint di = lane + e * 32u;
    \\                    if (di < hd) acc[e] = fma(w, vp[di], acc[e] * alpha);
    \\                }
    \\                m_i = m_new;
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    if (active) {
    \\        float inv_l = 1.0f / l_i;
    \\        device float* out_ptr = out + ulong(p.row_offset + q_row) * d + ulong(h) * hd;
    \\        for (uint e = 0u; e < n_elems; ++e) {
    \\            uint di = lane + e * 32u;
    \\            if (di < hd) out_ptr[di] = acc[e] * inv_l;
    \\        }
    \\    }
    \\}
    \\
    \\// High-throughput FlashAttention-2 specialized for head_dim == 72 (9 * 8):
    \\// BQ = 32 queries, BK = 16 keys/values, 4 SIMDgroups (128 threads),
    \\// pure simdgroup_float8x8 MMA for both Q*K^T and P*V, tile-level softmax.
    \\kernel void vit_flash_attn_hd72(
    \\    device const float* qkv [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant AttnParams& p [[buffer(2)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]]
    \\) {
    \\    const uint HD = 72u;
    \\    const uint BQ = 32u;
    \\    const uint BK = 16u;
    \\    const uint d = p.heads * HD;
    \\    const uint h = tg_pos.y;
    \\    const uint q0 = tg_pos.x * BQ;
    \\    if (h >= p.heads || q0 >= p.span) return;
    \\
    \\    // Total threadgroup memory: 9216 + 9216 + 4608 + 2048 + 384 = 25,472 B (< 32 KiB).
    \\    threadgroup float Qs[BQ][HD];
    \\    threadgroup float Os[BQ][HD];
    \\    threadgroup float KV[HD * BK]; // [HD][BK] for K^T, then [BK][HD] for V
    \\    threadgroup float Ss[BQ][BK];
    \\    threadgroup float m_row[BQ];
    \\    threadgroup float l_row[BQ];
    \\    threadgroup float alpha_row[BQ];
    \\
    \\    // Load Q[q0..q0+31, 0..71] and zero-init Os, m_row, l_row.
    \\    for (uint idx = tid; idx < BQ * HD; idx += 128u) {
    \\        uint r = idx / HD;
    \\        uint c = idx % HD;
    \\        uint gr = q0 + r;
    \\        Qs[r][c] = (gr < p.span) ? qkv[ulong(p.row_offset + gr) * 3ul * d + ulong(h) * HD + c] : 0.0f;
    \\        Os[r][c] = 0.0f;
    \\    }
    \\    if (tid < BQ) {
    \\        m_row[tid] = -INFINITY;
    \\        l_row[tid] = 0.0f;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    const uint sg_row = sg_id * 8u;
    \\
    \\    for (uint k0 = 0u; k0 < p.span; k0 += BK) {
    \\        uint tile_len = min(BK, p.span - k0);
    \\
    \\        // 1. Load K^T into KV[c][tk] (HD x BK, stride BK = 16).
    \\        for (uint idx = tid; idx < BK * HD; idx += 128u) {
    \\            uint tk = idx / HD;
    \\            uint c = idx % HD;
    \\            KV[c * BK + tk] = (tk < tile_len)
    \\                ? qkv[ulong(p.row_offset + k0 + tk) * 3ul * d + d + ulong(h) * HD + c]
    \\                : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // 2. S[sg_row..+7, 0..15] = Q * K^T via simdgroup_float8x8.
    \\        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        for (uint d0 = 0u; d0 < HD; d0 += 8u) {
    \\            simdgroup_float8x8 qm, k0m, k1m;
    \\            simdgroup_load(qm, &Qs[sg_row][d0], HD);
    \\            simdgroup_load(k0m, &KV[d0 * BK + 0u], BK);
    \\            simdgroup_load(k1m, &KV[d0 * BK + 8u], BK);
    \\            simdgroup_multiply_accumulate(s0, qm, k0m, s0);
    \\            simdgroup_multiply_accumulate(s1, qm, k1m, s1);
    \\        }
    \\        simdgroup_store(s0, &Ss[sg_row][0u], BK);
    \\        simdgroup_store(s1, &Ss[sg_row][8u], BK);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // 3. Online tile-level softmax: 4 SIMDgroups x 8 rows = 32 rows;
    \\        //    lanes 0..15 hold columns 0..15 of row r.
    \\        for (uint dr = 0u; dr < 8u; ++dr) {
    \\            uint r = sg_row + dr;
    \\            float sv = (lane < tile_len) ? (Ss[r][lane] * p.scale) : -INFINITY;
    \\            float rmax = simd_max(sv);
    \\            float m_old = m_row[r];
    \\            float m_new = max(m_old, rmax);
    \\            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
    \\            float w = (lane < tile_len) ? exp(sv - m_new) : 0.0f;
    \\            float rsum = simd_sum(w);
    \\            if (lane < BK) Ss[r][lane] = w;
    \\            if (lane == 0u) {
    \\                l_row[r] = l_row[r] * alpha + rsum;
    \\                m_row[r] = m_new;
    \\                alpha_row[r] = alpha;
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // 4. Rescale Os by alpha_row AND load V into KV[tk][c] (BK x HD, stride HD = 72).
    \\        for (uint idx = tid; idx < BQ * HD; idx += 128u) {
    \\            uint r = idx / HD;
    \\            uint c = idx % HD;
    \\            Os[r][c] *= alpha_row[r];
    \\        }
    \\        for (uint idx = tid; idx < BK * HD; idx += 128u) {
    \\            uint tk = idx / HD;
    \\            uint c = idx % HD;
    \\            KV[tk * HD + c] = (tk < tile_len)
    \\                ? qkv[ulong(p.row_offset + k0 + tk) * 3ul * d + 2ul * d + ulong(h) * HD + c]
    \\                : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // 5. Os += P * V via simdgroup_float8x8 (9 output tiles of 8 cols each).
    \\        simdgroup_float8x8 p0, p1;
    \\        simdgroup_load(p0, &Ss[sg_row][0u], BK);
    \\        simdgroup_load(p1, &Ss[sg_row][8u], BK);
    \\        for (uint c0 = 0u; c0 < HD; c0 += 8u) {
    \\            simdgroup_float8x8 om, v0, v1;
    \\            simdgroup_load(om, &Os[sg_row][c0], HD);
    \\            simdgroup_load(v0, &KV[0u * HD + c0], HD);
    \\            simdgroup_load(v1, &KV[8u * HD + c0], HD);
    \\            simdgroup_multiply_accumulate(om, p0, v0, om);
    \\            simdgroup_multiply_accumulate(om, p1, v1, om);
    \\            simdgroup_store(om, &Os[sg_row][c0], HD);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    // Final normalize and store.
    \\    for (uint idx = tid; idx < BQ * HD; idx += 128u) {
    \\        uint r = idx / HD;
    \\        uint c = idx % HD;
    \\        uint gr = q0 + r;
    \\        if (gr < p.span) {
    \\            out[ulong(p.row_offset + gr) * d + ulong(h) * HD + c] = Os[r][c] / l_row[r];
    \\        }
    \\    }
    \\}
;

const PosAddParams = extern struct {
    pos_off: u64,
    total_bytes: u64,
    pos_dtype: u32,
    d: u32,
    side: u32,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    merge: u32,
    row_offset: u32,
};

const NormParams = extern struct {
    w_off: u64,
    b_off: u64,
    total_bytes: u64,
    w_dtype: u32,
    b_dtype: u32,
    has_bias: u32,
    rows: u32,
    width: u32,
    eps: f32,
    _pad: u32 = 0,
};

const LinearParams = extern struct {
    w_off: u64,
    b_off: u64,
    total_bytes: u64,
    w_dtype: u32,
    b_dtype: u32,
    has_bias: u32,
    M: u32,
    N: u32,
    K: u32,
    act: u32,
    add_res: u32,
};

const RopeParams = extern struct {
    span: u32,
    heads: u32,
    head_dim: u32,
    row_offset: u32,
};

const AttnParams = extern struct {
    span: u32,
    heads: u32,
    head_dim: u32,
    row_offset: u32,
    scale: f32,
};

fn dtypeCode(dt: st.DType) u32 {
    return switch (dt) {
        .bf16 => 0,
        .f16 => 1,
        .f32 => 2,
        else => unreachable,
    };
}

fn weightOffset(file: *const st.File, w: c.Weight) u64 {
    return @intFromPtr(w.bytes.ptr) - @intFromPtr(file.mapping.ptr);
}

pub const MetalVision = struct {
    device: metal.Device,
    queue: metal.Queue,
    library: metal.Library,
    shard: metal.Buffer,
    p_pos_add: metal.Pipeline,
    p_layernorm: metal.Pipeline,
    p_linear: metal.Pipeline,
    p_rope: metal.Pipeline,
    p_attn: metal.Pipeline,
    p_attn_hd72: metal.Pipeline,
    // Reusable scratch buffers grown lazily to the largest seen image.
    buf_patches: ?metal.Buffer = null,
    buf_x: ?metal.Buffer = null,
    buf_tmp: ?metal.Buffer = null,
    buf_normal: ?metal.Buffer = null,
    buf_qkv: ?metal.Buffer = null,
    buf_ff: ?metal.Buffer = null,
    buf_phases: ?metal.Buffer = null,
    buf_out: ?metal.Buffer = null,

    pub fn init(file: *const st.File) !MetalVision {
        const pool = metal.Pool.init();
        defer pool.deinit();
        const device = try metal.Device.init();
        errdefer device.deinit();
        const queue = try device.newQueue();
        errdefer queue.deinit();
        const library = try device.compileLibrary(shader_source);
        errdefer library.deinit();
        const shard = try device.mapBuffer(file.mapping);
        errdefer shard.deinit();
        const p_pos_add = try library.pipeline(device, "vit_pos_add");
        errdefer p_pos_add.deinit();
        const p_layernorm = try library.pipeline(device, "vit_layernorm");
        errdefer p_layernorm.deinit();
        const p_linear = try library.pipeline(device, "vit_linear_gemm");
        errdefer p_linear.deinit();
        const p_rope = try library.pipeline(device, "vit_rope_qk");
        errdefer p_rope.deinit();
        const p_attn = try library.pipeline(device, "vit_flash_attn");
        errdefer p_attn.deinit();
        const p_attn_hd72 = try library.pipeline(device, "vit_flash_attn_hd72");
        errdefer p_attn_hd72.deinit();
        return .{
            .device = device,
            .queue = queue,
            .library = library,
            .shard = shard,
            .p_pos_add = p_pos_add,
            .p_layernorm = p_layernorm,
            .p_linear = p_linear,
            .p_rope = p_rope,
            .p_attn = p_attn,
            .p_attn_hd72 = p_attn_hd72,
        };
    }

    pub fn deinit(self: *MetalVision) void {
        if (self.buf_patches) |b| b.deinit();
        if (self.buf_x) |b| b.deinit();
        if (self.buf_tmp) |b| b.deinit();
        if (self.buf_normal) |b| b.deinit();
        if (self.buf_qkv) |b| b.deinit();
        if (self.buf_ff) |b| b.deinit();
        if (self.buf_phases) |b| b.deinit();
        if (self.buf_out) |b| b.deinit();
        self.p_attn_hd72.deinit();
        self.p_attn.deinit();
        self.p_rope.deinit();
        self.p_linear.deinit();
        self.p_layernorm.deinit();
        self.p_pos_add.deinit();
        self.shard.deinit();
        self.library.deinit();
        self.queue.deinit();
        self.device.deinit();
        self.* = undefined;
    }

    fn ensureBuf(self: *MetalVision, slot: *?metal.Buffer, bytes: usize) !metal.Buffer {
        const need = @max(bytes, 16);
        if (slot.*) |existing| {
            if (existing.length >= need) return existing;
            existing.deinit();
            slot.* = null;
        }
        const created = try self.device.newBuffer(need);
        slot.* = created;
        return created;
    }

    fn dispatchLinear(
        self: *const MetalVision,
        enc: metal.Encoder,
        file: *const st.File,
        lin: c.Linear,
        src: metal.Buffer,
        dst: metal.Buffer,
        m_rows: usize,
        act: u32,
        add_res: bool,
    ) void {
        const params: LinearParams = .{
            .w_off = weightOffset(file, lin.weight),
            .b_off = if (lin.bias) |b| weightOffset(file, b) else 0,
            .total_bytes = file.mapping.len,
            .w_dtype = dtypeCode(lin.weight.dtype),
            .b_dtype = if (lin.bias) |b| dtypeCode(b.dtype) else 0,
            .has_bias = if (lin.bias != null) 1 else 0,
            .M = @intCast(m_rows),
            .N = @intCast(lin.to),
            .K = @intCast(lin.from),
            .act = act,
            .add_res = if (add_res) 1 else 0,
        };
        enc.setPipeline(self.p_linear);
        enc.setBuffer(0, self.shard.binding());
        enc.setBuffer(1, src.binding());
        enc.setBuffer(2, dst.binding());
        enc.setBytes(3, std.mem.asBytes(&params));
        enc.dispatchGroups(
            .{ .width = c.ceilDiv(lin.to, 32), .height = c.ceilDiv(m_rows, 32) },
            .{ .width = 128 },
        );
    }

    fn dispatchNorm(
        self: *const MetalVision,
        enc: metal.Encoder,
        file: *const st.File,
        norm: c.Norm,
        src: metal.Buffer,
        dst: metal.Buffer,
        rows: usize,
        eps: f32,
    ) void {
        const params: NormParams = .{
            .w_off = weightOffset(file, norm.weight),
            .b_off = if (norm.bias) |b| weightOffset(file, b) else 0,
            .total_bytes = file.mapping.len,
            .w_dtype = dtypeCode(norm.weight.dtype),
            .b_dtype = if (norm.bias) |b| dtypeCode(b.dtype) else 0,
            .has_bias = if (norm.bias != null) 1 else 0,
            .rows = @intCast(rows),
            .width = @intCast(norm.width),
            .eps = eps,
        };
        const tg_size: usize = if (norm.width >= 256) 256 else 128;
        enc.setPipeline(self.p_layernorm);
        enc.setBuffer(0, self.shard.binding());
        enc.setBuffer(1, src.binding());
        enc.setBuffer(2, dst.binding());
        enc.setBytes(3, std.mem.asBytes(&params));
        enc.dispatchGroups(.{ .width = rows }, .{ .width = tg_size });
    }

    pub fn encode(
        self: *MetalVision,
        encoder: *const qwen4.Encoder,
        a: Allocator,
        patches: []const f32,
        grids: []const c.Grid,
        n: usize,
        cancel: ?c.CancelToken,
    ) !c.Features {
        const cfg = encoder.config;
        const d = cfg.hidden_size;
        const m = cfg.spatial_merge_size;
        const head = d / cfg.num_heads;
        if (head > 256) return error.UnsupportedHeadDim;
        const nd = try c.mul(n, d);
        const rows = n / (m * m);
        const out_elems = try c.mul(rows, cfg.out_hidden_size);
        const half = head / 2;

        // Allocate/grow reusable GPU scratch buffers.
        const b_patches = try self.ensureBuf(&self.buf_patches, try c.mul(patches.len, @sizeOf(f32)));
        const b_x = try self.ensureBuf(&self.buf_x, try c.mul(nd, @sizeOf(f32)));
        const b_tmp = try self.ensureBuf(&self.buf_tmp, try c.mul(nd, @sizeOf(f32)));
        const b_normal = try self.ensureBuf(&self.buf_normal, try c.mul(nd, @sizeOf(f32)));
        const b_qkv = try self.ensureBuf(&self.buf_qkv, try c.mul(try c.mul(nd, 3), @sizeOf(f32)));
        const b_ff = try self.ensureBuf(&self.buf_ff, try c.mul(try c.mul(n, cfg.intermediate_size), @sizeOf(f32)));
        const b_phases = try self.ensureBuf(&self.buf_phases, try c.mul(try c.mul(n, half), @sizeOf(c.AxialPhase)));
        const b_out = try self.ensureBuf(&self.buf_out, try c.mul(out_elems, @sizeOf(f32)));

        if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;

        // Upload patch embeddings and compute exact axial phases once on CPU (microseconds).
        @memcpy(std.mem.bytesAsSlice(f32, b_patches.contents())[0..patches.len], patches);
        if (encoder.blocks.len > 0) {
            const phases_dst = std.mem.bytesAsSlice(c.AxialPhase, b_phases.contents())[0 .. n * half];
            var off: usize = 0;
            for (grids) |g| {
                const hw = g.h * g.w;
                const pspan = hw * half;
                const first_phases = phases_dst[off * half ..][0..pspan];
                for (0..hw) |i| {
                    const row, const col = qwen4.mergeCoords(i, g.w, m);
                    c.axialPhase(first_phases[i * half ..][0..half], row, col, cfg.rope_theta);
                }
                for (1..g.t) |t| {
                    @memcpy(phases_dst[(off + t * hw) * half ..][0..pspan], first_phases);
                }
                off += g.t * hw;
            }
        }

        const side = std.math.sqrt(cfg.num_position_embeddings);
        const attn_tg_mem = 16 * head * @sizeOf(f32) * 2;
        const scale = 1.0 / @sqrt(c.fl(head));

        // Submit patch + pos_embed + blocks in responsive chunks so client disconnects abort fast.
        const blocks_per_submit: usize = 3;
        var block_idx: usize = 0;
        var did_stem = false;
        while (!did_stem or block_idx < encoder.blocks.len) {
            if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;
            const pool = metal.Pool.init();
            defer pool.deinit();
            const cmd = try self.queue.commandBuffer();
            const enc = try cmd.encoder();

            if (!did_stem) {
                self.dispatchLinear(enc, &encoder.file, encoder.patch, b_patches, b_x, n, 0, false);
                var offset: usize = 0;
                for (grids) |g| {
                    const hw = g.h * g.w;
                    const p_pos: PosAddParams = .{
                        .pos_off = weightOffset(&encoder.file, encoder.position),
                        .total_bytes = encoder.file.mapping.len,
                        .pos_dtype = dtypeCode(encoder.position.dtype),
                        .d = @intCast(d),
                        .side = @intCast(side),
                        .grid_t = @intCast(g.t),
                        .grid_h = @intCast(g.h),
                        .grid_w = @intCast(g.w),
                        .merge = @intCast(m),
                        .row_offset = @intCast(offset),
                    };
                    enc.setPipeline(self.p_pos_add);
                    enc.setBuffer(0, self.shard.binding());
                    enc.setBuffer(1, b_x.binding());
                    enc.setBytes(2, std.mem.asBytes(&p_pos));
                    enc.dispatchThreads(.{ .width = d, .height = hw }, .{ .width = @min(d, 32), .height = @min(hw, 8) });
                    offset += g.t * hw;
                }
                did_stem = true;
            }

            const chunk_end = @min(block_idx + blocks_per_submit, encoder.blocks.len);
            while (block_idx < chunk_end) : (block_idx += 1) {
                const b = encoder.blocks[block_idx];
                self.dispatchNorm(enc, &encoder.file, b.norm1, b_x, b_normal, n, cfg.layer_norm_eps);
                self.dispatchLinear(enc, &encoder.file, b.qkv, b_normal, b_qkv, n, 0, false);

                var offset: usize = 0;
                for (grids) |g| {
                    const span = g.h * g.w;
                    for (0..g.t) |_| {
                        const rp: RopeParams = .{
                            .span = @intCast(span),
                            .heads = @intCast(cfg.num_heads),
                            .head_dim = @intCast(head),
                            .row_offset = @intCast(offset),
                        };
                        enc.setPipeline(self.p_rope);
                        enc.setBuffer(0, b_qkv.binding());
                        enc.setBuffer(1, b_phases.binding());
                        enc.setBytes(2, std.mem.asBytes(&rp));
                        enc.dispatchThreads(
                            .{ .width = half, .height = 2 * cfg.num_heads, .depth = span },
                            .{ .width = @min(half, 32), .height = @min(2 * cfg.num_heads, 4), .depth = 1 },
                        );

                        const ap: AttnParams = .{
                            .span = @intCast(span),
                            .heads = @intCast(cfg.num_heads),
                            .head_dim = @intCast(head),
                            .row_offset = @intCast(offset),
                            .scale = scale,
                        };
                        if (head == 72) {
                            enc.setPipeline(self.p_attn_hd72);
                            enc.setBuffer(0, b_qkv.binding());
                            enc.setBuffer(1, b_tmp.binding());
                            enc.setBytes(2, std.mem.asBytes(&ap));
                            enc.dispatchGroups(
                                .{ .width = c.ceilDiv(span, 32), .height = cfg.num_heads },
                                .{ .width = 128 },
                            );
                        } else {
                            enc.setPipeline(self.p_attn);
                            enc.setBuffer(0, b_qkv.binding());
                            enc.setBuffer(1, b_tmp.binding());
                            enc.setBytes(2, std.mem.asBytes(&ap));
                            enc.setThreadgroupMemory(0, attn_tg_mem);
                            enc.dispatchGroups(
                                .{ .width = c.ceilDiv(span, 4), .height = cfg.num_heads },
                                .{ .width = 128 },
                            );
                        }
                        offset += span;
                    }
                }

                self.dispatchLinear(enc, &encoder.file, b.proj, b_tmp, b_x, n, 0, true);
                self.dispatchNorm(enc, &encoder.file, b.norm2, b_x, b_normal, n, cfg.layer_norm_eps);
                self.dispatchLinear(enc, &encoder.file, b.fc1, b_normal, b_ff, n, 1, false);
                self.dispatchLinear(enc, &encoder.file, b.fc2, b_ff, b_x, n, 0, true);
            }

            if (block_idx == encoder.blocks.len) {
                const norm_rows = nd / encoder.merger_norm.width;
                self.dispatchNorm(enc, &encoder.file, encoder.merger_norm, b_x, b_normal, norm_rows, cfg.layer_norm_eps);
                self.dispatchLinear(enc, &encoder.file, encoder.merge_fc1, b_normal, b_tmp, rows, 2, false);
                self.dispatchLinear(enc, &encoder.file, encoder.merge_fc2, b_tmp, b_out, rows, 0, false);
            }

            enc.end();
            _ = try cmd.submitAndWait();
        }

        if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;
        const y = try a.alloc(f32, out_elems);
        @memcpy(y, std.mem.bytesAsSlice(f32, b_out.contents())[0..out_elems]);
        return .{ .values = y, .rows = rows, .width = cfg.out_hidden_size };
    }
};
