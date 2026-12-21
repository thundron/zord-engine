#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Standalone V4.1-Flash shared key=value attention. See deepseek_v41_gpu.zig.
struct Attention {
    uint head_dim, heads, queries, raw_rows, compressed_rows, selected_len;
    float scale;
    uint output;
};
static_assert(sizeof(Attention) == 32, "DeepSeek V4.1 attention ABI");

inline float cast_output(float x, uint mode) {
    if (mode == 0) return x;
    const uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return as_type<float>((bits & 0xffff0000u) | 0x00400000u);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// One full SIMDgroup per query/head. No materialized score buffer. Register
// chunks cover the entire packed latent, including all rotated tail columns.
kernel void deepseek_v41_attention(
    device const float* query [[buffer(0)]],
    device const float* raw [[buffer(1)]],
    device const float* compressed [[buffer(2)]],
    device const uint* routes [[buffer(3)]],
    device const float* sink [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Attention& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint lanes = 32;
    constexpr uint max_chunks = 16; // head_dim <= 512
    const uint base = (group.y * p.heads + group.x) * p.head_dim;
    const uint chunks = (p.head_dim + lanes - 1) / lanes;
    query += base;
    out += base;

    const uint route = group.y * 4;
    uint raw_row = routes[route];
    uint raw_left = routes[route + 1];
    uint selected = routes[route + 2];
    const uint selected_count = routes[route + 3];
    bool valid = raw_left <= p.raw_rows && (raw_left == 0 || raw_row < p.raw_rows) &&
                 selected <= p.selected_len && selected_count <= p.selected_len - selected;
    const uint end = valid ? selected + selected_count : selected;
    const uint selected_base = p.queries * 4;

    float q[max_chunks] = {};
    float acc[max_chunks] = {};
    for (uint j = 0; j < chunks; ++j) {
        const uint col = j * lanes + lane;
        if (col < p.head_dim) q[j] = query[col];
    }

    float peak = sink[group.x];
    float mass = 1.0f; // virtual zero-value sink row
    while (valid && (raw_left > 0 || selected < end)) {
        device const float* kv;
        if (raw_left > 0) {
            kv = raw + raw_row * p.head_dim;
            --raw_left;
            if (++raw_row == p.raw_rows) raw_row = 0;
        } else {
            const uint row = routes[selected_base + selected++];
            if (row >= p.compressed_rows) {
                valid = false;
                break;
            }
            kv = compressed + row * p.head_dim;
        }

        float v[max_chunks];
        float dot = 0;
        for (uint j = 0; j < chunks; ++j) {
            const uint col = j * lanes + lane;
            v[j] = col < p.head_dim ? kv[col] : 0.0f;
            dot += q[j] * v[j];
        }
        const float score = p.scale * simd_sum(dot);
        const float next_peak = metal::max(peak, score);
        const float prev = metal::precise::exp(peak - next_peak);
        const float weight = metal::precise::exp(score - next_peak);
        mass = mass * prev + weight;
        for (uint j = 0; j < chunks; ++j) acc[j] = acc[j] * prev + weight * v[j];
        peak = next_peak;
    }

    for (uint j = 0; j < chunks; ++j) {
        const uint col = j * lanes + lane;
        if (col < p.head_dim) out[col] = valid ? cast_output(acc[j] / mass, p.output) : 0.0f;
    }
}

// Flash decode operations. Matrix slab layout: deepseek_v41_ops.zig.
#define X(i) as_type<float>(x[(i)])
#define W(i) weights[(i)]
#define R(i) route_data[(i)]
#define Z(i) as_type<float>(z[(i)])
#define E(i) as_type<float>(extra[(i)])
#define STORE(i, v) result[(i)] = as_type<uint>(v)
#define STORE_ID(i, v) result[(i)] = (v)
#define F as_type<float>
#define H(i) float(as_type<half>(ushort(i)))
#define SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)
#define EXP metal::precise::exp
#define LOG metal::precise::log
#define PRECISE

float sigmoid_value(float x) {
    float ex = EXP(-abs(x));
    return x >= 0.0f ? 1.0f / (1.0f + ex) : ex / (1.0f + ex);
}

float sqrt_softplus(float x) {
    float u = EXP(-abs(x));
    float y = 1.0f + u;
    return sqrt(max(0.0f, x) + (y == 1.0f ? u : LOG(y) * (u / (y - 1.0f))));
}

float decode_e4m3(uint bits) {
    uint mantissa = bits & 7u;
    uint exponent = (bits >> 3u) & 15u;
    if (exponent == 15u && mantissa == 7u) return F(0x7fc00000u);
    float val = float(exponent == 0u ? mantissa : mantissa + 8u) * F((max(exponent, 1u) + 117u) << 23u);
    return (bits & 128u) != 0u ? -val : val;
}

float decode_e8m0(uint bits) {
    return F(bits == 255u ? 0x7fc00000u : (bits == 0u ? 0x00400000u : bits << 23u));
}

inline float mul1(uint state) {
    uint x = state * 0x83dcd12du;
    uint pairs = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
    uint sum = (pairs & 65535u) + (pairs >> 16u);
    half a = as_type<half>(ushort(0x6400u + sum));
    return float(metal::fma(a, as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931))));
}

struct DecodeOps { uint a, b, c, d, e, f, g, flags; };
static_assert(sizeof(DecodeOps) == 32, "DeepSeek V4.1 operation ABI");

kernel void deepseek_v41_ops(
    device const uint* x [[buffer(0)]],
    device const uint* weights [[buffer(1)]],
    device const uint* route_data [[buffer(2)]],
    device const uint* z [[buffer(3)]],
    device const uint* extra [[buffer(4)]],
    device uint* result [[buffer(5)]],
    constant DecodeOps& p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint a = p.a, b = p.b, c = p.c, d = p.d, e = p.e, f = p.f, g = p.g, flags = p.flags;
    threadgroup float had[128];
    threadgroup uint best_ids[32];
    const uint none = 0xffffffffu;
    uint op = flags & 255u;
    uint bf = flags & 256u;
    uint i = group * 32u + lane;
    if (op <= 3u) {
        // a=K, b=N, c=0 for one matrix or number of route slots,
        // d/e=first expert/count, f=destination offset for static chunks.
        uint width = op == 1u ? a : b;
        uint block = op == 2u ? 32u : 128u;
        uint groups = (width + block - 1u) / block;
        uint slot = group / groups;
        uint tile = group % groups;
        bool ext = (flags & 4096u) != 0u;
        device const uint* hdr = ext ? extra : weights;
        uint m = 0u;
        if (c != 0u) {
            uint id = R(slot);
            if (id < d || id - d >= e) return;
            m = ext ? hdr[id] : hdr[id - d];
        }
        uint encoding = hdr[m];
        uint rate = hdr[m + 1u];
        uint data = ext ? hdr[m + 2u] : (m + hdr[m + 2u]);
        uint xi = ((flags & 8192u) != 0u || (flags & 512u) != 0u) ? g : (g + slot * a);
        uint yi = slot * b;
        if (op == 2u) {
            if ((flags & 8192u) != 0u) {
                // One full 32-lane SIMDgroup per output row for small-N dense projections.
                uint row = group;
                if (row >= b) return;
                PRECISE float sum = 0.0f;
                if (encoding == 4u) {
                    uint scales = m + hdr[m + 5u];
                    uint srow = (row >> 5) * rate;
                    for (uint j = lane; j < a; j += 32u) {
                        uint at = j * b + row;
                        uint si = srow + (j >> 5);
                        uint wc = (W(data + (at >> 2)) >> ((at & 3u) * 8u)) & 255u;
                        uint sc = (W(scales + (si >> 2)) >> ((si & 3u) * 8u)) & 255u;
                        sum += X(xi + j) * (decode_e4m3(wc) * decode_e8m0(sc));
                    }
                } else if (encoding == 0u) {
                    for (uint j = lane; j < a; j += 32u) {
                        sum += X(xi + j) * F(W(data + j * b + row));
                    }
                } else if (encoding == 1u) {
                    for (uint j = lane; j < a; j += 32u) {
                        uint at = j * b + row;
                        uint code = (W(data + (at >> 1)) >> ((at & 1u) * 16u)) & 65535u;
                        sum += X(xi + j) * F(code << 16u);
                    }
                } else {
                    for (uint j = lane; j < a; j += 32u) {
                        uint at = j * b + row;
                        uint code = (W(data + (at >> 1)) >> ((at & 1u) * 16u)) & 65535u;
                        sum += X(xi + j) * H(code);
                    }
                }
                sum = simd_sum(sum);
                if (lane == 0u) {
                    if ((flags & 2048u) != 0u) {
                        STORE(f + row, cast_output(sum, bf));
                    } else {
                        STORE(row, sum);
                    }
                }
                return;
            }
            uint row = tile * 32u + lane;
            if (row >= b) return;
            PRECISE float sum = 0.0f;
            if (encoding == 4u) {
                uint scales = m + W(m + 5u);
                for (uint j = 0u; j < a; ++j) {
                    uint at = j * b + row;
                    uint si = (row / 32u) * rate + j / 32u;
                    uint wc = (W(data + at / 4u) >> ((at & 3u) * 8u)) & 255u;
                    uint sc = (W(scales + si / 4u) >> ((si & 3u) * 8u)) & 255u;
                    sum += X(xi + j) * (decode_e4m3(wc) * decode_e8m0(sc));
                }
            } else if (encoding != 3u) {
                for (uint j = 0u; j < a; ++j) {
                    uint at = j * b + row;
                    uint code = W(data + (encoding == 0u ? at : at / 2u));
                    if (encoding != 0u) code = (code >> ((at & 1u) * 16u)) & 65535u;
                    float w = encoding == 0u ? F(code) : (encoding == 1u ? F(code << 16u) : H(code));
                    sum += X(xi + j) * w;
                }
            } else {
                const uint words = 4u * rate;
                const uint bits = words * 32u;
                const uint row_lo = (row & 7u) * 4u;
                const uint code_base = 4u * ((row >> 3u) & 1u);
                const uint base_c = ((code_base + 1u) * rate) >> 1;
                const uint d1 = (((code_base + 2u) * rate) >> 1) - base_c;
                const uint d2 = (((code_base + 3u) * rate) >> 1) - base_c;
                const uint d3 = (((code_base + 4u) * rate) >> 1) - base_c;
                const uint s1 = 48u - d1;
                const uint s2 = 48u - d2;
                const uint s3 = 48u - d3;
                uint k0_g[4], k1_g[4], k2_g[4], off_g[4];
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    uint b0 = bits + (row_lo + g) * words + base_c - 16u;
                    if (b0 >= bits) b0 -= bits;
                    if (b0 >= bits) b0 -= bits;
                    uint k0 = b0 >> 5;
                    uint k1 = k0 + 1u == words ? 0u : k0 + 1u;
                    uint k2 = k1 + 1u == words ? 0u : k1 + 1u;
                    k0_g[g] = k0;
                    k1_g[g] = k1;
                    k2_g[g] = k2;
                    off_g[g] = b0 & 31u;
                }
                const uint tile_stride = (b >> 4) * words;
                uint ring = data + (row >> 4) * words;
                const uint z_base = slot * a;
                for (uint kt = 0u; kt < a; kt += 16u) {
                    float zv = (lane < 16u) ? Z(z_base + kt + lane) : 0.0f;
                    #pragma unroll
                    for (uint g = 0u; g < 4u; ++g) {
                        uint off0 = off_g[g];
                        uint w0 = W(ring + k0_g[g]);
                        uint w1 = W(ring + k1_g[g]);
                        uint hi = off0 ? ((w0 << off0) | (w1 >> (32u - off0))) : w0;
                        uint lo;
                        if (off0 == 0u) {
                            lo = w1;
                        } else if (off0 + d3 > 48u) {
                            uint w2 = W(ring + k2_g[g]);
                            lo = (w1 << off0) | (w2 >> (32u - off0));
                        } else {
                            lo = w1 << off0;
                        }
                        ulong w64 = (ulong(hi) << 32) | ulong(lo);
                        ushort c0 = ushort(g * 2u);
                        sum = fma(simd_shuffle(zv, c0), mul1(uint(w64 >> 48u)), sum);
                        sum = fma(simd_shuffle(zv, ushort(c0 + 1u)), mul1(uint(w64 >> s1) & 65535u), sum);
                        sum = fma(simd_shuffle(zv, ushort(c0 + 8u)), mul1(uint(w64 >> s2) & 65535u), sum);
                        sum = fma(simd_shuffle(zv, ushort(c0 + 9u)), mul1(uint(w64 >> s3) & 65535u), sum);
                    }
                    ring += tile_stride;
                }
            }
            if ((flags & 2048u) != 0u) {
                STORE(f + yi + row, cast_output(sum, bf));
            } else {
                STORE(yi + row, sum);
            }
            return;
        }
        if (op == 1u && encoding != 3u) return;
        if (encoding != 3u) {
            for (uint row = tile * 128u + lane; row < min(b, (tile + 1u) * 128u); row += 32u) {
                STORE(f + yi + row, cast_output(X(yi + row), bf));
            }
            return;
        }
        uint base = tile * 128u;
        uint meta = hdr[m + (op == 1u ? 3u : 4u)];
        for (uint j = lane; j < 128u; j += 32u) {
            uint at = base + j;
            had[j] = op == 1u ? X(xi + at) * F(hdr[m + meta + at]) : X(yi + at);
        }
        SYNC();
        for (uint step = 1u; step < 128u; step *= 2u) {
            for (uint j = lane; j < 64u; j += 32u) {
                uint l = (j / step) * 2u * step + j % step;
                float v0 = had[l];
                float v1 = had[l + step];
                had[l] = v0 + v1;
                had[l + step] = v0 - v1;
            }
            SYNC();
        }
        uint scale = hdr[m + 5u];
        uint bias = hdr[m + 6u];
        for (uint j = lane; j < 128u; j += 32u) {
            uint at = base + j;
            PRECISE float v = had[j] * 0.08838834764831844f;
            if (op == 1u) {
                STORE(slot * a + at, v);
            } else {
                v *= F(hdr[m + meta + at]);
                if (scale != none) v *= F(hdr[m + scale + at]);
                if (bias != none) v += F(hdr[m + bias + at]);
                STORE(f + yi + at, cast_output(v, bf));
            }
        }
    } else if (op == 4u) {
        // a=flattened residual width, b=Sinkhorn iterations, c/d=epsilons.
        PRECISE float sum = 0.0f;
        for (uint j = lane; j < a; j += 32u) sum += X(j) * X(j);
        had[lane] = sum;
        SYNC();
        if (lane != 0u) return;
        sum = 0.0f;
        for (uint j = 0u; j < 32u; ++j) sum += had[j];
        float inv = 1.0f / sqrt(sum / float(a) + F(c));
        float eps = F(d);
        for (uint j = 0u; j < 4u; ++j) {
            STORE(j, sigmoid_value((Z(j) * inv) * F(W(0u)) + F(W(3u + j))) + eps);
            STORE(4u + j, 2.0f * sigmoid_value((Z(4u + j) * inv) * F(W(1u)) + F(W(7u + j))));
        }
        float mixv[16];
        for (uint j = 0u; j < 16u; ++j) mixv[j] = (Z(8u + j) * inv) * F(W(2u)) + F(W(11u + j));
        for (uint iter = 0u; iter < b; ++iter) {
            for (uint r = 0u; r < 16u; r += 4u) {
                sum = eps;
                if (iter == 0u) {
                    float peak = max(max(mixv[r], mixv[r + 1u]), max(mixv[r + 2u], mixv[r + 3u]));
                    sum = 0.0f;
                    for (uint j = r; j < r + 4u; ++j) {
                        mixv[j] = EXP(mixv[j] - peak);
                        sum += mixv[j];
                    }
                } else {
                    for (uint j = r; j < r + 4u; ++j) sum += mixv[j];
                }
                for (uint j = r; j < r + 4u; ++j) mixv[j] = mixv[j] / sum + (iter == 0u ? eps : 0.0f);
            }
            for (uint j = 0u; j < 4u; ++j) {
                sum = eps;
                for (uint r = j; r < 16u; r += 4u) sum += mixv[r];
                for (uint r = j; r < 16u; r += 4u) mixv[r] /= sum;
            }
        }
        for (uint j = 0u; j < 16u; ++j) STORE(8u + j, mixv[j]);
    } else if (op == 5u || op == 6u) {
        if (i >= a) return;
        if (op == 5u) {
            PRECISE float sum = 0.0f;
            for (uint s = 0u; s < 4u; ++s) sum += X(s * a + i) * F(W(s));
            STORE(i, cast_output(sum, bf));
        } else {
            for (uint to = 0u; to < 4u; ++to) {
                PRECISE float sum = 0.0f;
                for (uint s = 0u; s < 4u; ++s) sum += X(s * a + i) * F(W(8u + s * 4u + to));
                STORE(to * a + i, cast_output(sum + F(W(4u + to)) * Z(i), bf));
            }
        }
    } else if (op == 7u) {
        // a=experts, b=top-k, g=routed scaling factor. The unweighted
        // shared expert is an extra slot. Output order matches the oracle.
        if (lane != 0u) return;
        bool softmax = (flags & 1024u) != 0u;
        float score[8];
        float prob[8];
        uint ids[8];
        float peak = -F(0x7f800000u);
        float denom = 1.0f;
        for (uint j = 0u; j < a; ++j) {
            float v = X(j);
            if (isnan(v) || isinf(v)) {
                for (uint s = 0u; s <= b; ++s) STORE_ID(s, none);
                return;
            }
            peak = max(peak, v);
        }
        if (softmax) {
            denom = 0.0f;
            for (uint j = 0u; j < a; ++j) denom += EXP(X(j) - peak);
        }
        uint count = 0u;
        for (uint j = 0u; j < a; ++j) {
            float logit = X(j);
            float v = softmax ? EXP(logit - peak) / denom : sqrt_softplus(logit);
            float sel = softmax ? logit : (v + F(W(j)));
            uint s = 0u;
            while (s < count && sel <= score[s]) ++s;
            if (s == b) continue;
            count = min(count + 1u, b);
            for (uint j2 = count - 1u; j2 > s; --j2) {
                score[j2] = score[j2 - 1u];
                prob[j2] = prob[j2 - 1u];
                ids[j2] = ids[j2 - 1u];
            }
            score[s] = sel;
            prob[s] = v;
            ids[s] = j;
        }
        denom = 1.0f;
        if ((flags & 512u) != 0u && b > 1u) {
            denom = 0.0f;
            for (uint s = 0u; s < b; ++s) denom += prob[s];
            denom = softmax ? max(denom, 1e-12f) : denom + 1e-20f;
        }
        for (uint s = 0u; s < b; ++s) {
            uint rank = 0u;
            for (uint j = 0u; j < b; ++j) if (ids[j] < ids[s]) ++rank;
            STORE_ID(rank, ids[s]);
            STORE(b + 1u + rank, (prob[s] / denom) * F(g));
        }
        STORE_ID(b, a);
        STORE(2u * b + 1u, 1.0f);
    } else if (op == 8u) {
        // a=intermediate width, b=route slots, g=clamp limit.
        if (i >= a * b || R(i / a) == none) return;
        float gate = X(i);
        float up = F(W(i));
        float limit = F(g);
        if (limit > 0.0f) {
            gate = min(gate, limit);
            up = clamp(up, -limit, limit);
        }
        PRECISE float activated = (gate * sigmoid_value(gate)) * up;
        STORE(i, cast_output(activated * F(R(b + i / a)), bf));
    } else if (op == 9u) {
        if (i >= a) return;
        if (R(0u) == none) {
            STORE(i, F(0x7fc00000u));
            return;
        }
        PRECISE float sum = 0.0f;
        for (uint slot = 0u; slot < b; ++slot) sum += X(slot * a + i);
        STORE(i, cast_output(sum, bf));
    } else if (op == 10u) {
        // a=logit count, [b,c)=permitted tokens, d=excluded token.
        // A separate score buffer is optional (DSpark Markov addition).
        float best = -F(0x7f800000u);
        uint id = none;
        bool invalid = false;
        for (uint j = b + lane; j < min(a, c); j += 32u) {
            if (j == d) continue;
            float score = X(j);
            if (e != 0u) {
                score += E(j);
                invalid = invalid || !metal::isfinite(score);
            }
            if (score > best || (score == best && j < id)) {
                best = score;
                id = j;
            }
        }
        had[lane] = best;
        had[32u + lane] = invalid ? 1.0f : 0.0f;
        best_ids[lane] = id;
        SYNC();
        if (lane == 0u) {
            for (uint j = 1u; j < 32u; ++j) {
                if (had[j] > best || (had[j] == best && best_ids[j] < id)) {
                    best = had[j];
                    id = best_ids[j];
                }
            }
            for (uint j = 0u; j < 32u; ++j) if (had[32u + j] != 0.0f) id = none;
            STORE_ID(0u, id);
        }
    } else if (op == 11u) {
        PRECISE float sum = 0.0f;
        for (uint j = lane; j < a; j += 32u) {
            float v = X(j);
            sum += v * v;
        }
        sum = simd_sum(sum);
        if (lane == 0u) had[0] = 1.0f / sqrt(sum / float(a) + F(g));
        SYNC();
        for (uint j = lane; j < a; j += 32u) {
            PRECISE float value = (X(j) * had[0]) * F(W(j));
            STORE(j, cast_output(value, bf));
        }
    } else if (op == 12u) {
        uint offset = group * a;
        PRECISE float dot = 0.0f;
        PRECISE float qnorm = 0.0f;
        PRECISE float knorm = 0.0f;
        for (uint j = offset + lane; j < offset + a; j += 32u) {
            float x0 = X(j);
            float k0 = Z(j);
            dot += ((x0 * F(W(j))) * F(R(j))) * k0;
            qnorm += x0 * x0;
            knorm += k0 * k0;
        }
        dot = simd_sum(dot);
        qnorm = simd_sum(qnorm);
        knorm = simd_sum(knorm);
        if (lane == 0u) {
            float qi = 1.0f / sqrt(qnorm / float(a) + F(g));
            float ki = 1.0f / sqrt(knorm / float(a) + F(g));
            dot *= (qi * ki) * (1.0f / sqrt(float(a)));
            float mag = sqrt(max(abs(dot), 1e-6f));
            had[0] = sigmoid_value(dot < 0.0f ? -mag : mag);
        }
        SYNC();
        for (uint j = lane; j < a; j += 32u) {
            PRECISE float value = X(offset + j) + had[0] * Z(4u * a + j);
            STORE(offset + j, cast_output(value, bf));
        }
    }
}
