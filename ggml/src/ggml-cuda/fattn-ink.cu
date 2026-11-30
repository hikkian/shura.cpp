// Scheme based on Strata, Copyright (c) 2026 Niko1221 and the Strata contributors, MIT license.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// The V transpose descends from inkling-rocm/kernels/relpos_fa.cuh.
// Copyright 2026 Can Ahmet Ozguven, Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0).

#include "fattn-ink.cuh"
#include "fattn-common.cuh"
#include "dequantize.cuh"

#include <atomic>
#include <climits>
#include <type_traits>

#if defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE)
namespace {

constexpr int nqt = 4;
constexpr int tile_k = 32;
constexpr int gqa = 3;
constexpr int head_dim = 128;
constexpr int wmma_dim = 16;
constexpr int wave_size = 32;
constexpr int queries_per_block = nqt * wmma_dim;
constexpr int threads = wave_size * gqa * nqt;
constexpr int k_stride = head_dim + 8;
constexpr int v_stride = tile_k + 8;
constexpr int quant_size = 32;

struct ink_input {
    const char * data;
    size_t row_stride;
    size_t head_stride;
};

struct ink_params {
    ink_input q, k, v;
    const half * mask;
    const float * sinks;
    const float * table;
    const int32_t * pos_k;
    const int32_t * pos_q;
    const int * kv_max;
    const uint8_t * visibility;
    float * out;
    size_t mask_stride;
    bool causal_pos;
    bool edge;           // SHURA (KVREAD1): see "lonely" keys below
    bool far;            // SHURA (ATTN-LONG): tiles without a key within the extent read no bias table
    const uint8_t * open; // SHURA (ATTN-CUT): [ntiles_q][n_key_tiles_all] 1 = every query of the tile has mask 0 on every key
    int n_key_tiles_all;
    int n_q, n_kv, n_head, extent;
    float scale;
};

#if defined(RDNA3_0)
using ink_f16x2      = _Float16 __attribute__((ext_vector_type(2)));
using ink_f16x16     = _Float16 __attribute__((ext_vector_type(16)));
using ink_lds_f16x16 = _Float16 __attribute__((ext_vector_type(16), aligned(16)));
using ink_f32x8      = float __attribute__((ext_vector_type(8)));
using ink_u32x8      = uint32_t __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t ink_pack(float a, float b) {
    return __builtin_bit_cast(uint32_t, (ink_f16x2{(_Float16) a, (_Float16) b}));
}

// Exchange the two lanes that hold the even and odd rows of a WMMA output column.
static __device__ __forceinline__ uint32_t ink_swap_rows(uint32_t x) {
    return __builtin_amdgcn_permlanex16(0, x, 0x76543210u, 0xfedcba98u, false, false);
}

template <ggml_type type>
static __device__ __forceinline__ void ink_unpack(const char * row, int chunk, uint32_t (&packed)[quant_size/2]) {
    if constexpr (type == GGML_TYPE_Q5_0) {
#pragma unroll
        for (int j = 0; j < quant_size/4; ++j) {
            float2 a, b;
            dequantize_q5_0(row, chunk, 2*j, a);
            dequantize_q5_0(row, chunk, 2*j + 1, b);
            packed[j]                = ink_pack(a.x, b.x);
            packed[j + quant_size/4] = ink_pack(a.y, b.y);
        }
    } else {
#pragma unroll
        for (int j = 0; j < quant_size/2; ++j) {
            if constexpr (type == GGML_TYPE_Q8_0) {
                float2 values;
                dequantize_q8_0(row, chunk, 2*j, values);
                packed[j] = ink_pack(values.x, values.y);
            } else {
                memcpy(&packed[j], row + (chunk*quant_size + 2*j)*sizeof(half), sizeof(uint32_t));
            }
        }
    }
}

template <ggml_type type, bool transpose>
static __device__ __forceinline__ void ink_load_kv(
        const char * row, int j, int chunk, _Float16 * lds) {
    uint32_t packed[quant_size/2] = {};
    if (row) {
        ink_unpack<type>(row, chunk, packed);
    }

    if constexpr (transpose) {
        // A pair of lanes writes keys j and j^2 as one dword in the even/odd key layout.
        const bool upper = (j & 2) != 0;
        const int slot = (j & ~15) + 8*(j & 1) + 2*((j >> 2) & 3);
        _Float16 * col = lds + chunk*quant_size*v_stride + slot;
        const uint32_t lo = upper ? 0x01000504u : 0x05040100u;
        const uint32_t hi = upper ? 0x03020706u : 0x07060302u;
#pragma unroll
        for (int d = 0; d < quant_size/2; d += 2) {
            const uint32_t keep = upper ? packed[d + 1] : packed[d];
            const uint32_t send = upper ? packed[d] : packed[d + 1];
            const uint32_t recv = __builtin_amdgcn_mov_dpp(send, 0x4e, 0xf, 0xf, true);
            uint32_t * dst0 = reinterpret_cast<uint32_t *>(col + 2*(d + upper)*v_stride);
            uint32_t * dst1 = reinterpret_cast<uint32_t *>(col + (2*(d + upper) + 1)*v_stride);
            *dst0 = __builtin_amdgcn_perm(recv, keep, lo);
            *dst1 = __builtin_amdgcn_perm(recv, keep, hi);
        }
    } else {
        uint4 * dst = reinterpret_cast<uint4 *>(lds + j*k_stride + chunk*quant_size);
#pragma unroll
        for (int d = 0; d < quant_size/8; ++d) {
            dst[d] = make_uint4(packed[4*d], packed[4*d + 1], packed[4*d + 2], packed[4*d + 3]);
        }
    }
}
#endif // defined(RDNA3_0)

// SHURA (ATTN-CUT): one block per (query tile, key tile): 1 if the mask of every query of the tile is 0 on all tile_k keys.
// Such a key tile far from the queries (no key within the relative extent) needs neither the mask nor the bias table.
constexpr int open_threads = 2*queries_per_block;

static __global__ __launch_bounds__(open_threads) void flash_attn_ink_open(
        const half * mask, size_t mask_stride, int n_q, int n_kv, int n_key_tiles_all, uint8_t * open,
        const int32_t * pos_k, const int32_t * pos_q) {
    const int query_tile = blockIdx.x;
    const int key_tile = blockIdx.y;
    const int qi = threadIdx.x % queries_per_block;
    const int part = threadIdx.x / queries_per_block;   // which half of the tile_k keys
    const int q = query_tile*queries_per_block + qi;
    const int key0 = key_tile*tile_k;
    __shared__ int closed;
    if (threadIdx.x == 0) {
        closed = key0 + tile_k > n_kv ? 1 : 0;
    }
    __syncthreads();
    if (!closed && q < n_q) {
        const int k = key0 + part*(tile_k/2);
        const uint16_t * row = reinterpret_cast<const uint16_t *>(mask + size_t(q)*mask_stride + k);
        const int pq = pos_q ? pos_q[q] : 0;
        bool ok = true;
#pragma unroll
        for (int i = 0; i < tile_k/2; ++i) {
            ok &= row[i] == 0x0000 && (!pos_k || pos_k[k + i] <= pq);
        }
        if (!ok) {
            atomicOr(&closed, 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        open[size_t(query_tile)*n_key_tiles_all + key_tile] = closed ? 0 : 1;
    }
}

template <ggml_type type_k, ggml_type type_v, bool CUT>
__launch_bounds__(threads, 1)
static __global__ void flash_attn_ink(const ink_params p) {
#if defined(RDNA3_0)
    static_assert(wave_size == ggml_cuda_get_physical_warp_size(), "INK WMMA needs wave32");
    static_assert(tile_k % wave_size == 0, "K/V load must keep key pairs in one wave");
    __shared__ __align__(16) _Float16 k_lds[tile_k * k_stride];
    __shared__ __align__(16) _Float16 v_lds[head_dim * v_stride];
    __shared__ int32_t pos_lds[tile_k];

    const int tid = threadIdx.x;
    const int wave = tid / wave_size;
    const int lane = tid % wave_size;
    const int lc = lane % wmma_dim;
    const int lh = lane / wmma_dim;
    // Later query tiles generally visit more keys in a sorted causal cache.
    const int query_tile = gridDim.x - 1 - blockIdx.x;
    const int hkv = blockIdx.y;
    const int head = hkv*gqa + wave % gqa;
    const int q = query_tile*queries_per_block + (wave / gqa)*wmma_dim + lc;
    const bool valid_q = q < p.n_q;
    const int kv_end = p.kv_max[query_tile];
    const uint8_t * visibility = p.visibility ?
        p.visibility + size_t(query_tile)*((p.n_kv - 1) / FATTN_KQ_STRIDE + 1) : nullptr;
    const char * k = p.k.data + size_t(hkv)*p.k.head_stride;
    const char * v = p.v.data + size_t(hkv)*p.v.head_stride;
    const float * qr = valid_q ? reinterpret_cast<const float *>(p.q.data + size_t(q)*p.q.row_stride + size_t(head)*p.q.head_stride) : nullptr;
    const half * mask = valid_q ? p.mask + size_t(q)*p.mask_stride : nullptr;
    const int qpos = valid_q ? p.pos_q[q] : 0;
    const float * bias_row = valid_q ? p.table + (size_t(q)*p.n_head + head)*(size_t(p.extent) + 1) : nullptr;
    const float bias_far = valid_q ? bias_row[p.extent] : 0.0f;

    constexpr int n_dim_tiles = head_dim / wmma_dim;
    constexpr int n_key_tiles = tile_k / wmma_dim;
    ink_f16x16 q_frag[n_dim_tiles];
    ink_f32x8 out[n_dim_tiles];
#pragma unroll
    for (int d = 0; d < n_dim_tiles; ++d) {
        ink_f16x16 frag = {};
#pragma unroll
        for (int e = 0; e < wmma_dim; ++e) {
            frag[e] = valid_q ? (_Float16) qr[d*wmma_dim + e] : (_Float16) 0;
        }
        q_frag[d] = frag;
        out[d] = ink_f32x8{};
    }

    const float sink = p.sinks ? p.sinks[head] : -INFINITY;
    float m = sink;
    float l = lh == 0 && sink != -INFINITY ? 1.0f : 0.0f;

    constexpr int kv_load_threads = tile_k * (head_dim/quant_size);
    for (int key0 = 0; key0 < kv_end; key0 += tile_k) {
        const int bit = key0 % FATTN_KQ_STRIDE / tile_k;
        if (visibility && !(visibility[key0 / FATTN_KQ_STRIDE] & (1u << bit))) {
            continue;
        }
        __syncthreads();
        // Separate waves load K and V.
        for (int i = tid; i < 2*kv_load_threads; i += threads) {
            const int j = i % tile_k;
            const int chunk = (i % kv_load_threads) / tile_k;
            const int key = key0 + j;
            if (i < kv_load_threads) {
                ink_load_kv<type_k, false>(key < kv_end ? k + size_t(key)*p.k.row_stride : nullptr, j, chunk, k_lds);
            } else {
                ink_load_kv<type_v, true>(key < kv_end ? v + size_t(key)*p.v.row_stride : nullptr, j, chunk, v_lds);
            }
        }
        for (int j = tid; j < tile_k; j += threads) {
            const int key = key0 + j;
            pos_lds[j] = key < kv_end ? p.pos_k[key] : -1;
        }
        __syncthreads();

        // S^T = K Q^T. Each pair of lanes owns one query and alternates key rows.
        ink_f32x8 scores[n_key_tiles] = {};
#pragma unroll
        for (int d = 0; d < n_dim_tiles; ++d) {
#pragma unroll
            for (int slab = 0; slab < n_key_tiles; ++slab) {
                const auto k_frag = *reinterpret_cast<const ink_lds_f16x16 *>(k_lds + (slab*wmma_dim + lc)*k_stride + d*wmma_dim);
                scores[slab] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k_frag, q_frag[d], scores[slab]);
            }
        }

        float tile_max = -INFINITY;
        // SHURA (ATTN-LONG): at depth almost every tile holds no key within the extent of the relative bias for any query of
        // the wave. Every score of such a tile takes bias_far, but the per score load of the table (skipped lane by lane) still
        // cost a fifth of the kernel; those tiles take a copy of the score loop without it (the same values).
        auto score_tile = [&](auto near_tag) {
            constexpr bool NEAR = decltype(near_tag)::value;
#pragma unroll
            for (int slab = 0; slab < n_key_tiles; ++slab) {
#pragma unroll
                for (int r = 0; r < wmma_dim/2; ++r) {
                    const int j = slab*wmma_dim + 2*r + lh;
                    const int key = key0 + j;
                    float mask_val;
                    if constexpr (CUT && !NEAR) {
                        // an open tile: every key of it is visible to every query of this wave, so its mask is 0
                        mask_val = valid_q ? 0.0f : -INFINITY;
                    } else {
                        mask_val = valid_q && key < kv_end && (!p.causal_pos || pos_lds[j] <= qpos) ?
                            __half2float(mask[key]) : -INFINITY;
                    }
                    float score = -INFINITY;
                    if (mask_val != -INFINITY) {
                        const int pk = pos_lds[j];
                        const uint32_t dist = uint32_t(qpos) - uint32_t(pk);
                        const float bias = NEAR && pk >= 0 && qpos >= pk && dist < uint32_t(p.extent) ? bias_row[dist] : bias_far;
                        score = scores[slab][r]*p.scale + mask_val + bias;
                    }
                    scores[slab][r] = score;
                    tile_max = fmaxf(tile_max, score);
                }
            }
        };
        bool near = true;
        bool open_tile = false;
        if constexpr (CUT) {
            open_tile = p.open[size_t(query_tile)*p.n_key_tiles_all + key0/tile_k] != 0;
        }
        if (CUT ? open_tile : p.far) {
            bool near_lane = false;
#pragma unroll
            for (int slab = 0; slab < n_key_tiles; ++slab) {
#pragma unroll
                for (int r = 0; r < wmma_dim/2; ++r) {
                    const int pk = pos_lds[slab*wmma_dim + 2*r + lh];
                    near_lane |= pk >= 0 && qpos >= pk && uint32_t(qpos) - uint32_t(pk) < uint32_t(p.extent);
                }
            }
            near = __any(valid_q && near_lane);
        }
        if (near) {
            score_tile(std::true_type{});
        } else {
            score_tile(std::false_type{});
        }

        const float other_max = __builtin_bit_cast(float, ink_swap_rows(__builtin_bit_cast(uint32_t, tile_max)));
        const float m_new = fmaxf(m, fmaxf(tile_max, other_max));
        const float alpha = m_new == -INFINITY ? 1.0f : __expf(m - m_new);
        m = m_new;
        float sum = 0.0f;
        ink_f16x16 p_frag[n_key_tiles];
        // SHURA (KVREAD1): keys j and j^2 share a dword of the V and P fragments, and the f16 matrix instruction of RDNA3 rounds
        // such a pair differently when one weight is zero and that key's V is not: a closed key (a later token of the batch, an
        // empty cell, a cell outside the window or of another sequence) reached the output through the V of its open partner's
        // pair. A pair of two closed keys is exact. So an open key whose partner is closed (a "lonely" key: at most two per query
        // at the causal edge and two at the window edge) gets zero weight here and its p*V is added in f32 after the matrix pass.
        // lone: the weight, negative when the open key is the second of the pair
        float lone[n_key_tiles][wmma_dim/4];
        uint32_t lone_mask = 0;   // bit slab*(wmma_dim/4) + i: this lane has a non-zero lonely weight there
#pragma unroll
        for (int slab = 0; slab < n_key_tiles; ++slab) {
            ink_u32x8 packed;
#pragma unroll
            for (int i = 0; i < wmma_dim/4; ++i) {
                const float s0 = scores[slab][2*i], s1 = scores[slab][2*i + 1];
                float p0 = s0 == -INFINITY ? 0.0f : __expf(s0 - m_new);
                float p1 = s1 == -INFINITY ? 0.0f : __expf(s1 - m_new);
                sum += p0 + p1;
                lone[slab][i] = 0.0f;
                if (p.edge && (s0 == -INFINITY) != (s1 == -INFINITY)) {
                    // the weight rounded to f16, as the matrix pass would use it
                    lone[slab][i] = s0 == -INFINITY ? -(float) (_Float16) p1 : (float) (_Float16) p0;
                    lone_mask |= uint32_t(lone[slab][i] != 0.0f) << (slab*(wmma_dim/4) + i);
                    p0 = 0.0f;
                    p1 = 0.0f;
                }
                const uint32_t local = ink_pack(p0, p1);
                const uint32_t other = ink_swap_rows(local);
                packed[i]             = lh ? other : local;
                packed[wmma_dim/4 + i] = lh ? local : other;
            }
            p_frag[slab] = __builtin_bit_cast(ink_f16x16, packed);
        }
        l = l*alpha + sum;

        // O^T += V^T P^T with matching [even | odd] key order in both operands.
#pragma unroll
        for (int d = 0; d < n_dim_tiles; ++d) {
            out[d] *= alpha;
#pragma unroll
            for (int slab = 0; slab < n_key_tiles; ++slab) {
                const auto v_frag = *reinterpret_cast<const ink_lds_f16x16 *>(v_lds + (d*wmma_dim + lc)*v_stride + slab*wmma_dim);
                out[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v_frag, p_frag[slab], out[d]);
            }
        }

        // the lonely keys of this query: this lane saw one key parity, the partner lane the other; most tiles have none
        const uint32_t their_mask = p.edge ? ink_swap_rows(lone_mask) : 0;
        const uint32_t todo = lone_mask | their_mask;
        // todo must be the same on both lanes of a pair (their_mask is lone_mask swapped), or the permlane below reads an inactive lane
        if (todo) {   // static indices: a dynamic one would move lone[][] out of the registers
#pragma unroll
            for (int bit = 0; bit < n_key_tiles*(wmma_dim/4); ++bit) {
                if (!((todo >> bit) & 1u)) {
                    continue;
                }
                const int slab = bit/(wmma_dim/4), i = bit%(wmma_dim/4);
                const float mine = lone[slab][i];
                const float theirs = __builtin_bit_cast(float, ink_swap_rows(__builtin_bit_cast(uint32_t, mine)));
#pragma unroll
                for (int side = 0; side < 2; ++side) {
                    const float x = side ? theirs : mine;
                    if (x != 0.0f) {
                        // element of the key in the fragments: [even keys | odd keys], in pairs j, j^2
                        const int e = (wmma_dim/2)*(side ? lh ^ 1 : lh) + 2*i + (x < 0.0f);
                        const float w = fabsf(x);
#pragma unroll
                        for (int d = 0; d < n_dim_tiles; ++d) {
#pragma unroll
                            for (int r = 0; r < wmma_dim/2; ++r) {
                                // fused on purpose: the rounding must not depend on what the compiler contracts
                                out[d][r] = __builtin_fmaf(w, (float) v_lds[(d*wmma_dim + 2*r + lh)*v_stride + slab*wmma_dim + e], out[d][r]);
                            }
                        }
                    }
                }
            }
        }
    }

    const float total = l + __builtin_bit_cast(float, ink_swap_rows(__builtin_bit_cast(uint32_t, l)));
    const float inv = total == 0.0f ? 0.0f : 1.0f/total;
    if (valid_q) {
        float * dst = p.out + (size_t(q)*p.n_head + head)*head_dim;
#pragma unroll
        for (int d = 0; d < n_dim_tiles; ++d) {
#pragma unroll
            for (int r = 0; r < wmma_dim/2; ++r) {
                dst[d*wmma_dim + 2*r + lh] = out[d][r]*inv;
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // defined(RDNA3_0)
}

static bool ink_kv_type_supported(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0;
}

template <ggml_type type_k, bool CUT>
static void ink_launch(ggml_type type_v, const ggml_cuda_kernel_launch_params & lp, const ink_params & p) {
    switch (type_v) {
        case GGML_TYPE_F16:
            ggml_cuda_kernel_launch(flash_attn_ink<type_k, GGML_TYPE_F16, CUT>, lp, p);
            break;
        case GGML_TYPE_Q8_0:
            ggml_cuda_kernel_launch(flash_attn_ink<type_k, GGML_TYPE_Q8_0, CUT>, lp, p);
            break;
        case GGML_TYPE_Q5_0:
            ggml_cuda_kernel_launch(flash_attn_ink<type_k, GGML_TYPE_Q5_0, CUT>, lp, p);
            break;
        default:
            GGML_ABORT("unsupported INK V type");
    }
}

} // namespace
#endif // defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE)

bool ggml_cuda_flash_attn_ext_ink_supported(int cc, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE)
    static const bool enabled = []() {
        const char * e = getenv("SHURA_INK_FA_STRATA");
        return !ggml_shura_baseline() && e && strcmp(e, "1") == 0;
    }();
    if (!enabled || !GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return false;
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * table = dst->src[6];
    float max_bias, logit_softcap;
    memcpy(&max_bias,      dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, dst->op_params + 2, sizeof(float));

    return table && table->ne[0] > 0 && table->ne[0] <= INT_MAX && !dst->src[5] &&
        max_bias == 0.0f && logit_softcap == 0.0f &&
        q->type == GGML_TYPE_F32 && q->nb[0] == sizeof(float) && q->ne[0] == head_dim &&
        q->ne[1] >= 64 && q->ne[1] <= INT_MAX && q->ne[3] == 1 &&
        k->ne[2] > 0 && k->ne[2] <= 65535 && q->ne[2] == gqa*k->ne[2] &&
        k->ne[0] == head_dim && v->ne[0] == head_dim && k->ne[3] == 1 && v->ne[3] == 1 &&
        k->ne[1] > 0 && k->ne[1] <= INT_MAX - tile_k && v->ne[1] == k->ne[1] && v->ne[2] == k->ne[2] &&
        ink_kv_type_supported(k->type) && k->nb[0] == ggml_type_size(k->type) &&
        ink_kv_type_supported(v->type) && v->nb[0] == ggml_type_size(v->type) &&
        mask && mask->type == GGML_TYPE_F16 && mask->nb[0] == sizeof(half) && mask->nb[1] % sizeof(half) == 0 &&
        mask->ne[0] >= k->ne[1] && (mask->ne[1] >= q->ne[1] || ggml_flash_attn_ext_get_causal_pos(dst)) &&
        mask->ne[2] == 1 && mask->ne[3] == 1;
#else
    GGML_UNUSED_VARS(cc, dst);
    return false;
#endif
}

void ggml_cuda_flash_attn_ext_ink(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE)
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    static const bool skip = []() { const char * e = getenv("SHURA_INK_FA_SKIP"); return !(e && e[0] == '0'); }();
    const int ntiles_q = (q->ne[1] + queries_per_block - 1) / queries_per_block;
    const cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<int> kv_max(ctx.pool(), ntiles_q);
    ggml_cuda_pool_alloc<uint8_t> visibility(ctx.pool());
    if (skip) {
        const size_t nbytes = (k->ne[1] - 1) / FATTN_KQ_STRIDE + 1;
        visibility.alloc(size_t(ntiles_q)*nbytes);
    }

    ink_params p = {};
    p.q = { (const char *) q->data, q->nb[1], q->nb[2] };
    p.k = { (const char *) k->data, k->nb[1], k->nb[2] };
    p.v = { (const char *) v->data, v->nb[1], v->nb[2] };
    p.mask = (const half *) mask->data;
    p.sinks = sinks ? (const float *) sinks->data : nullptr;
    p.table = (const float *) dst->src[6]->data;
    p.pos_k = (const int32_t *) dst->src[7]->data;
    p.pos_q = (const int32_t *) dst->src[8]->data;
    p.kv_max = kv_max.ptr;
    p.visibility = visibility.ptr;
    p.out = (float *) dst->data;
    static const bool edge = []() { const char * e = getenv("SHURA_INK_FA_EDGE"); return !e || e[0] != '0'; }();
    p.edge = edge;
    static const bool far = []() { const char * e = getenv("SHURA_INK_FA_FAR"); return e && e[0] == '1'; }();
    p.far = far;
    p.causal_pos = ggml_flash_attn_ext_get_causal_pos(dst);
    p.mask_stride = p.causal_pos ? 0 : mask->nb[1] / sizeof(half);
    p.n_q = q->ne[1];
    p.n_kv = k->ne[1];
    p.n_head = q->ne[2];
    p.extent = dst->src[6]->ne[0] - 1;
    memcpy(&p.scale, dst->op_params, sizeof(float));

    const ggml_cuda_kernel_launch_params mask_lp(dim3(ntiles_q), dim3(FATTN_KQ_STRIDE/2), 0, stream);
    const int32_t * mask_pos_k = p.causal_pos ? p.pos_k : nullptr;
    const int32_t * mask_pos_q = p.causal_pos ? p.pos_q : nullptr;
    if (skip) {
        ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<queries_per_block, true, tile_k>, mask_lp,
            p.mask, kv_max.ptr, p.n_kv, p.n_q, int64_t(p.mask_stride), int64_t(0), visibility.ptr, mask_pos_k, mask_pos_q);
    } else {
        ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<queries_per_block, true>, mask_lp,
            p.mask, kv_max.ptr, p.n_kv, p.n_q, int64_t(p.mask_stride), int64_t(0), nullptr, mask_pos_k, mask_pos_q);
    }

    static const bool cutfar = []() { const char * e = getenv("SHURA_INK_FA_CUTFAR"); return e && e[0] == '1'; }();
    const bool cut = cutfar && far; // part of the far-tile path: SHURA_INK_FA_FAR=0 brings the whole old path back
    ggml_cuda_pool_alloc<uint8_t> open(ctx.pool());
    if (cut) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_WARN("%s: SHURA_INK_FA_CUTFAR active: far open key tiles read neither mask nor bias\n", __func__);
        }
        p.n_key_tiles_all = (p.n_kv + tile_k - 1)/tile_k;
        open.alloc(size_t(ntiles_q)*p.n_key_tiles_all);
        p.open = open.ptr;
        const ggml_cuda_kernel_launch_params open_lp(dim3(ntiles_q, p.n_key_tiles_all), dim3(open_threads), 0, stream);
        ggml_cuda_kernel_launch(flash_attn_ink_open, open_lp,
            p.mask, p.mask_stride, p.n_q, p.n_kv, p.n_key_tiles_all, open.ptr, mask_pos_k, mask_pos_q);
    }

    const ggml_cuda_kernel_launch_params lp(dim3(ntiles_q, k->ne[2]), dim3(threads), 0, stream);
    switch (k->type) {
        case GGML_TYPE_F16:
            cut ? ink_launch<GGML_TYPE_F16, true>(v->type, lp, p) : ink_launch<GGML_TYPE_F16, false>(v->type, lp, p);
            break;
        case GGML_TYPE_Q8_0:
            cut ? ink_launch<GGML_TYPE_Q8_0, true>(v->type, lp, p) : ink_launch<GGML_TYPE_Q8_0, false>(v->type, lp, p);
            break;
        case GGML_TYPE_Q5_0:
            cut ? ink_launch<GGML_TYPE_Q5_0, true>(v->type, lp, p) : ink_launch<GGML_TYPE_Q5_0, false>(v->type, lp, p);
            break;
        default:
            GGML_ABORT("unsupported INK K type");
    }
#else
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("INK flash attention requires HIP");
#endif
}
