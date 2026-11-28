// Scheme based on Strata, Copyright (c) 2026 Niko1221 and the Strata contributors, MIT license.
// Implementation for ggml.
#include "mmid-nvfp4-wmma.cuh"

#ifdef GGML_USE_HIP
#include "mmid.cuh"
#include "mma.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>

constexpr int nvfp4_wave_size = 32; // RDNA3 WMMA uses wave32.
constexpr int nvfp4_nwaves = 8;

static __global__ void nvfp4_gather(const float * src, half * dst, const int32_t * map,
        int k, int used, int64_t s11, int64_t s12, bool inverse) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        if (inverse) {
            const half value = __float2half(src[row*s12 + i]);
            for (int slot = 0; slot < used; ++slot) {
                dst[(int64_t) map[row*used + slot]*k + i] = value;
            }
        } else {
            dst[(int64_t) row*k + i] = __float2half(src[(int64_t) map[row]*s11 + i]);
        }
    }
}

template<int tm>
static __global__ __launch_bounds__(nvfp4_nwaves*nvfp4_wave_size) void nvfp4_wmma(
        const char * weights, const half * activations,
        const int32_t * ids_dst, const ggml_cuda_mm_id_tile_spec * specs, float * dst,
        const float * x_scale, int k, int n, int64_t nb01, int64_t nb02, int64_t s1, const int skip_empty) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    using namespace ggml_cuda_mma;
    using input_tile = tile<16, 8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using output_tile = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
    static_assert(tm == 64 || tm == 128, "bad activation tile size");
    constexpr int tn = 128;
    constexpr int tk = 64;
    constexpr int stride = tk + 8;
    constexpr int mi = tm/32;
    constexpr int a_rows_per_load = nvfp4_nwaves*nvfp4_wave_size/(tk/8);
    constexpr int b_rows_per_load = nvfp4_nwaves*nvfp4_wave_size/(tk/QK_NVFP4_SUB);
    __shared__ __align__(16) half a[tm][stride];
    __shared__ __align__(16) half b[tn][stride];
    __shared__ half2 lut[256];
    const auto spec = specs[blockIdx.x];
    if (spec.col_low >= spec.col_high) return;
    const int tid = threadIdx.y*nvfp4_wave_size + threadIdx.x;
    const int warp = threadIdx.y;
    const int wm = warp / 4;
    const int wn = warp % 4;
    const int n0 = blockIdx.y * tn;
    const char * w = weights + (int64_t) spec.expert * nb02;
    const int ar = tid / 8;
    const int aq = tid % 8;
    const half * ap[tm/a_rows_per_load];
#pragma unroll
    for (int u = 0; u < tm/a_rows_per_load; ++u) {
        const int row = spec.col_low + ar + u*a_rows_per_load;
        ap[u] = row < spec.col_high ? activations + (int64_t) row*k + aq*8 : nullptr;
    }
    const int nr = n0 + tid/4;
    const int sub = tid%4;
    const bool w_valid[2] = { nr < n, nr + b_rows_per_load < n };
    const char * wp[2] = { w_valid[0] ? w + (int64_t) nr*nb01 : nullptr,
                          w_valid[1] ? w + (int64_t) (nr + b_rows_per_load)*nb01 : nullptr };
    // fragments of this wave whose 16 rows are all past col_high give rows that are never written:
    // skip their loads and products (same for the whole wave); SHURA_INK_NVFP4_SKIP=0 keeps them
    const int live_frags = skip_empty ? max(0, min(mi, (spec.col_high - spec.col_low - wm*mi*16 + 15)/16)) : mi;
    output_tile c[mi][2];
    uint4 av[tm/a_rows_per_load];
    uint32_t qv[tn/b_rows_per_load][2];
    uint8_t sv[tn/b_rows_per_load];

    lut[tid] = __halves2half2(__float2half(0.5f*kvalues_mxfp4[tid & 15]), __float2half(0.5f*kvalues_mxfp4[tid >> 4]));
    auto load = [&](int k0) {
#pragma unroll
        for (int u = 0; u < tm/a_rows_per_load; ++u) {
            av[u] = ap[u] ? *(const uint4 *) (ap[u] + k0) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < tn/b_rows_per_load; ++u) {
            qv[u][0] = qv[u][1] = 0;
            sv[u] = 0;
            if (w_valid[u]) {
                const block_nvfp4 & blk = ((const block_nvfp4 *) wp[u])[k0/64];
                sv[u] = blk.d[sub];
                const uint8_t * q = blk.qs + sub*8;
                if (((uintptr_t) q & 3) == 0) {
                    qv[u][0] = ((const uint32_t *) q)[0];
                    qv[u][1] = ((const uint32_t *) q)[1];
                } else {
                    memcpy(&qv[u][0], q, 8);
                }
            }
        }
    };
    __syncthreads();
    load(0);
    for (int k0 = 0; k0 < k; k0 += tk) {
#pragma unroll
        for (int u = 0; u < tm/a_rows_per_load; ++u) *(uint4 *) &a[ar + u*a_rows_per_load][aq*8] = av[u];
        // Each weight sub-block has one owner in the block. All waves read the decoded B from LDS.
#pragma unroll
        for (int u = 0; u < tn/b_rows_per_load; ++u) {
            const int row = tid/4 + u*b_rows_per_load;
            const uint8_t s = sv[u];
            // Rebase normal scales directly to FP16. Keep the v2 zero and subnormal rules.
            const uint16_t bits = s == 0x7f ? 0 : ((s & 0x7f) + 64) << 7;
            half d;
            memcpy(&d, &bits, sizeof(d));
            if ((s & 0x78) == 0) d = __float2half((s & 7)*0x1p-9f);
            const half2 scale = __half2half2(d);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = qv[u][j/2] >> ((j%2)*16);
                const int lo = (q & 15) | ((q >> 4) & 0xf0);
                const int hi = ((q >> 4) & 15) | ((q >> 8) & 0xf0);
                ((half2 *) &b[row][sub*16])[j] = __hmul2(lut[lo], scale);
                ((half2 *) &b[row][sub*16 + 8])[j] = __hmul2(lut[hi], scale);
            }
        }
        __syncthreads();
        if (k0 + tk < k) load(k0 + tk);
        for (int kk = 0; kk < tk; kk += 16) {
            input_tile bt[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) load_ldmatrix(bt[j], (const half2 *) &b[wn*32 + j*16][kk], stride/2);
            // Keep two A fragments live at a time for both tile heights.
#pragma unroll
            for (int i = 0; i < mi; i += 2) {
                if (i >= live_frags) break;
                input_tile at[2];
#pragma unroll
                for (int ai = 0; ai < 2; ++ai) load_ldmatrix(at[ai], (const half2 *) &a[(wm*mi + i + ai)*16][kk], stride/2);
#pragma unroll
                for (int ai = 0; ai < 2; ++ai) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) mma(c[i + ai][j], at[ai], bt[j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < mi; ++i) {
#pragma unroll
        for (int l = 0; l < output_tile::ne; ++l) {
            const int row = spec.col_low + wm*mi*16 + i*16 + output_tile::get_i(l);
            if (row >= spec.col_high) continue;
            const int64_t dst_row = (int64_t) ids_dst[row]*s1;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = n0 + wn*32 + j*16 + output_tile::get_j(l);
                if (col < n) {
                    dst[dst_row + col] = c[i][j].x[l] * (x_scale ? x_scale[spec.expert] : 1.0f);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(weights, activations, ids_dst, specs, dst, x_scale, k, n, nb01, nb02, s1, skip_empty);
#endif
}
#endif

bool ggml_cuda_mul_mat_id_nvfp4_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
#ifdef GGML_USE_HIP
    static const bool enabled = [] { const char * s = getenv("SHURA_INK_NVFP4_WMMA"); return !ggml_shura_baseline() && (!s || atoi(s) != 0); }();
    static const int min_tokens = [] { const char * s = getenv("SHURA_INK_NVFP4_WMMA_MIN"); return s ? atoi(s) : 256; }();
    if (!enabled || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) ||
        !ids || src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        src1->ne[2] < min_tokens || src1->ne[0] <= 0 || src1->ne[0] % 64 || src0->ne[0] != src1->ne[0] ||
        src1->ne[3] != 1 || src0->ne[3] != 1 || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        ids->nb[0] != sizeof(int32_t) || src1->nb[1] == 0 || src1->nb[2] % src1->nb[1] || dst->nb[1] % sizeof(float) ||
        src1->nb[1] % sizeof(float) || src1->nb[2] % sizeof(float) || ids->nb[1] % sizeof(int32_t)) return false;
    if (fusion && (fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->gate_scale ||
                   fusion->shared_up || fusion->shared_gate || fusion->shared_dst)) return false;
    const ggml_tensor * scale = fusion ? fusion->x_scale : nullptr;
    if (scale && (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != src0->ne[2])) return false;
    const int64_t used = ids->ne[0], tokens = src1->ne[2];
    if (used <= 0 || used >= 1024 || tokens <= 0 || tokens >= (1 << 22)) return false;
    const int64_t rows = used*tokens;
    if (src0->ne[1] <= 0 || src0->ne[1] > INT_MAX - 127 || src0->ne[2] <= 0 || src0->ne[2] > INT_MAX ||
        src1->ne[0] > INT_MAX || src1->ne[1] <= 0 || src1->ne[1] > INT_MAX ||
        ids->nb[1]/sizeof(int32_t) > INT_MAX || src1->nb[2]/src1->nb[1] > INT_MAX ||
        (tokens - 1)*(ids->nb[1]/sizeof(int32_t)) + used > INT_MAX ||
        (tokens - 1)*(src1->nb[2]/src1->nb[1]) + src1->ne[1] > INT_MAX ||
        ids->ne[1] != tokens || dst->ne[0] != src0->ne[1] || dst->ne[2] != tokens ||
        dst->ne[1] != used || dst->nb[1] == 0 || dst->nb[2] % dst->nb[1] || dst->nb[2]/dst->nb[1] != (size_t) used ||
        (size_t) rows > SIZE_MAX / sizeof(half) / (size_t) src1->ne[0]) return false;
    static const int forced_tm = [] {
        const char * s = getenv("SHURA_INK_NVFP4_TM");
        if (s && std::strcmp(s, "64") == 0) return 64;
        if (s && std::strcmp(s, "128") == 0) return 128;
        return 0;
    }();
    const int tm = forced_tm ? forced_tm : (rows/src0->ne[2] >= 96 ? 128 : 64);
    const int64_t nt64 = (rows + tm - 1)/tm + src0->ne[2];
    if (rows > INT_MAX - tm || nt64 > INT_MAX || (src0->ne[1] + 127)/128 > 65535) return false;
    const int nt = nt64;
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> specs(ctx.pool(), nt);
    ggml_cuda_pool_alloc<half> a(ctx.pool(), (size_t) rows*src1->ne[0]);
    const bool inverse = src1->ne[1] == 1 && used > 1;
    cudaStream_t stream = ctx.stream();
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), specs.get(),
        src0->ne[2], tokens, used, src1->ne[1], tm, ids->nb[1]/sizeof(int32_t), src1->nb[2]/src1->nb[1], inverse, stream);
    CUDA_CHECK(cudaGetLastError());
    nvfp4_gather<<<inverse ? tokens : rows, 256, 0, stream>>>((const float *) src1->data, a.get(), ids_src1.get(), src1->ne[0], used,
        src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float), inverse);
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(nt, (src0->ne[1] + 127)/128);
    const dim3 block(nvfp4_wave_size, nvfp4_nwaves);
    const float * xs = scale ? (const float *) scale->data : nullptr;
    static const int skip_empty = []() { const char * e = getenv("SHURA_INK_NVFP4_SKIP"); return !(e && e[0] == '0'); }();
    if (tm == 128) {
        nvfp4_wmma<128><<<grid, block, 0, stream>>>((const char *) src0->data, a.get(), ids_dst.get(), specs.get(),
            (float *) dst->data, xs, src1->ne[0], src0->ne[1], src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), skip_empty);
    } else {
        nvfp4_wmma<64><<<grid, block, 0, stream>>>((const char *) src0->data, a.get(), ids_dst.get(), specs.get(),
            (float *) dst->data, xs, src1->ne[0], src0->ne[1], src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), skip_empty);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion);
    return false;
#endif
}
