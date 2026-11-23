// Scheme based on Strata, Copyright (c) 2026 Niko1221 and the Strata contributors, MIT license.
// Implementation for ggml.
#include "mmid-nvfp4-wmma.cuh"

#ifdef GGML_USE_HIP
#include "mmid.cuh"
#include "mma.cuh"
#include "unary.cuh"

#include <climits>
#include <cstdlib>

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

template<bool has_gate>
static __global__ __launch_bounds__(256) void nvfp4_wmma(
        const char * weights, const char * gate_weights, const half * activations,
        const int32_t * ids_dst, const ggml_cuda_mm_id_tile_spec * specs, float * dst,
        const float * x_scale, const float * gate_scale, ggml_glu_op glu_op, float glu_limit,
        int k, int n, int64_t nb01, int64_t nb02, int64_t s1) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    using namespace ggml_cuda_mma;
    using input_tile = tile<16, 8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using output_tile = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
    constexpr int tm = 64;
    constexpr int tn = has_gate ? 64 : 128;
    constexpr int tk = 64;
    constexpr int stride = tk + 8;
    constexpr int mi = has_gate ? 1 : 2;
    __shared__ __align__(16) half a[tm][stride];
    __shared__ half b[tn][stride];
    __shared__ half g[has_gate ? tn : 1][stride];
    __shared__ half2 lut[256];
    const auto spec = specs[blockIdx.x];
    if (spec.col_low >= spec.col_high) return;
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int wm = has_gate ? warp / 2 : warp / 4;
    const int wn = has_gate ? warp % 2 : warp % 4;
    const int n0 = blockIdx.y * 128 + (has_gate ? blockIdx.z * 64 : 0);
    const char * w = weights + (int64_t) spec.expert * nb02;
    const char * gw = has_gate ? gate_weights + (int64_t) spec.expert * nb02 : nullptr;
    const int ar = tid / 8;
    const int aq = tid % 8;
    const bool a_valid[2] = { spec.col_low + ar < spec.col_high, spec.col_low + ar + 32 < spec.col_high };
    const half * ap[2] = { a_valid[0] ? activations + (int64_t) (spec.col_low + ar)*k + aq*8 : nullptr,
                           a_valid[1] ? activations + (int64_t) (spec.col_low + ar + 32)*k + aq*8 : nullptr };
    const int nr = n0 + tid/4;
    const int sub = tid%4;
    const bool w_valid[2] = { nr < n, !has_gate && nr + 64 < n };
    const char * wp[2] = { w_valid[0] ? w + (int64_t) nr*nb01 : nullptr, w_valid[1] ? w + (int64_t) (nr + 64)*nb01 : nullptr };
    const char * gp[2] = { has_gate && w_valid[0] ? gw + (int64_t) nr*nb01 : nullptr,
                           has_gate && w_valid[1] ? gw + (int64_t) (nr + 64)*nb01 : nullptr };
    output_tile c[mi][2];
    output_tile cg[has_gate ? mi : 1][has_gate ? 2 : 1];
    uint4 av[2];
    uint32_t qv[2][2], qg[1][2];
    uint8_t sv[2], sg[1];

    lut[tid] = __halves2half2(__float2half(0.5f*kvalues_mxfp4[tid & 15]), __float2half(0.5f*kvalues_mxfp4[tid >> 4]));
    auto load = [&](int k0) {
        for (int u = 0; u < 2; ++u) {
            av[u] = a_valid[u] ? *(const uint4 *) (ap[u] + k0) : make_uint4(0, 0, 0, 0);
        }
        for (int u = 0; u < tn/64; ++u) {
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
                if constexpr (has_gate) {
                    const block_nvfp4 & bg = ((const block_nvfp4 *) gp[u])[k0/64];
                    sg[u] = bg.d[sub];
                    q = bg.qs + sub*8;
                    if (((uintptr_t) q & 3) == 0) {
                        qg[u][0] = ((const uint32_t *) q)[0];
                        qg[u][1] = ((const uint32_t *) q)[1];
                    } else {
                        memcpy(&qg[u][0], q, 8);
                    }
                }
            } else if constexpr (has_gate) {
                sg[u] = 0;
                qg[u][0] = qg[u][1] = 0;
            }
        }
    };
    __syncthreads();
    load(0);
    for (int k0 = 0; k0 < k; k0 += tk) {
        for (int u = 0; u < 2; ++u) *(uint4 *) &a[ar + u*32][aq*8] = av[u];
        for (int u = 0; u < tn/64; ++u) {
            const int row = tid/4 + u*64;
            const half2 scale = __half2half2(__float2half(2.0f*ggml_cuda_ue4m3_to_fp32(sv[u])));
            half2 scale_g;
            if constexpr (has_gate) scale_g = __half2half2(__float2half(2.0f*ggml_cuda_ue4m3_to_fp32(sg[u])));
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = qv[u][j/2] >> ((j%2)*16);
                const int lo = (q & 15) | ((q >> 4) & 0xf0);
                const int hi = ((q >> 4) & 15) | ((q >> 8) & 0xf0);
                ((half2 *) &b[row][sub*16])[j] = __hmul2(lut[lo], scale);
                ((half2 *) &b[row][sub*16 + 8])[j] = __hmul2(lut[hi], scale);
                if constexpr (has_gate) {
                    const uint32_t q_gate = qg[u][j/2] >> ((j%2)*16);
                    const int lo_g = (q_gate & 15) | ((q_gate >> 4) & 0xf0);
                    const int hi_g = ((q_gate >> 4) & 15) | ((q_gate >> 8) & 0xf0);
                    ((half2 *) &g[row][sub*16])[j] = __hmul2(lut[lo_g], scale_g);
                    ((half2 *) &g[row][sub*16 + 8])[j] = __hmul2(lut[hi_g], scale_g);
                }
            }
        }
        __syncthreads();
        if (k0 + tk < k) load(k0 + tk);
        for (int kk = 0; kk < tk; kk += 16) {
            input_tile at[mi], bt[2];
            for (int i = 0; i < mi; ++i) load_ldmatrix(at[i], (const half2 *) &a[wm*mi*16 + i*16][kk], stride/2);
            for (int j = 0; j < 2; ++j) load_ldmatrix(bt[j], (const half2 *) &b[wn*32 + j*16][kk], stride/2);
            for (int i = 0; i < mi; ++i) for (int j = 0; j < 2; ++j) mma(c[i][j], at[i], bt[j]);
            if constexpr (has_gate) {
                for (int j = 0; j < 2; ++j) load_ldmatrix(bt[j], (const half2 *) &g[wn*32 + j*16][kk], stride/2);
                for (int i = 0; i < mi; ++i) for (int j = 0; j < 2; ++j) mma(cg[i][j], at[i], bt[j]);
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < mi; ++i) for (int l = 0; l < output_tile::ne; ++l) {
        const int row = spec.col_low + wm*mi*16 + i*16 + output_tile::get_i(l);
        if (row >= spec.col_high) continue;
        const int64_t dst_row = (int64_t) ids_dst[row]*s1;
        for (int j = 0; j < 2; ++j) {
            const int col = n0 + wn*32 + j*16 + output_tile::get_j(l);
            if (col < n) {
                float up = c[i][j].x[l] * (x_scale ? x_scale[spec.expert] : 1.0f);
                if constexpr (has_gate) {
                    const float gate = cg[i][j].x[l] * (gate_scale ? gate_scale[spec.expert] : 1.0f);
                    up = ggml_cuda_op_glu_single(glu_op, gate, up, glu_limit);
                }
                dst[dst_row + col] = up;
            }
        }
    }
#else
    GGML_UNUSED_VARS(weights, gate_weights, activations, ids_dst, specs, dst, x_scale, gate_scale, glu_op, glu_limit, k, n, nb01, nb02, s1);
#endif
}
#endif

bool ggml_cuda_mul_mat_id_nvfp4_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
#ifdef GGML_USE_HIP
    if (getenv("SHURA_INK_NVFP4_DEBUG")) fprintf(stderr, "nvfp4_wmma call: type=%d tokens=%ld k=%ld m=%ld fusion=%p gate=%p\n", (int) src0->type, (long) src1->ne[2], (long) src1->ne[0], (long) src0->ne[1], (void *) fusion, fusion ? (void *) fusion->gate : nullptr);
    static const bool enabled = [] { const char * s = getenv("SHURA_INK_NVFP4_WMMA"); return !s || atoi(s) != 0; }();
    static const int min_tokens = [] { const char * s = getenv("SHURA_INK_NVFP4_WMMA_MIN"); return s ? atoi(s) : 256; }();
    if (!enabled || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) ||
        !ids || src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        src1->ne[2] < min_tokens || src1->ne[0] <= 0 || src1->ne[0] % 64 || src0->ne[0] != src1->ne[0] ||
        src1->ne[3] != 1 || src0->ne[3] != 1 || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        ids->nb[0] != sizeof(int32_t) || src1->nb[1] == 0 || src1->nb[2] % src1->nb[1] || dst->nb[1] % sizeof(float) ||
        src1->nb[1] % sizeof(float) || src1->nb[2] % sizeof(float) || ids->nb[1] % sizeof(int32_t)) return false;
    if (fusion && (fusion->x_bias || fusion->gate_bias || fusion->shared_up || fusion->shared_gate || fusion->shared_dst || (!fusion->gate && fusion->gate_scale))) return false;
    if (fusion && fusion->gate && (fusion->gate->type != src0->type || !ggml_are_same_shape(fusion->gate, src0) || !ggml_are_same_stride(fusion->gate, src0))) return false;
    if (fusion) for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
        if (scale && (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != src0->ne[2])) return false;
    }
    const int64_t used = ids->ne[0], tokens = src1->ne[2];
    if (used <= 0 || used >= 1024 || tokens <= 0 || tokens >= (1 << 22)) return false;
    const int64_t rows = used*tokens;
    if (rows > INT_MAX - 64 ||
        src0->ne[1] <= 0 || src0->ne[1] > INT_MAX - 127 || src0->ne[2] <= 0 || src0->ne[2] > INT_MAX ||
        src1->ne[0] > INT_MAX || src1->ne[1] <= 0 || src1->ne[1] > INT_MAX ||
        ids->nb[1]/sizeof(int32_t) > INT_MAX || src1->nb[2]/src1->nb[1] > INT_MAX ||
        (tokens - 1)*(ids->nb[1]/sizeof(int32_t)) + used > INT_MAX ||
        (tokens - 1)*(src1->nb[2]/src1->nb[1]) + src1->ne[1] > INT_MAX ||
        ids->ne[1] != tokens || dst->ne[0] != src0->ne[1] || dst->ne[2] != tokens ||
        dst->ne[1] != used || dst->nb[1] == 0 || dst->nb[2] % dst->nb[1] || dst->nb[2]/dst->nb[1] != (size_t) used ||
        (size_t) rows > SIZE_MAX / sizeof(half) / (size_t) src1->ne[0]) return false;
    const int64_t nt64 = (rows + 63)/64 + src0->ne[2];
    if (nt64 > INT_MAX || (src0->ne[1] + 127)/128 > 65535) return false;
    const int nt = nt64;
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> specs(ctx.pool(), nt);
    ggml_cuda_pool_alloc<half> a(ctx.pool(), (size_t) rows*src1->ne[0]);
    const bool inverse = src1->ne[1] == 1 && used > 1;
    cudaStream_t stream = ctx.stream();
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), specs.get(),
        src0->ne[2], tokens, used, src1->ne[1], 64, ids->nb[1]/sizeof(int32_t), src1->nb[2]/src1->nb[1], inverse, stream);
    CUDA_CHECK(cudaGetLastError());
    nvfp4_gather<<<inverse ? tokens : rows, 256, 0, stream>>>((const float *) src1->data, a.get(), ids_src1.get(), src1->ne[0], used,
        src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float), inverse);
    CUDA_CHECK(cudaGetLastError());
    const bool gate = fusion && fusion->gate;
    const dim3 grid(nt, (src0->ne[1] + 127)/128, gate ? 2 : 1);
    const float * xs = fusion && fusion->x_scale ? (const float *) fusion->x_scale->data : nullptr;
    const float * gs = fusion && fusion->gate_scale ? (const float *) fusion->gate_scale->data : nullptr;
    const ggml_glu_op op = gate ? fusion->glu_op : GGML_GLU_OP_SWIGLU;
    const float limit = fusion ? fusion->glu_limit : 0.0f;
    if (gate) {
        nvfp4_wmma<true><<<grid, dim3(32, 8), 0, stream>>>((const char *) src0->data, (const char *) fusion->gate->data, a.get(), ids_dst.get(), specs.get(), (float *) dst->data, xs, gs, op, limit, src1->ne[0], src0->ne[1], src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float));
    } else {
        nvfp4_wmma<false><<<grid, dim3(32, 8), 0, stream>>>((const char *) src0->data, nullptr, a.get(), ids_dst.get(), specs.get(), (float *) dst->data, xs, gs, op, limit, src1->ne[0], src0->ne[1], src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion);
    return false;
#endif
}
