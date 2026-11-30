#include "common.cuh"
#include "fattn-common.cuh"

#include <type_traits>

#ifndef GQA_UNR
#define GQA_UNR 2 // unroll count of the key loop in the GQA-packed kernel
#endif

#ifndef GQA_UNRV
#define GQA_UNRV 4 // unroll count of the V loop in the GQA-packed kernel
#endif

#ifndef GQA_ABL
#define GQA_ABL 0 // profiling only: 1 skip K loads, 2 skip V loads, 4 skip dp4a, 8 skip K-row warp reduce
#endif

static int ggml_cuda_fattn_vec_get_nthreads_host(const int cc) {
    return 128;
    GGML_UNUSED(cc);
}

static constexpr __device__ int ggml_cuda_fattn_vec_get_nthreads_device() {
    return 128;
}

static constexpr __host__ __device__ bool fattn_vec_gqa_quant_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q4_0;
}

static constexpr bool fattn_vec_rel_gqa_type(ggml_type type) {
    return type == GGML_TYPE_F16 || fattn_vec_gqa_quant_type(type);
}

// Currently llvm with the amdgcn target does not support unrolling loops
// that contain a break that can not be resolved at compile time.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__
template<int D, int ncols, int ncols2, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, bool use_dfar = false> // D == head size; ncols2 > 1: GQA-packed, columns are the Q heads of one KV head
__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), 1)
static __global__ void flash_attn_ext_vec(
        const char * Q_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const char * mask_ptr,
        const char * sinks_ptr,
        const int  * KV_max_ptr,
        const int  * KV_rows_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int64_t nb32, const int64_t nb33,
        const fattn_rel_t rel, const fattn_kv_slice_t kv_slice) {
    ggml_cuda_pdl_lc();
#ifdef FLASH_ATTN_AVAILABLE
    const char * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char * GGML_CUDA_RESTRICT K        = K_ptr;
    const char * GGML_CUDA_RESTRICT V        = V_ptr;
    const char * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const char * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;
    GGML_UNUSED(KV_rows_ptr);

    // Skip unused kernel variants for faster compilation:
    if (use_logit_softcap && !(D == 128 || D == 256)) {
        GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, dst, dst_meta, scale,
            max_bias, m0, m1, n_head_log2, logit_softcap,
            ne00, ne01, ne02, ne03,
                  nb01, nb02, nb03,
            ne10, ne11, ne12, ne13,
                  nb11, nb12, nb13,
                  nb21, nb22, nb23,
                  ne31, ne32, ne33,
                  nb31, nb32, nb33);
        NO_DEVICE_CODE;
        return;
    }

    //In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

#ifdef GGML_USE_HIP
#ifdef RDNA
#ifndef GGML_HIP_FA_VEC_KQ_Q
#define GGML_HIP_FA_VEC_KQ_Q 2
#endif
#ifndef GGML_HIP_FA_GQA_KQ_Q
#define GGML_HIP_FA_GQA_KQ_Q 8
#endif
    constexpr int nthreads_KQ_q = ncols2 > 1 ? GGML_HIP_FA_GQA_KQ_Q : GGML_HIP_FA_VEC_KQ_Q;
#else
    constexpr int nthreads_KQ_q = 4;
#endif // RDNA
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#else
    constexpr int nthreads_KQ_q = (D/4 < 32 ? D/4 : 32);
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#endif // GGML_USE_HIP

    constexpr int nthreads    = ggml_cuda_fattn_vec_get_nthreads_device();
    constexpr bool K_blk_regs = ncols2 == 3 && fattn_vec_gqa_quant_type(type_K);
    constexpr int nthreads_KQ = K_blk_regs ? D/QK8_1 :
        (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_BF16) ? 128/cpy_nb : nthreads_KQ_q;
    constexpr int nthreads_V  = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_V_q;

    static_assert(WARP_SIZE % nthreads_KQ == 0, "bad nthreads_K");
    static_assert(WARP_SIZE % nthreads_V  == 0, "bad nthreads_V");

    constexpr int V_rows_per_thread = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 2*cpy_ne : 4;
    constexpr int V_cols_per_iter   = WARP_SIZE / nthreads_V;

    constexpr vec_dot_KQ_t vec_dot_KQ = get_vec_dot_KQ<type_K, D, nthreads_KQ>();
    constexpr bool Q_q8_1 = type_K != GGML_TYPE_F16 && type_K != GGML_TYPE_BF16 && type_K != GGML_TYPE_F8_E4M3;
    // SHURA (gqavec2): GQA-packed q8_0 K: each thread owns one whole q8_0 block (8 ints + scale) of the K row, loads it once and dots
    // it with the Q of all packed heads. (The turbo4 V shuffle of the shura branch is gone with the TurboQuant types.)
    constexpr bool V_shfl = false;
    // REBASE1: also K q4_0 (the long 262k profile, K/V q4_0): the thread unpacks its q4_0 block into the same 8 ints
    constexpr bool K_blk = ncols2 > 1 && fattn_vec_gqa_quant_type(type_K) && nthreads_KQ == D/QK8_1;
    constexpr bool K_blk_shared = K_blk && !K_blk_regs;
    static_assert(ncols2 != 3 || (D == 128 && ncols == 3 && !use_logit_softcap));
    static_assert(FATTN_KQ_STRIDE % nthreads == 0);
#ifdef V_DOT2_F32_F16_AVAILABLE
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, half,  V_rows_per_thread>();
#else
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, float, V_rows_per_thread>();
#endif // V_DOT2_F32_F16_AVAILABLE

    constexpr int ncols1 = ncols / ncols2; // tokens per block
    const int ic0 = blockIdx.x * ncols1; // Index of the Q/QKV token to work on.

    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.
    // ncols2 == 1: blockIdx.z runs over Q heads. ncols2 > 1: blockIdx.z runs over KV heads, the block handles all gqa_ratio (== ncols2) Q heads of the group.
    const int block_z  = blockIdx.z + kv_slice.block_z;
    const int sequence = block_z / (ncols2 > 1 ? ne12 : ne02);
    const int kvhead   = ncols2 > 1 ? block_z - sequence*ne12 : (block_z - sequence*ne02) / gqa_ratio;
    const int head     = ncols2 > 1 ? kvhead*gqa_ratio : block_z - sequence*ne02; // first Q head of this block
    Q += int64_t(nb03)*sequence + int64_t(nb02)*head + int64_t(nb01)*ic0;
    K += nb13*sequence + int64_t(nb12)*kvhead;
    V += nb23*sequence + int64_t(nb22)*kvhead;

    const half * maskh  = mask ? (const half  *) (mask + nb33*(sequence % ne33) + nb32*(head % ne32) + nb31*ic0) : nullptr;

    const float slope = get_alibi_slope(max_bias, head, n_head_log2, m0, m1); // ncols2 > 1 requires max_bias == 0 (slope 1 for every head)

    static_assert(D % (2*WARP_SIZE) == 0, "D not divisible by 2*WARP_SIZE == 64.");
    constexpr int nwarps = nthreads / WARP_SIZE;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    constexpr int ne_KQ      = ncols*D;
    constexpr int ne_combine = nwarps*V_cols_per_iter*D;
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2            VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ __align__(16) half  KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#else
    float2           VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ __align__(16) float KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#endif // V_DOT2_F32_F16_AVAILABLE

    float KQ_max[ncols];
    float KQ_sum[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        KQ_max[j] = -FLT_MAX/2.0f;
        KQ_sum[j] = 0.0f;
    }

    // Convert Q to float2 (f16 K) or q8_1 (quantized K) and store in registers:
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2  Q_reg[ncols][K_blk ? 1 : (D/2)/nthreads_KQ]; // Will be initialized completely.
#else
    __align__(16) float2 Q_reg[ncols][K_blk ? 1 : (D/2)/nthreads_KQ] = {{{0.0f, 0.0f}}}; // May be only partially initialized.
#endif // V_DOT2_F32_F16_AVAILABLE
    constexpr int Q_i32_per_lane = D/(sizeof(int)*nthreads_KQ);
    int    Q_i32[ncols][K_blk_shared || Q_i32_per_lane == 0 ? 1 : Q_i32_per_lane];
    float2 Q_ds[ncols][K_blk_regs || K_blk_shared || Q_i32_per_lane == 0 ? 1 : Q_i32_per_lane];
    __shared__ __align__(16) int Q_sh_i32[K_blk_shared ? ncols : 1][K_blk_shared ? D/sizeof(int) : 1];
    __shared__ float2 Q_sh_ds[K_blk_shared ? ncols : 1][K_blk_shared ? D/QK8_1 : 1];

    ggml_cuda_pdl_sync();
    if constexpr (Q_q8_1) {
#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }

            // Reuse KQ as temporary storage for converting Q to q8_1:
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

            // Set memory to zero if out of bounds:
            if (ncols1 > 1 && ic0 + j/ncols2 >= int(ne01.z)) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += WARP_SIZE) {
                    const int i = i0 + threadIdx.x;

                    if (i0 + WARP_SIZE <= int(D/sizeof(int)) || i < int(D/sizeof(int))) {
                        tmp_q_i32[i] = 0;
                    }
                }
                if (threadIdx.x < D/QK8_1) {
                    tmp_q_ds[threadIdx.x] = make_float2(0.0f, 0.0f);
                }
            } else {
                const float * Q_f = (const float *) (Q + (j/ncols2)*nb01 + (j%ncols2)*nb02);
                constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<float2, nthreads_quantize>
                        (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
                }
            }
        }

        __syncthreads();

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

            if constexpr (K_blk_shared) {
                // copy the quantized Q of column j to its dedicated LDS slot (read per K block in the key loop)
                for (int i = tid; i < int(D/sizeof(int)); i += nthreads) {
                    Q_sh_i32[j][i] = tmp_q_i32[i];
                }
                if (tid < D/QK8_1) {
                    Q_sh_ds[j][tid] = tmp_q_ds[tid];
                }
            } else if constexpr (K_blk_regs) {
                const int lane_KQ = threadIdx.x % nthreads_KQ;
#pragma unroll
                for (int m = 0; m < QI8_1; ++m) {
                    Q_i32[j][m] = tmp_q_i32[lane_KQ*QI8_1 + m];
                }
                Q_ds[j][0] = tmp_q_ds[lane_KQ];
            } else {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
                    const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ);

                    Q_i32[j][i0/nthreads_KQ] = tmp_q_i32[i];
                    Q_ds[j][i0/nthreads_KQ]  = tmp_q_ds[i/QI8_1];
                }
            }
        }

        __syncthreads();
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float * Q_j = (const float *) (Q + j*nb01);
#pragma unroll
            for (int i0 = 0; i0 < D; i0 += nthreads_KQ*4) {
                const int i = i0 + (threadIdx.x % nthreads_KQ)*4;
                float4 tmp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (ncols == 1 || ic0 + j < int(ne01.z)) {
                    ggml_cuda_memcpy_1<sizeof(tmp)>(&tmp, Q_j + i);
                }
#ifdef V_DOT2_F32_F16_AVAILABLE
                const half2 scale_h2 = make_half2(scale, scale);
                Q_reg[j][i0/(2*nthreads_KQ) + 0] = __hmul2(make_half2(tmp.x, tmp.y), scale_h2);
                Q_reg[j][i0/(2*nthreads_KQ) + 1] = __hmul2(make_half2(tmp.z, tmp.w), scale_h2);
#else
                Q_reg[j][i0/(2*nthreads_KQ) + 0] = make_float2(tmp.x*scale, tmp.y*scale);
                Q_reg[j][i0/(2*nthreads_KQ) + 1] = make_float2(tmp.z*scale, tmp.w*scale);
#endif
            }
        }
    } else {
#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = (const float2 *) (Q + (j/ncols2)*nb01 + (j%ncols2)*nb02);
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;

                __align__(16) float2 tmp[cpy_ne] = {{0.0f, 0.0f}};
                if (ncols1 == 1 || ic0 + j/ncols2 < int(ne01.z)) {
                    ggml_cuda_memcpy_1<cpy_nb>(tmp,            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(tmp + cpy_ne/2, &Q_j[i + cpy_ne/2]);
                }
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne; ++i1) {
                    Q_reg[j][i0/nthreads_KQ + i1] = make_half2(tmp[i1].x, tmp[i1].y);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k] *= scale_h2;
            }
        }
#else
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = (const float2 *) (Q + (j/ncols2)*nb01 + (j%ncols2)*nb02);
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;
                if (ncols1 == 1 || ic0 + j/ncols2 < int(ne01.z)) {
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ],            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ + cpy_ne/2], &Q_j[i + cpy_ne/2]);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k].x *= scale;
                Q_reg[j][k].y *= scale;
            }
        }
#endif // V_DOT2_F32_F16_AVAILABLE
    }

    float far_bias[ncols];
#ifdef GGML_USE_HIP
    const int * tile_flags = nullptr;
    if constexpr (use_dfar) {
        static_assert(D == 128 && ncols == 3 && ncols2 == 3 && !use_logit_softcap && nthreads == FATTN_VEC_DFAR_TILE);
        const int64_t row = int64_t(sequence)*rel.n_q + ic0;
        tile_flags = KV_rows_ptr + row*(ne11/nthreads);
        const int64_t head_stride = int64_t(rel.extent) + 1;
        const float * far_row = rel.table + int64_t(sequence)*rel.nb_s + int64_t(ic0)*rel.nb_q + head*head_stride + rel.extent;
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            far_bias[j] = far_row[j*head_stride];
        }
    }
#endif // GGML_USE_HIP

    const int k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nthreads) {
        const char * K_tile = K + int64_t(k_VKQ_0)*nb11;
        const char * V_tile = V + int64_t(k_VKQ_0)*nb21;

        // Calculate KQ tile and keep track of new maximum KQ values:
        float KQ_reg[ncols]; // KQ in registers.

        float KQ_max_new[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

        const auto score_tile = [&](auto far_tag, auto open_tag)
#ifdef GGML_USE_HIP
            __attribute__((always_inline))
#endif
        {
            constexpr bool far = decltype(far_tag)::value;
            constexpr bool open = decltype(open_tag)::value;
            // the unroll counts are constexpr variables: nvcc does not expand macros inside #pragma unroll (CUDA build of shura.cpp 1.0)
            constexpr int unroll_KQ = ncols2 > 1 ? GQA_UNR : 16;
#pragma unroll unroll_KQ
            for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
                const int i_KQ = threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;

                constexpr bool K_f16_packed = ncols2 == 3 && type_K == GGML_TYPE_F16;
                float KQ_f16[ncols] = {};
                if constexpr (K_f16_packed) {
                    vec_dot_fattn_vec_KQ_f16_packed<D, nthreads_KQ>(K_tile + i_KQ*nb11, Q_reg, KQ_f16);
                }

                int   K_blk_i32[K_blk ? QI8_1 : 1];
                float K_blk_d = 0.0f;
                if constexpr (K_blk && type_K == GGML_TYPE_Q8_0) {
                    const block_q8_0 * K_b = ((const block_q8_0 *) (K_tile + i_KQ*nb11)) + (threadIdx.x % nthreads_KQ);
#pragma unroll
                    for (int m = 0; m < int(QI8_1); ++m) {
                        if (GQA_ABL & 1) { K_blk_i32[m] = m ^ int(threadIdx.x); } else
                        ggml_cuda_memcpy_1<sizeof(int), 2>(&K_blk_i32[m], K_b->qs + 4*m);
                    }
                    K_blk_d = (GQA_ABL & 1) ? 1.0f : __half2float(K_b->d);
                } else if constexpr (K_blk && type_K == GGML_TYPE_Q4_0) {
                    // q4_0: qs[i] holds element i (low nibble) and element i+16 (high nibble), so int m gives the elements of
                    // Q ints m (low) and m+4 (high); the -8 offset is applied once per block with the Q sum
                    const block_q4_0 * K_b = ((const block_q4_0 *) (K_tile + i_KQ*nb11)) + (threadIdx.x % nthreads_KQ);
#pragma unroll
                    for (int m = 0; m < int(QI4_0); ++m) {
                        int v;
                        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_b->qs + 4*m);
                        K_blk_i32[m]         =  v       & 0x0F0F0F0F;
                        K_blk_i32[m + QI4_0] = (v >> 4) & 0x0F0F0F0F;
                    }
                    K_blk_d = __half2float(K_b->d);
                } else if constexpr (K_blk && type_K == GGML_TYPE_Q5_0) {
                    // q5_0: as q4_0, plus the fifth bit of element i from qh bit i; offset -16
                    const block_q5_0 * K_b = ((const block_q5_0 *) (K_tile + i_KQ*nb11)) + (threadIdx.x % nthreads_KQ);
                    uint32_t qh;
                    ggml_cuda_memcpy_1<sizeof(int), 2>(&qh, K_b->qh);
#pragma unroll
                    for (int m = 0; m < int(QI5_0); ++m) {
                        int v;
                        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_b->qs + 4*m);
                        int lo = v & 0x0F0F0F0F;
                        int hi = (v >> 4) & 0x0F0F0F0F;
                        const uint32_t bl = qh >> (4*m);
                        const uint32_t bh = qh >> (4*m + 16);
                        lo |= ((bl << 4) & 0x00000010) | ((bl << 11) & 0x00001000) | ((bl << 18) & 0x00100000) | ((bl << 25) & 0x10000000);
                        hi |= ((bh << 4) & 0x00000010) | ((bh << 11) & 0x00001000) | ((bh << 18) & 0x00100000) | ((bh << 25) & 0x10000000);
                        K_blk_i32[m]         = lo;
                        K_blk_i32[m + QI5_0] = hi;
                    }
                    K_blk_d = __half2float(K_b->d);
                }

#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    float sum;
                    if constexpr (K_f16_packed) {
                        sum = KQ_f16[j];
                    } else if constexpr (K_blk) {
                        int4 qa, qb;
                        float2 qds;
                        if constexpr (K_blk_regs) {
                            qa = make_int4(Q_i32[j][0], Q_i32[j][1], Q_i32[j][2], Q_i32[j][3]);
                            qb = make_int4(Q_i32[j][4], Q_i32[j][5], Q_i32[j][6], Q_i32[j][7]);
                            qds = Q_ds[j][0];
                        } else {
                            const int lane_KQ = threadIdx.x % nthreads_KQ;
                            const int4 * q4 = (const int4 *) &Q_sh_i32[j][lane_KQ*QI8_1];
                            qa = q4[0];
                            qb = q4[1];
                            qds = Q_sh_ds[j][lane_KQ];
                        }
                        int sumi = ggml_cuda_dp4a(K_blk_i32[0], qa.x, 0);
                        sumi = ggml_cuda_dp4a(K_blk_i32[1], qa.y, sumi);
                        sumi = ggml_cuda_dp4a(K_blk_i32[2], qa.z, sumi);
                        sumi = ggml_cuda_dp4a(K_blk_i32[3], qa.w, sumi);
                        sumi = ggml_cuda_dp4a(K_blk_i32[4], qb.x, sumi);
                        sumi = ggml_cuda_dp4a(K_blk_i32[5], qb.y, sumi);
                        sumi = ggml_cuda_dp4a(K_blk_i32[6], qb.z, sumi);
                        sumi = ggml_cuda_dp4a(K_blk_i32[7], qb.w, sumi);
                        if constexpr (type_K == GGML_TYPE_Q4_0) {
                            sum = K_blk_d * (qds.x * float(sumi) - 8.0f * qds.y);
                        } else if constexpr (type_K == GGML_TYPE_Q5_0) {
                            sum = K_blk_d * (qds.x * float(sumi) - 16.0f * qds.y);
                        } else {
                            sum = K_blk_d * qds.x * float(sumi);
                        }
                    } else {
                        sum = vec_dot_KQ(K_tile + i_KQ*nb11, Q_reg[j], Q_i32[j], Q_ds[j]);
                    }
                    if (!(GQA_ABL & 8)) sum = warp_reduce_sum<nthreads_KQ>(sum);

                    if (use_logit_softcap) {
                        sum = logit_softcap*tanhf(sum);
                    }

                    if constexpr (open) {
                        sum += 0.0f; // Keep the addition for signed zero.
                    } else if (mask && (ncols1 == 1 || ic0 + j/ncols2 < int(ne01.z))) {
                        const int k = k_VKQ_0 + i_KQ;
                        const float mask_val = fattn_rel_key_after_query(rel, sequence, ic0 + j/ncols2, k) ?
                            -INFINITY : __half2float(maskh[(j/ncols2)*(nb31/sizeof(half)) + k]);
                        sum += slope*mask_val;
                    }
                    if constexpr (far) {
                        sum += far_bias[j];
                    } else if ((ncols2 == 1 || ncols2 == 3) && rel.table && (ncols1 == 1 || ic0 + j/ncols2 < int(ne01.z))) {
                        sum += fattn_rel_bias(rel, sequence, head + j%ncols2, ic0 + j/ncols2, k_VKQ_0 + i_KQ);
                    }

                    KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);

                    if ((nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ) == uint32_t(i_KQ_0)) {
                        KQ_reg[j] = sum;
                    }
                }
            }
        };

#ifdef GGML_USE_HIP
        if constexpr (use_dfar) {
            const int flags = tile_flags[k_VKQ_0/nthreads];
            const bool far = flags & FATTN_VEC_DFAR_FAR;
            const bool open = flags & FATTN_VEC_DFAR_OPEN;
            if (far && open) {
                score_tile(std::true_type{}, std::true_type{});
            } else if (far) {
                score_tile(std::true_type{}, std::false_type{});
            } else if (open) {
                score_tile(std::false_type{}, std::true_type{});
            } else {
                score_tile(std::false_type{}, std::false_type{});
            }
        } else
#endif // GGML_USE_HIP
        {
            score_tile(std::false_type{}, std::false_type{});
        }

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int offset = nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[j] = fmaxf(KQ_max_new[j], ggml_cuda_shfl_xor(KQ_max_new[j], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];

            KQ_reg[j] = expf(KQ_reg[j] - KQ_max[j]);
            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + KQ_reg[j];
            KQ[j*nthreads + tid] = KQ_reg[j];

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

        ggml_cuda_syncwarp(); // Needed for KQ synchronization.

        constexpr int unroll_V = ncols2 > 1 ? GQA_UNRV : 64;
#pragma unroll unroll_V
        for (int k0 = 0; k0 < WARP_SIZE; k0 += V_cols_per_iter) {
            const int k = threadIdx.y*WARP_SIZE + k0 + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V);

#ifdef V_DOT2_F32_F16_AVAILABLE
            half2 KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = __half2half2(KQ[j*nthreads + k]);
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                half2 tmp[V_rows_per_thread/2];
                if constexpr (type_V == GGML_TYPE_BF16) {
                    float2 tmp_f[V_rows_per_thread/2];
                    dequantize_V(V_tile + k*nb21, tmp_f,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                    for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                        tmp[i_VKQ_1] = __float22half2_rn(tmp_f[i_VKQ_1]);
                    }
                } else {
                    dequantize_V(V_tile + k*nb21, tmp,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
                }
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k[j];
                    }
                }
            }
#else
            float KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = KQ[j*nthreads + k];
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                float2 tmp[V_rows_per_thread/2];
                dequantize_V(V_tile + k*nb21, tmp,
                    2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x*KQ_k[j];
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y*KQ_k[j];
                    }
                }
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

        ggml_cuda_syncwarp(); // Needed for KQ synchronization.
    }

    if (sinks && blockIdx.y == 0) {
#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }

            const float sink = ((const float *) sinks)[head + j % ncols2];

            const float kqmax_new_j = fmaxf(sink, KQ_max[j]);
            const float KQ_max_scale = expf(KQ_max[j] - kqmax_new_j);
            KQ_max[j] = kqmax_new_j;

            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + (threadIdx.x == 0 ? expf(sink - KQ_max[j]) : 0.0f);

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    __shared__ float KQ_max_shared[ncols][WARP_SIZE];
    __shared__ float KQ_sum_shared[ncols][WARP_SIZE];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.y == 0) {
            KQ_max_shared[j][threadIdx.x] = -FLT_MAX/2.0f;
            KQ_sum_shared[j][threadIdx.x] = 0.0f;
        }
    }

    __syncthreads();

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.x == 0) {
            KQ_max_shared[j][threadIdx.y] = KQ_max[j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ncols; ++j_VKQ) {
        if (ncols1 > 1 && ic0 + j_VKQ/ncols2 >= int(ne01.z)) {
            break;
        }

        float kqmax_new = KQ_max_shared[j_VKQ][threadIdx.x];
        kqmax_new = warp_reduce_max(kqmax_new);
        const float kqmax_scale = expf(KQ_max[j_VKQ] - kqmax_new);
        KQ_max[j_VKQ] = kqmax_new;

#ifdef V_DOT2_F32_F16_AVAILABLE
        half2 * VKQ_tmp = (half2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

        const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread*sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
        }
#else
        float2 * VKQ_tmp = (float2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].x *= kqmax_scale;
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].y *= kqmax_scale;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ,                       &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ + V_rows_per_thread/4, &VKQ[j_VKQ][i_VKQ_0/nthreads_V + V_rows_per_thread/4]);
        }
#endif // V_DOT2_F32_F16_AVAILABLE

        KQ_sum[j_VKQ] *= kqmax_scale;
        KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);
        if (threadIdx.x == 0) {
            KQ_sum_shared[j_VKQ][threadIdx.y] = KQ_sum[j_VKQ];
        }

        __syncthreads();

        if (nthreads <= D || tid < D) {
            KQ_sum[j_VKQ] = KQ_sum_shared[j_VKQ][threadIdx.x];
            KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);

#pragma unroll
            for (int i0 = 0; i0 < D; i0 += nthreads) {
                float dst_val = 0;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
#pragma unroll
                    for (int v = 0; v < V_cols_per_iter; ++v) {
                        dst_val += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                    }
                }
                if (gridDim.y == 1) {
                    dst_val /= KQ_sum[j_VKQ];
                }
                dst[(((sequence*int(ne01.z) + ic0 + j_VKQ/ncols2)*ne02 + head + j_VKQ%ncols2)*gridDim.y + blockIdx.y)*D + i0 + tid] = dst_val;
            }
        }

        if (gridDim.y != 1 && tid == j_VKQ) {
            dst_meta[((sequence*int(ne01.z) + ic0 + j_VKQ/ncols2)*ne02 + head + j_VKQ%ncols2)*gridDim.y + blockIdx.y] = make_float2(KQ_max[j_VKQ], KQ_sum[j_VKQ]);
        }

        if (j_VKQ < ncols-1) {
            __syncthreads();
        }

    }

#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33, kv_slice);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

template <int D, int cols_per_block, int ncols2, ggml_type type_K, ggml_type type_V, bool use_logit_softcap>
void ggml_cuda_flash_attn_ext_vec_case_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int nthreads = ggml_cuda_fattn_vec_get_nthreads_host(cc);
    const int nwarps   = nthreads / WARP_SIZE;
    fattn_kernel_t fattn_kernel = flash_attn_ext_vec<D, cols_per_block*ncols2, ncols2, type_K, type_V, use_logit_softcap>;
    const bool need_f16_K = type_K == GGML_TYPE_F16;
    const bool need_f16_V = type_V == GGML_TYPE_F16;
    constexpr size_t nbytes_shared = 0;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    // The mask scan reads whole query tiles and expects one mask per sequence.
    const bool allow_mask_scan = mask &&
        (mask->ne[1] >= GGML_PAD(Q->ne[1], cols_per_block) ||
         (ggml_flash_attn_ext_get_causal_pos(dst) && Q->ne[1] % cols_per_block == 0)) &&
        mask->ne[3] == Q->ne[3] && mask->nb[1] % sizeof(half2) == 0;
    fattn_kernel_t fattn_kernel_dfar = nullptr;
#ifdef GGML_USE_HIP
    if constexpr (D == 128 && cols_per_block == 1 && ncols2 == 3 && type_K == GGML_TYPE_Q5_0 &&
                  type_V == GGML_TYPE_Q5_0 && !use_logit_softcap) {
        static const bool dfar_enabled = []() {
            const char * e = getenv("SHURA_INK_ATTN_DFAR");
            return !ggml_shura_baseline() && e && strcmp(e, "1") == 0;
        }();
        const auto & device = ggml_cuda_info().devices[ctx.device];
        if (dfar_enabled && cc == GGML_CUDA_CC_GFX1101 && device.warp_size == WARP_SIZE &&
                ggml_cuda_fattn_has_rel(dst) && mask && dst->src[1]->ne[1] <= INT32_MAX && mask->nb[1] <= INT32_MAX) {
            fattn_kernel_dfar = flash_attn_ext_vec<D, cols_per_block*ncols2, ncols2, type_K, type_V, use_logit_softcap, true>;
            static const bool logged = []() {
                GGML_LOG_INFO("SHURA_INK_ATTN_DFAR=1: using HIP gfx1101 relative GQA VEC dboth\n");
                return true;
            }();
            GGML_UNUSED(logged);
        }
    }
#endif // GGML_USE_HIP
    launch_fattn<D, cols_per_block, ncols2>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, D, need_f16_K, need_f16_V,
        false, false, WARP_SIZE, false, allow_mask_scan, fattn_kernel_dfar);
}


// SHURA (gqavec2, REBASE1): the GQA-packed decode path applies (HIP, GGML_HIP_FA_GQA_VEC=1, head 256, K and V q8_0, q4_0 or q5_0,
// GQA 4 or 8, no ALiBi, no softcap, up to 3 tokens = the MTP verify batch). The kernel choice must ask this too: for 3 tokens with
// GQA 8 it would otherwise pick the WMMA kernel on RDNA3, which converts the whole quantized KV to f16 at every step.
static inline bool ggml_cuda_fattn_gqa_vec_applies(const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() { const char * e = getenv("GGML_HIP_FA_GQA_VEC"); return !ggml_shura_baseline() && e && e[0] == '1'; }();
    if (!enabled) {
        return false;
    }
    if (ggml_cuda_fattn_has_rel(dst)) {
        return false; // INK5: the relative bias is read per head
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    float max_bias, logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const int gqa_ratio = Q->ne[2] / K->ne[2];
    return Q->ne[0] == 256 && (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0 || K->type == GGML_TYPE_Q5_0) &&
        (V->type == GGML_TYPE_Q8_0 || V->type == GGML_TYPE_Q4_0 || V->type == GGML_TYPE_Q5_0) &&
        Q->ne[1] <= 3 && max_bias == 0.0f && logit_softcap == 0.0f && (gqa_ratio == 8 || gqa_ratio == 4);
#else
    GGML_UNUSED(dst);
    return false;
#endif // GGML_USE_HIP
}

static inline bool ggml_cuda_fattn_rel_gqa_vec_applies(const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!ggml_cuda_fattn_has_rel(dst) || dst->src[5] || !mask || mask->ne[2] != 1 ||
            Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128 || Q->ne[1] > 8 ||
            Q->ne[2] != 3*K->ne[2] || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1] ||
            K->ne[1] % FATTN_KQ_STRIDE != 0 || mask->ne[0] < K->ne[1] || (mask->ne[1] < Q->ne[1] && !ggml_flash_attn_ext_get_causal_pos(dst)) ||
            !fattn_vec_rel_gqa_type(K->type) || !fattn_vec_rel_gqa_type(V->type)) {
        return false;
    }
    float max_bias, logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return max_bias == 0.0f && logit_softcap == 0.0f;
}

template <int D, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_vec_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV = dst;
    const ggml_tensor * Q   = dst->src[0];

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if constexpr (D == 128 && fattn_vec_rel_gqa_type(type_K) && fattn_vec_rel_gqa_type(type_V)) {
        static const bool rel_gqa_enabled = []() {
            const char * e = getenv("SHURA_INK_FA_GQA");
            return !ggml_shura_baseline() && (!e || strcmp(e, "0") != 0);
        }();
        if (rel_gqa_enabled && ggml_cuda_fattn_rel_gqa_vec_applies(dst)) {
            ggml_cuda_flash_attn_ext_vec_case_impl<D, 1, 3, type_K, type_V, false>(ctx, dst);
            return;
        }
    }

#if defined(GGML_USE_HIP)
    // GQA-packed decode path (opt-in): one block handles all Q heads of one KV head, K/V rows are read and unpacked once.
    // SHURA (gqavec2; REBASE1: the V types of shura.cpp 1.0, q8_0 and q4_0, instead of turbo4)
    if constexpr (D == 256 && (type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_Q4_0 || type_K == GGML_TYPE_Q5_0) &&
                  (type_V == GGML_TYPE_Q8_0 || type_V == GGML_TYPE_Q4_0 || type_V == GGML_TYPE_Q5_0)) {
        const ggml_tensor * K = dst->src[1];
        const int gqa_ratio = Q->ne[2] / K->ne[2];
        // REBASE1: up to 3 tokens, the MTP verify batch (draft n_max 2 + 1) of the long profile; the shura branch stopped at 2
        if (ggml_cuda_fattn_gqa_vec_applies(dst)) {
            constexpr bool use_logit_softcap = false;
            if (gqa_ratio == 8) {
                ggml_cuda_flash_attn_ext_vec_case_impl<D, 1, 8, type_K, type_V, use_logit_softcap>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_vec_case_impl<D, 1, 4, type_K, type_V, use_logit_softcap>(ctx, dst);
            }
            return;
        }
    }
#endif // GGML_USE_HIP

    if (Q->ne[1] == 1) {
        constexpr int cols_per_block = 1;
        if (logit_softcap == 0.0f) {
            constexpr bool use_logit_softcap = false;
            ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, 1, type_K, type_V, use_logit_softcap>(ctx, dst);
        } else {
            constexpr bool use_logit_softcap = true;
            ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, 1, type_K, type_V, use_logit_softcap>(ctx, dst);
        }
        return;
    }

    constexpr int cols_per_block = 2;
    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
        ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, 1, type_K, type_V, use_logit_softcap>(ctx, dst);
    } else {
        constexpr bool use_logit_softcap = true;
        ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, 1, type_K, type_V, use_logit_softcap>(ctx, dst);
    }
}

#define DECL_FATTN_VEC_CASE(D, type_K, type_V)                              \
    template void ggml_cuda_flash_attn_ext_vec_case                         \
    <D, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst) \

#define EXTERN_DECL_FATTN_VEC_CASES(D, type_K)             \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_F16);  \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q8_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_BF16); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_F8_E4M3); \

EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_BF16)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_F8_E4M3)

EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_BF16)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_F8_E4M3)

EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_BF16)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_F8_E4M3)
