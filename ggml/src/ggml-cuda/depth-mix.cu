#include "depth-mix.cuh"

static constexpr int block_size = 256;
static constexpr int decode_tile = 32;
static constexpr int decode_groups = 4;

static __global__ void depth_mix_f32(const char * cur, const char * query, const char * stacked, float * dst,
                                      const int64_t n_embd, const int64_t nq, const int nb,
                                      const size_t cur_nb1, const size_t query_nb1,
                                      const size_t stack_nb1, const size_t stack_nb2,
                                      const float eps, const float score_scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps = block_size / warp_size;
    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int64_t row = blockIdx.x;
    const int64_t t = row / nq;
    const int64_t i = row % nq;
    const float * x = (const float *) (cur + t*cur_nb1);
    const float * q = (const float *) (query + i*query_nb1);
    const char * entries = stacked ? stacked + t*stack_nb2 : nullptr;
    float * out = dst + row*n_embd;

    __shared__ float2 cur_partial[n_warps];
    __shared__ float weights[GGML_CUDA_DEPTH_MIX_MAX_BLOCKS + 1];

    ggml_cuda_pdl_sync();

    float2 sums = make_float2(0.0f, 0.0f);
    for (int64_t k = tid; k < n_embd; k += block_size) {
        const float v = x[k];
        sums.x += v*v;
        if (nb > 0) {
            sums.y += v*q[k];
        }
    }
    sums = warp_reduce_sum<warp_size>(sums);
    if (lane == 0) {
        cur_partial[warp] = sums;
    }

    for (int j = warp; j < nb; j += n_warps) {
        const float * entry = (const float *) (entries + j*stack_nb1);
        float dot = 0.0f;
        for (int64_t k = lane; k < n_embd; k += warp_size) {
            dot += entry[k]*q[k];
        }
        dot = warp_reduce_sum<warp_size>(dot);
        if (lane == 0) {
            weights[j] = dot*score_scale;
        }
    }
    __syncthreads();

    if (warp == 0) {
        sums = lane < n_warps ? cur_partial[lane] : make_float2(0.0f, 0.0f);
        sums = warp_reduce_sum<warp_size>(sums);
        const float rms_scale = rsqrtf(sums.x/n_embd + eps);
        if (nb == 0) {
            if (lane == 0) {
                weights[0] = rms_scale;
            }
        } else {
            // Each lane keeps the same entries through max, sum and normalization.
            const float cur_score = sums.y*rms_scale*score_scale;
            float max_score = cur_score;
            for (int j = lane; j < nb; j += warp_size) {
                max_score = fmaxf(max_score, weights[j]);
            }
            max_score = warp_reduce_max<warp_size>(max_score);

            float sum = 0.0f;
            for (int j = lane; j < nb; j += warp_size) {
                weights[j] = expf(weights[j] - max_score);
                sum += weights[j];
            }
            const float cur_exp = expf(cur_score - max_score);
            if (lane == 0) {
                sum += cur_exp;
            }
            const float inv_sum = 1.0f/warp_reduce_sum<warp_size>(sum);
            for (int j = lane; j < nb; j += warp_size) {
                weights[j] *= inv_sum;
            }
            if (lane == 0) {
                weights[nb] = cur_exp*inv_sum*rms_scale;
            }
        }
    }
    __syncthreads();

    for (int64_t k = tid; k < n_embd; k += block_size) {
        float value = 0.0f;
        for (int j = 0; j < nb; ++j) {
            const float * entry = (const float *) (entries + j*stack_nb1);
            value += weights[j]*entry[k];
        }
        out[k] = value + weights[nb]*x[k];
    }
}

static __global__ void depth_mix_scores_f32(const char * cur, const char * query, const char * stacked, float * scores,
                                            const int64_t n_embd, const int64_t nq, const int nb,
                                            const size_t cur_nb1, const size_t query_nb1,
                                            const size_t stack_nb1, const size_t stack_nb2,
                                            const float eps, const float score_scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps = block_size / warp_size;
    const int tid = threadIdx.x;
    const int j = blockIdx.x;
    const int i = blockIdx.y;
    const int t = blockIdx.z;
    const int64_t row = t*nq + i;
    const bool is_cur = j == nb;
    const float * entry = (const float *) (is_cur ? cur + t*cur_nb1 : stacked + t*stack_nb2 + j*stack_nb1);
    const float * q = (const float *) (query + i*query_nb1);
    scores += row*(nb + 2);

    __shared__ float2 partial[n_warps];

    ggml_cuda_pdl_sync();

    float2 sums = make_float2(0.0f, 0.0f);
#pragma unroll 4
    for (int64_t k = tid; k < n_embd; k += block_size) {
        const float v = entry[k];
        sums.x += v*q[k];
        if (is_cur) {
            sums.y += v*v;
        }
    }
    sums = warp_reduce_sum<warp_size>(sums);
    const int lane = tid % warp_size;
    if (lane == 0) {
        partial[tid / warp_size] = sums;
    }
    __syncthreads();

    if (tid < warp_size) {
        sums = lane < n_warps ? partial[lane] : make_float2(0.0f, 0.0f);
        sums = warp_reduce_sum<warp_size>(sums);
        if (lane == 0) {
            if (is_cur) {
                const float rms_scale = rsqrtf(sums.y/n_embd + eps);
                scores[nb + 1] = rms_scale;
                sums.x *= rms_scale;
            }
            scores[j] = sums.x*score_scale;
        }
    }
}

static __global__ void depth_mix_apply_f32(const char * cur, const char * stacked, const float * scores, float * dst,
                                           const int64_t n_embd, const int64_t nq, const int nb, const size_t cur_nb1,
                                           const size_t stack_nb1, const size_t stack_nb2) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.x;
    const int col = tid % decode_tile;
    const int group = tid / decode_tile;
    const int i = blockIdx.y;
    const int t = blockIdx.z;
    const int64_t row = t*nq + i;
    const int64_t k = (int64_t) blockIdx.x*decode_tile + col;
    const char * entries = stacked + t*stack_nb2;
    const float * x = (const float *) (cur + t*cur_nb1);
    scores += row*(nb + 2);

    __shared__ float weights[GGML_CUDA_DEPTH_MIX_MAX_BLOCKS + 1];
    __shared__ float partial[decode_groups][decode_tile];

    ggml_cuda_pdl_sync();

    if (tid < warp_size) {
        float max_score = -INFINITY;
        for (int j = tid; j <= nb; j += warp_size) {
            max_score = fmaxf(max_score, scores[j]);
        }
        max_score = warp_reduce_max<warp_size>(max_score);

        float sum = 0.0f;
        for (int j = tid; j <= nb; j += warp_size) {
            const float w = expf(scores[j] - max_score);
            weights[j] = w;
            sum += w;
        }
        const float inv_sum = 1.0f/warp_reduce_sum<warp_size>(sum);
        for (int j = tid; j <= nb; j += warp_size) {
            weights[j] *= inv_sum;
            if (j == nb) {
                weights[j] *= scores[nb + 1];
            }
        }
    }
    __syncthreads();

    // Groups process different entries for the same output columns.
    if (k < n_embd) {
        float value = 0.0f;
#pragma unroll 4
        for (int j = group; j < nb; j += decode_groups) {
            const float * entry = (const float *) (entries + j*stack_nb1);
            value += weights[j]*entry[k];
        }
        partial[group][col] = value;
    }
    __syncthreads();

    if (group == 0 && k < n_embd) {
        float value = partial[0][col];
#pragma unroll
        for (int g = 1; g < decode_groups; ++g) {
            value += partial[g][col];
        }
        dst[row*n_embd + k] = value + weights[nb]*x[k];
    }
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cur     = dst->src[0];
    const ggml_tensor * query   = dst->src[1];
    const ggml_tensor * stacked = dst->src[2];
    const int nb = stacked ? stacked->ne[1] : 0;
    const unsigned rows = ggml_nrows(dst);
    const int64_t n_embd = dst->ne[0];
    const int64_t nq = dst->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const float score_scale = 1.0f/sqrtf(n_embd);
    if (rows <= 8 && nb > 0 && n_embd >= block_size) {
        const unsigned tokens = dst->ne[2];
        // Each row stores one score per entry and the RMS scale of cur.
        ggml_cuda_pool_alloc<float> scores(ctx.pool(), rows*(nb + 2));
        depth_mix_scores_f32<<<dim3(nb + 1, nq, tokens), block_size, 0, ctx.stream()>>>(
            (const char *) cur->data, (const char *) query->data, (const char *) stacked->data, scores.get(),
            n_embd, nq, nb, cur->nb[1], query->nb[1], stacked->nb[1], stacked->nb[2], eps, score_scale);
        CUDA_CHECK(cudaGetLastError());

        const dim3 grid((n_embd + decode_tile - 1)/decode_tile, nq, tokens);
        depth_mix_apply_f32<<<grid, decode_tile*decode_groups, 0, ctx.stream()>>>(
            (const char *) cur->data, (const char *) stacked->data, scores.get(), (float *) dst->data,
            n_embd, nq, nb, cur->nb[1], stacked->nb[1], stacked->nb[2]);
    } else {
        depth_mix_f32<<<rows, block_size, 0, ctx.stream()>>>(
            (const char *) cur->data, (const char *) query->data, stacked ? (const char *) stacked->data : nullptr,
            (float *) dst->data, n_embd, nq, nb, cur->nb[1], query->nb[1],
            stacked ? stacked->nb[1] : 0, stacked ? stacked->nb[2] : 0, eps, score_scale);
    }
    CUDA_CHECK(cudaGetLastError());
}
