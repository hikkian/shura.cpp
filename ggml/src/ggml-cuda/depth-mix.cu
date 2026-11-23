#include "depth-mix.cuh"

static constexpr int block_size = 256;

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

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cur     = dst->src[0];
    const ggml_tensor * query   = dst->src[1];
    const ggml_tensor * stacked = dst->src[2];
    const int nb = stacked ? stacked->ne[1] : 0;
    depth_mix_f32<<<(unsigned) ggml_nrows(dst), block_size, 0, ctx.stream()>>>(
        (const char *) cur->data, (const char *) query->data, stacked ? (const char *) stacked->data : nullptr,
        (float *) dst->data, dst->ne[0], dst->ne[1], nb, cur->nb[1], query->nb[1],
        stacked ? stacked->nb[1] : 0, stacked ? stacked->nb[2] : 0,
        ggml_get_op_params_f32(dst, 0), 1.0f/sqrtf(dst->ne[0]));
    CUDA_CHECK(cudaGetLastError());
}
