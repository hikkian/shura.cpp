#include "clip-norm.cuh"

static __global__ void clip_norm_f32(const char * src, const float * scale, float * dst,
                                     const int64_t ne0, const int64_t ne1, const int64_t ne2,
                                     const int64_t sn1, const int64_t sn2, const int64_t sn3,
                                     const size_t nb1, const size_t nb2, const size_t nb3,
                                     const float threshold) {
    constexpr int block_size = 256;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int64_t row = blockIdx.x;
    const int64_t i1 = row % ne1;
    const int64_t i2 = row / ne1 % ne2;
    const int64_t i3 = row / (ne1 * ne2);
    const float * x = (const float *) (src + i1*nb1 + i2*nb2 + i3*nb3);
    if (scale) {
        scale += ((i3 % sn3)*sn2*sn1 + (i2 % sn2)*sn1 + i1 % sn1)*ne0;
    }
    float * y = dst + row*ne0;
    __shared__ float partial[block_size / warp_size];
    __shared__ float factor;

    ggml_cuda_pdl_sync();
    float sum = 0.0f;
    for (int64_t i = tid; i < ne0; i += block_size) {
        const float v = scale ? x[i]*scale[i] : x[i];
        sum += v*v;
    }
    sum = warp_reduce_sum<warp_size>(sum);
    if (lane == 0) {
        partial[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = lane < block_size / warp_size ? partial[lane] : 0.0f;
        sum = warp_reduce_sum<warp_size>(sum);
        if (lane == 0) {
            factor = fminf(1.0f, fmaxf(0.0f, threshold / (sqrtf(sum) + 1e-6f)));
        }
    }
    __syncthreads();
    for (int64_t i = tid; i < ne0; i += block_size) {
        const float v = scale ? x[i]*scale[i] : x[i];
        y[i] = v*factor;
    }
}

void ggml_cuda_op_clip_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    float threshold;
    memcpy(&threshold, dst->op_params, sizeof(threshold));
    clip_norm_f32<<<(unsigned) ggml_nrows(dst), 256, 0, ctx.stream()>>>(
        (const char *) src->data, scale ? (const float *) scale->data : nullptr, (float *) dst->data,
        src->ne[0], src->ne[1], src->ne[2], scale ? scale->ne[1] : 1, scale ? scale->ne[2] : 1, scale ? scale->ne[3] : 1, src->nb[1], src->nb[2], src->nb[3], threshold);
    CUDA_CHECK(cudaGetLastError());
}
