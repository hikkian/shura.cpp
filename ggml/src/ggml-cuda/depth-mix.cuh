#include "common.cuh"

constexpr int GGML_CUDA_DEPTH_MIX_MAX_BLOCKS = 64;

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
