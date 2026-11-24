// Ported from unslothai/llama.cpp PR #412 (MIT)
#pragma once

#include "common.cuh"

// normalized router weights: SUM_ROWS, SCALE or CLAMP, DIV[, RESHAPE, SCALE]
struct ggml_cuda_row_norm_div_match {
    const ggml_tensor * x   = nullptr;
    ggml_tensor       * dst = nullptr;
    bool  clamp       = false;
    float p0          = 0.0f; // SCALE: scale, CLAMP: min
    float p1          = 0.0f; // SCALE: bias,  CLAMP: max
    bool  has_scale   = false;
    float out_scale   = 1.0f;
    float out_bias    = 0.0f;
};

int ggml_cuda_match_row_norm_div(const ggml_cgraph * cgraph, int i, ggml_cuda_row_norm_div_match & match, bool check_overlap = true);

void ggml_cuda_op_row_norm_div(ggml_backend_cuda_context & ctx, const ggml_cuda_row_norm_div_match & match);
