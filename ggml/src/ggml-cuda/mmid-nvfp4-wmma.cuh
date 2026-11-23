#pragma once

// Scheme based on Strata, Copyright (c) 2026 Niko1221 and the Strata contributors, MIT license.

#include "common.cuh"

bool ggml_cuda_mul_mat_id_nvfp4_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);
