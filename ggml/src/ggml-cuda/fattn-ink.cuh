#pragma once

#include "common.cuh"

bool ggml_cuda_flash_attn_ext_ink_supported(int cc, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_ink(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
