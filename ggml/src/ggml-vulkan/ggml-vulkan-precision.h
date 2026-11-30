#pragma once

// Graph hint for Vulkan only. Keep this bit separate from the common ggml tensor flags.
constexpr int GGML_VK_TENSOR_FLAG_F32 = 1 << 16;

enum ggml_vk_f32_class {
    GGML_VK_F32_MULMAT    = 1 << 0,
    GGML_VK_F32_ATTENTION = 1 << 1,
    GGML_VK_F32_OTHER     = 1 << 2,
};
