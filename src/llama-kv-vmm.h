#pragma once

#include <algorithm>
#include <cstdint>

constexpr uint32_t llama_kv_vmm_step = 8192;

constexpr uint32_t llama_kv_vmm_prefix_size(uint32_t size, uint32_t need) {
    const uint64_t steps = (std::max(need, 1u) + uint64_t(llama_kv_vmm_step) - 1) / llama_kv_vmm_step;
    return std::min<uint64_t>(size, steps * llama_kv_vmm_step);
}

constexpr uint32_t llama_kv_vmm_prefix_count(uint32_t first, uint32_t end, uint32_t limit) {
    end = std::min(end, limit);
    return end > first ? end - first : 0;
}
