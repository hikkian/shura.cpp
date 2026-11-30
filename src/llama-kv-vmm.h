#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

constexpr uint32_t llama_kv_vmm_step = 8192;

constexpr uint32_t llama_kv_vmm_prefix_size(uint32_t size, uint32_t need) {
    const uint64_t steps = (std::max(need, 1u) + uint64_t(llama_kv_vmm_step) - 1) / llama_kv_vmm_step;
    return std::min<uint64_t>(size, steps * llama_kv_vmm_step);
}

constexpr uint32_t llama_kv_vmm_prefix_count(uint32_t first, uint32_t end, uint32_t limit) {
    end = std::min(end, limit);
    return end > first ? end - first : 0;
}

constexpr size_t llama_kv_vmm_unknown_free = std::numeric_limits<size_t>::max();

bool llama_kv_vmm_floor_active();
bool llama_kv_vmm_cache_fits(size_t bytes);

constexpr size_t llama_kv_vmm_deficit(size_t floor, size_t step, size_t free) {
    if (floor == 0 || step == 0 || free == llama_kv_vmm_unknown_free) {
        return 0;
    }
    if (free >= floor) {
        return step - std::min(step, free - floor);
    }
    const size_t missing = floor - free;
    return missing + std::min(step, std::numeric_limits<size_t>::max() - missing);
}

template<class ReadFree, class Reclaim, class Map>
bool llama_kv_vmm_map(size_t floor, size_t step, ReadFree read_free, Reclaim reclaim, Map map) {
    if (floor > 0 && step > 0) {
        // Reclaim waits for delayed releases. Only the next card sample counts as free.
        for (size_t need = llama_kv_vmm_deficit(floor, step, read_free()); need > 0;
                need = llama_kv_vmm_deficit(floor, step, read_free())) {
            if (!reclaim(need)) {
                break;
            }
        }
    }
    return map();
}
