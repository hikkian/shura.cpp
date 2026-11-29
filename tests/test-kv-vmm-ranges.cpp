#include "../src/llama-kv-vmm.h"

int main() {
    constexpr uint32_t size = 300032;
    constexpr uint32_t first = llama_kv_vmm_prefix_size(size, 1);
    static_assert(first == 8192);
    static_assert(llama_kv_vmm_prefix_count(9000, 12000, first) == 0);
    static_assert(llama_kv_vmm_prefix_count(8191, 12000, first) == 1);
    static_assert(llama_kv_vmm_prefix_count(UINT32_MAX, 0, first) == 0);

    static_assert(llama_kv_vmm_prefix_size(size, first) == first);
    static_assert(llama_kv_vmm_prefix_size(size, first + 1) == 16384);
    static_assert(llama_kv_vmm_prefix_size(size, 122041) == 122880);
    static_assert(llama_kv_vmm_prefix_size(size, size) == size);
    static_assert(llama_kv_vmm_prefix_size(UINT32_MAX, UINT32_MAX) == UINT32_MAX);

    constexpr uint32_t before_shrink = llama_kv_vmm_prefix_size(size, 40000);
    constexpr uint32_t after_shrink  = llama_kv_vmm_prefix_size(size, 10000);
    constexpr uint32_t after_growth  = llama_kv_vmm_prefix_size(size, 41000);
    static_assert(llama_kv_vmm_prefix_count(after_shrink, after_growth, before_shrink) == 24576);
    static_assert(llama_kv_vmm_prefix_count(after_shrink, after_shrink, before_shrink) == 0);
}
