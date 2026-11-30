#include "../src/llama-kv-vmm.h"

#include <cassert>
#include <vector>

static void test_vram_floor() {
    static_assert(llama_kv_vmm_deficit(1792, 3000, 5000) == 0);
    static_assert(llama_kv_vmm_deficit(1792, 3000, 4792) == 0);
    static_assert(llama_kv_vmm_deficit(1792, 3000, 4000) == 792);
    static_assert(llama_kv_vmm_deficit(1792, 100, 1500) == 392);
    static_assert(llama_kv_vmm_deficit(1792, 100, 0) == 1892);
    static_assert(llama_kv_vmm_deficit(1792, 0, 0) == 0);
    static_assert(llama_kv_vmm_deficit(1792, 100, llama_kv_vmm_unknown_free) == 0);
    static_assert(llama_kv_vmm_deficit(llama_kv_vmm_unknown_free, 100, 0) == llama_kv_vmm_unknown_free);

    enum event { READ, RECLAIM, MAP };
    std::vector<event> events;
    std::vector<size_t> requested;
    size_t free = 4000;
    size_t cache = 4054;
    size_t desktop = 200;
    const auto read = [&] {
        events.push_back(READ);
        return free;
    };
    const auto reclaim = [&](size_t need) {
        events.push_back(RECLAIM);
        requested.push_back(need);
        const size_t released = std::min(cache, need);
        cache -= released;
        // The first release is partly taken by the desktop while the driver returns the bank.
        free += released - std::min(released, desktop);
        desktop = 0;
        return released > 0;
    };
    const auto map = [&] {
        events.push_back(MAP);
        return free >= 3000;
    };
    assert(llama_kv_vmm_map(1792, 3000, read, reclaim, map));
    assert((events == std::vector<event>{ READ, RECLAIM, READ, RECLAIM, READ, MAP }));
    assert((requested == std::vector<size_t>{ 792, 200 }));
    assert(free - 3000 == 1792);

    events.clear();
    assert(llama_kv_vmm_map(1792, 3000, read, reclaim, map));
    assert((events == std::vector<event>{ READ, MAP }));

    events.clear();
    requested.clear();
    cache = 0;
    free = 2000;
    assert(!llama_kv_vmm_map(1792, 3000, read, reclaim, map));
    assert((events == std::vector<event>{ READ, RECLAIM, MAP }));
    assert((requested == std::vector<size_t>{ 2792 }));

    events.clear();
    free = 4000;
    assert(llama_kv_vmm_map(1792, 3000, read, reclaim, map));
    assert((events == std::vector<event>{ READ, RECLAIM, MAP }));

    events.clear();
    assert(llama_kv_vmm_map(0, 3000, read, reclaim, map));
    assert((events == std::vector<event>{ MAP }));

    events.clear();
    int samples = 0;
    assert(llama_kv_vmm_map(1792, 3000, [&] {
        events.push_back(READ);
        // The next sample still counts the old bank despite the resize returning.
        return ++samples < 3 ? size_t(4500) : size_t(4792);
    }, [&](size_t need) {
        events.push_back(RECLAIM);
        assert(need == 292);
        return true;
    }, [&] {
        events.push_back(MAP);
        return samples == 3;
    }));
    assert((events == std::vector<event>{ READ, RECLAIM, READ, RECLAIM, READ, MAP }));
}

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

    test_vram_floor();
}
