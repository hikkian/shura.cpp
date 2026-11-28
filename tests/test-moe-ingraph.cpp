#include "../src/llama-moe-cache-lru.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-moe-cache.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <random>

namespace {

constexpr int n_layers = 2;
constexpr int n_expert = 8;
constexpr int n_slots = 8;
constexpr int n_used = 2;
constexpr int n_proj = 2;
constexpr int n_banks = 2;
constexpr int n_keys = n_layers*n_expert;
constexpr int n_state = n_keys + 4*n_slots + 2*GGML_MOE_CACHE_CLASSES + 1;
constexpr size_t error_offset = (n_keys + n_layers + GGML_MOE_CACHE_STATS_SIZE)*sizeof(int64_t);

using mapped_ptr_t = void * (*)(ggml_backend_t, const ggml_tensor *);

template<class T>
void write_tensor(ggml_tensor * tensor, const T & values) {
    ggml_backend_tensor_set(tensor, std::data(values), 0, std::size(values)*sizeof(*std::data(values)));
}

template<class T>
void check_tensor(const ggml_tensor * tensor, const T & expected, size_t offset = 0) {
    using value = typename T::value_type;
    std::vector<value> result(expected.size());
    ggml_backend_tensor_get(tensor, result.data(), offset, result.size()*sizeof(value));
    GGML_ASSERT(memcmp(result.data(), expected.data(), result.size()*sizeof(value)) == 0);
}

struct layer_nodes {
    ggml_tensor * ids;
    ggml_tensor * plan;
    ggml_tensor * product;
    std::array<ggml_tensor *, n_proj> snapshots;
};

void run(ggml_backend_t backend, mapped_ptr_t mapped_ptr) {
    const ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_context_ptr host_ctx(ggml_init({n_layers*n_proj*ggml_tensor_overhead(), nullptr, true}));
    ggml_context_ptr ctx(ggml_init({2*1024*1024, nullptr, true}));
    GGML_ASSERT(host_ctx && ctx);

    auto * state = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_state);
    auto * crf   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_keys);
    auto * times = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, n_keys + n_layers + GGML_MOE_CACHE_STATS_SIZE + 1);
    auto * decay = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, GGML_MOE_CACHE_DECAY_SIZE + GGML_MOE_CACHE_CLASSES);

    std::array<std::array<ggml_tensor *, n_proj>, n_banks> banks;
    std::array<std::array<ggml_tensor *, n_proj>, n_layers> weights;
    std::array<std::array<ggml_tensor *, n_proj>, n_layers> sources;
    std::array<std::vector<float>, n_proj> expected_banks;
    size_t expert_bytes = 0;
    for (int ip = 0; ip < n_proj; ++ip) {
        for (auto & bank : banks) {
            bank[ip] = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 4, ip + 1, n_slots + 1);
        }
        expected_banks[ip].resize(ggml_nelements(banks[0][ip]));
        expert_bytes += banks[0][ip]->nb[2];
        for (int il = 0; il < n_layers; ++il) {
            weights[il][ip] = ggml_new_tensor_3d(host_ctx.get(), GGML_TYPE_F32, 4, ip + 1, n_expert);
            sources[il][ip] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 2);
        }
    }
    constexpr std::array<int, 4> shapes{1, 8, 9, 32};
    constexpr size_t n_graphs = shapes.size()*n_banks;
    std::array<ggml_cgraph *, n_graphs> graphs;
    std::array<std::array<layer_nodes, n_layers>, n_graphs> nodes;
    std::array<ggml_tensor *, n_graphs> inputs;
    for (size_t ib = 0; ib < n_graphs; ++ib) {
        const int n_tokens = shapes[ib % shapes.size()];
        const auto & bank = banks[ib / shapes.size()];
        graphs[ib] = ggml_new_graph_custom(ctx.get(), 64, false);
        inputs[ib] = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 4, 1, n_tokens);
        ggml_tensor * previous = nullptr;
        for (int il = 0; il < n_layers; ++il) {
            auto & layer = nodes[ib][il];
            layer.ids   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tokens);
            layer.plan  = ggml_moe_cache_plan(ctx.get(), layer.ids, state, crf, times, decay, previous,
                    il, n_expert, n_slots, expert_bytes, n_proj);
            auto * slots = ggml_view_2d(ctx.get(), layer.plan, n_used, n_tokens, n_used*sizeof(int32_t), 0);
            for (int ip = 0; ip < n_proj; ++ip) {
                auto * fetch = ggml_moe_cache_fetch(ctx.get(), bank[ip], layer.plan, sources[il][ip]);
                GGML_ASSERT(ggml_backend_supports_op(backend, layer.plan) && ggml_backend_supports_op(backend, fetch));
                if (ip == 0) {
                    layer.product = ggml_mul_mat_id(ctx.get(), fetch, inputs[ib], slots);
                    ggml_build_forward_expand(graphs[ib], layer.product);
                }
                layer.snapshots[ip] = ggml_dup(ctx.get(), fetch);
                ggml_build_forward_expand(graphs[ib], layer.snapshots[ip]);
            }
            if (il + 1 < n_layers) {
                previous = ggml_add(ctx.get(), ggml_sum(ctx.get(), layer.product),
                        ggml_add(ctx.get(), ggml_sum(ctx.get(), layer.snapshots[0]), ggml_sum(ctx.get(), layer.snapshots[1])));
            }
        }
        GGML_ASSERT(nodes[ib][1].plan->src[5] != nullptr);
    }

    const auto host_buft = mapped_ptr ? ggml_backend_dev_host_buffer_type(dev) : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_ptr host_buf(ggml_backend_alloc_ctx_tensors_from_buft(host_ctx.get(), host_buft));
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(host_buf && buf);
    for (int il = 0; il < n_layers; ++il) {
        for (int ip = 0; ip < n_proj; ++ip) {
            auto * w = weights[il][ip];
            auto * data = static_cast<float *>(w->data);
            for (int i = 0; i < ggml_nelements(w); ++i) {
                data[i] = float(1 + 1024*il + 128*ip + i);
            }
            const void * address = mapped_ptr ? mapped_ptr(backend, w) : w->data;
            GGML_ASSERT(address);
            write_tensor(sources[il][ip], std::array<uint64_t, 2>{reinterpret_cast<uintptr_t>(address), w->nb[2]});
        }
    }
    for (size_t ib = 0; ib < n_graphs; ++ib) {
        write_tensor(inputs[ib], std::vector<float>(4*shapes[ib % shapes.size()], 1.0f));
    }
    std::vector<float> decay_table(ggml_nelements(decay));
    ggml_moe_cache_init_decay(decay_table.data());
    write_tensor(decay, decay_table);

    moe_cache_lru reference;
    std::array<std::array<int32_t, n_expert>, n_layers> slot_maps;
    std::array<uint64_t, GGML_MOE_CACHE_STATS_SIZE> stats{};
    auto state_from_ref = [&]() {
        std::vector<int32_t> packed;
        auto append = [&](const auto & values) {
            packed.insert(packed.end(), std::begin(values), std::end(values));
        };
        for (const auto & map : slot_maps) {
            append(map);
        }
        append(reference.key_of);
        append(reference.prev);
        append(reference.next);
        append(reference.list_of);
        append(reference.head);
        append(reference.tail);
        packed.push_back(reference.n_filled);
        return packed;
    };
    auto time_from_ref = [&]() {
        auto packed = reference.last_use;
        packed.insert(packed.end(), reference.clock.begin(), reference.clock.end());
        return packed;
    };
    auto fill_bank = [&](int il, int e, int s) {
        for (int ip = 0; ip < n_proj; ++ip) {
            const auto * w = weights[il][ip];
            const size_t count = w->nb[2]/sizeof(float);
            const auto * source = static_cast<const float *>(w->data);
            std::copy_n(source + e*count, count, expected_banks[ip].begin() + s*count);
        }
    };
    auto reset = [&](bool tie) {
        reference.init(n_layers, n_expert, n_slots);
        for (int il = 0; il < n_layers; ++il) {
            slot_maps[il].fill(n_slots);
            reference.slot_map[il] = slot_maps[il].data();
        }
        for (auto & bank : expected_banks) {
            std::fill(bank.begin(), bank.end(), -1.0f);
        }
        if (tie) {
            reference.clock = {20000, 20};
            reference.crf[reference.make_key(0, 7)] = 128.0f;
            reference.last_use[reference.make_key(0, 7)] = 0;
            for (int s = 0; s < n_slots; ++s) {
                const int il = s == 0 || s == 2 ? 0 : 1;
                const int e  = il == 0 ? s/2 : (s == 1 ? 0 : s - 2);
                const int key = reference.make_key(il, e);
                reference.key_of[s] = key;
                slot_maps[il][e] = s;
                reference.crf[key] = s == 1 ? 2.0f : 1.0f;
                reference.last_use[key] = il == 0 ? reference.clock[0] - 5 : (s == 1 ? 10 : 19);
                reference.move(s, reference.class_of(key));
                fill_bank(il, e, s);
            }
            reference.n_filled = n_slots;
        }
        write_tensor(state, state_from_ref());
        write_tensor(crf, reference.crf);
        write_tensor(times, time_from_ref());
        ggml_backend_tensor_set(times, stats.data(), (n_keys + n_layers)*sizeof(int64_t), sizeof(stats));
        const int64_t no_error = 0;
        ggml_backend_tensor_set(times, &no_error, error_offset, sizeof(no_error));
        for (int ip = 0; ip < n_proj; ++ip) {
            write_tensor(banks[0][ip], expected_banks[ip]);
        }
    };
    reset(false);

    std::mt19937 rng(12345);
    std::vector<moe_cache_lru::fill> fills, cpu;
    std::array<std::vector<float>, n_proj> retired_banks;
    for (int step = 0; step < 200; ++step) {
        const size_t pool = step < 100 ? 0 : 1;
        if (step == 100) {
            retired_banks = expected_banks;
            for (int ip = 0; ip < n_proj; ++ip) {
                GGML_ASSERT(banks[1][ip]->data != banks[0][ip]->data);
                write_tensor(banks[1][ip], expected_banks[ip]);
            }
        }
        if (step == 1) {
            reset(true);
        }
        const size_t batch = step < 2 ? 0 : step % shapes.size();
        const size_t ib = pool*shapes.size() + batch;
        const int n_tokens = shapes[batch];
        std::array<std::vector<int32_t>, n_layers> ids;
        for (int il = 0; il < n_layers; ++il) {
            ids[il].resize(n_tokens*n_used);
            for (size_t i = 0; i < ids[il].size(); ++i) {
                const int32_t a = step % 17 == 0 ? i % n_expert : rng() % n_expert;
                ids[il][i] = i >= n_used && i % 5 == 0 ? ids[il][i - n_used] : a;
            }
            if (step == 1 && il == 0) {
                ids[il] = {7, 1}; // Both candidates score 5. The later hit in slot 2 must be pinned.
            }
            write_tensor(nodes[ib][il].ids, ids[il]);
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend, graphs[ib]) == GGML_STATUS_SUCCESS);
        for (int il = 0; il < n_layers; ++il) {
            size_t hits = 0;
            GGML_ASSERT(reference.plan(il, ids[il].data(), ids[il].size(), n_tokens, n_used, 0,
                    [](size_t) { return size_t{0}; }, fills, cpu, hits));
            if (step == 1 && il == 0) {
                GGML_ASSERT(fills.size() == 1 && fills[0].slot == 0 && slot_maps[0][1] == 2);
            }
            auto & layer = nodes[ib][il];
            std::vector<int32_t> packet;
            std::vector<float> products;
            for (int32_t e : ids[il]) {
                packet.push_back(slot_maps[il][e]);
                const auto * values = static_cast<const float *>(weights[il][0]->data) + e*4;
                products.push_back(values[0] + values[1] + values[2] + values[3]);
            }
            packet.push_back((int32_t) fills.size());
            for (const auto & fill : fills) {
                packet.push_back(fill.expert);
                packet.push_back(fill.slot);
                fill_bank(il, fill.expert, fill.slot);
            }
            const int offset = n_tokens <= 8 ? 0 : 4;
            stats[offset]     += hits;
            stats[offset + 1] += fills.size();
            stats[offset + 3] += fills.size()*expert_bytes;
            check_tensor(layer.plan, packet);
            check_tensor(layer.product, products);
            for (int ip = 0; ip < n_proj; ++ip) {
                check_tensor(layer.snapshots[ip], expected_banks[ip]);
            }
        }
        for (int ip = 0; ip < n_proj; ++ip) {
            check_tensor(banks[pool][ip], expected_banks[ip]);
            if (pool != 0) {
                check_tensor(banks[0][ip], retired_banks[ip]);
            }
        }
        check_tensor(state, state_from_ref());
        check_tensor(crf, reference.crf);
        check_tensor(times, time_from_ref());
        check_tensor(times, stats, (n_keys + n_layers)*sizeof(int64_t));
        check_tensor(times, std::array<int64_t, 1>{0}, error_offset);
    }

    if (mapped_ptr) {
        for (const int32_t invalid : {-1, n_expert}) {
            reset(false);
            write_tensor(nodes[0][0].ids, std::array<int32_t, n_used>{0, invalid});
            write_tensor(nodes[0][1].ids, std::array<int32_t, n_used>{1, 2});
            GGML_ASSERT(ggml_backend_graph_compute(backend, graphs[0]) == GGML_STATUS_SUCCESS);
            check_tensor(times, std::array<int64_t, 1>{GGML_MOE_CACHE_ERROR_BAD_EXPERT}, error_offset);
            check_tensor(state, state_from_ref());
            check_tensor(crf, reference.crf);
            check_tensor(times, time_from_ref());
            for (int ip = 0; ip < n_proj; ++ip) {
                check_tensor(banks[0][ip], expected_banks[ip]);
            }
        }

        reset(false);
        auto blocked = state_from_ref();
        const size_t head = n_keys + 4*n_slots;
        // Leave one reachable slot, so the second miss fails after the first fill was added to the packet.
        blocked[n_keys + 2*n_slots] = -1; // next[0]
        blocked[head + GGML_MOE_CACHE_CLASSES] = 0; // tail[0]
        write_tensor(state, blocked);
        write_tensor(nodes[0][0].ids, std::array<int32_t, n_used>{0, 1});
        GGML_ASSERT(ggml_backend_graph_compute(backend, graphs[0]) == GGML_STATUS_SUCCESS);
        check_tensor(times, std::array<int64_t, 1>{GGML_MOE_CACHE_ERROR_NO_VICTIM}, error_offset);
        for (int il = 0; il < n_layers; ++il) {
            check_tensor(nodes[0][il].plan, std::array<int32_t, n_used + 1>{0, 1, 0});
        }
        blocked[0] = 0; // slots[0]
        blocked[n_keys] = 0; // key_of[0]
        blocked.back() = 1; // filled
        check_tensor(state, blocked);
        for (int ip = 0; ip < n_proj; ++ip) {
            check_tensor(banks[0][ip], expected_banks[ip]);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(cpu);
    run(cpu.get(), nullptr);
    if (argc == 2 && strcmp(argv[1], "--gpu") == 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            auto * reg = ggml_backend_dev_backend_reg(dev);
            auto mapped_ptr = reg ? reinterpret_cast<mapped_ptr_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_cache_mapped_ptr")) : nullptr;
            if (mapped_ptr) {
                ggml_backend_ptr gpu(ggml_backend_dev_init(dev, nullptr));
                GGML_ASSERT(gpu);
                run(gpu.get(), mapped_ptr);
                return 0;
            }
        }
        std::fprintf(stderr, "No HIP/CUDA backend for --gpu\n");
        return 1;
    }
    return 0;
}
