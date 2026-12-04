#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void upload_kv(ggml_tensor * tensor, const std::vector<float> & data) {
    if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> packed(data.size());
        ggml_fp32_to_fp16_row(data.data(), packed.data(), data.size());
        ggml_backend_tensor_set(tensor, packed.data(), 0, ggml_nbytes(tensor));
    } else {
        std::vector<uint8_t> packed(ggml_nbytes(tensor));
        ggml_quantize_chunk(tensor->type, data.data(), packed.data(), 0, ggml_nrows(tensor), tensor->ne[0], nullptr);
        ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
    }
}

static int test_case(ggml_backend_t backend, ggml_type type, int head, int batch, bool holes, bool pair_aligned = false) {
    constexpr int n_kv_heads = 2;
    constexpr int n_q_heads = 8*n_kv_heads;
    const int rows = batch == 16 ? 512 : 1024;
    const int prefix = rows - batch;
    const int cut = prefix + batch/2 + !pair_aligned;
    const int compared = cut - prefix;
    const auto hole = [holes](int key) { return holes && (key % 8 == 1 || key % 8 == 2); };

    ggml_context_ptr ctx(ggml_init({ 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
    ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, head, batch, n_q_heads, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), type, head, rows, n_kv_heads, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), type, head, rows, n_kv_heads, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, rows, batch);
    ggml_tensor * out = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, 1.0f/std::sqrt(float(head)), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);

    const char * mask_name = pair_aligned ? "causal complete pairs" : (holes ? "causal+holes" : "causal");
    std::printf("head=%d batch=%d KV=%d %s %s: ", head, batch, rows, ggml_type_name(type), mask_name);
    if (!ggml_backend_supports_op(backend, out)) {
        std::puts("unsupported");
        return 2;
    }
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        std::puts("allocation failed");
        return 2;
    }

    std::vector<ggml_fp16_t> mask_data(ggml_nelements(mask));
    const ggml_fp16_t closed = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < batch; ++i) {
        const int end = prefix + i + 1;
        const int visible = pair_aligned ? end - end % 2 : end;
        for (int j = 0; j < rows; ++j) {
            mask_data[i*rows + j] = j >= visible || hole(j) ? closed : ggml_fp32_to_fp16(0.0f);
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    std::vector<float> q_data(ggml_nelements(q));
    std::vector<float> k_data(ggml_nelements(k));
    for (float & value : q_data) {
        value = 2.0f*sample(rng);
    }
    for (float & value : k_data) {
        value = sample(rng);
    }
    ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
    upload_kv(k, k_data);

    std::vector<float> v_data(ggml_nelements(v));
    for (int h = 0; h < n_kv_heads; ++h) {
        for (int j = 0; j < rows; ++j) {
            for (int d = 0; d < head; ++d) {
                v_data[(h*rows + j)*head + d] = j >= cut || hole(j) ? 0.0f : sample(rng);
            }
        }
    }
    upload_kv(v, v_data);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::puts("reference compute failed");
        return 2;
    }
    const size_t count = size_t(compared)*head*n_q_heads;
    std::vector<float> ref(count), changed(count);
    ggml_backend_tensor_get(out, ref.data(), 0, count*sizeof(float));

    for (int h = 0; h < n_kv_heads; ++h) {
        for (int j = 0; j < rows; ++j) {
            if (j >= cut || hole(j)) {
                for (int d = 0; d < head; ++d) {
                    v_data[(h*rows + j)*head + d] = 16.0f*sample(rng);
                }
            }
        }
    }
    upload_kv(v, v_data);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::puts("changed-V compute failed");
        return 2;
    }
    ggml_backend_tensor_get(out, changed.data(), 0, count*sizeof(float));

    size_t different = 0;
    size_t nonfinite = 0;
    constexpr int rows_per_range = 8;
    std::vector<size_t> nonfinite_by_range((compared + rows_per_range - 1)/rows_per_range);
    size_t first_differences[5];
    for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&ref[i], &changed[i], sizeof(float)) != 0) {
            if (different < 5) {
                first_differences[different] = i;
            }
            ++different;
        }
        if (!std::isfinite(ref[i]) || !std::isfinite(changed[i])) {
            ++nonfinite;
            ++nonfinite_by_range[i/(head*n_q_heads*rows_per_range)];
        }
    }
    const bool failed = different || nonfinite;
    std::printf("%s (%zu/%zu differ, %zu non-finite)\n", failed ? "FAIL" : "bitwise identical", different, count, nonfinite);
    if (failed) {
        std::puts("  First differences (head, query row, dim, ref, got):");
        for (size_t i = 0; i < different && i < 5; ++i) {
            const size_t index = first_differences[i];
            std::printf("    (%zu, %zu, %zu, %a, %a)\n", index/head % n_q_heads, index/(head*n_q_heads), index % head,
                    double(ref[index]), double(changed[index]));
        }
        std::puts("  Non-finite values by query row range:");
        for (size_t range = 0; range < nonfinite_by_range.size(); ++range) {
            const int begin = int(range)*rows_per_range;
            const int end = begin + rows_per_range < compared ? begin + rows_per_range : compared;
            std::printf("    [%d, %d) %zu\n", begin, end, nonfinite_by_range[range]);
        }
    }
    return failed;
}

int main(int argc, char ** argv) {
    const bool cpu = argc > 1 && std::strcmp(argv[1], "cpu") == 0;
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_type(cpu ? GGML_BACKEND_DEVICE_TYPE_CPU : GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    if (!backend) {
        std::fprintf(stderr, "%s backend unavailable\n", cpu ? "CPU" : "GPU");
        return 2;
    }
    int status = 0;
    for (const int head : { 256, 128 }) {
        for (const int batch : { 16, 512 }) {
            for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q5_0 }) {
                for (const bool holes : { false, true }) {
                    const int result = test_case(backend.get(), type, head, batch, holes);
                    if (result != 0 && status != 1) {
                        status = result;
                    }
                }
            }
        }
    }
    const int result = test_case(backend.get(), GGML_TYPE_F16, 128, 16, false, true);
    if (result != 0 && status != 1) {
        status = result;
    }
    return status;
}
