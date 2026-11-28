#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "llama-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
static constexpr size_t cache_offset = sizeof(uint32_t) + sizeof(llama_seq_id);
static constexpr size_t version_offset = cache_offset + sizeof(uint32_t);

static void set_keep_cells(bool keep) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s("SHURA_CKPT_KEEP_CELLS", keep ? "1" : "") == 0);
#else
    if (keep) {
        GGML_ASSERT(setenv("SHURA_CKPT_KEEP_CELLS", "1", 1) == 0);
    } else {
        GGML_ASSERT(unsetenv("SHURA_CKPT_KEEP_CELLS") == 0);
    }
#endif
}

static llama_context_ptr make_context(llama_model * model) {
    auto params = llama_context_default_params();
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.offload_kqv = false;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    GGML_ASSERT(ctx);
    return ctx;
}

static void decode(llama_context * ctx, llama_pos pos, int32_t count, int32_t n_vocab) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    GGML_ASSERT(batch);
    for (int32_t i = 0; i < count; ++i) {
        const llama_token token = ((pos + i) * 17 + 3) % n_vocab;
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, token);
        GGML_ASSERT(idx >= 0);
        const llama_pos positions[] = { pos + i, pos + i, pos + i, 0 };
        llama_batch_ext_set_pos(batch.get(), idx, positions);
        llama_batch_ext_set_output_logits(batch.get(), idx, i == count - 1);
    }
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
}

static std::vector<uint8_t> save(llama_context * ctx) {
    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx, 0, flags));
    GGML_ASSERT(state.size() >= cache_offset + sizeof(uint32_t));
    GGML_ASSERT(llama_state_seq_get_data_ext(ctx, state.data(), state.size(), 0, flags) == state.size());
    return state;
}

static uint32_t state_word(const std::vector<uint8_t> & state, size_t offset) {
    uint32_t word;
    GGML_ASSERT(state.size() >= offset + sizeof(word));
    std::memcpy(&word, state.data() + offset, sizeof(word));
    return word;
}

static void test_round_trip(llama_model * model, bool keep) {
    auto reference = make_context(model);
    auto restored = make_context(model);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t n_swa = llama_model_n_swa(model);
    GGML_ASSERT(n_swa > 1);

    // Exercise saved cells outside the window in the indexed case.
    const int32_t prefix = keep ? n_swa + 16 : n_swa / 2;
    decode(reference.get(), 0, prefix, n_vocab);
    decode(restored.get(), 0, prefix, n_vocab);

    set_keep_cells(keep);
    const auto state = save(restored.get());
    GGML_ASSERT(state_word(state, cache_offset) == (keep ? 0x4c4c4543 : 1));
    if (keep) {
        GGML_ASSERT(state_word(state, version_offset) == 1);
        GGML_ASSERT(state_word(state, version_offset + sizeof(uint32_t)) == 1);
    }
    const size_t count_offset = keep ? version_offset + 2 * sizeof(uint32_t) : version_offset;
    GGML_ASSERT(state_word(state, count_offset) == uint32_t(prefix));

    set_keep_cells(!keep);
    GGML_ASSERT(llama_state_seq_set_data_ext(restored.get(), state.data(), state.size(), 0, flags) == state.size());

    for (llama_pos pos = prefix; pos < prefix + 8; ++pos) {
        decode(reference.get(), pos, 1, n_vocab);
        decode(restored.get(), pos, 1, n_vocab);
        const float * expected = llama_get_logits_ith(reference.get(), -1);
        const float * actual = llama_get_logits_ith(restored.get(), -1);
        GGML_ASSERT(expected && actual && std::isfinite(expected[0]));
        GGML_ASSERT(std::memcmp(expected, actual, n_vocab * sizeof(float)) == 0);
    }
}

static void test_invalid_state(llama_model * model) {
    auto ctx = make_context(model);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    decode(ctx.get(), 0, llama_model_n_swa(model) + 16, n_vocab);

    set_keep_cells(true);
    const auto state = save(ctx.get());
    auto unknown_version = state;
    const uint32_t version = 2;
    std::memcpy(unknown_version.data() + version_offset, &version, sizeof(version));

    set_keep_cells(false);
    GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), unknown_version.data(), unknown_version.size(), 0, flags) == 0);
    GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), state.data(), version_offset + 1, 0, flags) == 0);
    set_keep_cells(true);
    GGML_ASSERT(save(ctx.get()) == state);

    // Halfway through this model's partial state is still inside the SWA tensor data.
    set_keep_cells(false);
    GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), state.data(), state.size() / 2, 0, flags) == 0);
    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == -1);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s inkling2-moe.gguf\n", argv[0]);
        return 1;
    }

    ggml_backend_load_all();
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    params.devices = devices;
    params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    GGML_ASSERT(model);

    test_round_trip(model.get(), true);
    test_round_trip(model.get(), false);
    test_invalid_state(model.get());
    return 0;
}
