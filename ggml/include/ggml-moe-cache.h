#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    GGML_MOE_CACHE_CLASSES = 8,
    GGML_MOE_CACHE_HALF_LIFE = 128,
    GGML_MOE_CACHE_DECAY_SIZE = 150*GGML_MOE_CACHE_HALF_LIFE,
    GGML_MOE_CACHE_STATS_SIZE = 8,
    GGML_MOE_CACHE_ERROR_BAD_EXPERT = 1,
    GGML_MOE_CACHE_ERROR_NO_VICTIM  = 2,
};

// State layout: slots by key, four arrays by slot (key, prev, next, class), heads, tails, filled.
// Times: last use by key, clocks by layer, (hits, misses, CPU misses, bytes) for each batch size class, then a sticky error word (layer in the high 32 bits, error in the low 32 bits).
// Schedule all n_fetch projections on the same backend as PLAN before reading the banks.
GGML_API struct ggml_tensor * ggml_moe_cache_plan(
        struct ggml_context * ctx,
        struct ggml_tensor * ids,
        struct ggml_tensor * state,
        struct ggml_tensor * crf,
        struct ggml_tensor * times,
        struct ggml_tensor * decay,
        struct ggml_tensor * previous_read,
        int32_t layer,
        int32_t n_expert,
        int32_t n_slots,
        size_t expert_bytes,
        int32_t n_fetch);

// Packet: one slot per input ID, then fill count and sorted (expert, slot) pairs.
// Source descriptor: I64 [mapped address, bytes per expert]. The result aliases bank.
GGML_API struct ggml_tensor * ggml_moe_cache_fetch(
        struct ggml_context * ctx,
        struct ggml_tensor * bank,
        struct ggml_tensor * plan,
        struct ggml_tensor * source);

// Uses the CPU ClassLRU's exp2f and log2f to build the device lookup table and class thresholds.
GGML_API void ggml_moe_cache_init_decay(float * table);

#ifdef __cplusplus
}
#endif
