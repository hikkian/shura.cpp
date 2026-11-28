#pragma once

#include "ggml-moe-cache.h"

#include <assert.h>

#ifndef GGML_MOE_CACHE_FN
#define GGML_MOE_CACHE_FN static inline
#endif

GGML_MOE_CACHE_FN void ggml_moe_cache_move(
        int32_t s, int32_t c, int32_t * prev, int32_t * next, int32_t * list, int32_t * head, int32_t * tail) {
    const int32_t from = list[s];
    if (from == c && s == tail[from]) {
        return;
    }
    if (prev[s] >= 0) {
        next[prev[s]] = next[s];
    } else {
        head[from] = next[s];
    }
    if (next[s] >= 0) {
        prev[next[s]] = prev[s];
    } else {
        tail[from] = prev[s];
    }
    prev[s] = tail[c];
    next[s] = -1;
    if (tail[c] >= 0) {
        next[tail[c]] = s;
    } else {
        head[c] = s;
    }
    tail[c] = s;
    list[s] = c;
}

GGML_MOE_CACHE_FN int32_t ggml_moe_cache_class(float crf, const float * threshold) {
    int32_t c = 0;
    while (c + 1 < GGML_MOE_CACHE_CLASSES && crf >= threshold[c + 1]) {
        ++c;
    }
    return c;
}

GGML_MOE_CACHE_FN int32_t ggml_moe_cache_compute_plan(
        const int32_t * ids, int32_t * packet, int32_t * state, float * crf, int64_t * times, const float * decay,
        int32_t n_ids, int32_t n_tokens, int32_t n_layers, int32_t il, int32_t n_expert, int32_t n_slots,
        uint64_t expert_bytes) {
    const int32_t n_keys = n_layers*n_expert;
    int32_t * slots = state + il*n_expert;
    int32_t * key_of = state + n_keys;
    int32_t * prev = key_of + n_slots;
    int32_t * next = prev + n_slots;
    int32_t * list = next + n_slots;
    int32_t * head = list + n_slots;
    int32_t * tail = head + GGML_MOE_CACHE_CLASSES;
    int32_t * filled = tail + GGML_MOE_CACHE_CLASSES;
    int64_t * last_use = times;
    int64_t * clock = times + n_keys;
    uint64_t * stats = (uint64_t *) (clock + n_layers);
    int64_t * error = clock + n_layers + GGML_MOE_CACHE_STATS_SIZE;
    if (*error != 0) {
        return (int32_t) (uint32_t) *error;
    }
    for (int32_t i = 0; i < n_ids; ++i) {
        if (ids[i] < 0 || ids[i] >= n_expert) {
            *error = ((int64_t) il << 32) | GGML_MOE_CACHE_ERROR_BAD_EXPERT;
            return GGML_MOE_CACHE_ERROR_BAD_EXPERT;
        }
    }
    stats += n_tokens <= 8 ? 0 : GGML_MOE_CACHE_STATS_SIZE/2;
    const int64_t now = clock[il];
    const float * threshold = decay + GGML_MOE_CACHE_DECAY_SIZE;

    int32_t n_hit = 0;
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        const int32_t key = il*n_expert + e;
        // Mark all selected keys before choosing a victim. The clock advances after every plan.
        if (last_use[key] == now) {
            continue;
        }
        const int64_t age = now - last_use[key];
        assert(age >= 0);
        const float factor = age < GGML_MOE_CACHE_DECAY_SIZE ? decay[age] : 0.0f;
        const volatile float decayed = crf[key]*factor;
        crf[key] = decayed + 1.0f;
        last_use[key] = now;
        if (slots[e] < n_slots) {
            ggml_moe_cache_move(slots[e], ggml_moe_cache_class(crf[key], threshold), prev, next, list, head, tail);
            ++n_hit;
        }
    }

    int32_t n_fill = 0;
    for (int32_t e = 0; e < n_expert; ++e) {
        const int32_t key = il*n_expert + e;
        if (last_use[key] != now || slots[e] < n_slots) {
            continue;
        }
        int32_t victim = -1;
        double best = -1.0;
        for (int32_t c = 0; c < GGML_MOE_CACHE_CLASSES; ++c) {
            int32_t s = head[c];
            while (s >= 0) {
                const int32_t owner = key_of[s];
                if (owner < 0 || owner/n_expert != il || last_use[owner] != now) {
                    break;
                }
                s = next[s];
            }
            if (s < 0) {
                continue;
            }
            const int32_t owner = key_of[s];
            if (owner < 0) {
                victim = s;
                break;
            }
            const double score = (double) (clock[owner/n_expert] - last_use[owner]) * (1.0/(1 << c));
            if (score > best) {
                best = score;
                victim = s;
            }
        }
        if (victim < 0) {
            *error = ((int64_t) il << 32) | GGML_MOE_CACHE_ERROR_NO_VICTIM;
            return GGML_MOE_CACHE_ERROR_NO_VICTIM;
        }
        if (key_of[victim] >= 0) {
            state[key_of[victim]] = n_slots;
        } else {
            ++*filled;
        }
        key_of[victim] = key;
        slots[e] = victim;
        ggml_moe_cache_move(victim, ggml_moe_cache_class(crf[key], threshold), prev, next, list, head, tail);
        packet[n_ids + 1 + 2*n_fill] = e;
        packet[n_ids + 2 + 2*n_fill] = victim;
        ++n_fill;
    }
    for (int32_t i = 0; i < n_ids; ++i) {
        packet[i] = slots[ids[i]];
    }
    packet[n_ids] = n_fill;
    clock[il] += n_tokens;
    stats[0] += n_hit;
    stats[1] += n_fill;
    stats[3] += n_fill*expert_bytes;
    return 0;
}

#undef GGML_MOE_CACHE_FN
