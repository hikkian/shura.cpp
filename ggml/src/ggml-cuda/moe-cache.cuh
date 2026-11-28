#pragma once

#include "common.cuh"
#define GGML_MOE_CACHE_FN static __device__ __forceinline__
#include "ggml-moe-cache-impl.h"

static __global__ void moe_cache_plan_kernel(
        const int32_t * ids, int32_t * packet, int32_t * state, float * crf, int64_t * times, const float * decay,
        int32_t n_ids, int32_t n_tokens, int32_t n_layers, int32_t layer, int32_t n_expert, int32_t n_slots,
        uint64_t expert_bytes) {
    const int32_t error = ggml_moe_cache_compute_plan(ids, packet, state, crf, times, decay, n_ids, n_tokens, n_layers, layer, n_expert,
            n_slots, expert_bytes);
    if (error != 0) {
        // Disable all FETCH copies. Queued matmuls still need in-range slots until the host checks the error.
        packet[n_ids] = 0;
        for (int32_t i = 0; i < n_ids; ++i) {
            packet[i] = i % n_slots;
        }
    }
}

static __global__ void moe_cache_fetch_kernel(
        const int32_t * plan, const uint64_t * source, uint8_t * bank, int32_t n_ids, size_t slot_bytes) {
    const int32_t i = blockIdx.x;
    if (i >= plan[n_ids]) {
        return;
    }
    const size_t bytes = source[1];
    assert(bytes == slot_bytes);
    const int32_t * fill = plan + n_ids + 1 + 2*i;
    const uint8_t * src = reinterpret_cast<const uint8_t *>((uintptr_t) source[0]) + fill[0]*bytes;
    uint8_t * dst = bank + fill[1]*bytes;
    if (((uintptr_t) src | (uintptr_t) dst | bytes) % sizeof(uint32_t) == 0) {
        for (size_t j = threadIdx.x*sizeof(uint32_t); j < bytes; j += blockDim.x*sizeof(uint32_t)) {
            uint32_t word;
            memcpy(&word, src + j, sizeof(word));
            memcpy(dst + j, &word, sizeof(word));
        }
    } else {
        for (size_t j = threadIdx.x; j < bytes; j += blockDim.x) {
            dst[j] = src[j];
        }
    }
}

static void ggml_cuda_moe_cache_plan(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t n_expert = ggml_get_op_params_i32(dst, 1);
    uint64_t bytes;
    memcpy(&bytes, dst->op_params + 4, sizeof(bytes));
    moe_cache_plan_kernel<<<1, 1, 0, ctx.stream()>>>(
            static_cast<const int32_t *>(dst->src[0]->data), static_cast<int32_t *>(dst->data),
            static_cast<int32_t *>(dst->src[1]->data), static_cast<float *>(dst->src[2]->data),
            static_cast<int64_t *>(dst->src[3]->data), static_cast<const float *>(dst->src[4]->data),
            ggml_nelements(dst->src[0]), dst->src[0]->ne[1], dst->src[2]->ne[0]/n_expert,
            ggml_get_op_params_i32(dst, 0), n_expert, ggml_get_op_params_i32(dst, 2),
            bytes);
}

static void ggml_cuda_moe_cache_fetch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    moe_cache_fetch_kernel<<<ggml_get_op_params_i32(dst, 1), 256, 0, ctx.stream()>>>(
            static_cast<const int32_t *>(dst->src[1]->data), static_cast<const uint64_t *>(dst->src[2]->data),
            static_cast<uint8_t *>(dst->data), ggml_get_op_params_i32(dst, 0), dst->nb[2]);
}
