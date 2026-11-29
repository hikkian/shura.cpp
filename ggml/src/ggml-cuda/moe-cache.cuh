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

// One expert is copied by MOE_CACHE_FETCH_BLOCKS blocks with 16-byte accesses: reading pinned host memory is bound by the
// number of requests in flight (RX 7800 XT, one expert of 3.5 MiB: one block with 4-byte accesses 1.2 GiB/s, this 23 GiB/s).
#define MOE_CACHE_FETCH_BLOCKS 16

static __global__ void moe_cache_fetch_kernel(
        const int32_t * plan, const uint64_t * source, uint8_t * bank, int32_t n_ids, size_t slot_bytes) {
    const int32_t i    = blockIdx.x / MOE_CACHE_FETCH_BLOCKS;
    const int32_t part = blockIdx.x % MOE_CACHE_FETCH_BLOCKS;
    if (i >= plan[n_ids]) {
        return;
    }
    const size_t bytes = source[1];
    assert(bytes == slot_bytes);
    const int32_t * fill = plan + n_ids + 1 + 2*i;
    const uint8_t * src = reinterpret_cast<const uint8_t *>((uintptr_t) source[0]) + fill[0]*bytes;
    uint8_t * dst = bank + fill[1]*bytes;

    const size_t n_vec = bytes / sizeof(uint4);
    const size_t chunk = (n_vec + MOE_CACHE_FETCH_BLOCKS - 1) / MOE_CACHE_FETCH_BLOCKS;
    const size_t end   = min(n_vec, (part + 1)*chunk);
    for (size_t j = part*chunk + threadIdx.x; j < end; j += blockDim.x) {
        // the expert size need not be a multiple of 16, so neither address is assumed to be aligned
        uint4 v;
        __builtin_memcpy(&v, src + j*sizeof(uint4), sizeof(v));
        __builtin_memcpy(dst + j*sizeof(uint4), &v, sizeof(v));
    }
    if (part == 0) {
        for (size_t j = n_vec*sizeof(uint4) + threadIdx.x; j < bytes; j += blockDim.x) {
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
    moe_cache_fetch_kernel<<<ggml_get_op_params_i32(dst, 1)*MOE_CACHE_FETCH_BLOCKS, 256, 0, ctx.stream()>>>(
            static_cast<const int32_t *>(dst->src[1]->data), static_cast<const uint64_t *>(dst->src[2]->data),
            static_cast<uint8_t *>(dst->data), ggml_get_op_params_i32(dst, 0), dst->nb[2]);
}
