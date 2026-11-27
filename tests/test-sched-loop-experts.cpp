// SHURA (SCHED1): a host expert weight read by several offloaded MUL_MAT_ID nodes (the passes of looped layers) must hold, at each
// node, the experts that the ids of that node select. The copy callback, like llama_context::sched_copy_experts, uploads only the
// experts selected by the first node of the split; here it first fills the whole copy with NaN so that an expert it did not upload
// cannot be right by accident. Two expert stacks A and B are read in the order A B A B A B with different experts in every pass, and the
// graph is computed repeatedly with other ids. A last node reads the whole stack A with another op (it must see every expert).
// Modes: callback "used" / none (full copy) / "refuses" (returns false, full copy), one and several pipeline copies, the expert
// prefetch of the scheduler off and on (GGML_SCHED_PREFETCH_EXPERTS=3 and 5). The graph is computed six times: a backend that
// captures graphs replays them from the third compute on, and with 5 slots and 6 expert reads per graph a slot assignment that
// changed between computes would make a replay read a slot that holds the other stack.
// F32 and F16 weights: on RDNA3 the F32 MUL_MAT_ID of more than 8 tokens synchronizes the stream (no captured graph), the F16
// one runs the matrix kernel and is captured and replayed.
// Every output is compared with the product computed in double. Prints the size of the GPU compute buffer. Skips without a GPU.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <vector>

static const int64_t K = 256, M = 256, N_EXPERT = 48, N_USED = 4;
static const int N_STACK = 2, N_PASS = 3;

static bool copy_refuse(ggml_backend_t, const ggml_tensor *, ggml_tensor *, ggml_cgraph *, void * user_data) {
    ++*(int *) user_data;
    return false;
}

static bool copy_used(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    if (ggml_graph_n_nodes(graph) == 0) { return false; }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) { return false; }
    const ggml_tensor * ids = node->src[2];
    std::vector<int32_t> v(ggml_nelements(ids));
    ggml_backend_tensor_get_async(backend, ids, v.data(), 0, ggml_nbytes(ids));
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_memset(dst, 0xff, 0, ggml_nbytes(dst));
    std::vector<bool> used(src->ne[2], false);
    for (int32_t i : v) { used[i] = true; }
    for (int64_t e = 0; e < src->ne[2]; ++e) {
        if (used[e]) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + e*src->nb[2], e*src->nb[2], src->nb[2]);
        }
    }
    ++*(int *) user_data;
    return true;
}

enum cb_mode { CB_NONE, CB_USED, CB_REFUSE };

static int run(ggml_backend_t gpu, ggml_backend_t cpu, ggml_type wtype, int n_tokens, cb_mode callback, bool parallel, int prefetch) {
    ggml_init_params ip = { 256*ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false), nullptr, true };
    ggml_context_ptr wctx(ggml_init(ip)), ctx(ggml_init(ip));

    std::vector<ggml_tensor *> w;
    for (int s = 0; s < N_STACK; ++s) {
        w.push_back(ggml_new_tensor_3d(wctx.get(), wtype, K, M, N_EXPERT));
        ggml_format_name(w.back(), "experts%d", s);
    }
    ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors_from_buft(wctx.get(), ggml_backend_cpu_buffer_type()));
    ggml_backend_buffer_set_usage(wbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<std::vector<float>> wv(N_STACK);
    for (int s = 0; s < N_STACK; ++s) {
        wv[s].resize((size_t) K*M*N_EXPERT);
        for (size_t i = 0; i < wv[s].size(); ++i) { wv[s][i] = std::sin(0.001f*(float) ((i + 7919*s) % 100003)) / 16.0f; }
        if (wtype == GGML_TYPE_F16) { // wv keeps the values the tensor holds
            std::vector<ggml_fp16_t> h(wv[s].size());
            ggml_fp32_to_fp16_row(wv[s].data(), h.data(), (int64_t) h.size());
            ggml_fp16_to_fp32_row(h.data(), wv[s].data(), (int64_t) h.size());
            ggml_backend_tensor_set(w[s], h.data(), 0, ggml_nbytes(w[s]));
        } else {
            ggml_backend_tensor_set(w[s], wv[s].data(), 0, ggml_nbytes(w[s]));
        }
    }

    ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, K, 1, n_tokens);
    ggml_set_input(x);
    std::vector<ggml_tensor *> ids, out;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 256, false);
    for (int p = 0; p < N_PASS; ++p) {
        for (int s = 0; s < N_STACK; ++s) {
            ids.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_USED, n_tokens));
            ggml_set_input(ids.back());
            out.push_back(ggml_mul_mat_id(ctx.get(), w[s], x, ids.back()));
            ggml_format_name(out.back(), "pass%d-stack%d", p, s);
            ggml_set_output(out.back());
            ggml_build_forward_expand(gf, out.back());
        }
    }

    // another reader of the whole stack
    const float whole_factor = wtype == GGML_TYPE_F32 ? 2.0f : 1.0f;
    ggml_tensor * whole = wtype == GGML_TYPE_F32 ? ggml_scale(ctx.get(), w[0], 2.0f) : ggml_cast(ctx.get(), w[0], GGML_TYPE_F32);
    ggml_set_name(whole, "whole-stack0");
    ggml_set_output(whole);
    ggml_build_forward_expand(gf, whole);

    setenv("GGML_SCHED_PREFETCH_EXPERTS", std::to_string(prefetch).c_str(), 1);
    std::vector<ggml_backend_t> backends = { gpu, cpu };
    std::vector<ggml_backend_buffer_type_t> bufts = { ggml_backend_get_default_buffer_type(gpu), ggml_backend_get_default_buffer_type(cpu) };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), bufts.data(), 2, 256, parallel, true);
    int n_calls = 0;
    if (callback != CB_NONE) { ggml_backend_sched_set_copy_callback(sched, callback == CB_USED ? copy_used : copy_refuse, &n_calls); }
    if (!ggml_backend_sched_alloc_graph(sched, gf)) { printf("alloc failed\n"); ggml_backend_sched_free(sched); return 1; }

    int bad = 0;
    for (int rep = 0; rep < 6; ++rep) {
        std::vector<float> xv((size_t) K*n_tokens);
        for (size_t i = 0; i < xv.size(); ++i) { xv[i] = std::cos(0.013f*(float) ((i + 31*rep) % 7919)); }
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        std::vector<std::vector<int32_t>> iv(ids.size(), std::vector<int32_t>(N_USED*n_tokens));
        for (size_t n = 0; n < ids.size(); ++n) {
            const int pass = (int) n / N_STACK;
            // each pass of a repeat selects its own third of the experts, the repeats rotate the thirds
            const int first = 16*((pass + rep) % N_PASS);
            for (int i = 0; i < N_USED*n_tokens; ++i) { iv[n][i] = first + (i + (int) n) % 16; }
            ggml_backend_tensor_set(ids[n], iv[n].data(), 0, ggml_nbytes(ids[n]));
        }
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); ++bad; break; }
        ggml_backend_sched_synchronize(sched);
        for (size_t n = 0; n < out.size(); ++n) {
            const int s = (int) n % N_STACK;
            std::vector<float> y(ggml_nelements(out[n]));
            ggml_backend_tensor_get(out[n], y.data(), 0, ggml_nbytes(out[n]));
            double num = 0.0, den = 0.0;
            for (int t = 0; t < n_tokens; ++t) {
                for (int u = 0; u < N_USED; ++u) {
                    const float * we = wv[s].data() + (size_t) iv[n][t*N_USED + u]*K*M;
                    for (int64_t r = 0; r < M; r += 7) { // every 7th row is enough to see a wrong expert
                        double v = 0.0;
                        for (int64_t j = 0; j < K; ++j) { v += (double) we[r*K + j]*(double) xv[(size_t) t*K + j]; }
                        const double d = (double) y[((size_t) t*N_USED + u)*M + r] - v;
                        num += d*d; den += v*v;
                    }
                }
            }
            const double rel = std::sqrt(num/den);
            // a wrong expert or stack gives an error of the order of 1; the F16 matrix kernel also rounds the vector
            const bool ok = std::isfinite(rel) && rel < (wtype == GGML_TYPE_F32 ? 1e-4 : 5e-3);
            if (!ok) {
                printf("  WRONG %s repeat %d: relative error %.3e\n", out[n]->name, rep, rel);
                ++bad;
            }
        }
        std::vector<float> z(ggml_nelements(whole));
        ggml_backend_tensor_get(whole, z.data(), 0, ggml_nbytes(whole));
        size_t n_wrong = 0;
        for (size_t i = 0; i < z.size(); ++i) { n_wrong += !(z[i] == whole_factor*wv[0][i]); }
        if (n_wrong) {
            printf("  WRONG %s repeat %d: %zu of %zu values\n", whole->name, rep, n_wrong, z.size());
            ++bad;
        }
    }
    printf("%s tokens %4d prefetch %d callback %d parallel %d: splits %d, GPU compute buffer %.1f MiB (one stack %.1f MiB), callback calls %d, %s\n",
            ggml_type_name(wtype), n_tokens, prefetch, (int) callback, parallel, ggml_backend_sched_get_n_splits(sched),
            ggml_backend_sched_get_buffer_size(sched, gpu)/1048576.0, ggml_nbytes(w[0])/1048576.0, n_calls, bad ? "FAIL" : "ok");
    ggml_backend_sched_free(sched);
    return bad != 0;
}

// A prefetch slot is reused by the next expert weight: the padding past a quantized tensor must not keep the bytes of the
// tensor before it. Stack N is F16 filled with 0xFF bytes (its outputs are not checked), stack Q is Q8_0 and smaller; the reads
// alternate N Q N Q N Q, so with 3 slots every slot that gets Q has held N.
static int run_padding(ggml_backend_t gpu, ggml_backend_t cpu, int n_tokens, int prefetch) {
    ggml_init_params ip = { 256*ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false), nullptr, true };
    ggml_context_ptr wctx(ggml_init(ip)), ctx(ggml_init(ip));
    ggml_tensor * wn = ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F16,  K, M, N_EXPERT);
    ggml_tensor * wq = ggml_new_tensor_3d(wctx.get(), GGML_TYPE_Q8_0, K, M, N_EXPERT);
    ggml_set_name(wn, "experts-nan");
    ggml_set_name(wq, "experts-q8");
    ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors_from_buft(wctx.get(), ggml_backend_cpu_buffer_type()));
    ggml_backend_buffer_set_usage(wbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_memset(wn, 0xff, 0, ggml_nbytes(wn));
    std::vector<float> wv((size_t) K*M*N_EXPERT);
    for (size_t i = 0; i < wv.size(); ++i) { wv[i] = std::sin(0.001f*(float) (i % 100003)) / 16.0f; }
    std::vector<uint8_t> packed(ggml_nbytes(wq));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wv.data(), packed.data(), 0, M*N_EXPERT, K, nullptr);
    ggml_backend_tensor_set(wq, packed.data(), 0, packed.size());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(packed.data(), wv.data(), (int64_t) wv.size()); // the values the tensor holds

    ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, K, 1, n_tokens);
    ggml_set_input(x);
    std::vector<ggml_tensor *> ids, out;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 256, false);
    for (int p = 0; p < N_PASS; ++p) {
        for (ggml_tensor * w : { wn, wq }) {
            ids.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_USED, n_tokens));
            ggml_set_input(ids.back());
            out.push_back(ggml_mul_mat_id(ctx.get(), w, x, ids.back()));
            ggml_set_output(out.back());
            ggml_build_forward_expand(gf, out.back());
        }
    }
    setenv("GGML_SCHED_PREFETCH_EXPERTS", std::to_string(prefetch).c_str(), 1);
    std::vector<ggml_backend_t> backends = { gpu, cpu };
    std::vector<ggml_backend_buffer_type_t> bufts = { ggml_backend_get_default_buffer_type(gpu), ggml_backend_get_default_buffer_type(cpu) };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), bufts.data(), 2, 256, false, true);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) { printf("alloc failed\n"); ggml_backend_sched_free(sched); return 1; }
    int bad = 0;
    double worst = 0.0;
    for (int rep = 0; rep < 6; ++rep) {
        std::vector<float> xv((size_t) K*n_tokens);
        for (size_t i = 0; i < xv.size(); ++i) { xv[i] = std::cos(0.013f*(float) ((i + 31*rep) % 7919)); }
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        std::vector<std::vector<int32_t>> iv(ids.size(), std::vector<int32_t>(N_USED*n_tokens));
        for (size_t n = 0; n < ids.size(); ++n) {
            const int first = 16*(((int) n/2 + rep) % N_PASS);
            for (int i = 0; i < N_USED*n_tokens; ++i) { iv[n][i] = first + (i + (int) n) % 16; }
            ggml_backend_tensor_set(ids[n], iv[n].data(), 0, ggml_nbytes(ids[n]));
        }
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); ++bad; break; }
        ggml_backend_sched_synchronize(sched);
        for (size_t n = 1; n < out.size(); n += 2) {
            std::vector<float> y(ggml_nelements(out[n]));
            ggml_backend_tensor_get(out[n], y.data(), 0, ggml_nbytes(out[n]));
            size_t n_bad = 0;
            for (float v : y) { n_bad += !std::isfinite(v); }
            double num = 0.0, den = 0.0;
            for (int t = 0; t < n_tokens; ++t) {
                for (int u = 0; u < N_USED; ++u) {
                    const float * we = wv.data() + (size_t) iv[n][t*N_USED + u]*K*M;
                    for (int64_t r = 0; r < M; ++r) { // every row: the padding is read next to the last rows of the last expert
                        double v = 0.0;
                        for (int64_t j = 0; j < K; ++j) { v += (double) we[r*K + j]*(double) xv[(size_t) t*K + j]; }
                        const double d = (double) y[((size_t) t*N_USED + u)*M + r] - v;
                        num += d*d; den += v*v;
                    }
                }
            }
            const double rel = std::sqrt(num/den);
            worst = std::max(worst, std::isfinite(rel) ? rel : 1e30);
            if (n_bad || !(rel < 5e-2)) { printf("  WRONG padding split %zu repeat %d: %zu non-finite, relative error %.3e\n", n, rep, n_bad, rel); ++bad; }
        }
    }
    printf("padding tokens %4d prefetch %d: worst relative error %.3e, %s\n", n_tokens, prefetch, worst, bad ? "FAIL" : "ok");
    ggml_backend_sched_free(sched);
    return bad != 0;
}

int main(void) {
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) { printf("SKIP: no GPU backend\n"); return 0; }
    ggml_backend_ptr gpu(ggml_backend_dev_init(gpu_dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    int bad = 0;
    for (ggml_type wtype : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (int n_tokens : { 1, 8, 64, 256 }) {
            for (int prefetch : { 0, 3, 5 }) {
                for (cb_mode callback : { CB_USED, CB_NONE, CB_REFUSE }) {
                    for (bool parallel : { false, true }) {
                        bad += run(gpu.get(), cpu.get(), wtype, n_tokens, callback, parallel, prefetch);
                    }
                }
            }
        }
    }
    for (int n_tokens : { 64, 256 }) {
        for (int prefetch : { 0, 3 }) {
            bad += run_padding(gpu.get(), cpu.get(), n_tokens, prefetch);
        }
    }
    printf(bad ? "FAILED: %d cases\n" : "PASSED\n", bad);
    return bad != 0;
}
