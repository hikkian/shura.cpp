// Compares relative attention with dense and cell masks using Inkling 2 Mini head shapes.
// Usage: test-dmask [cpu|gpu] [n_kv] [--dump|--bad-mask]
// --dump writes output bytes to stdout for comparisons between processes.
// test-dmask gpu [n_kv] --draft-kv compares marked and unmarked DSpark attention on gfx1101.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const int64_t HS = 128, N_KV_HEADS = 8, N_Q_HEADS = 24, EXTENT = 1024;

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static int run(ggml_backend_t backend, ggml_type type, int64_t kv, int64_t nb, bool shuffled, bool compact, bool bad_mask, FILE * dump) {
    ggml_init_params ip = { 1024*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_context * c = ctx.get();

    ggml_tensor * q  = ggml_new_tensor_4d(c, GGML_TYPE_F32, HS, nb, N_Q_HEADS, 1);
    ggml_tensor * k  = ggml_new_tensor_4d(c, type, HS, kv, N_KV_HEADS, 1);
    ggml_tensor * v  = ggml_new_tensor_4d(c, type, HS, kv, N_KV_HEADS, 1);
    ggml_tensor * md = ggml_new_tensor_2d(c, GGML_TYPE_F16, kv, nb);
    ggml_tensor * mr = ggml_new_tensor_2d(c, GGML_TYPE_F16, kv, compact ? 1 : nb);
    ggml_tensor * t  = ggml_new_tensor_3d(c, GGML_TYPE_F32, EXTENT + 1, N_Q_HEADS, nb);
    ggml_tensor * pk = ggml_new_tensor_2d(c, GGML_TYPE_I32, kv, 1);
    ggml_tensor * pq = ggml_new_tensor_2d(c, GGML_TYPE_I32, nb, 1);
    ggml_tensor * s  = ggml_new_tensor_1d(c, GGML_TYPE_F32, N_Q_HEADS);
    for (ggml_tensor * x : { q, k, v, md, mr, t, pk, pq, s }) {
        ggml_set_input(x);
    }
    const float scale = 1.0f/std::sqrt((float) HS);

    ggml_tensor * out[2];
    for (int m = 0; m < 2; ++m) {
        out[m] = ggml_flash_attn_ext_rel(c, q, k, v, m ? mr : md, t, pk, pq, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(out[m], s);
        ggml_prec_set_acc(out[m], GGML_PREC_F32);
        if (m && compact) {
            ggml_flash_attn_ext_set_causal_pos(out[m]);
        }
        ggml_set_output(out[m]);
    }
    if (!ggml_backend_supports_op(backend, out[0]) || !ggml_backend_supports_op(backend, out[1])) {
        fprintf(stderr, "%-5s kv=%lld nb=%lld shuffled=%d: not supported (dense %d, candidate %d)\n", ggml_type_name(type), (long long) kv,
                (long long) nb, shuffled, ggml_backend_supports_op(backend, out[0]), ggml_backend_supports_op(backend, out[1]));
        return 1;
    }

    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, out[0]);
    ggml_build_forward_expand(gf, out[1]);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    if (!buf) {
        fprintf(stderr, "tensor allocation failed\n");
        return 1;
    }

    constexpr int64_t n_future = 256;
    const int64_t n_past = kv - nb - n_future - 8;
    std::vector<int32_t> vpk(kv, -1), vpq(nb);
    std::vector<char> mine(kv, 0);
    int64_t p = 5000;
    for (int64_t j = 0; j < n_past; ++j) {
        if (shuffled && j > 0 && rnd() % 50 == 0) { p += 1 + rnd() % 3000; }
        const uint64_t r = j < 256 ? 2 : rnd() % 97; // Keep at least one open far tile in the ordered cases.
        if (r == 0) { continue; }
        vpk[j] = r == 1 ? (int32_t) (rnd() % 20000) : (int32_t) p++;
        mine[j] = r != 1;
    }
    p += EXTENT + 1;
    for (int64_t i = 0; i < nb; ++i) { vpq[i] = (int32_t) (p + i); vpk[n_past + i] = vpq[i]; mine[n_past + i] = 1; }
    for (int64_t i = 0; i < n_future; ++i) {
        const int64_t j = n_past + nb + i;
        vpk[j] = (int32_t) (p + nb + EXTENT + i);
        mine[j] = 1;
    }
    if (n_past >= 768) {
        // A future tile before the last visible cell also exercises the visibility bitmap.
        for (int64_t j = 256; j < 512; ++j) {
            vpk[j] = (int32_t) (p + nb + EXTENT + j);
            mine[j] = 1;
        }
        mine[512] = 0; // another sequence
        vpk[512] = (int32_t) p;
        mine[513] = 0; // empty
        vpk[513] = -1;
    }
    if (shuffled) {
        for (int64_t j = kv - 1; j > 0; --j) { const int64_t o = rnd() % (j + 1); std::swap(vpk[j], vpk[o]); std::swap(mine[j], mine[o]); }
    }
    std::vector<ggml_fp16_t> d((size_t) kv*nb), row(kv);
    for (int64_t j = 0; j < kv; ++j) {
        float mask_val = 0.0f;
        if (j == 128) {
            mask_val = -0.0f;
        } else if (j == 192) {
            mask_val = 0.125f;
        }
        row[j] = ggml_fp32_to_fp16(mine[j] ? mask_val : -INFINITY);
        for (int64_t i = 0; i < nb; ++i) {
            d[i*kv + j] = vpk[j] <= vpq[i] ? row[j] : ggml_fp32_to_fp16(-INFINITY);
        }
    }
    ggml_backend_tensor_set(md, d.data(), 0, ggml_nbytes(md));
    auto & candidate = compact ? row : d;
    if (bad_mask) {
        std::fill(candidate.begin(), candidate.end(), ggml_fp32_to_fp16(-INFINITY));
    }
    ggml_backend_tensor_set(mr, candidate.data(), 0, ggml_nbytes(mr));
    ggml_backend_tensor_set(pk, vpk.data(), 0, ggml_nbytes(pk));
    ggml_backend_tensor_set(pq, vpq.data(), 0, ggml_nbytes(pq));

    const auto fill_f32 = [](ggml_tensor * x, float amp) {
        std::vector<float> a(ggml_nelements(x));
        for (auto & y : a) { y = amp*((float) (int) (rnd() % 2001) - 1000.0f)/1000.0f; }
        ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
    };
    fill_f32(q, 2.0f); fill_f32(t, 4.0f); fill_f32(s, 2.0f);
    for (ggml_tensor * x : { k, v }) {
        std::vector<float> a((size_t) HS*kv*N_KV_HEADS);
        for (auto & y : a) { y = ((float) (int) (rnd() % 2001) - 1000.0f)/1000.0f; }
        std::vector<uint8_t> packed(ggml_nbytes(x));
        if (type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(a.data(), (ggml_fp16_t *) packed.data(), a.size());
        } else {
            ggml_quantize_chunk(type, a.data(), packed.data(), 0, kv*N_KV_HEADS, HS, nullptr);
        }
        ggml_backend_tensor_set(x, packed.data(), 0, packed.size());
    }

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        return 1;
    }
    std::vector<float> a(ggml_nelements(out[0])), b(a.size());
    ggml_backend_tensor_get(out[0], a.data(), 0, ggml_nbytes(out[0]));
    ggml_backend_tensor_get(out[1], b.data(), 0, ggml_nbytes(out[1]));
    size_t n_diff = 0, n_nan = 0;
    double max_diff = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        n_diff += memcmp(&a[i], &b[i], sizeof(float)) != 0;
        n_nan  += !std::isfinite(a[i]) || !std::isfinite(b[i]);
        max_diff = std::max(max_diff, (double) std::fabs(a[i] - b[i]));
        max_abs  = std::max(max_abs, (double) std::fabs(a[i]));
    }
    const bool failed = n_diff || n_nan || max_abs == 0.0;
    fprintf(stderr, "%-5s kv=%lld nb=%4lld shuffled=%d: %zu of %zu values differ, max diff %g (max abs %g), non-finite %zu %s\n",
            ggml_type_name(type), (long long) kv, (long long) nb, shuffled, n_diff, a.size(), max_diff, max_abs, n_nan, failed ? "FAIL" : "ok");
    return failed || (dump && fwrite(b.data(), sizeof(float), b.size(), dump) != b.size());
}

static bool run_draft_kv(ggml_backend_t backend, ggml_type type, int64_t kv, int64_t nb, int64_t n_seq, float max_bias,
                         bool scratch_enabled) {
    constexpr int64_t n_head = N_Q_HEADS;
    constexpr int64_t changed_head = 3;
    const int64_t changed_seq = n_seq - 1;
    const int64_t stride_rows = kv + (n_seq > 1 ? 256 : 0);
    ggml_context_ptr ctx(ggml_init({ 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
    ggml_context * c = ctx.get();
    ggml_tensor * q_buf = ggml_new_tensor_4d(c, GGML_TYPE_F32, HS, n_head, nb, n_seq);
    ggml_tensor * k_buf = ggml_new_tensor_3d(c, type, HS*N_KV_HEADS, stride_rows, n_seq);
    ggml_tensor * v_buf = ggml_new_tensor_3d(c, type, HS*N_KV_HEADS, stride_rows, n_seq);
    const auto kv_view = [&](ggml_tensor * t) {
        return ggml_view_4d(c, t, HS, kv, N_KV_HEADS, n_seq, t->nb[1], ggml_row_size(type, HS), t->nb[2], 0);
    };
    ggml_tensor * q = ggml_permute(c, q_buf, 0, 2, 1, 3);
    ggml_tensor * k = kv_view(k_buf);
    ggml_tensor * v = kv_view(v_buf);
    ggml_tensor * mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, kv, nb, 1, n_seq);
    for (ggml_tensor * input : { q_buf, k_buf, v_buf, mask }) {
        ggml_set_input(input);
    }
    ggml_tensor * ref = ggml_flash_attn_ext(c, q, k, v, mask, 1.0f/std::sqrt(float(HS)), max_bias, 0.0f);
    ggml_tensor * out = ggml_flash_attn_ext(c, q, k, v, mask, 1.0f/std::sqrt(float(HS)), max_bias, 0.0f);
    ggml_flash_attn_ext_set_draft_kv(out);
    ggml_prec_set_acc(ref, GGML_PREC_F32);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_set_output(ref);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, ref);
    ggml_build_forward_expand(gf, out);

    const auto buft = ggml_backend_get_default_buffer_type(backend);
    const size_t output_bytes = ggml_nbytes(ref);
    const size_t head_bytes = 2*HS*kv*sizeof(ggml_fp16_t);
    const size_t full_bytes = output_bytes + N_KV_HEADS*n_seq*head_bytes;
    const size_t ref_bytes = ggml_backend_buft_get_alloc_size(buft, ref);
    const size_t out_bytes = ggml_backend_buft_get_alloc_size(buft, out);
    const size_t expected = scratch_enabled && ref_bytes == full_bytes ? output_bytes + head_bytes : ref_bytes;
    fprintf(stderr, "draft KV %s kv=%lld queries=%lld streams=%lld bias=%g: reserve %zu -> %zu\n",
            ggml_type_name(type), (long long) kv, (long long) nb, (long long) n_seq, max_bias, ref_bytes, out_bytes);
    // The larger batches must actually reserve less with the switch on. A single query can use direct VEC.
    if ((ref_bytes != full_bytes && (nb != 1 || ref_bytes != output_bytes)) || out_bytes != expected) {
        fprintf(stderr, "FAIL: unexpected Flash Attention allocation size\n");
        return false;
    }
    ggml_gallocr_ptr alloc(ggml_gallocr_new(buft));
    if (!ggml_gallocr_reserve(alloc.get(), gf) || !ggml_gallocr_alloc_graph(alloc.get(), gf)) {
        fprintf(stderr, "FAIL: tensor allocation\n");
        return false;
    }

    const auto fill = [](std::vector<float> & data) {
        for (float & x : data) {
            x = (int(rnd() % 2001) - 1000)*0.001f;
        }
    };
    std::vector<float> queries(ggml_nelements(q_buf));
    fill(queries);
    ggml_backend_tensor_set(q_buf, queries.data(), 0, ggml_nbytes(q_buf));
    std::vector<float> keys(ggml_nelements(k_buf));
    std::vector<float> values(ggml_nelements(v_buf));
    std::vector<uint8_t> packed(ggml_nbytes(k_buf));
    const auto set_kv = [&](ggml_tensor * t, const std::vector<float> & data) {
        ggml_quantize_chunk(type, data.data(), packed.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
    };
    fill(keys);
    fill(values);
    set_kv(k_buf, keys);
    set_kv(v_buf, values);

    std::vector<ggml_fp16_t> masks(ggml_nelements(mask));
    for (int64_t s = 0; s < n_seq; ++s) {
        for (int64_t j = 0; j < nb; ++j) {
            for (int64_t i = 0; i < kv; ++i) {
                masks[(s*nb + j)*kv + i] = ggml_fp32_to_fp16(i < kv - (s + 1)*256 - j%3 ? 0.0f : -INFINITY);
            }
        }
    }
    ggml_backend_tensor_set(mask, masks.data(), 0, ggml_nbytes(mask));

    std::vector<float> reference(ggml_nelements(ref)), result(reference.size()), before(reference.size());
    for (int pass = 0; pass < 4; ++pass) {
        if (pass == 3) {
            // Replay with changed data at the same address in only one KV head and stream.
            for (int64_t i = 0; i < kv; ++i) {
                float * row = values.data() + ((changed_seq*stride_rows + i)*N_KV_HEADS + changed_head)*HS;
                std::fill_n(row, HS, 2.0f);
            }
            set_kv(v_buf, values);
        }
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL: draft attention compute, pass %d\n", pass);
            return false;
        }
        ggml_backend_tensor_get(ref, reference.data(), 0, output_bytes);
        ggml_backend_tensor_get(out, result.data(), 0, output_bytes);
        if (memcmp(reference.data(), result.data(), output_bytes) != 0 ||
                !std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); })) {
            fprintf(stderr, "FAIL: draft attention bytes, pass %d\n", pass);
            return false;
        }
        if (pass == 0) {
            before = result;
        }
        for (int64_t s = 0; s < n_seq; ++s) {
            for (int64_t j = 0; j < nb; ++j) {
                for (int64_t h = 0; h < n_head; ++h) {
                    const size_t offset = ((s*nb + j)*n_head + h)*HS;
                    const bool differs = memcmp(before.data() + offset, result.data() + offset, HS*sizeof(float)) != 0;
                    const bool must_differ = pass == 3 && s == changed_seq && h/(n_head/N_KV_HEADS) == changed_head;
                    if (differs != must_differ) {
                        fprintf(stderr, "FAIL: positive control at pass %d, stream %lld, query %lld, head %lld\n",
                                pass, (long long) s, (long long) j, (long long) h);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

static int test_draft_kv(ggml_backend_t backend, int64_t kv) {
    const char * env = getenv("SHURA_DRAFT_KV_SCRATCH");
    const bool scratch_enabled = !ggml_shura_baseline() && env && strcmp(env, "1") == 0;
    int failed = 0;
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0 }) {
        for (int nb : { 1, 8, 64 }) {
            for (int n_seq : { 1, 2 }) {
                failed += !run_draft_kv(backend, type, kv, nb, n_seq, 0.0f, scratch_enabled);
            }
        }
    }
    failed += !run_draft_kv(backend, GGML_TYPE_Q5_0, kv, 3, 2, 0.0f, scratch_enabled);
    // ALiBi selects TILE for this shape and depends on the original query head index.
    failed += !run_draft_kv(backend, GGML_TYPE_Q5_0, kv, 8, 2, 2.0f, scratch_enabled);
    fprintf(stderr, failed ? "FAILED: %d draft KV cases\n" : "PASSED: draft KV\n", failed);
    return failed != 0;
}

int main(int argc, char ** argv) {
    const bool gpu = argc > 1 && std::string(argv[1]) == "gpu";
    const int64_t kv = argc > 2 ? atoll(argv[2]) : 2048;
    const std::string mode = argc > 3 ? argv[3] : "";
    const bool bad_mask = mode == "--bad-mask";
    const bool draft_kv = mode == "--draft-kv";
    FILE * dump = mode == "--dump" ? stdout : nullptr;
    if (argc > 4 || (argc > 1 && !gpu && std::string(argv[1]) != "cpu") ||
            kv < 1024 || kv > INT32_MAX || kv % 256 != 0 || (draft_kv && (!gpu || kv > 65536)) ||
            (!mode.empty() && !dump && !bad_mask && !draft_kv)) {
        fprintf(stderr, "usage: test-dmask [cpu|gpu] [n_kv >= 1024, multiple of 256] [--dump|--bad-mask|--draft-kv]\n");
        return 2;
    }
    const char * env = getenv("SHURA_INK_DMASK");
    const bool compact = !ggml_shura_baseline() && (!env || strcmp(env, "1") == 0);

    ggml_backend_ptr backend;
    ggml_backend_load_all();
    if (gpu) {
        ggml_backend_dev_t dev = draft_kv ? ggml_backend_dev_by_name("ROCm0") :
                                          ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (dev) {
            backend.reset(ggml_backend_dev_init(dev, nullptr));
        }
    } else {
        backend.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    }
    if (!backend) {
        fprintf(stderr, "backend unavailable\n");
        return 2;
    }
    if (draft_kv) {
        return test_draft_kv(backend.get(), kv);
    }
    if (bad_mask) {
        const int decode  = run(backend.get(), GGML_TYPE_Q5_0, kv,  8, false, compact, true, nullptr);
        const int prefill = run(backend.get(), GGML_TYPE_Q5_0, kv, 65, false, compact, true, nullptr);
        return decode && prefill ? 1 : 2;
    }
    int bad = 0;
    for (ggml_type type : { GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        for (int64_t nb : { 1, 2, 4, 5, 8, 9, 40, 63, 64, 65, 100, 512 }) {
            for (bool shuffled : { false, true }) {
                bad += run(backend.get(), type, kv, nb, shuffled, compact, false, dump);
            }
        }
    }
    if (kv >= 2048) {
        bad += run(backend.get(), GGML_TYPE_Q5_0, kv, 1024, false, compact, false, dump);
    }
    if (dump && fflush(dump) != 0) {
        return 2;
    }
    fprintf(stderr, bad ? "FAILED: %d cases\n" : "PASSED\n", bad);
    return bad != 0;
}
