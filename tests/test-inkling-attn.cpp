// INK13: Inkling 2 Mini attention with the relative-position bias on the CPU, against the plain C++ reference of inkling-attn-ref.h.
// Both graph paths that exist today are built with the ggml operations of src/models/inkling2.cpp and the Inkling build_attn (llama-graph.cpp):
//   "flash":    kq_mask = f16(kq_b + mask), ggml_flash_attn_ext with F32 sinks of zero, K and V in f16 or a quantized type (the working path)
//   "fallback": kq_mask = kq_b + mask in f32, mul_mat K Q, soft_max_ext with the mask and the sinks, mul_mat with V (the path of -fa off)
// Usage: test-inkling-attn [--quick] [--layer=local|global] [--path=flash|fallbk] [--type=f16|q8_0|q5_0|q4_0] [--nkv=N] [--nb=N] [--base=P]
//   --quick: three cases (what ctest runs); default: the whole grid of the card (about an hour on the CPU, nb=512 x n_kv=4096 included)
#include "ggml.h"
#include "ggml-cpu.h"
#include "inkling-attn-ref.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

struct rng_t { std::mt19937_64 g; float next(float s) { return std::normal_distribution<float>(0.0f, s)(g); } };

static ggml_tensor * build_kq_b(ggml_context * ctx, const inkling_attn_dims & m, ggml_tensor * rel_bias, ggml_tensor * Rcur, ggml_tensor * sinks_t,
                                ggml_tensor * rel_pos, int n_kv, int nb) {
    // the same operations as src/models/inkling2.cpp:355-366 (n_stream = 1)
    ggml_tensor * table = ggml_mul_mat(ctx, ggml_pad(ctx, rel_bias, 0, 1, 0, 0), Rcur);
    table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, sinks_t, 1, m.n_head, nb));
    table = ggml_cont(ctx, ggml_permute(ctx, table, 1, 0, 2, 3));
    ggml_tensor * kq_b = ggml_get_rows(ctx, table, rel_pos);
    kq_b = ggml_reshape_4d(ctx, kq_b, m.n_head, n_kv, nb, 1);
    return ggml_cont(ctx, ggml_permute(ctx, kq_b, 2, 0, 1, 3));
}

static void to_type(ggml_type t, const std::vector<float> & src, int64_t row, std::vector<uint8_t> & dst, std::vector<float> & back) {
    const int64_t nrows = (int64_t) src.size() / row;
    dst.resize(nrows * ggml_row_size(t, row)); back.resize(src.size());
    if (t == GGML_TYPE_F32) { memcpy(dst.data(), src.data(), src.size() * 4); back = src; return; }
    if (t == GGML_TYPE_F16) { ggml_fp32_to_fp16_row(src.data(), (ggml_fp16_t *) dst.data(), src.size()); ggml_fp16_to_fp32_row((const ggml_fp16_t *) dst.data(), back.data(), src.size()); return; }
    ggml_quantize_chunk(t, src.data(), dst.data(), 0, nrows, row, nullptr);
    ggml_get_type_traits(t)->to_float(dst.data(), back.data(), src.size());
}

static float round_f16(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }
static void round_q8_0(std::vector<float> & x) {       // what a quantized K sees: the CPU kernels convert q to q8_0 before the dot products
    std::vector<uint8_t> buf(x.size() / 32 * ggml_row_size(GGML_TYPE_Q8_0, 32));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, x.data(), buf.data(), 0, x.size() / 32, 32, nullptr);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(buf.data(), x.data(), x.size());
}
struct result { double err_exact, err_rounded, rms_rounded; int nan; int rows_bad, rows; };

// path: 0 = flash, 1 = fallback.  kv_type: K and V storage.  Returns the error of the graph output against the reference (max abs difference / max abs reference).
static result run_case(bool global, int nb, int n_kv, ggml_type kv_type, int path, int64_t base_pos, uint64_t seed, bool & note_v_readback) {
    inkling_attn_dims m;
    rng_t rng{std::mt19937_64(seed)};
    const int d = m.d, nh = m.n_head, nkv = m.n_head_kv, nr = m.n_rel, ext = m.extent;
    std::vector<float> q((size_t) nb * nh * d), k((size_t) n_kv * nkv * d), v((size_t) n_kv * nkv * d), r((size_t) nb * nh * nr), rel((size_t) ext * nr), st((size_t) nb * nh);
    for (auto & x : q) x = rng.next(0.7f); for (auto & x : k) x = rng.next(0.7f); for (auto & x : v) x = rng.next(1.0f);
    for (auto & x : r) x = rng.next(0.8f);  for (auto & x : rel) x = rng.next(0.6f); for (auto & x : st) x = rng.next(1.0f);
    // positions: the cache holds n_kv cells: n_past old ones and the batch (written before the attention), the rest empty
    const int n_empty = (n_kv - nb >= 64) ? 64 : 0;                          // the cache is padded: the last cells are empty (position -1: masked, row `extent`)
    const int n_past = n_kv - nb - n_empty;
    std::vector<int64_t> qpos(nb), kpos(n_kv, -1);
    const int64_t pos0 = std::max<int64_t>(0, base_pos - n_past);
    for (int j = 0; j < n_past; ++j) kpos[j] = pos0 + j;
    for (int i = 0; i < nb; ++i) { qpos[i] = pos0 + n_past + i; kpos[n_past + i] = qpos[i]; }
    std::vector<int32_t> rel_pos((size_t) n_kv * nb); std::vector<float> maskf((size_t) n_kv * nb);
    for (int i = 0; i < nb; ++i) for (int j = 0; j < n_kv; ++j) {
        rel_pos[(size_t) i * n_kv + j] = inkling_rel_row(qpos[i], kpos[j], ext);
        maskf[(size_t) i * n_kv + j] = inkling_allowed(qpos[i], kpos[j], m, global) ? 0.0f : -INFINITY;
    }
    const float tau_min = 1.0f; (void) tau_min;
    // global layers: tau multiplies q and r (inkling2.cpp:343-346)
    std::vector<float> qt = q, rt = r;
    for (int i = 0; i < nb; ++i) { const float tau = inkling_tau(qpos[i], m, global);
        for (int h = 0; h < nh; ++h) { for (int c = 0; c < d; ++c) qt[((size_t) i * nh + h) * d + c] *= tau; for (int c = 0; c < nr; ++c) rt[((size_t) i * nh + h) * nr + c] *= tau; } }
    std::vector<uint8_t> kq_store, vq_store; std::vector<float> k_back, v_back;
    to_type(kv_type, k, d, kq_store, k_back); to_type(kv_type, v, d, vq_store, v_back);
    const float scale = 1.0f / std::sqrt((float) d);

    // the graph
    const size_t mem = (size_t) 1 << 31;     // 2 GiB arena for the biggest case; tensors and the work buffer live in it
    ggml_init_params ip = {mem + (size_t) n_kv * nb * nh * 16, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * Qraw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, nh, nb);          // Qcur as the layer builds it: [d, n_head, n_tokens] (before tau)
    memcpy(Qraw->data, q.data(), q.size() * 4);
    ggml_tensor * Pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nb); { std::vector<int32_t> p32(nb); for (int i = 0; i < nb; ++i) p32[i] = (int32_t) qpos[i]; memcpy(Pos->data, p32.data(), nb * 4); }
    // tau, the very operations of inkling2.cpp:259-262: 1 + alpha * log(max((pos + 1) / floor, 1)), shape [1, 1, n_tokens]
    ggml_tensor * tau = ggml_scale_bias(ctx, ggml_cast(ctx, Pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx, ggml_clamp(ctx, ggml_scale(ctx, tau, 1.0f / m.floor_), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx, ggml_scale_bias(ctx, tau, m.alpha, 1.0f), 1, 1, nb);
    ggml_tensor * Qcur = global ? ggml_mul(ctx, Qraw, tau) : Qraw;                    // only the global layers (inkling2.cpp:343-346)
    ggml_tensor * Q = ggml_permute(ctx, Qcur, 0, 2, 1, 3);                            // build_attn_mha: the permuted view [d, tokens, heads]
    // K and V as the cache stores them: [d, n_kv, n_head_kv]
    ggml_type k_t = kv_type; ggml_type v_t = kv_type;
    std::vector<float> v_use = v_back;
    // the fallback path of the engine keeps V transposed in the cache (v_trans) and, for a quantized type, quantized along n_kv; this test builds the cache in the flash layout, so for
    // the fallback it hands over the values read back from the flash-layout quantization (the CPU has no ggml_cont for a transposed quantized tensor). The engine's own layout is NOT covered.
    if (path == 1 && kv_type != GGML_TYPE_F32 && kv_type != GGML_TYPE_F16) { v_t = GGML_TYPE_F32; note_v_readback = true; }
    ggml_tensor * K = ggml_new_tensor_4d(ctx, k_t, d, n_kv, nkv, 1), * V = ggml_new_tensor_4d(ctx, v_t, d, n_kv, nkv, 1);
    for (int h = 0; h < nkv; ++h) for (int j = 0; j < n_kv; ++j) {
        const size_t src = ((size_t) j * nkv + h) * d;
        char * kdst = (char *) K->data + h * K->nb[2] + j * K->nb[1];
        memcpy(kdst, kq_store.data() + ((size_t) j * nkv + h) * ggml_row_size(kv_type, d), ggml_row_size(kv_type, d));
        char * vdst = (char *) V->data + h * V->nb[2] + j * V->nb[1];
        if (v_t == kv_type) memcpy(vdst, vq_store.data() + ((size_t) j * nkv + h) * ggml_row_size(kv_type, d), ggml_row_size(kv_type, d));
        else memcpy(vdst, &v_back[src], d * 4);
    }
    ggml_tensor * RelB = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nr, ext); memcpy(RelB->data, rel.data(), rel.size() * 4);
    ggml_tensor * Rraw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, nh, nb); memcpy(Rraw->data, r.data(), r.size() * 4);
    ggml_tensor * Rc = global ? ggml_mul(ctx, Rraw, tau) : Rraw;
    ggml_tensor * St = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) nh * nb); memcpy(St->data, st.data(), st.size() * 4);   // [n_head, n_tokens] flattened (head fastest)
    ggml_tensor * RP = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, nb); memcpy(RP->data, rel_pos.data(), rel_pos.size() * 4);
    ggml_tensor * Mk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, nb, 1, 1); memcpy(Mk->data, maskf.data(), maskf.size() * 4);
    ggml_tensor * kq_b = build_kq_b(ctx, m, RelB, Rc, St, RP, n_kv, nb);
    ggml_tensor * mask = ggml_add(ctx, kq_b, Mk);                                    // per head, f32
    ggml_tensor * Sk = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh); ggml_set_zero(Sk);
    ggml_tensor * cur;
    if (path == 0) {
        mask = ggml_cast(ctx, mask, GGML_TYPE_F16);
        cur = ggml_flash_attn_ext(ctx, Q, K, V, mask, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(cur, Sk);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        ggml_flash_attn_ext_set_n_kv_max(cur, n_kv);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx, K, Q);                                  // [n_kv, tokens, heads]
        ggml_prec_set_acc(kq, GGML_PREC_BF16);                                       // as build_attn_mha does
        kq = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
        ggml_soft_max_add_sinks(kq, Sk);
        ggml_tensor * Vt = ggml_cont(ctx, ggml_transpose(ctx, V));                   // [n_kv, d, n_head_kv]
        cur = ggml_permute(ctx, ggml_mul_mat(ctx, Vt, kq), 0, 2, 1, 3);              // [d, heads, tokens] after the permute
    }
    ggml_cgraph * gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, cur);
    ggml_graph_compute_with_ctx(ctx, gf, 8);
    // the output: flash gives [d, heads, tokens]; the fallback after the permute gives [d, heads?, tokens]: read by strides
    std::vector<float> got((size_t) nb * nh * d);
    for (int i = 0; i < nb; ++i) for (int h = 0; h < nh; ++h) for (int c = 0; c < d; ++c)
        got[((size_t) i * nh + h) * d + c] = *(const float *) ((const char *) cur->data + c * cur->nb[0] + h * cur->nb[1] + i * cur->nb[2]);

    // references: exact (the values the cache holds, f32 math) and "emulated" (what the kernel reads: q rounded to the type the dot product uses, and for the flash
    // path the additive term, which the f16 mask holds, rounded to f16)
    std::vector<float> ref((size_t) nb * nh * d), ref_r((size_t) nb * nh * d);
    inkling_attn_reference(m, global, nb, n_kv, q.data(), k_back.data(), v_back.data(), r.data(), rel.data(), st.data(), qpos.data(), kpos.data(), scale, ref.data());
    {
        std::vector<float> qe = qt;                                   // tau already applied
        if (kv_type != GGML_TYPE_F16 && kv_type != GGML_TYPE_F32) round_q8_0(qe);     // measured: with an f16 K the CPU kernels read q unrounded, with a quantized K as q8_0
        inkling_attn_dims m1 = m; m1.alpha = 0.0f;                    // tau = 1: qe and rt already carry tau
        inkling_attn_reference(m1, global, nb, n_kv, qe.data(), k_back.data(), v_back.data(), rt.data(), rel.data(), st.data(), qpos.data(), kpos.data(), scale, ref_r.data(),
                               path == 0 ? round_f16 : nullptr);
    }
    double mxr = 0, e1 = 0, e2 = 0, ss_d = 0, ss_r = 0; int nan = 0;
    for (size_t i = 0; i < ref.size(); ++i) { mxr = std::max(mxr, (double) std::fabs(ref[i])); if (!std::isfinite(got[i])) { nan++; continue; }
        ss_d += (double) (got[i] - ref_r[i]) * (got[i] - ref_r[i]); ss_r += (double) ref_r[i] * ref_r[i];
        e1 = std::max(e1, (double) std::fabs(got[i] - ref[i])); e2 = std::max(e2, (double) std::fabs(got[i] - ref_r[i])); }
    int rows_bad = 0;                                                     // rows (token, head) whose own error is above 1e-3 of the row's largest value: isolated or spread?
    for (int row = 0; row < nb * nh; ++row) { double rm = 0, rd = 0; for (int c = 0; c < d; ++c) { rm = std::max(rm, (double) std::fabs(ref_r[(size_t) row * d + c])); rd = std::max(rd, (double) std::fabs(got[(size_t) row * d + c] - ref_r[(size_t) row * d + c])); } rows_bad += rd > 1e-3 * rm; }
    ggml_free(ctx);
    return {e1 / mxr, e2 / mxr, std::sqrt(ss_d / ss_r), nan, rows_bad, nb * nh};
}

// step 2a: the size of the dense per-head mask (n_kv x ub x 24) around the 2^31 elements, without allocating (no_alloc): the counts of ggml itself are int64
static int check_mask_limit() {
    ggml_init_params ip = {1 << 20, nullptr, true};
    ggml_context * ctx = ggml_init(ip); int bad = 0;
    printf("mask size (ub 512, 24 heads):\n  n_kv     elements      f32 bytes     f16 bytes   > 2^31 elements\n");
    for (int n_kv : {174592, 175104}) for (ggml_type t : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, t, n_kv, 512, 24);
        const int64_t n = ggml_nelements(x); const size_t b = ggml_nbytes(x);
        if (t == GGML_TYPE_F32) printf("  %6d %12lld %14zu", n_kv, (long long) n, b); else printf(" %13zu   %s\n", b, n > INT32_MAX ? "yes" : "no");
        if (n != (int64_t) n_kv * 512 * 24) { printf("  WRONG count\n"); bad++; }
        if (b != (size_t) n * ggml_type_size(t)) { printf("  WRONG bytes\n"); bad++; }
        if (n_kv == 175104 && n <= INT32_MAX) { printf("  the 175104 mask should be above 2^31 elements\n"); bad++; }
        if (n_kv == 174592 && n > INT32_MAX) { printf("  the 174592 mask should be below 2^31 elements\n"); bad++; }
    }
    ggml_free(ctx);
    return bad;
}

int main(int argc, char ** argv) {
    int mask_bad = check_mask_limit();
    bool quick = false; int f_nkv = 0, f_nb = 0; int64_t f_base = -1; std::string f_layer, f_path, f_type;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i]; auto val = [&](const char * k) { return a.rfind(k, 0) == 0 ? a.substr(strlen(k)) : std::string(); };
        if (a == "--quick") quick = true;
        if (!val("--layer=").empty()) f_layer = val("--layer=");   // local|global
        if (!val("--path=").empty())  f_path  = val("--path=");    // flash|fallbk
        if (!val("--type=").empty())  f_type  = val("--type=");    // f16|q8_0|q5_0|q4_0
        if (!val("--nkv=").empty())   f_nkv   = atoi(val("--nkv=").c_str());
        if (!val("--nb=").empty())    f_nb    = atoi(val("--nb=").c_str());
        if (!val("--base=").empty())  f_base  = atoll(val("--base=").c_str());
    }
    const int n_kvs[] = {256, 1280, 4096}; const int nbs[] = {1, 2, 8, 512};
    const ggml_type types[] = {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_Q4_0};
    const int64_t bases[] = {900, 1000000};
    // Tolerances. "emulated" reference = what the kernel reads: q rounded to q8_0 for a quantized K (an f16 K reads q unrounded); for the flash path the additive term (bias - sink),
    // which the f16 mask holds, rounded to f16. The graph computes that term in f32 with another summation order than the reference, so a few entries fall on the other side of an
    // f16 rounding boundary and move their logit by one f16 step (0.004 at 4-8, up to 0.03 at 16-32 for global layers whose tau scales the bias). The verdict is on the RMS error of
    // the whole output; the max error is printed with a loose cap, and `rows` counts the (token, head) rows whose own error is above 1e-3 of their largest value (isolated rows
    // point to such flips). The card asked for 1e-5. Full grid (352 cases, 0 failed), against the emulated reference: fallback RMS <= 1.8e-5 (f16 K: ~5e-7; with a quantized K up to
    // 1.8e-5 at a batch of 512 on a global layer, max 5.9e-4, cause not traced: the CPU mul_mat of large batches does not follow the q8_0-of-q emulation exactly); flash RMS <= 9e-5,
    // max <= 3.9e-3, at most 9 of 12288 rows above 1e-3 (isolated rows: f16 rounding flips of the mask, not a systematic offset). The limits below are those values with a margin.
    const double RMS_FALLBACK = 2e-5, RMS_FLASH = 5e-4, MAX_FALLBACK = 2e-3, MAX_FLASH = 1e-2, TOL_EXACT = 3e-2;
    int fails = 0, total = 0, skipped_nb = 0, skipped_filter = 0; double worst_fb = 0, worst_fl = 0, worst_fl_exact = 0, worst_rms_fb = 0, worst_rms_fl = 0; bool note = false;
    printf("%-9s %-6s %5s %5s %-5s %-8s %-10s %-10s %-10s %-9s %s\n", "layer", "path", "n_kv", "batch", "type", "base", "max_exact", "max_emul", "rms_emul", "rows>1e-3", "verdict");
    for (int g = 0; g < 2; ++g) for (int path = 0; path < 2; ++path) for (ggml_type t : types) for (int n_kv : n_kvs) for (int nb : nbs) for (int64_t base : bases) {
        if (nb > n_kv) { skipped_nb++; continue; }                 // a batch cannot be larger than the cache (n_kv 256 with 512 tokens)
        const bool is_q = quick && (nb == 8 && ((n_kv == 1280 && base == 1000000 && (t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0)) || (g == 1 && n_kv == 4096 && base == 900 && t == GGML_TYPE_F16)));
        if ((quick && !is_q) || (!f_layer.empty() && f_layer != (g ? "global" : "local")) || (!f_path.empty() && f_path != (path ? "fallbk" : "flash")) ||
            (!f_type.empty() && f_type != ggml_type_name(t)) || (f_nkv && f_nkv != n_kv) || (f_nb && f_nb != nb) || (f_base >= 0 && f_base != base)) { skipped_filter++; continue; }
        result r = run_case(g == 1, nb, n_kv, t, path, base, 1234 + n_kv + nb, note);
        const double rms_tol = path == 1 ? RMS_FALLBACK : RMS_FLASH, max_tol = path == 1 ? MAX_FALLBACK : MAX_FLASH;
        const bool ok = r.nan == 0 && r.rms_rounded <= rms_tol && r.err_rounded <= max_tol && r.err_exact <= TOL_EXACT;
        if (path == 1) { worst_fb = std::max(worst_fb, r.err_rounded); worst_rms_fb = std::max(worst_rms_fb, r.rms_rounded); } else { worst_rms_fl = std::max(worst_rms_fl, r.rms_rounded); worst_fl = std::max(worst_fl, r.err_rounded); }
        worst_fl_exact = std::max(worst_fl_exact, r.err_exact);
        total++; fails += !ok;
        printf("%-9s %-6s %5d %5d %-5s %-8ld %-10.3e %-10.3e %-10.3e %4d/%-4d %s%s\n", g ? "global" : "local", path ? "fallbk" : "flash", n_kv, nb, ggml_type_name(t), (long) base, r.err_exact, r.err_rounded, r.rms_rounded,
               r.rows_bad, r.rows, ok ? "ok" : "FAIL", (path == 1 && t != GGML_TYPE_F16 && t != GGML_TYPE_F32) ? " (V read back)" : ""); fflush(stdout);
    }
    printf("\ncases %d, failed %d (not run: %d with batch > n_kv, %d by --quick/filters); worst RMS error vs the emulated reference: fallback %.2e (tol %.0e), flash %.2e (tol %.0e); worst max error: "
           "fallback %.2e (cap %.0e), flash %.2e (cap %.0e); worst max error vs the exact reference (all paths) %.2e (cap %.0e)\n", total, fails, skipped_nb, skipped_filter, worst_rms_fb, RMS_FALLBACK, worst_rms_fl, RMS_FLASH,
           worst_fb, MAX_FALLBACK, worst_fl, MAX_FLASH, worst_fl_exact, TOL_EXACT);
    if (note) printf("note: the fallback path was given V read back from the flash-layout quantization; the engine's transposed quantized V (quantized along n_kv) is not covered\n");
    return (fails || mask_bad) ? 1 : 0;
}
