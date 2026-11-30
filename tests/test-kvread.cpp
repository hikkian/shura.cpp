// SHURA (KVREAD1): the bytes of the K/V of cells a query may not read must not change its output. One ggml_flash_attn_ext_rel node
// (shapes of Inkling 2 Mini: head 128, 24 query heads on 8 K/V heads, extent 1024), K/V of the closed cells filled with zeros
// (reference), random values, huge values (K +-1e4, V +-5e3) and NaN rows. Closed kinds: empty cells, cells of another sequence, cells older than a
// sliding window, and later cells of the batch itself (causality: only the queries before them are compared).
// "far": long K/V (most keys beyond the relative extent), 2048 queries, three sequences in one batch; prints a hash of every
// output, to compare two settings (SHURA_INK_FA_CUTFAR=0 and 1) byte by byte.
// "dfar": compares DFAR off/on on gfx1101 with HIP graphs, including replay after edits to the mask and positions.
// Usage: test-kvread [gpu|cpu|fallback|far|dfar] [verbose]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static const int64_t HS = 128, N_KV_HEADS = 8, N_Q_HEADS = 24, EXTENT = 1024;

enum closed_kind { CK_EMPTY, CK_OTHER, CK_WINDOW, CK_FUTURE, CK_MULTI };
static const char * ck_name[] = { "empty", "other", "window", "future", "multi" };
enum fill_kind { F_ZERO, F_RAND, F_HUGE, F_NAN };
static const char * f_name[] = { "zero", "rand", "huge", "nan" };

struct shape { int64_t used, nb, kv; };

static uint64_t rs;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static float rndf() { return ((float) (int) (rnd() % 2001) - 1000.0f)/1000.0f; }

// runs the node once; out gets [n_q_head*head, nb] floats
static bool run_once(ggml_backend_t backend, ggml_type type, shape sh, closed_kind ck, fill_kind fk, bool cells_mask, int64_t cut,
                     std::vector<float> & out_data, ggml_backend_sched_t sched = nullptr) {
    const int64_t kv = sh.kv, nb = sh.nb, used = sh.used;
    rs = 0x9E3779B97F4A7C15ull ^ (uint64_t) (used*1000003 + nb*10007 + kv*101 + ck);

    ggml_init_params ip = { 1024*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_context * c = ctx.get();

    ggml_tensor * q  = ggml_new_tensor_4d(c, GGML_TYPE_F32, HS, nb, N_Q_HEADS, 1);
    ggml_tensor * k  = ggml_new_tensor_4d(c, type, HS, kv, N_KV_HEADS, 1);
    ggml_tensor * v  = ggml_new_tensor_4d(c, type, HS, kv, N_KV_HEADS, 1);
    ggml_tensor * m  = ggml_new_tensor_2d(c, GGML_TYPE_F16, kv, cells_mask ? 1 : nb);
    ggml_tensor * t  = ggml_new_tensor_3d(c, GGML_TYPE_F32, EXTENT + 1, N_Q_HEADS, nb);
    ggml_tensor * pk = ggml_new_tensor_2d(c, GGML_TYPE_I32, kv, 1);
    ggml_tensor * pq = ggml_new_tensor_2d(c, GGML_TYPE_I32, nb, 1);
    ggml_tensor * s  = ggml_new_tensor_1d(c, GGML_TYPE_F32, N_Q_HEADS);
    for (ggml_tensor * x : { q, k, v, m, t, pk, pq, s }) {
        ggml_set_input(x);
    }
    const float scale = 1.0f/std::sqrt((float) HS);

    ggml_tensor * out = ggml_flash_attn_ext_rel(c, q, k, v, m, t, pk, pq, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, s);
    if (out->op != GGML_OP_FLASH_ATTN_EXT_REL || !ggml_prec_set_acc(out, GGML_PREC_F32)) {
        return false;
    }
    GGML_UNUSED(cells_mask);   // this engine has no one-row mask (DMASK1)
    ggml_set_output(out);
    if (!ggml_backend_supports_op(backend, out)) {
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf;
    if (sched) {
        if (!ggml_backend_sched_alloc_graph(sched, gf) || ggml_backend_sched_get_tensor_backend(sched, out) != backend) {
            return false;
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors(c, backend));
        if (!buf) {
            return false;
        }
    }

    // cells [0, used) hold positions 0..used-1 of the sequence (the batch is the last nb of them), cells [used, kv) are empty
    std::vector<int32_t> vpk(kv, -1), vpq(nb);
    std::vector<char> mine(kv, 0), closed(kv, 0);
    for (int64_t j = 0; j < used; ++j) { vpk[j] = (int32_t) j; mine[j] = 1; }
    for (int64_t i = 0; i < nb; ++i) { vpq[i] = (int32_t) (used - nb + i); }
    const int64_t window = ck == CK_WINDOW ? 64 : 0;
    for (int64_t j = 0; j < kv; ++j) {
        if (ck == CK_OTHER && j < used - nb && j % 7 == 3) { mine[j] = 0; vpk[j] = (int32_t) (rnd() % 4000); }
        if (ck == CK_EMPTY)  { closed[j] = j >= used; }
        if (ck == CK_OTHER)  { closed[j] = j < used - nb && !mine[j]; }
        if (ck == CK_WINDOW) { closed[j] = j < used && vpq[0] - vpk[j] > window; }
        if (ck == CK_FUTURE) { closed[j] = j >= cut && j < used; }
        if (ck == CK_MULTI)  { closed[j] = j >= used; }   // three sequences interleaved: closed to every query only past the used cells
    }
    std::vector<ggml_fp16_t> d((size_t) kv*(cells_mask ? 1 : nb));
    for (int64_t i = 0; i < (cells_mask ? 1 : nb); ++i) {
        for (int64_t j = 0; j < kv; ++j) {
            bool open = cells_mask ? mine[j] : mine[j] && vpk[j] <= vpq[i] && (window == 0 || vpq[i] - vpk[j] <= window);
            if (ck == CK_MULTI) { open = open && (j/37)%3 == (i/5)%3; }
            d[i*kv + j] = ggml_fp32_to_fp16(open ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(m, d.data(), 0, ggml_nbytes(m));
    ggml_backend_tensor_set(pk, vpk.data(), 0, ggml_nbytes(pk));
    ggml_backend_tensor_set(pq, vpq.data(), 0, ggml_nbytes(pq));

    const auto fill_f32 = [](ggml_tensor * x, float amp) {
        std::vector<float> a(ggml_nelements(x));
        for (auto & y : a) { y = amp*rndf(); }
        ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
    };
    fill_f32(q, 2.0f); fill_f32(t, 4.0f); fill_f32(s, 2.0f);
    for (ggml_tensor * x : { k, v }) {
        const bool is_k = x == k;
        std::vector<float> a((size_t) HS*kv*N_KV_HEADS);
        for (auto & y : a) { y = rndf(); }
        const uint64_t keep = rs;
        rs = 0x1234567ull + is_k;
        for (int64_t h = 0; h < N_KV_HEADS; ++h) {
            for (int64_t j = 0; j < kv; ++j) {
                if (!closed[j]) { continue; }
                float * row = a.data() + (h*kv + j)*HS;
                for (int64_t e = 0; e < HS; ++e) {
                    const float r = rndf();
                    row[e] = fk == F_ZERO ? 0.0f : fk == F_HUGE ? (r < 0 ? -1e4f : 1e4f)*(is_k ? 1.0f : 0.5f) : 3.0f*r;
                }
            }
        }
        rs = keep;
        std::vector<uint8_t> packed(ggml_nbytes(x));
        if (type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(a.data(), (ggml_fp16_t *) packed.data(), a.size());
        } else {
            ggml_quantize_chunk(type, a.data(), packed.data(), 0, kv*N_KV_HEADS, HS, nullptr);
        }
        if (fk == F_NAN) {   // the closed rows as bytes 0xFF: NaN for f16 and for the f16 scales of the quantized types
            const size_t row_bytes = ggml_row_size(type, HS);
            for (int64_t h = 0; h < N_KV_HEADS; ++h) {
                for (int64_t j = 0; j < kv; ++j) {
                    if (closed[j]) { memset(packed.data() + (h*kv + j)*row_bytes, 0xFF, row_bytes); }
                }
            }
        }
        ggml_backend_tensor_set(x, packed.data(), 0, packed.size());
    }
    const ggml_status status = sched ? ggml_backend_sched_graph_compute(sched, gf) : ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        printf("compute failed\n");
        exit(2);
    }
    out_data.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, out_data.data(), 0, ggml_nbytes(out));
    return true;
}

static bool test_relative_attention_fallback() {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!cpu) {
        ggml_backend_load_all();
        cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        if (!cpu) {
            return false;
        }
    }

    const shape sh = { 3, 1, 8 };
    std::vector<float> expected, actual;
    if (!run_once(cpu.get(), GGML_TYPE_F16, sh, CK_EMPTY, F_ZERO, false, 0, expected) ||
            !std::all_of(expected.begin(), expected.end(), [](float value) { return std::isfinite(value); })) {
        return false;
    }

    ggml_backend_device device = *ggml_backend_get_device(cpu.get());
    device.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * op) {
        return op->op != GGML_OP_FLASH_ATTN_EXT_REL;
    };
    ggml_backend first = *cpu;
    first.device = &device;
    first.iface.graph_compute = [](ggml_backend_t, ggml_cgraph *) { return GGML_STATUS_FAILED; };

    ggml_backend_t backends[] = { &first, cpu.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false));
    return sched && run_once(cpu.get(), GGML_TYPE_F16, sh, CK_EMPTY, F_ZERO, false, 0, actual, sched.get()) &&
        actual.size() == expected.size() &&
        memcmp(actual.data(), expected.data(), actual.size()*sizeof(float)) == 0;
}

#ifndef _WIN32
struct dfar_shape {
    int keys, n_q, sequences, mask_streams, pos_k_streams;
};

struct dfar_graph_storage {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
};

struct dfar_log_state {
    int selected = 0;
    int replays = 0;
};

static void dfar_log(ggml_log_level level, const char * message, void * user_data) {
    auto & state = *static_cast<dfar_log_state *>(user_data);
    if (strstr(message, "SHURA_INK_ATTN_DFAR=1: using HIP")) {
        ++state.selected;
    }
    if (strcmp(message, "HIP graph replay\n") == 0) {
        ++state.replays;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        fputs(message, stderr);
    }
}

static bool run_dfar_case(ggml_backend_t backend, const dfar_shape & sh, dfar_graph_storage & storage,
                          FILE * reference, bool enabled, const dfar_log_state & log) {
    const int n_kv = GGML_PAD(sh.keys, 256);
    const int n_q = sh.n_q;
    const int n_seq = sh.sequences;
    const int mask_width = n_kv + 2;
    // The TILE fallback scans all 64 rows, including the query padding.
    const int mask_rows = n_q == 63 ? 64 : n_q;
    const ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    storage.ctx.reset(ggml_init(ip));
    ggml_context * c = storage.ctx.get();
    ggml_tensor * q  = ggml_new_tensor_4d(c, GGML_TYPE_F32, HS, n_q, N_Q_HEADS, n_seq);
    ggml_tensor * k  = ggml_new_tensor_4d(c, GGML_TYPE_Q5_0, HS, n_kv, N_KV_HEADS, n_seq);
    ggml_tensor * v  = ggml_dup_tensor(c, k);
    ggml_tensor * m  = ggml_new_tensor_4d(c, GGML_TYPE_F16, mask_width, mask_rows, 1, sh.mask_streams);
    ggml_tensor * t  = ggml_new_tensor_4d(c, GGML_TYPE_F32, EXTENT + 1, N_Q_HEADS, n_q, n_seq);
    ggml_tensor * pk = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_kv, sh.pos_k_streams);
    ggml_tensor * pq = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_q, n_seq);
    ggml_tensor * s  = ggml_new_tensor_1d(c, GGML_TYPE_F32, N_Q_HEADS);
    for (ggml_tensor * x : { q, k, v, m, t, pk, pq, s }) {
        ggml_set_input(x);
    }
    ggml_tensor * out = ggml_flash_attn_ext_rel(c, q, k, v, m, t, pk, pq, 1.0f/std::sqrt(float(HS)), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, s);
    if (!ggml_prec_set_acc(out, GGML_PREC_F32) || !ggml_backend_supports_op(backend, out)) {
        return false;
    }
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, out);
    storage.buffer.reset(ggml_backend_alloc_ctx_tensors(c, backend));
    if (!storage.buffer) {
        return false;
    }

    rs = 0xa5e2;
    for (ggml_tensor * x : { q, t, s, k, v }) {
        const float amp = x == q ? 0.5f : x == t ? 0.2f : x == s ? 0.0f : 1.0f;
        std::vector<float> data(ggml_nelements(x));
        for (float & value : data) {
            value = amp*rndf();
        }
        if (x->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        } else {
            std::vector<uint8_t> packed(ggml_nbytes(x));
            ggml_quantize_chunk(x->type, data.data(), packed.data(), 0, ggml_nrows(x), HS, nullptr);
            ggml_backend_tensor_set(x, packed.data(), 0, packed.size());
        }
    }

    std::vector<int32_t> pos_k(ggml_nelements(pk), -1), pos_q(ggml_nelements(pq));
    const auto closed = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> mask(ggml_nelements(m), closed);
    for (int seq = 0; seq < sh.pos_k_streams; ++seq) {
        int32_t * row = pos_k.data() + seq*n_kv;
        for (int i = 0; i < sh.keys; ++i) {
            row[i] = i + 13*seq;
        }
        if (sh.keys > 299) {
            row[3] = -1;
            row[5] = sh.keys + 100;
            row[299] = sh.keys - 1 + 13*seq;
            if (seq > 0) {
                row[173] = sh.keys - 1 + 13*seq;
            }
        }
    }
    for (int seq = 0; seq < n_seq; ++seq) {
        for (int iq = 0; iq < n_q; ++iq) {
            pos_q[seq*n_q + iq] = sh.keys - n_q + iq + 13*seq;
            if (seq >= sh.mask_streams) {
                continue;
            }
            ggml_fp16_t * row = mask.data() + (seq*mask_rows + iq)*mask_width;
            const int last_key = sh.keys - n_q + iq - 128*seq;
            std::fill_n(row, last_key + 1, ggml_fp16_t{0});
        }
    }
    if (sh.keys > 650) {
        mask[(n_q - 1)*mask_width + 128] = closed;
        mask[384] = 0x8000; // f16 -0
        mask[650] = ggml_fp32_to_fp16(0.125f);
        if (sh.mask_streams > 1) {
            mask[mask_rows*mask_width + 30] = closed;
        }
    }
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    ggml_backend_tensor_set(pk, pos_k.data(), 0, ggml_nbytes(pk));
    ggml_backend_tensor_set(pq, pos_q.data(), 0, ggml_nbytes(pq));

    std::vector<float> output(ggml_nelements(out)), previous(output.size()), expected(output.size());
    const size_t bytes = ggml_nbytes(out);
    for (int step = 0; step < 4; ++step) {
        if (step == 2) {
            // Invalidate OPEN on a previously all-+0 tile.
            mask[0] = ggml_fp32_to_fp16(0.5f);
            if (sh.keys > 7) {
                mask[7] = closed;
            }
            ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
        }
        if (step == 3) {
            // Put a near position in a physically early tile.
            if (sh.keys > 144) {
                pos_k[144] = pos_q[0];
            } else {
                pos_k[0] = -1;
            }
            pos_q[0] += 1;
            ggml_backend_tensor_set(pk, pos_k.data(), 0, ggml_nbytes(pk));
            ggml_backend_tensor_set(pq, pos_q.data(), 0, ggml_nbytes(pq));
        }
        ggml_backend_tensor_memset(out, 0xff, 0, bytes);
        const int replays_before = log.replays;
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        if (log.replays - replays_before != (step >= 2 ? 1 : 0)) {
            fprintf(stderr, "dfar: expected warmup, capture, then replay twice (step %d)\n", step);
            return false;
        }
        ggml_backend_tensor_get(out, output.data(), 0, bytes);
        if (!std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); })) {
            fprintf(stderr, "dfar: non-finite output at step %d\n", step);
            return false;
        }
        if (step && (memcmp(output.data(), previous.data(), bytes) == 0) != (step == 1)) {
            fprintf(stderr, "dfar: unexpected change or ineffective input edit at step %d\n", step);
            return false;
        }
        if (enabled) {
            if (fread(expected.data(), 1, bytes, reference) != bytes) {
                return false;
            }
            const auto diff = std::mismatch(output.begin(), output.end(), expected.begin(), [](const float & a, const float & b) {
                return memcmp(&a, &b, sizeof(float)) == 0;
            });
            if (diff.first != output.end()) {
                uint32_t got, want;
                memcpy(&got, &*diff.first, sizeof(got));
                memcpy(&want, &*diff.second, sizeof(want));
                fprintf(stderr, "dfar: step %d element %zu differs: 0x%08x vs 0x%08x\n",
                        step, size_t(diff.first - output.begin()), unsigned(got), unsigned(want));
                return false;
            }
        } else if (fwrite(output.data(), 1, bytes, reference) != bytes) {
            return false;
        }
        output.swap(previous);
    }
    return true;
}

static bool run_dfar_pass(bool enabled, FILE * reference) {
    if (setenv("SHURA_BASELINE", "0", 1) || setenv("SHURA_INK_FA_GQA", "1", 1) ||
            setenv("SHURA_INK_ATTN_DFAR", enabled ? "1" : "0", 1) || setenv("GGML_CUDA_GRAPH_DEBUG", "1", 1)) {
        return false;
    }
    dfar_log_state log;
    ggml_log_set(dfar_log, &log);
    std::vector<dfar_graph_storage> graphs;
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
    if (!dev) {
        ggml_backend_load_all();
        dev = ggml_backend_dev_by_name("ROCm0");
    }
    ggml_backend_ptr backend(dev ? ggml_backend_dev_init(dev, nullptr) : nullptr);
    bool ok = bool(backend);
    if (!ok) {
        fprintf(stderr, "dfar: requires ROCm0 on gfx1101 with HIP graphs enabled\n");
    }
    const dfar_shape shapes[] = {{1665, 63, 2, 2, 2}, {1, 1, 1, 1, 1}, {1537, 1, 1, 1, 1},
                                 {1665, 8, 1, 1, 1}, {1665, 8, 2, 2, 1}, {1537, 8, 2, 1, 2}};
    for (const dfar_shape & sh : shapes) {
        if (!ok) {
            break;
        }
        ok = run_dfar_case(backend.get(), sh, graphs.emplace_back(), reference, enabled, log);
        const int expected_messages = enabled && sh.n_q <= 8;
        if (ok && log.selected != expected_messages) {
            fprintf(stderr, "dfar: expected %d selection messages, got %d\n", expected_messages, log.selected);
            ok = false;
        }
        if (!ok || enabled) {
            fprintf(stderr, "dfar keys=%d n_q=%d n_seq=%d: %s\n", sh.keys, sh.n_q, sh.sequences, ok ? "PASS" : "FAIL");
        }
    }
    backend.reset(); // Drop the captured graphs before the tensors they use.
    ggml_log_set(nullptr, nullptr);
    return ok;
}

static bool test_dfar(const char * self) {
    // The switches are cached on first use, so start a fresh process for the reference.
    std::unique_ptr<FILE, decltype(&fclose)> reference(tmpfile(), fclose);
    if (!reference) {
        return false;
    }
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) {
        return false;
    }
    char * args[] = { const_cast<char *>(self), const_cast<char *>("dfar"), const_cast<char *>("--reference"), nullptr };
    pid_t pid;
    int err = posix_spawn_file_actions_adddup2(&actions, fileno(reference.get()), STDOUT_FILENO);
    if (!err) {
        err = posix_spawnp(&pid, self, &actions, nullptr, args, environ);
    }
    posix_spawn_file_actions_destroy(&actions);
    if (err) {
        fprintf(stderr, "dfar: could not start reference process: %s\n", strerror(err));
        return false;
    }
    int status;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0 || fseek(reference.get(), 0, SEEK_SET) != 0) {
        return false;
    }
    return run_dfar_pass(true, reference.get()) && fgetc(reference.get()) == EOF && !ferror(reference.get());
}
#endif // _WIN32

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "dfar") {
#ifndef _WIN32
        if (argc == 3 && std::string(argv[2]) == "--reference") {
            return !(run_dfar_pass(false, stdout) && fflush(stdout) == 0);
        }
        const bool ok = test_dfar(argv[0]);
        printf("dfar: %s\n", ok ? "PASS" : "FAIL");
        return !ok;
#else
        fprintf(stderr, "dfar: requires POSIX process spawning\n");
        return 1;
#endif
    }
    if (argc > 1 && std::string(argv[1]) == "fallback") {
        const bool ok = test_relative_attention_fallback();
        printf("relative attention scheduler fallback: %s\n", ok ? "PASS" : "FAIL");
        return !ok;
    }
    const bool far = argc > 1 && std::string(argv[1]) == "far";
    const bool gpu = argc <= 1 || std::string(argv[1]) != "cpu";
    const bool verbose = argc > 2;
    const auto hash = [](const std::vector<float> & a) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < a.size()*sizeof(float); ++i) { h = (h ^ ((const uint8_t *) a.data())[i])*1099511628211ull; }
        return h;
    };
    ggml_backend_ptr backend;
    if (gpu) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) { printf("SKIP: no GPU\n"); return 0; }
        backend.reset(ggml_backend_dev_init(dev, nullptr));
    } else {
        backend.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    }
    // {used cells, queries, cells in the window}; the sizes of the failing server batches are in the list
    const std::vector<shape> near_shapes = { {185, 185, 256}, {441, 256, 512}, {353, 353, 512}, {512, 512, 512}, {1064, 551, 1280}, {700, 64, 768},
                             {701, 65, 768}, {700, 40, 768}, {700, 9, 768}, {700, 4, 768}, {699, 1, 768} };
    const std::vector<shape> far_shapes = { {3000, 2048, 4096}, {3001, 1983, 4096}, {5000, 65, 5120}, {4093, 2048, 4128}, {5111, 1, 5120} };
    const std::vector<shape> & shapes = far ? far_shapes : near_shapes;
    int bad = 0, total = 0;
    for (ggml_type type : { GGML_TYPE_Q5_0, GGML_TYPE_F16 }) {
        for (const shape & sh : shapes) {
            for (int cm = 0; cm < 1; ++cm) {
                for (int ck = 0; ck < (far ? 5 : 4); ++ck) {
                    if (cm && ck == CK_WINDOW) { continue; }       // the one-row mask is for full attention
                    // later cells of the batch: three boundaries, one per residue mod 4
                    std::vector<int64_t> cuts = { 0 };
                    if (ck == CK_FUTURE) {
                        cuts.clear();
                        const int64_t mid = sh.used - sh.nb/2;
                        for (int r = 1; r <= 3; ++r) {
                            const int64_t cut = mid/4*4 + r;
                            if (cut > sh.used - sh.nb && cut < sh.used) { cuts.push_back(cut); }
                        }
                    }
                    for (int64_t cut : cuts) {
                        std::vector<float> ref, got;
                        if (!run_once(backend.get(), type, sh, (closed_kind) ck, F_ZERO, cm, cut, ref)) { continue; }
                        if (far) {
                            printf("hash %s %lld %lld %lld %s zero %lld %016llx\n", ggml_type_name(type), (long long) sh.used, (long long) sh.nb,
                                    (long long) sh.kv, ck_name[ck], (long long) cut, (unsigned long long) hash(ref));
                        }
                        for (int fk = F_RAND; fk <= F_NAN; ++fk) {
                            run_once(backend.get(), type, sh, (closed_kind) ck, (fill_kind) fk, cm, cut, got);
                            if (far) {
                                printf("hash %s %lld %lld %lld %s %s %lld %016llx\n", ggml_type_name(type), (long long) sh.used, (long long) sh.nb,
                                        (long long) sh.kv, ck_name[ck], f_name[fk], (long long) cut, (unsigned long long) hash(got));
                            }
                            const size_t per_q = got.size()/sh.nb;
                            const int64_t n_cmp = ck == CK_FUTURE ? cut - (sh.used - sh.nb) : sh.nb;
                            size_t n_diff = 0, n_nan = 0; int64_t first = -1, last = -1; double max_diff = 0.0;
                            for (int64_t i = 0; i < n_cmp; ++i) {
                                for (size_t e = i*per_q; e < (i + 1)*per_q; ++e) {
                                    if (memcmp(&ref[e], &got[e], sizeof(float)) != 0) {
                                        n_diff++; if (first < 0) { first = i; } last = i;
                                        if (std::isfinite(got[e])) { max_diff = std::max(max_diff, (double) std::fabs(ref[e] - got[e])); }
                                    }
                                    n_nan += !std::isfinite(got[e]) || !std::isfinite(ref[e]);
                                }
                            }
                            total++;
                            const bool fail = n_diff || n_nan;
                            bad += fail;
                            if (fail || verbose) {
                                printf("%-5s used=%4lld nb=%3lld kv=%4lld %s %-6s %-4s cut=%lld: %zu values differ (queries %lld..%lld of %lld; "
                                       "positions %lld..%lld), max %g, non-finite %zu %s\n", ggml_type_name(type), (long long) sh.used,
                                       (long long) sh.nb, (long long) sh.kv, cm ? "cells" : "dense", ck_name[ck], f_name[fk], (long long) cut,
                                       n_diff, (long long) first, (long long) last, (long long) n_cmp,
                                       (long long) (first < 0 ? -1 : sh.used - sh.nb + first), (long long) (last < 0 ? -1 : sh.used - sh.nb + last),
                                       max_diff, n_nan, fail ? "FAIL" : "ok");
                            }
                        }
                    }
                }
            }
        }
    }
    printf("%s: %d of %d cases differ\n", bad ? "FAILED" : "PASSED", bad, total);
    return bad != 0;
}
