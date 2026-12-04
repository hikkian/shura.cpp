// shura-logp: how probable the model finds a given continuation, position by position (exam 3, tiers A and B).
//
//   shura-logp --units IN.jsonl --out OUT.jsonl [--reset full|seq] [--step N] <the usual llama.cpp model and context options>
//
// --step 0 (default): the whole unit is read in batches of -b, the path of prompt reading. --step N: the unit is read like that up to
// the first scored position, the positions after it are given N tokens per call; N = 1 is the path of answer generation (decode).
//
// Input, one unit per line:
//   {"id": "...", "slice": "...", "prompt": "text" | [ids], "target": "text" | [ids], "special": false, "bos": true}
//       the target positions are scored. "special": parse special tokens in both strings; "bos": add_special when the prompt is tokenized.
//   {"id": "...", "slice": "...", "text_file": "path", "window": N, "offset": 0, "score_from": 0, "bos_replace": true, "special": false}
//       tokens [offset, offset + window) of the file; every position >= score_from that has a next token inside the window is scored.
//       With score_from = window/2 and bos_replace this is one chunk of llama-perplexity. A relative path is relative to IN.jsonl.
//
// Output: a header line, then one line per unit (appended as soon as the unit is done; a second run skips finished units, with
// --reset seq it computes them again for the history and writes only the missing ones).
// For every scored position: the input position, the target token, its log probability, the 20 most probable tokens with their log
// probabilities, a 64-bit hash of the raw logits row and the number of NaN/Inf values in the row (then the probabilities are null).
// With --step N, call_ms and call_n record synchronized decode times and token counts after the first scored position.
// SHURA_LOGP_SCORE=0 skips scoring and writes only the unit id, call timing (with --step N), and seconds.
//
// The tool uses only the public llama.h / common interface, so the same executable runs against the libraries of another build of the
// same headers: LD_LIBRARY_PATH=<that build>/bin shura-logp ...  (the header records which libraries were really loaded).

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
extern char ** environ;
#endif

using json = nlohmann::ordered_json;

static constexpr int N_TOP = 20;

struct unit_t {
    std::string              id;
    std::string              slice;
    std::vector<llama_token> tokens;           // everything that is known about the unit
    int                      n_feed     = 0;   // tokens given to the model
    int                      score_from = 0;   // first position whose prediction (of tokens[pos + 1]) is scored
    bool                     bos_replace = false;
};

struct row_t {
    double   lp      = 0.0;
    uint64_t hash    = 0;
    int      n_bad   = 0;
    int      n_top   = 0;
    int      top_id[N_TOP];
    double   top_lp[N_TOP];
};

static uint64_t hash_mix(uint64_t h, uint64_t w) {
    h = (h ^ w) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}

static uint64_t hash_bytes(const void * data, size_t size, uint64_t h = 0xCBF29CE484222325ull) {
    const uint8_t * p = (const uint8_t *) data;
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = hash_mix(h, w);
    }
    uint64_t w = 0;
    if (i < size) {
        std::memcpy(&w, p + i, size - i);
    }
    return hash_mix(hash_mix(h, w), (uint64_t) size);
}

static std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return buf;
}

static bool read_whole_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static void score_row(const float * logits, int n_vocab, int target, row_t & r) {
    r.hash  = hash_bytes(logits, (size_t) n_vocab * sizeof(float));
    r.n_bad = 0;
    r.n_top = 0;
    for (int i = 0; i < n_vocab; ++i) {
        r.n_bad += !std::isfinite(logits[i]);
    }
    if (r.n_bad > 0) {
        return;
    }
    // the N_TOP largest logits, ties by token id: a sorted array, almost every token is rejected by one comparison
    for (int i = 0; i < n_vocab; ++i) {
        const double v = logits[i];
        if (r.n_top == N_TOP && v <= r.top_lp[N_TOP - 1]) {
            continue;
        }
        int k = r.n_top < N_TOP ? r.n_top++ : N_TOP - 1;
        while (k > 0 && r.top_lp[k - 1] < v) {
            r.top_lp[k] = r.top_lp[k - 1];
            r.top_id[k] = r.top_id[k - 1];
            --k;
        }
        r.top_lp[k] = v;
        r.top_id[k] = i;
    }
    const double max = r.top_lp[0];
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum += std::exp((double) logits[i] - max);
    }
    const double lse = max + std::log(sum);
    r.lp = (double) logits[target] - lse;
    for (int k = 0; k < r.n_top; ++k) {
        r.top_lp[k] -= lse;
    }
}

static double round7(double v) {
    return std::nearbyint(v * 1e7) / 1e7;
}

static std::vector<llama_token> tokens_of(const llama_vocab * vocab, const json & v, bool add_special, bool special, const std::string & what) {
    if (v.is_string()) {
        return common_tokenize(vocab, v.get<std::string>(), add_special, special);
    }
    if (!v.is_array()) {
        throw std::runtime_error(what + " must be a string or an array of token ids");
    }
    std::vector<llama_token> out;
    for (const auto & t : v) {
        const int64_t id = t.get<int64_t>();
        if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
            throw std::runtime_error(what + ": token id out of range");
        }
        out.push_back((llama_token) id);
    }
    return out;
}

static std::vector<unit_t> load_units(const llama_vocab * vocab, const std::string & path, int n_ctx, uint64_t & files_hash) {
    std::string content;
    if (!read_whole_file(path, content)) {
        throw std::runtime_error("cannot read " + path);
    }
    files_hash = hash_bytes(content.data(), content.size());

    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "" : path.substr(0, slash + 1);

    std::map<std::string, std::vector<llama_token>> text_cache;
    std::vector<unit_t> units;
    std::set<std::string> ids;
    std::istringstream lines(content);
    std::string line;
    for (int n_line = 1; std::getline(lines, line); ++n_line) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }
        const std::string where = path + ":" + std::to_string(n_line) + ": ";
        try {
            const json j = json::parse(line);
            unit_t u;
            u.id    = j.at("id").get<std::string>();
            u.slice = j.at("slice").get<std::string>();
            const bool is_text = j.contains("text_file");
            const std::set<std::string> known = is_text
                ? std::set<std::string>{ "id", "slice", "text_file", "window", "offset", "score_from", "bos_replace", "special" }
                : std::set<std::string>{ "id", "slice", "prompt", "target", "special", "bos" };
            for (const auto & item : j.items()) {
                if (!known.count(item.key())) {
                    throw std::runtime_error("unknown field \"" + item.key() + "\"");
                }
            }
            const bool special = j.value("special", false);
            if (is_text) {
                std::string file = j.at("text_file").get<std::string>();
                if (!file.empty() && file[0] != '/') {
                    file = dir + file;
                }
                const std::string key = (special ? "1" : "0") + file;
                if (!text_cache.count(key)) {
                    std::string text;
                    if (!read_whole_file(file, text)) {
                        throw std::runtime_error("cannot read " + file);
                    }
                    files_hash = hash_bytes(text.data(), text.size(), files_hash);
                    if (!text.empty() && text.back() == '\n') {
                        text.pop_back(); // as llama.cpp reads a -f file
                    }
                    text_cache[key] = common_tokenize(vocab, text, true, special);
                }
                const auto & all = text_cache[key];
                const int64_t window = j.at("window").get<int64_t>();
                const int64_t offset = j.value("offset", (int64_t) 0);
                if (window < 2 || window > n_ctx || offset < 0 || offset + window > (int64_t) all.size()) {
                    throw std::runtime_error("window " + std::to_string(offset) + "+" + std::to_string(window) + " does not fit the file (" +
                            std::to_string(all.size()) + " tokens) or the context (" + std::to_string(n_ctx) + ")");
                }
                u.tokens.assign(all.begin() + offset, all.begin() + offset + window);
                u.n_feed      = (int) window;
                u.score_from  = j.value("score_from", 0);
                u.bos_replace = j.value("bos_replace", true) && llama_vocab_get_add_bos(vocab);
                if (u.score_from < 0 || u.score_from > u.n_feed - 2) {
                    throw std::runtime_error("score_from out of range");
                }
            } else {
                u.tokens = tokens_of(vocab, j.at("prompt"), j.value("bos", true), special, "prompt");
                const auto target = tokens_of(vocab, j.at("target"), false, special, "target");
                if (u.tokens.empty() || target.empty()) {
                    throw std::runtime_error("prompt and target need at least one token each");
                }
                u.score_from = (int) u.tokens.size() - 1;
                u.tokens.insert(u.tokens.end(), target.begin(), target.end());
                u.n_feed = (int) u.tokens.size() - 1; // the last target token predicts nothing that is scored
                if (u.n_feed > n_ctx) {
                    throw std::runtime_error("the unit is longer than the context");
                }
            }
            if (!ids.insert(u.id).second) {
                throw std::runtime_error("duplicate id " + u.id);
            }
            units.push_back(std::move(u));
        } catch (const std::exception & e) {
            throw std::runtime_error(where + e.what());
        }
    }
    if (units.empty()) {
        throw std::runtime_error("no units in " + path);
    }
    return units;
}

// the llama and ggml libraries this process really loaded, with a hash of their content
static json loaded_libraries() {
    std::set<std::string> paths;
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        const size_t slash = line.find('/');
        if (slash == std::string::npos) {
            continue;
        }
        const std::string path = line.substr(slash);
        const std::string name = path.substr(path.find_last_of('/') + 1);
        if (name.rfind("libllama", 0) == 0 || name.rfind("libggml", 0) == 0) {
            paths.insert(path);
        }
    }
    json libs = json::array();
    for (const auto & path : paths) {
        std::string data;
        const bool ok = read_whole_file(path, data);
        libs.push_back({ { "path", path }, { "hash", ok ? hex64(hash_bytes(data.data(), data.size())) : "unreadable" } });
    }
    return libs;
}

static json environment() {
    std::map<std::string, std::string> vars;
#ifndef _WIN32
    for (char ** e = environ; *e; ++e) {
        const std::string s = *e;
        const size_t eq = s.find('=');
        const std::string key = s.substr(0, eq);
        for (const char * prefix : { "SHURA_", "GGML_", "LLAMA_", "HIP_", "ROCM_", "ROCR_", "CUDA_", "GPU_", "HSA_", "LD_LIBRARY_PATH" }) {
            if (key.rfind(prefix, 0) == 0) {
                vars[key] = eq == std::string::npos ? "" : s.substr(eq + 1);
            }
        }
    }
#endif
    json out = json::object();
    for (const auto & kv : vars) {
        out[kv.first] = kv.second;
    }
    return out;
}

// reads a previous output: returns the finished unit ids and the valid part of the file (a torn last line is dropped)
static bool read_previous(const std::string & path, const json & header, std::set<std::string> & done, std::string & keep) {
    std::string content;
    if (!read_whole_file(path, content) || content.empty()) {
        return true;
    }
    size_t start = 0;
    bool first = true;
    while (start < content.size()) {
        const size_t end = content.find('\n', start);
        if (end == std::string::npos) {
            break; // torn line
        }
        const std::string line = content.substr(start, end - start);
        start = end + 1;
        json j = json::parse(line, nullptr, false);
        if (j.is_discarded()) {
            break;
        }
        if (first) {
            if (!j.contains("header")) {
                LOG_ERR("%s exists and is not a shura-logp output\n", path.c_str());
                return false;
            }
            for (const char * key : { "argv", "env", "libs", "commit", "input_hash", "reset", "step", "ckpt", "n_ctx", "n_batch", "n_ubatch", "n_vocab" }) {
                if (j["header"].value(key, json()) != header.value(key, json())) {
                    LOG_ERR("refusing to continue %s: \"%s\" differs from the run that wrote it\n", path.c_str(), key);
                    return false;
                }
            }
            first = false;
        } else {
            done.insert(j.at("id").get<std::string>());
        }
        keep += line + "\n";
    }
    return true;
}

// SHURA (QWEN4-PORT leak hunt 04.12): SHURA_DUMP=FILE writes, for every graph node whose name contains one of SHURA_DUMP_NAMES
// (comma list, empty = every node), a 64-bit hash of each token's slice of the node's output. Only calls whose positions contain
// SHURA_DUMP_AT (default: every call) are dumped. Compare two units with reports/qwen4/leak/dumpdiff.py. Run with -b equal to -ub
// so that one decode call is one ubatch (the callback then knows the positions). Asking for a node splits the graph there, so a
// short name list changes the computation least.
struct dump_t {
    FILE *                   f    = nullptr;
    std::vector<std::string> names;
    int                      at   = -1;
    std::string              unit;
    int                      p0   = 0;
    int                      n    = 0;
    bool                     on   = false;
    std::vector<uint8_t>     buf;
};
static dump_t g_dump;

static bool dump_wanted(const ggml_tensor * t) {
    if (!g_dump.on || t->name[0] == '\0') {
        return false;
    }
    if (g_dump.names.empty()) {
        return true;
    }
    for (const std::string & s : g_dump.names) {
        if (std::strstr(t->name, s.c_str()) != nullptr) {
            return true;
        }
    }
    return false;
}

static bool dump_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (ask) {
        return dump_wanted(t);
    }
    if (!dump_wanted(t) || !ggml_is_contiguous(t) || g_dump.n <= 1) {
        return true;
    }
    int d = -1;                         // the token dimension: the highest one of size n
    for (int i = GGML_MAX_DIMS - 1; i >= 1; --i) {
        if (t->ne[i] == g_dump.n) {
            d = i;
            break;
        }
    }
    if (d < 0) {
        return true;
    }
    const size_t nb = ggml_nbytes(t);
    g_dump.buf.resize(nb);
    ggml_backend_tensor_get(t, g_dump.buf.data(), 0, nb);
    // token i of dimension d: every block of nb[d] bytes at i*nb[d] + (outer index)*nb[d+1]
    int64_t outer = 1;
    for (int i = d + 1; i < GGML_MAX_DIMS; ++i) {
        outer *= t->ne[i];
    }
    const size_t stride_outer = d + 1 < GGML_MAX_DIMS ? t->nb[d + 1] : 0;
    std::fprintf(g_dump.f, "{\"u\":\"%s\",\"p0\":%d,\"n\":%d,\"name\":\"%s\",\"op\":\"%s\",\"type\":\"%s\",\"buf\":\"%s\",\"w\":\"%s\",\"h\":[",
                 g_dump.unit.c_str(), g_dump.p0, g_dump.n, t->name, ggml_op_desc(t), ggml_type_name(t->type),
                 t->buffer ? ggml_backend_buffer_name(t->buffer) : "-",
                 t->src[0] ? ggml_type_name(t->src[0]->type) : "-");
    for (int i = 0; i < g_dump.n; ++i) {
        uint64_t h = 0xCBF29CE484222325ull;
        for (int64_t o = 0; o < outer; ++o) {
            h = hash_bytes(g_dump.buf.data() + (size_t) i * t->nb[d] + (size_t) o * stride_outer, t->nb[d], h);
        }
        std::fprintf(g_dump.f, "%s\"%s\"", i ? "," : "", hex64(h).c_str());
    }
    std::fprintf(g_dump.f, "]}\n");
    return true;
}

static void print_own_usage(const char * argv0) {
    std::fprintf(stderr, "usage: %s --units IN.jsonl --out OUT.jsonl [--reset full|seq] [--step N] <llama.cpp model and context options>\n",
            argv0);
    std::fprintf(stderr, "  --reset full  clear the memory and its data before every unit (default)\n");
    std::fprintf(stderr, "  --reset seq   only remove the cells of the sequence, the data stays (to catch carry-over between requests)\n");
    std::fprintf(stderr, "  --step 0      read every unit in batches of -b, as a prompt (default)\n");
    std::fprintf(stderr, "  --ckpt B:F    take a window checkpoint B tokens before the first scored position (the middle if there is no room),\n"
                         "                read F tokens more, restore it and read on\n");
    std::fprintf(stderr, "  --step N      after the first scored position give the tokens N per call; N = 1 is the decode path\n");
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string units_path;
    std::string out_path;
    std::string reset = "full";
    std::string step_str = "0";
    std::string ckpt_str = "";
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        std::string * dst = a == "--units" ? &units_path : a == "--out" ? &out_path : a == "--reset" ? &reset
                : a == "--step" ? &step_str : a == "--ckpt" ? &ckpt_str : nullptr;
        if (dst == nullptr) {
            rest.push_back(argv[i]);
        } else if (i + 1 < argc) {
            *dst = argv[++i];
        } else {
            print_own_usage(argv[0]);
            return 1;
        }
    }

    common_params params;
    params.n_ctx  = 4096;
    params.escape = false;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    const bool step_ok = !step_str.empty() && step_str.size() < 7 && step_str.find_first_not_of("0123456789") == std::string::npos;
    const int  step    = step_ok ? std::stoi(step_str) : 0;
    // SHURA (INDEX-TIERB): "--ckpt BACK:FILL", the server's way back to a window checkpoint, inside one unit
    int ckpt_back = 0, ckpt_fill = 0;
    const bool ckpt_ok = ckpt_str.empty() || (std::sscanf(ckpt_str.c_str(), "%d:%d", &ckpt_back, &ckpt_fill) == 2 && ckpt_back > 0 && ckpt_fill > 0);
    if (units_path.empty() || out_path.empty() || (reset != "full" && reset != "seq") || !step_ok || !ckpt_ok || params.n_ctx <= 0) {
        print_own_usage(argv[0]);
        return 1;
    }
    params.n_parallel = 1;
    params.n_batch    = std::min(params.n_batch, params.n_ctx);

    if (const char * dp = getenv("SHURA_DUMP"); dp != nullptr && dp[0] != '\0') {
        g_dump.f = std::fopen(dp, "w");
        if (g_dump.f == nullptr) {
            LOG_ERR("cannot open SHURA_DUMP file %s\n", dp);
            return 1;
        }
        if (const char * nm = getenv("SHURA_DUMP_NAMES"); nm != nullptr && nm[0] != '\0') {
            std::stringstream ss(nm);
            for (std::string s; std::getline(ss, s, ',');) {
                if (!s.empty()) {
                    g_dump.names.push_back(s);
                }
            }
        }
        if (const char * at = getenv("SHURA_DUMP_AT"); at != nullptr && at[0] != '\0') {
            g_dump.at = std::atoi(at);
        }
        if (params.n_batch != params.n_ubatch) {
            LOG_WRN("SHURA_DUMP: -b %d differs from -ub %d, the positions in the dump are per call, not per ubatch\n",
                    params.n_batch, params.n_ubatch);
        }
        params.cb_eval           = dump_cb;
        params.cb_eval_user_data = nullptr;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("unable to load the model or to create the context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_ctx   = (int) llama_n_ctx(ctx);
    const int n_batch = (int) llama_n_batch(ctx);

    std::vector<unit_t> units;
    uint64_t input_hash = 0;
    try {
        units = load_units(vocab, units_path, n_ctx, input_hash);
    } catch (const std::exception & e) {
        LOG_ERR("%s\n", e.what());
        return 1;
    }

    json header;
    header["shura_logp"] = 1;
    header["cmdline"]    = std::vector<std::string>(argv, argv + argc);
    header["argv"]       = std::vector<std::string>(rest.begin() + 1, rest.end()); // without --units, --out, --reset
    header["env"]        = environment();
    header["commit"]     = llama_commit();
    header["build_info"] = llama_build_info();
    header["libs"]       = loaded_libraries();
    header["input_hash"] = hex64(input_hash);
    header["reset"]      = reset;
    header["step"]       = step;
    header["ckpt"]       = ckpt_str;
    header["n_ctx"]      = n_ctx;
    header["n_batch"]    = n_batch;
    header["n_ubatch"]   = (int) llama_n_ubatch(ctx);
    header["n_vocab"]    = n_vocab;
    header["n_top"]      = N_TOP;
    header["n_units"]    = units.size();

    std::set<std::string> done;
    std::string keep;
    if (!read_previous(out_path, header, done, keep)) {
        return 1;
    }
    if (keep.empty()) {
        keep = json({ { "header", header } }).dump() + "\n";
    }
    // rewrite the valid part through a temporary file, then append
    const std::string tmp_path = out_path + ".tmp";
    {
        std::ofstream tmp(tmp_path, std::ios::binary | std::ios::trunc);
        tmp << keep;
        if (!tmp.good()) {
            LOG_ERR("cannot write %s\n", tmp_path.c_str());
            return 1;
        }
    }
    if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        LOG_ERR("cannot write %s\n", out_path.c_str());
        return 1;
    }
    FILE * out = std::fopen(out_path.c_str(), "ab");
    if (out == nullptr) {
        LOG_ERR("cannot append to %s\n", out_path.c_str());
        return 1;
    }

    const char * score_env = std::getenv("SHURA_LOGP_SCORE");
    const bool score = score_env == nullptr || std::strcmp(score_env, "0") != 0;
    const int n_threads = std::max(1, params.cpuparams_batch.n_threads > 0 ? params.cpuparams_batch.n_threads : params.cpuparams.n_threads);
    common_batch batch(ctx);
    size_t  n_done = 0;
    int64_t n_bad_total = 0;
    int64_t n_scored_total = 0;
    int64_t n_input_total = 0;
    const auto t_run = std::chrono::steady_clock::now();

    for (const unit_t & u : units) {
        // with --reset seq the rows may depend on the units before: a resumed run computes the finished ones again (without writing
        // them), so that the next unit sees the same history as in an uninterrupted run
        const bool finished = done.count(u.id) > 0;
        if (finished && reset == "full") {
            ++n_done;
            continue;
        }
        const auto t_unit = std::chrono::steady_clock::now();
        if (reset == "full") {
            llama_memory_clear(llama_get_memory(ctx), true);
        } else {
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        }

        // positions score_from .. n_scored_end - 1 have a next token in u.tokens
        const int score_end = std::min(u.n_feed, (int) u.tokens.size() - 1);
        const int n_scored  = score_end - u.score_from;
        std::vector<row_t> rows(score ? n_scored : 0);
        std::vector<double> call_ms;
        std::vector<int> call_n;

        // the checkpoint position: BACK before the first scored one, or the middle of a unit scored from its start
        const int ck = ckpt_back == 0 ? -1 : u.score_from > ckpt_back ? u.score_from - ckpt_back : u.n_feed / 2;
        bool restored = false;

        for (int p0 = 0, n = 0; p0 < u.n_feed; p0 += n) {
            if (p0 == ck && ck > 0 && !restored) {
                // save the window here, read on without scoring (the ring head moves, as after a generated answer),
                // then go back the way the server does: load the partial state, drop everything from ck on
                std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                if (state.empty() || llama_state_seq_get_data_ext(ctx, state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != state.size()) {
                    LOG_ERR("unit %s: cannot take a checkpoint at position %d\n", u.id.c_str(), ck);
                    std::fclose(out);
                    return 1;
                }
                const int end = ck + ckpt_fill;
                for (int q = ck, m = 0; q < end; q += m) {
                    m = std::min(n_batch, end - q);
                    batch.clear();
                    for (int k = 0; k < m; ++k) {
                        // the tokens of the unit from ck on, repeated when the unit is shorter than the filler
                        batch.add(u.tokens[ck + (q + k - ck) % (u.n_feed - ck)], q + k, 0, false);
                    }
                    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                        LOG_ERR("unit %s: failed to decode the filler at position %d\n", u.id.c_str(), q);
                        std::fclose(out);
                        return 1;
                    }
                }
                if (llama_state_seq_set_data_ext(ctx, state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != state.size() ||
                        !llama_memory_seq_rm(llama_get_memory(ctx), 0, ck, -1)) {
                    LOG_ERR("unit %s: cannot go back to the checkpoint at position %d\n", u.id.c_str(), ck);
                    std::fclose(out);
                    return 1;
                }
                restored = true;
                LOG_INF("unit %s: checkpoint at %d, %zu bytes, restored after %d filler tokens\n", u.id.c_str(), ck, state.size(), ckpt_fill);
            }
            n = std::min(n_batch, u.n_feed - p0);
            if (step > 0) {
                // the first call(s) end with the first scored position, the rest come step by step
                n = p0 <= u.score_from ? std::min(n, u.score_from + 1 - p0) : std::min(n, step);
            }
            if (p0 < ck) {
                n = std::min(n, ck - p0);       // a call ends at the checkpoint position
            }
            batch.clear();
            for (int k = 0; k < n; ++k) {
                const int pos = p0 + k;
                const llama_token id = pos == 0 && u.bos_replace ? llama_vocab_bos(vocab) : u.tokens[pos];
                batch.add(id, pos, 0, pos >= u.score_from);
            }
            if (g_dump.f != nullptr) {
                g_dump.unit = u.id;
                g_dump.p0   = p0;
                g_dump.n    = n;
                g_dump.on   = g_dump.at < 0 || (p0 <= g_dump.at && g_dump.at < p0 + n);
            }
            const bool timed = step > 0 && p0 > u.score_from;
            int rc_dec;
            if (timed) {
                const auto t_call = std::chrono::steady_clock::now();
                rc_dec = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                llama_synchronize(ctx);
                const auto t_end = std::chrono::steady_clock::now();
                call_ms.push_back(std::chrono::duration<double, std::milli>(t_end - t_call).count());
                call_n.push_back(n);
            } else {
                rc_dec = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            }
            if (g_dump.f != nullptr) {
                g_dump.on = false;
                std::fflush(g_dump.f);
            }
            if (rc_dec) {
                LOG_ERR("unit %s: failed to decode at position %d\n", u.id.c_str(), p0);
                std::fclose(out);
                return 1;
            }
            const int first = std::max(p0, u.score_from);
            const int last  = std::min(p0 + n, score_end); // exclusive
            if (!score || first >= last) {
                continue;
            }
            std::vector<const float *> logits;
            for (int pos = first; pos < last; ++pos) {
                logits.push_back(llama_get_logits_ith(ctx, pos - p0));
                if (logits.back() == nullptr) {
                    LOG_ERR("unit %s: no logits at position %d\n", u.id.c_str(), pos);
                    std::fclose(out);
                    return 1;
                }
            }
            const int n_rows = last - first;
            const int n_workers = std::min(n_threads, n_rows);
            std::vector<std::thread> workers;
            for (int w = 0; w < n_workers; ++w) {
                workers.emplace_back([&, w]() {
                    for (int i = w; i < n_rows; i += n_workers) {
                        score_row(logits[i], n_vocab, u.tokens[first + i + 1], rows[first + i - u.score_from]);
                    }
                });
            }
            for (auto & t : workers) {
                t.join();
            }
        }

        if (finished) {
            ++n_done;
            continue;
        }

        int64_t n_bad = 0;
        json j;
        j["id"]      = u.id;
        if (score) {
            j["slice"]   = u.slice;
            j["n_input"] = u.n_feed;
            j["tokens_hash"] = hex64(hash_bytes(u.tokens.data(), u.tokens.size() * sizeof(llama_token)));
            json pos = json::array(), tok = json::array(), lp = json::array(), hash = json::array(), bad = json::array(),
                 top_id = json::array(), top_lp = json::array();
            for (int i = 0; i < n_scored; ++i) {
                const row_t & r = rows[i];
                pos.push_back(u.score_from + i);
                tok.push_back(u.tokens[u.score_from + i + 1]);
                lp.push_back(r.n_bad ? json() : json(round7(r.lp)));
                hash.push_back(hex64(r.hash));
                bad.push_back(r.n_bad);
                json ids = json::array(), lps = json::array();
                for (int k = 0; k < r.n_top; ++k) {
                    ids.push_back(r.top_id[k]);
                    lps.push_back(round7(r.top_lp[k]));
                }
                top_id.push_back(std::move(ids));
                top_lp.push_back(std::move(lps));
                n_bad += r.n_bad > 0;
            }
            j["pos"]    = std::move(pos);
            j["tok"]    = std::move(tok);
            j["lp"]     = std::move(lp);
            j["hash"]   = std::move(hash);
            j["bad"]    = std::move(bad);
            j["top_id"] = std::move(top_id);
            j["top_lp"] = std::move(top_lp);
        }
        if (step > 0) {
            j["call_n"] = call_n;
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_unit).count();
        j["seconds"] = std::round(seconds * 1000.0) / 1000.0;

        std::string line = j.dump();
        if (step > 0) {
            line.pop_back();
            line += ",\"call_ms\":[";
            for (size_t i = 0; i < call_ms.size(); ++i) {
                char ms[64];
                std::snprintf(ms, sizeof(ms), "%.3f", call_ms[i]);
                if (i > 0) {
                    line += ',';
                }
                line += ms;
            }
            line += "]}";
        }
        line += '\n';
        if (std::fwrite(line.data(), 1, line.size(), out) != line.size() || std::fflush(out) != 0) {
            LOG_ERR("cannot write %s\n", out_path.c_str());
            std::fclose(out);
            return 1;
        }
        ++n_done;
        n_bad_total    += n_bad;
        n_scored_total += score ? n_scored : 0;
        n_input_total  += u.n_feed;
        LOG_INF("unit %zu/%zu %s: %d input, %d scored, %lld rows with NaN/Inf, %.2f s\n", n_done, units.size(), u.id.c_str(), u.n_feed,
                score ? n_scored : 0, (long long) n_bad, seconds);
    }

    std::fclose(out);
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run).count();
    LOG_INF("done: %zu units, this run %lld input tokens (%.1f tok/s), %lld scored positions, %lld rows with NaN/Inf, %.1f s\n",
            units.size(), (long long) n_input_total, total > 0 ? n_input_total / total : 0.0, (long long) n_scored_total,
            (long long) n_bad_total, total);

    llama_backend_free();
    return 0;
}
