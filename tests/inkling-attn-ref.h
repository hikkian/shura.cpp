// INK13: reference (plain C++, double accumulation) of the attention of Inkling 2 Mini with the relative-position bias, to compare any attention kernel with.
// The math of src/models/inkling2.cpp (lines 340-373) and src/llama-graph.cpp (build_attn for the Inkling input):
//   logit(i, j, h) = kq_scale * (tau_i * q_i,h) . k_j,kvh(h)  +  bias(i, j, h)  +  mask(i, j)
//   bias(i, j, h)  = (rel_bias_row[row(i, j)] . (tau_i * r_i,h)) - sink_t(i, h)          (row `extent` is the added zero row: bias = -sink_t)
//   row(i, j)      = d if 0 <= d < extent else extent, d = pos_i - pos_j (an empty cell: -1 -> extent)       (llama-kv-cache.cpp:2240-2252)
//   tau_i          = 1 + alpha * log(max((pos_i + 1) / floor, 1)) for a global layer, 1 for a local one (it multiplies q and r)
//   out(i, h)      = sum_j softmax_j(logit) v_j, where the softmax has one more zero logit in the denominator (the sink, passed as 0 after t was subtracted)
// mask(i, j) = 0 for an allowed cell, -inf otherwise: an empty cell, a later position, and for a local layer a distance >= window.
// Header only; used by tests/test-inkling-attn.cpp, meant to be reused by INK5 for the new kernel.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

struct inkling_attn_dims {
    int d = 128, n_head = 24, n_head_kv = 8, n_rel = 16, extent = 1024, window = 1024;
    float alpha = 0.2f, floor_ = 64.0f;     // log-scale parameters of the global layers
};

// the row of the bias table for a query at position pq and a cell at position pk (pk < 0: empty cell)
static inline int inkling_rel_row(int64_t pq, int64_t pk, int extent) {
    const int64_t dist = pk < 0 ? -1 : pq - pk;
    return (dist >= 0 && dist < extent) ? (int) dist : extent;
}

static inline float inkling_tau(int64_t pos, const inkling_attn_dims & m, bool global) {
    if (!global) return 1.0f;
    return 1.0f + m.alpha * std::log(std::fmax((float) (pos + 1) / m.floor_, 1.0f));
}

static inline bool inkling_allowed(int64_t pq, int64_t pk, const inkling_attn_dims & m, bool global) {
    if (pk < 0 || pk > pq) return false;
    return global || (pq - pk) < m.window;
}

// q[nb][n_head][d], k and v [n_kv][n_head_kv][d] (already read back from a quantized cache when it is one), r[nb][n_head][n_rel] (before tau),
// rel_bias[extent][n_rel], sink_t[nb][n_head]; qpos[nb], kpos[n_kv] (-1 = empty); out[nb][n_head][d]
static inline void inkling_attn_reference(const inkling_attn_dims & m, bool global, int nb, int n_kv, const float * q, const float * k, const float * v,
                                          const float * r, const float * rel_bias, const float * sink_t, const int64_t * qpos, const int64_t * kpos,
                                          float kq_scale, float * out, float (*round_bias)(float) = nullptr) {
    // round_bias: applied to the whole additive term (tau*bias - sink_t), the way a kernel that reads it from an f16 mask sees it
    const int group = m.n_head / m.n_head_kv;
    std::vector<double> logit(n_kv);
    for (int i = 0; i < nb; ++i) {
        const double tau = inkling_tau(qpos[i], m, global);
        for (int h = 0; h < m.n_head; ++h) {
            const int kvh = h / group;
            const float * qi = q + ((size_t) i * m.n_head + h) * m.d;
            const float * ri = r + ((size_t) i * m.n_head + h) * m.n_rel;
            double mx = 0.0;                        // the zero sink logit takes part in the maximum
            for (int j = 0; j < n_kv; ++j) {
                if (!inkling_allowed(qpos[i], kpos[j], m, global)) { logit[j] = -INFINITY; continue; }
                const float * kj = k + ((size_t) j * m.n_head_kv + kvh) * m.d;
                double s = 0.0;
                for (int c = 0; c < m.d; ++c) s += (double) qi[c] * kj[c];
                const int row = inkling_rel_row(qpos[i], kpos[j], m.extent);
                double b = 0.0;
                if (row < m.extent) { const float * br = rel_bias + (size_t) row * m.n_rel; for (int c = 0; c < m.n_rel; ++c) b += (double) br[c] * ri[c]; }
                double add = tau * b - sink_t[(size_t) i * m.n_head + h];
                if (round_bias) add = round_bias((float) add);
                logit[j] = kq_scale * tau * s + add;
                if (logit[j] > mx) mx = logit[j];
            }
            double den = std::exp(-mx);             // the sink: exp(0 - mx)
            std::vector<double> acc(m.d, 0.0);
            for (int j = 0; j < n_kv; ++j) {
                if (logit[j] == -INFINITY) continue;
                const double p = std::exp(logit[j] - mx); den += p;
                const float * vj = v + ((size_t) j * m.n_head_kv + kvh) * m.d;
                for (int c = 0; c < m.d; ++c) acc[c] += p * vj[c];
            }
            float * o = out + ((size_t) i * m.n_head + h) * m.d;
            for (int c = 0; c < m.d; ++c) o[c] = (float) (acc[c] / den);
        }
    }
}
