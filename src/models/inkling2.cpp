#include "models.h"
#include "../llama-memory-hybrid-iswa.h"
#include "../../ggml/src/ggml-vulkan/ggml-vulkan-precision.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace {

constexpr unsigned inkling_vulkan_f32 = GGML_VK_F32_MULMAT | GGML_VK_F32_ATTENTION;

// Only the Vulkan backend reads the F32 flag: without a Vulkan device the graph is not walked at all (it is built at every step).
bool inkling_uses_vulkan(const llama_model & model) {
    for (const auto & d : model.devices) {
        if (d.dev && std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d.dev)), "Vulkan") == 0) {
            return true;
        }
    }
    return false;
}

void inkling_set_vulkan_precision(const llama_model & model, ggml_cgraph * graph, ggml_tensor * output) {
    if (!inkling_uses_vulkan(model)) {
        return;
    }
    const auto mark = [](ggml_tensor * node) {
        if (((inkling_vulkan_f32 & GGML_VK_F32_MULMAT) &&
             (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID)) ||
            ((inkling_vulkan_f32 & GGML_VK_F32_ATTENTION) && node->op == GGML_OP_FLASH_ATTN_EXT)) {
            node->flags |= GGML_VK_TENSOR_FLAG_F32;
        }
    };

    std::unordered_set<ggml_tensor *> seen;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        mark(node);
        seen.insert(node);
    }

    // The caller expands the logits after adding pooling.
    std::vector<ggml_tensor *> pending;
    if (output) {
        pending.push_back(output);
    }
    while (!pending.empty()) {
        auto * node = pending.back();
        pending.pop_back();
        if (seen.insert(node).second) {
            mark(node);
            for (auto * src : node->src) {
                if (src) {
                    pending.push_back(src);
                }
            }
        }
    }
}

class inkling2_input_last_rows : public llm_graph_input_i {
public:
    inkling2_input_last_rows(uint32_t n_past, uint32_t n_rollback) : n_past(n_past), n_rollback(n_rollback) {}

    void build(ggml_context * ctx, const llama_ubatch & ubatch) {
        const auto rows = select(ubatch);
        attn = build_ids(ctx, rows.attn.size(), ubatch.n_tokens, "inkling2_attn_rows");
        ffn  = build_ids(ctx, rows.ffn.size(),  ubatch.n_tokens, "inkling2_ffn_rows");
    }

    void set_input(const llama_ubatch * ubatch) override {
        if (!attn && !ffn) {
            return;
        }
        const auto rows = select(*ubatch);
        set_ids(attn, rows.attn);
        set_ids(ffn,  rows.ffn);
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto rows = select(params.ubatch);
        return rows.attn.size() == size_t(attn ? attn->ne[0] : params.ubatch.n_tokens) &&
               rows.ffn.size()  == size_t(ffn  ? ffn->ne[0]  : params.ubatch.n_tokens);
    }

    ggml_tensor * attn = nullptr;
    ggml_tensor * ffn  = nullptr;

private:
    using row_ids = std::vector<int32_t>;

    struct selected_rows {
        row_ids attn;
        row_ids ffn;
    };

    selected_rows select(const llama_ubatch & ubatch) const {
        const uint32_t n = ubatch.n_seq_tokens;
        const uint32_t tail = std::min<uint64_t>(n, uint64_t(n_past) + n_rollback);
        std::vector<bool> need_ffn(ubatch.n_tokens);

        // The recurrent batch stores each sequence set in one contiguous run, in convolution order.
        for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
            const uint32_t base = s*n;
            uint32_t remaining = tail;
            for (uint32_t t = n; t > 0; --t) {
                const uint32_t i = base + t - 1;
                if (ubatch.output[i]) {
                    remaining = std::max(remaining, n_past + 1);
                }
                if (remaining > 0) {
                    need_ffn[i] = true;
                    --remaining;
                }
            }
        }

        // Keep batched matmuls out of the small-batch vector kernels.
        pad_rows(need_ffn, 16);

        std::vector<bool> need_attn(ubatch.n_tokens);
        for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
            const uint32_t base = s*n;
            uint32_t remaining = 0;
            for (uint32_t t = n; t > 0; --t) {
                const uint32_t i = base + t - 1;
                if (need_ffn[i]) {
                    remaining = n_past + 1;
                }
                if (remaining > 0) {
                    need_attn[i] = true;
                    --remaining;
                }
            }
        }

        // Keep the same side of the relative flash attention dispatch threshold.
        if (ubatch.n_tokens >= 64) {
            pad_rows(need_attn, 64);
        }

        return { collect_rows(need_attn), collect_rows(need_ffn) };
    }

    static void pad_rows(std::vector<bool> & rows, size_t minimum) {
        size_t count = std::count(rows.begin(), rows.end(), true);
        for (size_t i = 0; count < minimum && i < rows.size(); ++i) {
            if (!rows[i]) {
                rows[i] = true;
                ++count;
            }
        }
    }

    static row_ids collect_rows(const std::vector<bool> & rows) {
        row_ids ids;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i]) {
                ids.push_back(static_cast<int32_t>(i));
            }
        }
        return ids;
    }

    static ggml_tensor * build_ids(ggml_context * ctx, size_t count, uint32_t n_tokens, const char * name) {
        if (count == n_tokens) {
            return nullptr;
        }
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
        ggml_set_input(ids);
        ggml_set_name(ids, name);
        return ids;
    }

    static void set_ids(ggml_tensor * ids, const row_ids & rows) {
        if (ids) {
            GGML_ASSERT(ids->ne[0] == int64_t(rows.size()));
            ggml_backend_tensor_set(ids, rows.data(), 0, ggml_nbytes(ids));
        }
    }

    const uint32_t n_past;
    const uint32_t n_rollback;
};

} // namespace

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

// SHURA (INK6b): one mul_mat for the projections that read the same input, from one stacked weight
static bool ink_proj_fused() {
    static const bool fused = []() { const char * e = getenv("SHURA_INK_PROJ_FUSED"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();
    return fused;
}

// SHURA (INK6b C2): the Q, K and V controllers of a looped layer in one batch, from one stacked weight per kind
bool ink_ctrl_group_enabled() {
    static const bool group = []() { const char * e = getenv("SHURA_INK_CTRL_GROUP"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();
    return group;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, 0);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        // the Q, relative table and gate projections read the Q input, K and V their own: in a SWA layer all of them read the same one.
        // Those of one quantized type become row views of one stacked weight (SHURA_INK_PROJ_FUSED=0 keeps them apart).
        // In a full-attention layer K and V have inputs of their own: only the Q group is stacked, so a stack never holds weights
        // that read different inputs. (BF16 tensors are never stacked: only quantized types are.)
        if (hparams.is_swa(i)) {
            create_tensors_stacked(i, n_embd, {
                { LLM_TENSOR_ATTN_Q,    n_embd_head*n_head,    &layer.wq        },
                { LLM_TENSOR_ATTN_REL,  n_rel*n_head,          &layer.attn_rel  },
                { LLM_TENSOR_ATTN_GATE, n_embd_head*n_head,    &layer.wqkv_gate },
                { LLM_TENSOR_ATTN_K,    n_embd_head*n_head_kv, &layer.wk        },
                { LLM_TENSOR_ATTN_V,    n_embd_head*n_head_kv, &layer.wv        },
            }, "attn", ink_proj_fused());
        } else {
            create_tensors_stacked(i, n_embd, {
                { LLM_TENSOR_ATTN_Q,    n_embd_head*n_head,    &layer.wq        },
                { LLM_TENSOR_ATTN_REL,  n_rel*n_head,          &layer.attn_rel  },
                { LLM_TENSOR_ATTN_GATE, n_embd_head*n_head,    &layer.wqkv_gate },
            }, "attn", ink_proj_fused());
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        }
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, 0);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, 0);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, 0);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    static const bool fused = []() { const char * e = getenv("SHURA_INK_CLIP_FUSED"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();
    if (fused) {
        return ggml_clip_norm(ctx0, cur, scale, threshold);
    }

    // the chain of nine operations (SHURA_INK_CLIP_FUSED=0)
    if (!ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx0, cur); // a row slice of a stacked projection (SHURA_INK_PROJ_FUSED)
    }
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    ggml_tensor * norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)));
    norm = ggml_scale_bias(ctx0, norm, 1.0f, 1e-6f);

    ggml_tensor * factor = ggml_div(ctx0, ggml_fill(ctx0, norm, threshold), norm);

    return ggml_mul(ctx0, cur, ggml_clamp(ctx0, factor, 0.0f, 1.0f));
}

// SHURA (INK6): rms_norm of every block once, stacked along dim 1 by one concat per new block (the concat chain of mix() used to be
// rebuilt for every layer: one kernel launch per block per mix); memoized on the sequence of blocks
ggml_tensor * llama_model_inkling2::graph::stack_blocks(const std::vector<ggml_tensor *> & blocks) {
    if (blocks.empty()) {
        return nullptr;
    }
    std::vector<const ggml_tensor *> key(blocks.begin(), blocks.end());
    auto it = stack_memo.find(key);
    if (it != stack_memo.end()) {
        return it->second;
    }
    ggml_tensor * last = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, blocks.back(), n_embd, 1, n_tokens), 1e-6f);
    ggml_tensor * res = last;
    if (blocks.size() > 1) {
        res = ggml_concat(ctx0, stack_blocks(std::vector<ggml_tensor *>(blocks.begin(), blocks.end() - 1)), last, 1);
    }
    stack_memo[key] = res;
    return res;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    static const bool fused = []() { const char * e = getenv("SHURA_INK_MIX_FUSED"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();
    if (fused) {
        return ggml_depth_mix(ctx0, stack_blocks(blocks), cur, query, 1e-6f);
    }

    static const bool stack = []() { const char * e = getenv("SHURA_INK_MIX_STACK"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();
    ggml_tensor * states;
    if (stack) {
        // the order of the entries does not matter (a softmax over them and a sum weighted by it): the blocks first, cur last
        states = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), 1e-6f);
        if (ggml_tensor * stacked = stack_blocks(blocks)) {
            states = ggml_concat(ctx0, stacked, states, 1);
        }
    } else {
        states = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
        for (ggml_tensor * block : blocks) {
            states = ggml_concat(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), states, 1);
        }
        states = ggml_rms_norm(ctx0, states, 1e-6f);
    }

    ggml_tensor * queries = ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset,
        ggml_tensor * residual) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    static const bool fused = []() { const char * e = getenv("SHURA_INK_CONV_FUSED"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();
    static const bool fused_state = []() { const char * e = getenv("SHURA_INK_CONV_STATE"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();
    // SHURA (INK6b): the fused kernel reads the input with its strides, the other paths reshape it and need it contiguous
    // (a row slice of a stacked projection with more than one token is not)
    if (!(fused && fused_state && n_conv > 1 && state->type == GGML_TYPE_F32) && !ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx0, cur);
    }
    ggml_tensor * taps = fused && dynamic ? ggml_reshape_3d(ctx0, dynamic, n_conv, dynamic->ne[0]/n_conv, n_tokens) : nullptr;
    const float scale = 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1);
    const size_t state_offset = offset*(n_conv - 1)*ggml_element_size(state);

    if (fused && fused_state && n_conv > 1 && state->type == GGML_TYPE_F32) {
        const int64_t n_snapshots = std::min(n_seq_tokens, (int64_t) cparams.n_rs_seq + 1);
        ggml_tensor * packed = ggml_ssm_conv_fused_state(ctx0, past, weight, taps, cur, scale, n_snapshots, residual);

        const int64_t state_width = (n_conv - 1)*n_channels;
        const size_t snapshot_row = ggml_row_size(packed->type, state_width);
        ggml_tensor * snapshots = ggml_view_3d(ctx0, packed, state_width, n_seqs, n_snapshots,
                snapshot_row, n_seqs*snapshot_row, ggml_row_size(packed->type, n_channels*n_tokens));

        // Slot zero is the latest history; older snapshots are one cache plane apart.
        const size_t row_size = state->nb[1];
        const size_t slot_size = (size_t) inp->mctx->get_size()*row_size;
        ggml_tensor * slots = ggml_view_3d(ctx0, state, state_width, n_seqs, n_snapshots,
                row_size, slot_size, inp->mctx->get_head()*row_size + state_offset);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, snapshots, slots));

        return ggml_view_2d(ctx0, packed, n_channels, n_tokens, ggml_row_size(packed->type, n_channels), 0);
    }

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, state_offset);

    if (fused) {
        return ggml_ssm_conv_fused(ctx0, x, weight, taps, cur, scale, residual);
    }

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), scale);
    return residual ? ggml_add(ctx0, residual, out) : out;
}

static bool ink_ctrl_fused() {
    static const bool fused = []() { const char * e = getenv("SHURA_INK_CTRL_FUSED"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();
    return fused;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    ggml_tensor * gate = ink_ctrl_fused() ? ggml_rms_norm_concat(ctx0, cur, message, 1e-6f) :
        ggml_concat(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f), ggml_rms_norm(ctx0, message, 1e-6f), 0);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain_pre   = build_lora_mm(loop.ctrl_gain[ctrl],   gate);
    ggml_tensor * forget_pre = build_lora_mm(loop.ctrl_forget[ctrl], gate);
    if (ink_ctrl_fused()) {
        return ggml_loop_gate(ctx0, cur, message, gain_pre, forget_pre);
    }

    ggml_tensor * gain   = ggml_tanh(ctx0, gain_pre);
    ggml_tensor * forget = ggml_tanh(ctx0, forget_pre);
    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

bool llama_model_inkling2::graph::plain_weight(ggml_tensor * w) const {
    if (model.get_w_scale(w) || prec_policy.prec_acc.count(w) || prec_policy.prec_src1.count(w) ||
            (hdmd && hdmd->rot.count(w)) || w->type == GGML_TYPE_NVFP4) {
        return false;
    }
    for (const auto & lora : *loras) {
        if (lora.first->get_weight(w)) {
            return false;
        }
    }
    return true;
}

bool llama_model_inkling2::graph::control_group_ok(const loop_layer & loop, int il) const {
    if (!ink_ctrl_group_enabled() || !ink_ctrl_fused()) {
        return false;
    }

    // The batched mul_mat must pick the kernel of the single one and sum in the same order. HIP on RDNA and CUDA run an F32 weight with
    // up to 8 (HIP, MMVF_MAX_BATCH_SIZE) or 3 (CUDA with tensor cores) columns by the vector kernel, whose launch for a batch only adds
    // a grid dimension; beyond that the single product is cuBLAS sgemm and the batched one strided-batched gemm, which need not agree
    // to the last bit. The CPU computes every output alone. SHURA_INK_CTRL_GROUP_MAX overrides the limit.
    static const int64_t max_env = []() { const char * e = getenv("SHURA_INK_CTRL_GROUP_MAX"); return e ? atoll(e) : -1ll; }();
    int64_t max_tokens = INT64_MAX;
    if (max_env >= 0) {
        max_tokens = max_env;
    } else if (auto dev = model.dev_layer(il)) {
        if (auto reg = ggml_backend_dev_backend_reg(dev)) {
            const char * name = ggml_backend_reg_name(reg);
            max_tokens = std::strcmp(name, "ROCm") == 0 ? 8 : (std::strcmp(name, "CUDA") == 0 ? 3 : INT64_MAX);
        }
    }
    if (n_tokens > max_tokens) {
        return false;
    }

    // the three weights of each kind: rows of one stacked tensor, one after another, the same plain F32 matrix
    const ggml_tensor * const * kinds[3] = { loop.ctrl_down, loop.ctrl_gain, loop.ctrl_forget };
    for (const ggml_tensor * const * kind : kinds) {
        const ggml_tensor * q = kind[LOOP_CTRL_Q];
        if (!q || !q->view_src || q->op != GGML_OP_NONE) {
            return false;
        }
        for (int j = 0; j < 3; ++j) {
            const ggml_tensor * w = kind[LOOP_CTRL_Q + j];
            if (!w || w->view_src != q->view_src || w->op != GGML_OP_NONE || w->type != GGML_TYPE_F32 || !ggml_are_same_shape(w, q) ||
                    !ggml_is_contiguous(w) || w->view_offs != q->view_offs + j*ggml_nbytes(q) || !plain_weight(const_cast<ggml_tensor *>(w))) {
                return false;
            }
        }
        // the stacked parent holds exactly these rows (all of its parts are read as one batch)
        if (ggml_nbytes(q->view_src) != 3*ggml_nbytes(q) || q->view_offs != 0) {
            return false;
        }
    }
    return true;
}

ggml_tensor * llama_model_inkling2::graph::control_group(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop) {
    GGML_ASSERT(cur->ne[2] == 3 && message->ne[2] == 3);

    // [n_in, n_out, 3]: the three parts of the stacked parent, a view of it
    const auto weights = [&](ggml_tensor * const * kind) {
        ggml_tensor * q = kind[LOOP_CTRL_Q];
        return ggml_view_3d(ctx0, q->view_src, q->ne[0], q->ne[1], 3, q->nb[1], q->nb[1]*q->ne[1], q->view_offs);
    };

    // the same operations as control(), each over the batch of three controllers
    ggml_tensor * gate = ggml_rms_norm_concat(ctx0, cur, message, 1e-6f);
    gate = ggml_mul_mat(ctx0, weights(loop.ctrl_down), gate);

    ggml_tensor * gain_pre   = ggml_mul_mat(ctx0, weights(loop.ctrl_gain),   gate);
    ggml_tensor * forget_pre = ggml_mul_mat(ctx0, weights(loop.ctrl_forget), gate);
    return ggml_loop_gate(ctx0, cur, message, gain_pre, forget_pre);
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    attn = inp->get_attn();
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    return cur;
}

void llama_model_inkling2::graph::build_last_layer_inputs(int il) {
    static const bool enabled = [] {
        const char * env = std::getenv("SHURA_INK_LAST_ROWS");
        return !ggml_shura_baseline() && (!env || std::strcmp(env, "0") != 0);
    }();

    if (!enabled || il < 0 || !inp_out_ids || n_tokens <= 16 || n_tokens > INT32_MAX || n_outputs == n_tokens || hparams.is_swa(il) ||
            !inp->rel_fa || !cparams.causal_attn || cparams.training || cparams.embeddings || cparams.embeddings_nextn ||
            params_patch_exposure || cparams.moe_random_routing || cparams.cb_eval ||
            std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool tap) { return tap; })) {
        return;
    }

    GGML_ASSERT(ubatch.output && ubatch.equal_seqs() && n_tokens == int64_t(ubatch.n_seqs)*ubatch.n_seq_tokens);
    auto rows = std::make_unique<inkling2_input_last_rows>(hparams.n_shortconv_l_cache - 1, cparams.n_rs_seq);
    rows->build(ctx0, ubatch);
    last_layer = il;
    attn_rows = rows->attn;
    ffn_rows  = rows->ffn;
    res->add_input(std::move(rows));
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    static const bool dedupe = []() { const char * e = getenv("SHURA_INK_DEDUPE"); return !ggml_shura_baseline() && !(e && e[0] == '0'); }();

    static const bool conv_res = []() { const char * e = getenv("SHURA_INK_CONV_RES"); return !ggml_shura_baseline() && e && e[0] == '1'; }();

    static const int lanes_mode = [] {
        const char * env = std::getenv("SHURA_INK_LANES");
        if (ggml_shura_baseline() || !env || std::getenv("GGML_CUDA_DISABLE_GRAPHS")) {
            return 0;
        }
        return std::strcmp(env, "2") == 0 ? 2 : (std::strcmp(env, "1") == 0 ? 1 : 0);
    }();
    int lanes = 0;
    if (lanes_mode && n_tokens == 1 && inp->rel_fa && !cparams.training && !cparams.cb_eval) {
        auto dev = model.dev_layer(il);
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg && std::strcmp(ggml_backend_reg_name(reg), "ROCm") == 0) {
            lanes = lanes_mode;
        }
    }

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    ggml_tensor * rows_attn = il == last_layer ? attn_rows : nullptr;
    ggml_tensor * rows_ffn  = il == last_layer ? ffn_rows  : nullptr;
    const int64_t n_queries = rows_attn ? rows_attn->ne[0] : n_tokens;

    auto restore_rows = [&](ggml_tensor * x, ggml_tensor * rows) {
        if (!rows) {
            return x;
        }
        // Keep the time axis of the convolution, including gaps between selected rows.
        auto * full = ggml_new_tensor_2d(ctx0, x->type, x->ne[0], n_tokens);
        return ggml_set_rows(ctx0, ggml_fill(ctx0, full, 0.0f), x, rows);
    };

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        ggml_tensor * view = ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[2], ctrl*messages->nb[1]);
        return ink_ctrl_fused() ? view : ggml_cont(ctx0, view);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;
    const bool starts_block = ip % hparams.attn_res_block_size == 0;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    // SHURA (INK6b C2): the controllers of Q, K and V in one batch (5 launches, not 15); then the inputs are read from the depth mix
    // in place (a strided batch, a SWA layer's one input repeated with stride 0), not copied first
    const bool group = messages && lanes == 0 && (!is_swa || dedupe) &&
            control_group_ok(*loop, il);
    ggml_tensor * inputs3 = nullptr;
    if (layer.attn_res_query) {
        static const bool mix_slice = []() { const char * e = getenv("SHURA_INK_MIX_SLICE"); return !ggml_shura_baseline() && e && e[0] == '1'; }();
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        if (group) {
            GGML_ASSERT(mixed->ne[1] == (is_swa ? 1 : 3));
            inputs3 = ggml_view_3d(ctx0, mixed, n_embd, n_tokens, 3, mixed->nb[2], is_swa ? 0 : mixed->nb[1], 0);
        } else {
            for (int j = 0; j < 3; ++j) {
                if (dedupe && is_swa && j > 0) {
                    inputs[j] = inputs[0];
                } else {
                    ggml_tensor * view = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[1]);
                    inputs[j] = mix_slice && ggml_is_contiguous(view) ? view : ggml_cont(ctx0, view);
                }
            }
        }
    } else if (group) {
        inputs3 = ggml_view_3d(ctx0, cur, n_embd, n_tokens, 3, cur->nb[1], 0, 0);
    }

    if (group) {
        ggml_tensor * messages3 = ggml_view_3d(ctx0, messages, n_embd, n_tokens, 3, messages->nb[2], messages->nb[1], LOOP_CTRL_Q*messages->nb[1]);
        static_assert(LOOP_CTRL_Q == 0 && LOOP_CTRL_K == 1 && LOOP_CTRL_V == 2, "the Q, K and V messages are consecutive");
        ggml_tensor * out = control_group(inputs3, messages3, *loop);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_view_2d(ctx0, out, n_embd, n_tokens, out->nb[1], j*out->nb[2]);
        }
    } else if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        if (rows_attn) {
            inputs[0] = ggml_get_rows(ctx0, inputs[0], rows_attn);
        }
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // SHURA (INK6b): the projections that read one input and are rows of one stacked weight come from one mul_mat; the output of
    // each is a strided view of its result, a row slice [n_out of this weight, n_tokens] of [sum of the n_out, n_tokens]
    struct fused_slice { ggml_tensor * res; size_t offs; };
    std::map<const ggml_tensor *, fused_slice> fused_out;
    // batches of up to 8 tokens only: at 512 tokens the stacked matrix gave different logits bytes (mmq path)
    if (ink_proj_fused() && lanes == 0 && ubatch.n_tokens <= 8) {
        // a weight with a scale, a precision policy, a rotation or an adapter needs more than the plain product
        const auto plain = [&](ggml_tensor * w) { return plain_weight(w); };

        struct request { ggml_tensor * w; ggml_tensor * in; };
        std::vector<request> requests;
        // one adapter, scale or policy on any of the layer's projection weights: the whole layer keeps separate mul_mats
        bool all_plain = true;
        for (const request & r : { request{ layer.wq, inputs[0] }, request{ layer.attn_rel, inputs[0] }, request{ layer.wqkv_gate, inputs[0] },
                                   request{ layer.wk, inputs[1] }, request{ layer.wv,        inputs[2] } }) {
            all_plain = all_plain && plain(r.w);
            if (r.w->view_src && ggml_is_contiguous(r.w) && r.w->op == GGML_OP_NONE) {
                requests.push_back(r);
            }
        }
        if (!all_plain) {
            requests.clear();
        }
        // by stacked weight and position in it, then split into runs of neighbours that read the same input
        std::sort(requests.begin(), requests.end(), [](const request & a, const request & b) {
            return a.w->view_src != b.w->view_src ? a.w->view_src < b.w->view_src : a.w->view_offs < b.w->view_offs;
        });
        for (size_t first = 0; first < requests.size(); ) {
            size_t last = first + 1;
            while (last < requests.size() && requests[last].w->view_src == requests[first].w->view_src &&
                    requests[last].in == requests[first].in &&
                    requests[last].w->view_offs == requests[last - 1].w->view_offs + ggml_nbytes(requests[last - 1].w)) {
                ++last;
            }
            if (last - first > 1) {
                ggml_tensor * stacked = requests[first].w->view_src;
                const size_t  begin   = requests[first].w->view_offs;
                const size_t  end     = requests[last - 1].w->view_offs + ggml_nbytes(requests[last - 1].w);
                ggml_tensor * w = begin == 0 && end == ggml_nbytes(stacked) ? stacked :
                        ggml_view_2d(ctx0, stacked, stacked->ne[0], (end - begin)/stacked->nb[1], stacked->nb[1], begin);
                ggml_tensor * res = ggml_mul_mat(ctx0, w, requests[first].in);
                size_t offs = 0;
                for (size_t k = first; k < last; ++k) {
                    fused_out[requests[k].w] = { res, offs };
                    offs += requests[k].w->ne[1]*sizeof(float);
                }
            }
            first = last;
        }
    }

    // the output of weight w on input in: [n_out, n tokens] ...
    const auto project = [&](ggml_tensor * w, ggml_tensor * in) -> ggml_tensor * {
        const auto it = fused_out.find(w);
        if (it == fused_out.end()) {
            return build_lora_mm(w, in);
        }
        return ggml_view_2d(ctx0, it->second.res, w->ne[1], it->second.res->ne[1], it->second.res->nb[1], it->second.offs);
    };
    // ... or [a, b, c] (a*b == n_out) in place of the reshape, which would need the slice contiguous
    const auto project_3d = [&](ggml_tensor * w, ggml_tensor * in, int64_t a, int64_t b, int64_t c) -> ggml_tensor * {
        const auto it = fused_out.find(w);
        if (it == fused_out.end()) {
            return ggml_reshape_3d(ctx0, build_lora_mm(w, in), a, b, c);
        }
        GGML_ASSERT(a*b == w->ne[1] && c == it->second.res->ne[1]);
        return ggml_view_3d(ctx0, it->second.res, a, b, c, a*sizeof(float), it->second.res->nb[1], it->second.offs);
    };

    // self-attention
    {
        const auto mark_lane = [&](int first, int lane) {
            for (int i = first; i < ggml_graph_n_nodes(gf); ++i) {
                ggml_graph_node(gf, i)->graph_lane = lane;
            }
        };
        const auto expand_lane = [&](ggml_tensor * t, int lane) {
            const int first = ggml_graph_n_nodes(gf);
            ggml_build_forward_expand(gf, t);
            mark_lane(first, lane);
        };
        const auto fork = [&] {
            // Q, the relative table and the output gate share this input.
            ggml_build_forward_expand(gf, inputs[0]);
            if (!is_swa) {
                ggml_build_forward_expand(gf, tau);
            }
            ggml_graph_node(gf, -1)->graph_lane = GGML_GRAPH_LANE_FORK;
        };

        ggml_tensor * Qcur = lanes ? build_lora_mm(layer.wq, inputs[0]) : nullptr;
        if (lanes == 2) {
            // Queue Q while the other streams prepare their projection inputs.
            fork();
            expand_lane(Qcur, 1);
            expand_lane(inputs[1], 2);
            expand_lane(inputs[2], 3);
        }
        int first = ggml_graph_n_nodes(gf);
        ggml_tensor * Kcur = convolve(project(layer.wk, inputs[1]), layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
        if (lanes == 2) {
            mark_lane(first, 2);
            first = ggml_graph_n_nodes(gf);
        }
        ggml_tensor * Vcur = convolve(project(layer.wv, inputs[2]), layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);
        if (lanes == 2) {
            mark_lane(first, 3);
        } else if (lanes == 1) {
            // Keep the already expanded K/V convolution state stores on stream 0.
            fork();
        }

        ggml_tensor * Rcur = lanes ? build_lora_mm(layer.attn_rel, inputs[0]) : nullptr;

        Qcur = clip(lanes ? ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_queries) :
                project_3d(layer.wq, inputs[0], n_embd_head, n_head, n_queries), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(lanes ? ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_queries) :
                project_3d(layer.attn_rel, inputs[0], hparams.n_relative, n_head, n_queries), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            ggml_tensor * tau_cur = tau;
            if (rows_attn) {
                tau_cur = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, tau, 1, n_tokens), rows_attn);
                tau_cur = ggml_reshape_3d(ctx0, tau_cur, 1, 1, n_queries);
            }
            Qcur = ggml_mul(ctx0, Qcur, tau_cur);
            Rcur = ggml_mul(ctx0, Rcur, tau_cur);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);

        // project r on the bias table first; the bias of every distance is read inside flash attention (INK5)
        ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_queries));

        ggml_tensor * zero_sink = nullptr;
        if (dedupe) {
            auto & cached = zero_sinks[n_head];
            if (!cached) {
                cached = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
            }
            zero_sink = cached;
        } else {
            zero_sink = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }

        ggml_tensor * gate = nullptr;
        if (inp->rel_fa) {
            // table: [extent + 1, n_head, n_queries]; the kernel finds the row from the positions of the query and of the cell
            cb(table, "rel_table", il);
            // the sink is the zero logit: the sink projection is already subtracted in the table
            sinks = zero_sink;
            if (lanes) {
                expand_lane(table, 2);
                if (lanes == 2) {
                    gate = build_lora_mm(layer.wqkv_gate, inputs[0]);
                    expand_lane(gate, 3);
                }
            }
            const int first = ggml_graph_n_nodes(gf);
            cur = build_attn_rel(inp, Qcur, Kcur, Vcur, table, sinks, 1.0f/sqrtf(n_embd_head), il, rows_attn, lanes);
            if (lanes) {
                ggml_build_forward_expand(gf, cur);
                // the attention node may already be in the graph (expanded inside build_attn_rel): find it from cur
                // breadth-first over all sources (the inverse rotation after attention takes the output as src[1])
                ggml_tensor * flash = nullptr;
                {
                    std::vector<ggml_tensor *> queue = {cur};
                    for (size_t q = 0; q < queue.size() && q < 64 && !flash; ++q) {
                        ggml_tensor * t = queue[q];
                        if (t->op == GGML_OP_FLASH_ATTN_EXT_REL) {
                            flash = t;
                            break;
                        }
                        for (int k = 0; k < GGML_MAX_SRC; ++k) {
                            if (t->src[k]) {
                                queue.push_back(t->src[k]);
                            }
                        }
                    }
                }
                GGML_ASSERT(flash);
                const int end = ggml_graph_n_nodes(gf);
                int i = first;
                while (i < end && ggml_graph_node(gf, i) != flash) {
                    ++i;
                }
                GGML_ASSERT(i < end);
                for (int j = first; j < i; ++j) {
                    auto * node = ggml_graph_node(gf, j);
                    // A cache cast, if present, must follow its SET_ROWS on the same stream.
                    // keep the lanes build_attn_rel gave to K/V preparation and the cache writes; mark only the rest
                    if (node->graph_lane == 0) {
                        node->graph_lane = lanes == 1 ? 1 : (node == flash->src[1] ? 2 : (node == flash->src[2] ? 3 : 1));
                    }
                }
                flash->graph_lane = GGML_GRAPH_LANE_JOIN;
            }
        } else {
            ggml_tensor * rel_pos = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

            const int64_t n_stream = (is_swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw)->ne[3];
            const int64_t n_kv     = rel_pos->ne[0];

            table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3));

            ggml_tensor * kq_b = ggml_get_rows(ctx0, table, rel_pos);
            kq_b = ggml_reshape_4d(ctx0, kq_b, n_head, n_kv, n_tokens/n_stream, n_stream);
            kq_b = ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 2, 0, 1, 3));
            cb(kq_b, "kq_b", il);

            sinks = zero_sink;

            cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, kq_b, sinks, 1.0f/sqrtf(n_embd_head), il);
        }

        if (!gate) {
            gate = project(layer.wqkv_gate, inputs[0]);
        }
        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
        cur = restore_rows(build_lora_mm(layer.wo, cur), rows_attn);
        cur = convolve(cur, layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa,
                conv_res && !starts_block ? inpSA : nullptr);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (starts_block) {
        blocks.push_back(inpSA);
    } else if (!conv_res) {
        cur = ggml_add(ctx0, inpSA, cur);
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    if (rows_ffn) {
        cur = ggml_get_rows(ctx0, cur, rows_ffn);
    }

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            ink_ctrl_fused() ? LLM_FFN_SITU_FUSED : LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(restore_rows(cur, rows_ffn), layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd,
            conv_res ? ffn_inp : nullptr);
    cb(cur, "ffn_out", il);

    if (!conv_res) {
        cur = ggml_add(ctx0, ffn_inp, cur);
    }
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    if ((attn_rows || ffn_rows) && n_outputs == 0) {
        inkling_set_vulkan_precision(model, gf, nullptr);
        return; // the KV and convolution state writes are already in the graph
    }

    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
    inkling_set_vulkan_precision(model, gf, cur);
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();
    build_last_layer_inputs(n_layer - 1);

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
