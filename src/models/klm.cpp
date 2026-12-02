#include "llama-memory-hybrid.h"
#include "models.h"

#include <algorithm>
#include <cmath>

void llama_model_klm::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, attention_interval);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_SSM_NORM_EPS, hparams.ssm_norm_eps);
    ml.get_key(LLM_KV_SSM_STATE_SIZE, hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_INNER_SIZE, hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL, hparams.ssm_d_conv);
    ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND, hparams.kda_gate_lower_bound);
    ml.get_key(LLM_KV_NGRAM_EMBEDDING_LENGTH, n_ngram_embd);
    ml.get_arr(LLM_KV_NGRAM_BIGRAM_KEYS, bigram_keys);
    ml.get_arr(LLM_KV_NGRAM_TRIGRAM_KEYS, trigram_keys);

    // WKV7 SIMD kernels process full vectors. KLM 1.6 uses 128 channels per head.
    if (attention_interval < 2 || attention_interval > hparams.n_layer() || hparams.ssm_d_conv != 4 ||
        hparams.ssm_d_state != 128 || hparams.ssm_d_inner == 0 || hparams.ssm_d_inner % hparams.ssm_d_state ||
        hparams.ssm_d_inner > UINT32_MAX / hparams.ssm_d_state || hparams.kda_gate_lower_bound >= 0 || !n_ngram_embd ||
        bigram_keys.size() >= INT32_MAX || trigram_keys.size() >= INT32_MAX ||
        !std::is_sorted(bigram_keys.begin(), bigram_keys.end()) ||
        !std::is_sorted(trigram_keys.begin(), trigram_keys.end())) {
        throw std::runtime_error("invalid KLM recurrent or n-gram parameters");
    }
    hparams.n_shortconv_l_cache = hparams.ssm_d_conv;
    hparams.n_sconv_channels    = 3 * hparams.ssm_d_inner;
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        hparams.is_recr_impl[i] = (i + 1) % attention_interval != 0;
    }
}

void llama_model_klm::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;
    const int64_t d     = hparams.ssm_d_state;
    const int64_t inner = hparams.ssm_d_inner;
    const int64_t taps  = hparams.ssm_d_conv;
    tok_embd            = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);
    output              = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    output_norm         = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output_res_query    = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), { n_embd }, 0);
    bigram_embd =
        create_tensor(tn(LLM_TENSOR_BIGRAM_EMBD, "weight"), { n_ngram_embd, (int64_t) bigram_keys.size() + 1 }, 0);
    trigram_embd =
        create_tensor(tn(LLM_TENSOR_TRIGRAM_EMBD, "weight"), { n_ngram_embd, (int64_t) trigram_keys.size() + 1 }, 0);
    bigram_proj  = create_tensor(tn(LLM_TENSOR_BIGRAM_PROJ, "weight"), { n_ngram_embd, n_embd }, 0);
    trigram_proj = create_tensor(tn(LLM_TENSOR_TRIGRAM_PROJ, "weight"), { n_ngram_embd, n_embd }, 0);
    for (int i = 0; i < n_layer; ++i) {
        auto &        l   = layers[i];
        const bool    rec = hparams.is_recr(i);
        const int64_t nq  = rec ? inner : n_embd_head_k * n_head;
        const int64_t nk  = rec ? inner : n_embd_k_gqa;
        l.wq              = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), { n_embd, nq }, 0);
        l.wk              = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), { n_embd, nk }, 0);
        l.wv              = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), { n_embd, nk }, 0);
        l.wo              = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { nq, n_embd }, 0);
        l.attn_norm       = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);
        l.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        l.ffn_gate        = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        l.ffn_up          = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", i), { n_embd, n_ff }, 0);
        l.ffn_down        = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        l.attn_res_query  = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), { n_embd }, 0);
        l.ffn_res_query   = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), { n_embd }, 0);
        if (rec) {
            l.ssm_a        = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, i), { inner / d }, 0);
            l.ssm_dt_b     = create_tensor(tn(LLM_TENSOR_SSM_DT, "bias", i), { inner }, 0);
            l.ssm_q_conv   = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_Q, "weight", i), { inner, taps }, 0);
            l.ssm_k_conv   = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_K, "weight", i), { inner, taps }, 0);
            l.ssm_v_conv   = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_V, "weight", i), { inner, taps }, 0);
            l.ssm_f_a      = create_tensor(tn(LLM_TENSOR_SSM_F_A, "weight", i), { n_embd, d }, 0);
            l.ssm_f_b      = create_tensor(tn(LLM_TENSOR_SSM_F_B, "weight", i), { d, inner }, 0);
            l.ssm_beta     = create_tensor(tn(LLM_TENSOR_SSM_BETA, "weight", i), { n_embd, inner }, 0);
            l.ssm_rda      = create_tensor(tn(LLM_TENSOR_SSM_RDA, "weight", i), { n_embd, inner }, 0);
            l.ssm_g_a      = create_tensor(tn(LLM_TENSOR_SSM_G_A, "weight", i), { n_embd, d }, 0);
            l.ssm_g_b      = create_tensor(tn(LLM_TENSOR_SSM_G_B, "weight", i), { d, inner }, 0);
            l.ssm_g_b_bias = create_tensor(tn(LLM_TENSOR_SSM_G_B, "bias", i), { inner }, 0);
            l.ssm_o_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM, "weight", i), { d }, 0);
        } else {
            l.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
            l.attn_k_norm    = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);
            l.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), { n_embd, nq }, 0);
            l.attn_value_mix = create_tensor(tn(LLM_TENSOR_ATTN_VALUE_MIX, "weight", i), { 2 }, 0);
        }
    }
}

namespace {
template <typename T> int32_t lookup(const std::vector<T> & keys, uint64_t key) {
    const auto it = std::lower_bound(keys.begin(), keys.end(), key);
    return it != keys.end() && *it == key ? (int32_t) (it - keys.begin()) + 1 : 0;
}

struct klm_input : llm_graph_input_i {
    klm_input(const llama_model_klm & model, llm_graph_input_mem_hybrid * mem) : model(model), mem(mem) {}

    const llama_model_klm &      model;
    llm_graph_input_mem_hybrid * mem;
    ggml_tensor *                bigram;
    ggml_tensor *                trigram;
    ggml_tensor *                taps;

    void set_input(const llama_ubatch * ub) override {
        const int64_t            n = ub->n_tokens;
        std::vector<llama_token> prev;
        mem->mctx->get_attn()->get_prev_tokens(*ub, 3, prev);
        std::vector<float>   masks(3 * n);
        std::vector<int32_t> bi(n), tri(n);
        const uint64_t       vocab = model.vocab.n_tokens();
        for (int64_t i = 0; i < n; ++i) {
            bool valid = true;
            for (int lag = 1; lag <= 3; ++lag) {
                const auto t             = prev[3 * i + 3 - lag];
                valid                    = valid && t != LLAMA_TOKEN_NULL && t != model.vocab.token_eos();
                masks[(lag - 1) * n + i] = valid;
            }
            const uint64_t a = masks[n + i] ? prev[3 * i + 1] : 0;
            const uint64_t b = masks[i] ? prev[3 * i + 2] : 0;
            if (ub->token && !(ub->is_mixed() && ub->type[i])) {
                bi[i]  = lookup(model.bigram_keys, b * vocab + ub->token[i]);
                tri[i] = lookup(model.trigram_keys, (a * vocab + b) * vocab + ub->token[i]);
            }
        }
        ggml_backend_tensor_set(bigram, bi.data(), 0, bi.size() * sizeof(int32_t));
        ggml_backend_tensor_set(trigram, tri.data(), 0, tri.size() * sizeof(int32_t));
        ggml_backend_tensor_set(taps, masks.data(), 0, masks.size() * sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override { return bigram->ne[0] == params.ubatch.n_tokens; }
};
}  // namespace

std::unique_ptr<llm_graph_context> llama_model_klm::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_klm::graph::mix(ggml_tensor * values, ggml_tensor * norms, ggml_tensor * query) {
    // Each token attends over its residual sources. Scores use normalized sources, values use the original sources.
    ggml_tensor * scores  = ggml_mul_mat(ctx0, query, norms);
    scores                = ggml_reshape_3d(ctx0, scores, values->ne[1], 1, n_tokens);
    ggml_tensor * weights = ggml_soft_max(ctx0, scores);
    ggml_tensor * mixed   = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, values)), weights);
    return ggml_reshape_2d(ctx0, mixed, n_embd, n_tokens);
}

ggml_tensor * llama_model_klm::graph::delta_net(ggml_tensor * x, llm_graph_input_rs * rs, ggml_tensor * taps, int il) {
    const auto &  l       = model.layers[il];
    const int64_t d       = hparams.ssm_d_state;
    const int64_t inner   = hparams.ssm_d_inner;
    const int64_t heads   = inner / d;
    const int64_t nt      = ubatch.n_seq_tokens;
    const int64_t ns      = ubatch.n_seqs;
    const int64_t past    = hparams.ssm_d_conv - 1;
    auto *        r       = rs->mctx->get_r_l(il);
    auto *        history = build_rs(rs, r, hparams.n_embd_r(), ns);
    history               = ggml_reshape_3d(ctx0, history, past, 3 * inner, ns);

    auto convolve = [&](ggml_tensor * proj, ggml_tensor * weight, int part) {
        auto * old =
            ggml_view_3d(ctx0, history, past, inner, ns, history->nb[1], history->nb[2], part * inner * history->nb[1]);
        auto * cur    = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, build_lora_mm(proj, x), inner, nt, ns));
        auto * window = ggml_concat(ctx0, old, cur, 0);
        build_conv_state_store(rs, r, window, past, part * inner * past * r->nb[0]);
        ggml_tensor * sum = nullptr;
        for (int64_t lag = 0; lag <= past; ++lag) {
            auto * column =
                ggml_view_3d(ctx0, window, nt, inner, ns, window->nb[1], window->nb[2], (past - lag) * window->nb[0]);
            column      = ggml_cont_2d(ctx0, ggml_transpose(ctx0, column), inner, n_tokens);
            auto * w    = ggml_view_1d(ctx0, weight, inner, (past - lag) * weight->nb[1]);
            auto * term = ggml_mul(ctx0, column, w);
            if (lag) {
                auto * keep = ggml_view_2d(ctx0, taps, 1, n_tokens, taps->nb[0], (lag - 1) * taps->nb[1]);
                term        = ggml_mul(ctx0, term, keep);
            }
            sum = sum ? ggml_add(ctx0, sum, term) : term;
        }
        return ggml_reshape_3d(ctx0, ggml_silu(ctx0, sum), d, heads, n_tokens);
    };
    auto * q = convolve(l.wq, l.ssm_q_conv, 0);
    auto * k = convolve(l.wk, l.ssm_k_conv, 1);
    auto * v = convolve(l.wv, l.ssm_v_conv, 2);
    // RMSNorm(x, eps/d) / sqrt(d) gives x / sqrt(sum(x*x) + eps).
    q        = ggml_scale(ctx0, ggml_rms_norm(ctx0, q, 1e-6f / d), 1.0f / d);
    k        = ggml_scale(ctx0, ggml_rms_norm(ctx0, k, 1e-6f / d), 1.0f / sqrtf(d));

    auto * f         = ggml_add(ctx0, build_lora_mm(l.ssm_f_b, build_lora_mm(l.ssm_f_a, x)), l.ssm_dt_b);
    f                = ggml_reshape_3d(ctx0, ggml_softplus(ctx0, f), d, heads, n_tokens);
    auto * log_decay = ggml_mul(ctx0, f, ggml_reshape_2d(ctx0, l.ssm_a, 1, heads));
    auto * decay     = ggml_exp(ctx0, ggml_clamp(ctx0, log_decay, hparams.kda_gate_lower_bound, 0));
    auto * keep      = ggml_view_3d(ctx0, taps, 1, 1, n_tokens, taps->nb[0], taps->nb[0], 0);
    decay            = ggml_mul(ctx0, decay, keep);
    auto * erase     = ggml_sigmoid(ctx0, ggml_reshape_3d(ctx0, build_lora_mm(l.ssm_beta, x), d, heads, n_tokens));
    auto * write     = ggml_sigmoid(ctx0, ggml_reshape_3d(ctx0, build_lora_mm(l.ssm_rda, x), d, heads, n_tokens));
    auto * a         = ggml_neg(ctx0, ggml_mul(ctx0, ggml_mul(ctx0, erase, k), decay));
    auto * s         = rs->mctx->get_s_l(il);
    auto * state     = build_rs(rs, s, hparams.n_embd_s(), ns);
    auto * scan      = ggml_rwkv_wkv7(ctx0, q, decay, k, ggml_mul(ctx0, v, write), a, k, state);
    auto * next      = ggml_view_1d(ctx0, scan, hparams.n_embd_s() * ns, inner * n_tokens * scan->nb[0]);
    auto * dst       = ggml_view_1d(ctx0, s, hparams.n_embd_s() * ns, rs->mctx->get_head() * s->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, next, dst));

    auto * out  = ggml_view_3d(ctx0, scan, d, heads, n_tokens, d * scan->nb[0], inner * scan->nb[0], 0);
    out         = ggml_mul(ctx0, ggml_rms_norm(ctx0, out, hparams.ssm_norm_eps), l.ssm_o_norm);
    auto * gate = ggml_add(ctx0, build_lora_mm(l.ssm_g_b, build_lora_mm(l.ssm_g_a, x)), l.ssm_g_b_bias);
    return build_lora_mm(l.wo, ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, inner, n_tokens), ggml_sigmoid(ctx0, gate)));
}

llama_model_klm::graph::graph(const llama_model_klm & klm, const llm_graph_params & params) :
    llm_graph_context(params) {
    auto * embd    = build_inp_embd(model.tok_embd);
    auto * pos     = build_inp_pos();
    auto * mem     = build_inp_mem_hybrid();
    auto * out_ids = build_inp_out_ids();
    auto   input   = std::make_unique<klm_input>(klm, mem);
    input->bigram  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->trigram = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->taps    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, 3);
    ggml_set_input(input->bigram);
    ggml_set_input(input->trigram);
    ggml_set_input(input->taps);
    auto * taps    = input->taps;
    auto * bigram  = build_lora_mm(klm.bigram_proj, ggml_get_rows(ctx0, klm.bigram_embd, input->bigram));
    auto * trigram = build_lora_mm(klm.trigram_proj, ggml_get_rows(ctx0, klm.trigram_embd, input->trigram));
    res->add_input(std::move(input));

    auto as_source = [&](ggml_tensor * t) {
        return ggml_reshape_3d(ctx0, t, n_embd, 1, n_tokens);
    };
    auto *        values  = ggml_concat(ctx0, as_source(embd), as_source(ggml_add(ctx0, bigram, trigram)), 1);
    auto *        norms   = ggml_rms_norm(ctx0, values, hparams.f_norm_rms_eps);
    ggml_tensor * first_v = nullptr;
    for (int il = 0; il < n_layer; ++il) {
        const auto &  l = model.layers[il];
        auto *        x = build_norm(mix(values, norms, l.attn_res_query), l.attn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * out;
        if (hparams.is_recr(il)) {
            out = delta_net(x, mem->get_recr(), taps, il);
        } else {
            auto project = [&](ggml_tensor * w, int64_t heads) {
                return ggml_reshape_3d(ctx0, build_lora_mm(w, x), n_embd_head_k, heads, n_tokens);
            };
            auto * q = build_rope(build_norm(project(l.wq, n_head), l.attn_q_norm, nullptr, LLM_NORM_RMS, il), pos, il);
            auto * k =
                build_rope(build_norm(project(l.wk, n_head_kv), l.attn_k_norm, nullptr, LLM_NORM_RMS, il), pos, il);
            auto * v = project(l.wv, n_head_kv);
            if (!first_v) {
                first_v = v;
            }
            auto * mix0 = ggml_view_1d(ctx0, l.attn_value_mix, 1, 0);
            auto * mix1 = ggml_view_1d(ctx0, l.attn_value_mix, 1, l.attn_value_mix->nb[0]);
            v           = ggml_add(ctx0, ggml_mul(ctx0, v, mix0), ggml_mul(ctx0, first_v, mix1));
            out         = build_attn(mem->get_attn(), nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr,
                                     1.0f / sqrtf(n_embd_head_k), il);
            out         = build_lora_mm(l.wo, ggml_mul(ctx0, out, ggml_sigmoid(ctx0, build_lora_mm(l.wqkv_gate, x))));
        }
        auto * partial = as_source(out);
        auto * ff =
            mix(ggml_concat(ctx0, values, partial, 1),
                ggml_concat(ctx0, norms, ggml_rms_norm(ctx0, partial, hparams.f_norm_rms_eps), 1), l.ffn_res_query);
        ff = build_norm(ff, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
        ff = build_ffn(ff, l.ffn_up, nullptr, l.ffn_gate, nullptr, l.ffn_down, nullptr, nullptr, LLM_FFN_SILU,
                       LLM_FFN_PAR, il);
        auto * source = as_source(ggml_add(ctx0, out, ff));
        values        = ggml_concat(ctx0, values, source, 1);
        norms         = ggml_concat(ctx0, norms, ggml_rms_norm(ctx0, source, hparams.f_norm_rms_eps), 1);
    }
    auto * cur = mix(values, norms, klm.output_res_query);
    if (out_ids) {
        cur = ggml_get_rows(ctx0, cur, out_ids);
    }
    res->t_embd   = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_logits = build_lora_mm(model.output, res->t_embd);
    cb(res->t_logits, "result_output", -1);
}
