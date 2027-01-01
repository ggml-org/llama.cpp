#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// ref: https://huggingface.co/riverai-org/River-1-Base/blob/89ec1a28776df17cd27a4289a83b4ff00e93e298/modeling_river1.py
void llama_model_river1::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SCALE,             hparams.f_attention_scale);
    ml.get_key(LLM_KV_ATTENTION_XSA_EPS,           hparams.f_xsa_eps);
    ml.get_key(LLM_KV_ATTENTION_GATE_LORA_RANK,    hparams.n_lora_gate);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,        hparams.n_expert_latent);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);

    hparams.router_bias_on_logits   = true;
    hparams.expert_weights_norm_eps = 1e-9f;
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
    hparams.rope_pattern = hparams.is_swa_impl;

    uint32_t n_pattern;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);
    if (!hparams.n_lora_gate || !hparams.n_lora_kv || !hparams.n_expert_latent || !hparams.n_expert_shared ||
            hparams.dsv4_hc_mult != 4 || !hparams.dsv4_hc_sinkhorn_iters || hparams.dsv4_hc_sinkhorn_iters > 64 ||
            hparams.n_shortconv_l_cache != 4 || !hparams.n_swa || hparams.n_swa > INT32_MAX ||
            n_pattern != hparams.n_layer() || !hparams.is_swa_any() || hparams.n_rot_full || !hparams.n_rot_swa ||
            hparams.n_rot_swa % 2 || hparams.n_rot_swa > hparams.n_embd_head_k_swa) {
        throw std::runtime_error("River-1: invalid layer dimensions or attention pattern");
    }
    for (float v : {hparams.f_norm_rms_eps, hparams.f_attention_scale, hparams.f_xsa_eps,
                    hparams.dsv4_hc_eps, hparams.expert_weights_scale}) {
        if (!std::isfinite(v) || v <= 0.0f) {
            throw std::runtime_error("River-1: invalid scale or epsilon");
        }
    }

    // One state row holds the key (or global latent) and both branch outputs.
    bool has_global = false;
    uint64_t channels = hparams.n_lora_kv;
    for (uint32_t i = 0; i < n_pattern; ++i) {
        if (!hparams.n_head(i) || !hparams.n_head_kv(i) || hparams.n_head(i) % hparams.n_head_kv(i) ||
                uint64_t(hparams.n_head(i))*hparams.n_embd_head_k(i) != hparams.n_embd ||
                hparams.n_embd_head_k(i) != hparams.n_embd_head_v(i) ||
                !hparams.n_expert_used(i) || !hparams.n_ff_exp(i) || !hparams.n_ff(i) || hparams.n_ff(i) != hparams.n_ff()) {
            throw std::runtime_error("River-1: invalid attention heads or expert count");
        }
        if (hparams.is_swa(i)) {
            channels = std::max<uint64_t>(channels, hparams.n_embd_k_gqa(i));
        } else {
            has_global = true;
        }
    }
    if (!has_global) {
        throw std::runtime_error("River-1: missing global attention for Engram history");
    }
    channels += 2ull*hparams.n_embd;
    if (channels*(hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("River-1: convolution state too large");
    }
    hparams.n_sconv_channels = channels;

    std::vector<uint32_t> ids;
    std::vector<uint64_t> mult, offsets, primes;
    ml.get_arr(LLM_KV_PLE_LAYERS,                ids);
    ml.get_key(LLM_KV_PLE_NGRAM_SIZE,            hparams.ple_ngram_size);
    ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,       hparams.ple_heads_per_ngram);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
    ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS,     mult);
    ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,          offsets);
    ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,      primes);
    ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID,       hparams.engram_pad_id);
    ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP,          engram_token_map);

    const size_t n = hparams.ple_ngram_size;
    const size_t heads = hparams.ple_heads_per_ngram;
    if (ids.empty() || n < 2 || n > LLAMA_MAX_PLE_NGRAM || !heads || heads > LLAMA_MAX_PLE_HEADS ||
            !hparams.ple_head_dim || ids.size()*n != mult.size() || mult.size() > LLAMA_MAX_PLE_NGRAM ||
            ids.size()*(n - 1)*heads != primes.size() || primes.size() > LLAMA_MAX_PLE_HEADS ||
            primes.size() != offsets.size() || hparams.engram_pad_id >= engram_token_map.size()) {
        throw std::runtime_error("River-1: inconsistent Engram dimensions");
    }
    hparams.ple_n_heads = (n - 1)*heads;
    hparams.ple_n_modules = ids.size();
    std::copy(mult.begin(), mult.end(), hparams.ple_layer_multipliers.begin());
    for (size_t j = 0; j < ids.size(); ++j) {
        if (ids[j] >= n_pattern || (j && ids[j] <= ids[j - 1])) {
            throw std::runtime_error("River-1: invalid Engram layer");
        }
        hparams.is_ple_impl.set(ids[j]);
    }
    for (size_t i = 0; i < primes.size(); ++i) {
        if (primes[i] < 2 || primes[i] > INT32_MAX || offsets[i] > INT32_MAX - primes[i]) {
            throw std::runtime_error("River-1: invalid Engram row range");
        }
        hparams.ple_head_offsets[i] = offsets[i];
        hparams.ple_head_vocab_sizes[i] = primes[i];
    }
}

void llama_model_river1::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t mix = hc*(hc + 2);
    const int64_t taps = hparams.n_shortconv_l_cache;
    const int64_t latent = hparams.n_expert_latent;

    if ((int64_t) engram_token_map.size() != n_vocab) {
        throw std::runtime_error("River-1: Engram token map does not match vocabulary");
    }
    tok_embd             = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,           "weight"), {n_embd, n_vocab}, 0);
    tok_norm             = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM,      "weight", 0), {n_embd}, 0);
    token_embd_norm_down = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM_DOWN, "weight", 0), {n_embd, hparams.n_lora_gate}, 0);
    token_embd_norm_up   = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM_UP,   "weight", 0), {hparams.n_lora_gate, n_embd}, 0);
    hc_head_fn           = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,           "weight"), {hc*n_embd, hc}, 0);
    hc_head_base         = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,         "weight"), {hc}, 0);
    hc_head_scale        = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE,        "weight"), {1}, 0);
    output_norm          = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,          "weight"), {n_embd}, 0);
    output_norm_down     = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM_DOWN,     "weight"), {n_embd, hparams.n_lora_gate}, 0);
    output_norm_up       = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM_UP,       "weight"), {hparams.n_lora_gate, n_embd}, 0);
    output               = create_tensor(tn(LLM_TENSOR_OUTPUT,               "weight"), {n_embd, n_vocab}, 0);

    auto require_f32 = [](const ggml_tensor * t) {
        if (t->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("River-1: expected F32 for %s", t->name));
        }
    };
    require_f32(hc_head_base);
    require_f32(hc_head_scale);

    size_t col = 0;
    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];
        const int64_t kv = hparams.n_embd_k_gqa(i);
        const int64_t nk = hparams.is_swa(i) ? n_embd : hparams.n_lora_kv;
        const int64_t nc = hparams.is_swa(i) ? kv : hparams.n_lora_kv;
        const int64_t ff = hparams.n_ff_exp(i);

        if (hparams.is_ple(i)) {
            int64_t rows = 0;
            for (size_t j = 0; j < hparams.ple_n_heads; ++j, ++col) {
                rows = std::max(rows, (int64_t) hparams.ple_head_offsets[col] + hparams.ple_head_vocab_sizes[col]);
            }
            const int64_t dim = hparams.ple_head_dim;
            l.engram_table = create_tensor(tn(LLM_TENSOR_ENGRAM_TABLE, "weight", i), {dim, rows}, TENSOR_READ_LAZY);
            l.engram_kv    = create_tensor(tn(LLM_TENSOR_ENGRAM_KV,    "weight", i), {dim*hparams.ple_n_heads, (hc + 1)*n_embd}, 0);
            l.engram_gate  = create_tensor(tn(LLM_TENSOR_ENGRAM_GATE,  "weight", i), {n_embd, hc}, 0);
        }

        l.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc*n_embd, mix}, 0);
        l.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {mix}, 0);
        l.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
        l.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc*n_embd, mix}, 0);
        l.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {mix}, 0);
        l.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);
        l.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        l.attn_norm_down = create_tensor(tn(LLM_TENSOR_ATTN_NORM_DOWN, "weight", i), {n_embd, hparams.n_lora_gate}, 0);
        l.attn_norm_up   = create_tensor(tn(LLM_TENSOR_ATTN_NORM_UP,   "weight", i), {hparams.n_lora_gate, n_embd}, 0);
        l.wq             = create_tensor(tn(LLM_TENSOR_ATTN_Q,         "weight", i), {n_embd, n_embd}, 0);
        if (!hparams.is_swa(i)) {
            l.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", i), {n_embd, hparams.n_lora_kv}, 0);
        }
        l.wk             = create_tensor(tn(LLM_TENSOR_ATTN_K,         "weight", i), {nk, kv}, 0);
        l.wv             = create_tensor(tn(LLM_TENSOR_ATTN_V,         "weight", i), {nk, kv}, 0);
        l.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), {n_embd, n_embd}, 0);
        l.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), {n_embd, hparams.n_head(i)}, 0);
        l.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {taps, nc}, 0);
        l.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {taps, n_embd}, 0);
        l.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {taps, n_embd}, 0);

        for (const auto * t : {l.hc_attn_base, l.hc_attn_scale, l.hc_ffn_base, l.hc_ffn_scale,
                               l.attn_k_conv, l.attn_post_conv, l.ffn_post_conv}) {
            require_f32(t);
        }

        l.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);
        l.ffn_norm_down   = create_tensor(tn(LLM_TENSOR_FFN_NORM_DOWN,   "weight", i), {n_embd, hparams.n_lora_gate}, 0);
        l.ffn_norm_up     = create_tensor(tn(LLM_TENSOR_FFN_NORM_UP,     "weight", i), {hparams.n_lora_gate, n_embd}, 0);
        l.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        l.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
        l.ffn_latent_down = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN, "weight", i), {n_embd, latent}, 0);
        l.ffn_norm_exps   = create_tensor(tn(LLM_TENSOR_FFN_NORM_EXPS,   "weight", i), {latent}, 0);
        l.ffn_latent_up   = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,   "weight", i), {latent, n_embd}, 0);
        create_tensor_gate_up_exps(l, i, latent, ff, n_expert, 0);
        l.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {ff, latent, n_expert}, 0);
        l.ffn_gate_shexp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,  "weight", i), {n_embd, n_ff}, 0);
        l.ffn_up_shexp    = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,    "weight", i), {n_embd, n_ff}, 0);
        l.ffn_down_shexp  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,  "weight", i), {n_ff, n_embd}, 0);
    }
}

llama_rope_params llama_model_river1::get_rope_params(const llama_cparams & cparams, int il) const {
    // The global KV projection does not change the local rotary prefix.
    auto rope = llama_model_base::get_rope_params(cparams, il);
    rope.n_offs = 0;
    return rope;
}

llama_model::memory_layers llama_model_river1::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;
    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };
    return res;
}

std::unique_ptr<llm_graph_context> llama_model_river1::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

struct llm_graph_input_river1 : public llm_graph_input_i {
    const llama_model & model;
    const llama_memory_hybrid_iswa_context * mem;
    ggml_tensor * ssmax;
    std::vector<ggml_tensor *> rows;

    llm_graph_input_river1(const llama_model & model, const llama_memory_hybrid_iswa_context * mem) :
        model(model), mem(mem) {}

    bool can_reuse(const llm_graph_params & params) override {
        mem = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);
        return (int64_t) params.ubatch.n_tokens == ssmax->ne[2];
    }

    void set_input(const llama_ubatch * ubatch) override {
        const auto & hp = model.hparams;
        const auto & map = model.engram_token_map;
        const size_t n = hp.ple_ngram_size;
        const size_t heads = hp.ple_heads_per_ngram;
        const size_t cols = hp.ple_n_heads;
        std::vector<float> scales(ubatch->n_tokens);
        for (size_t t = 0; t < ubatch->n_tokens; ++t) {
            const float length = ubatch->pos[t] + 1.0f;
            scales[t] = powf(std::max(1.0f, (1.0f + length/2048.0f)/3.0f), 0.1f);
        }
        if (ssmax->buffer) {
            ggml_backend_tensor_set(ssmax, scales.data(), 0, scales.size()*sizeof(float));
        }

        // Use the full attention cache so the window cannot evict an n-gram prefix.
        std::vector<llama_token> prev;
        mem->get_attn()->get_base()->get_prev_tokens(*ubatch, n - 1, prev);
        std::vector<int32_t> ids(cols*ubatch->n_tokens);
        for (size_t e = 0; e < rows.size(); ++e) {
            for (size_t t = 0; t < ubatch->n_tokens; ++t) {
                uint64_t hash = 0;
                for (size_t lag = 0; lag < n; ++lag) {
                    const llama_token tok = lag ? prev[(t + 1)*(n - 1) - lag] : (ubatch->token ? ubatch->token[t] : LLAMA_TOKEN_NULL);
                    const uint64_t id = tok >= 0 && (size_t) tok < map.size() ? map[tok] : map[hp.engram_pad_id];
                    hash ^= id*hp.ple_layer_multipliers[e*n + lag];
                    if (lag == 0) {
                        continue;
                    }
                    for (size_t h = 0; h < heads; ++h) {
                        const size_t c = (lag - 1)*heads + h;
                        const size_t j = e*cols + c;
                        ids[t*cols + c] = hp.ple_head_offsets[j] + hash % hp.ple_head_vocab_sizes[j];
                    }
                }
            }
            ggml_backend_tensor_set(rows[e], ids.data(), 0, ids.size()*sizeof(int32_t));
        }
    }
};

ggml_tensor * llama_model_river1::graph::gated_norm(
        ggml_tensor * x, ggml_tensor * norm, ggml_tensor * down, ggml_tensor * up, int il) {
    x = build_norm(x, norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * gate = ggml_silu(ctx0, build_lora_mm(down, x));
    return ggml_mul(ctx0, x, ggml_sigmoid(ctx0, build_lora_mm(up, gate)));
}

ggml_tensor * llama_model_river1::graph::engram(ggml_tensor * x, ggml_tensor * ids, int il) {
    const auto & l = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    ggml_tensor * rows = ggml_get_rows(ctx0, l.engram_table, ids);
    rows = ggml_reshape_2d(ctx0, rows, rows->ne[0]*hparams.ple_n_heads, n_tokens);
    ggml_tensor * kv = build_lora_mm(l.engram_kv, rows);
    ggml_tensor * k = ggml_view_3d(ctx0, kv, n_embd, hc, n_tokens, n_embd*kv->nb[0], kv->nb[1], 0);
    ggml_tensor * v = ggml_view_3d(ctx0, kv, n_embd, 1, n_tokens, n_embd*kv->nb[0], kv->nb[1], hc*n_embd*kv->nb[0]);

    ggml_tensor * q = ggml_rms_norm(ctx0, x, hparams.f_xsa_eps);
    k = ggml_rms_norm(ctx0, ggml_cont(ctx0, k), hparams.f_xsa_eps);
    ggml_tensor * dot = ggml_mul(ctx0, ggml_mul(ctx0, q, k), l.engram_gate);
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, dot), 1.0f/sqrtf(n_embd));
    // Smooth signed square root, followed by a separate gate per stream.
    ggml_tensor * denom = ggml_scale_bias(ctx0, ggml_sqr(ctx0, dot), 1.0f, 1e-6f);
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_div(ctx0, dot, ggml_sqrt(ctx0, ggml_sqrt(ctx0, denom))));
    return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_repeat(ctx0, v, x), gate));
}

ggml_tensor * llama_model_river1::graph::moe(ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    ggml_tensor * logits = build_lora_mm(l.ffn_gate_inp, x);
    ggml_tensor * latent = build_lora_mm(l.ffn_latent_down, x);
    latent = build_norm(latent, l.ffn_norm_exps, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * routed = build_moe_ffn(latent, nullptr,
            l.ffn_up_exps, l.ffn_gate_exps, l.ffn_down_exps, l.ffn_exp_probs_b,
            n_expert, hparams.n_expert_used(il), LLM_FFN_SILU, true, hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, il, logits, l.ffn_gate_up_exps);
    ggml_tensor * shared = build_ffn(x,
            l.ffn_up_shexp, nullptr, l.ffn_gate_shexp, nullptr, l.ffn_down_shexp, nullptr,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, routed));
}

llama_model_river1::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t hc = hparams.dsv4_hc_mult;
    auto * mem = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);
    auto * hybrid = build_inp_mem_hybrid_iswa();
    auto * inp_pos = build_inp_pos();
    auto * inp_out_ids = build_inp_out_ids();
    auto inp = std::make_unique<llm_graph_input_river1>(model, mem);
    inp->ssmax = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(inp->ssmax);
    for (uint32_t e = 0; e < hparams.ple_n_modules; ++e) {
        ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, hparams.ple_n_heads*n_tokens);
        ggml_set_input(ids);
        inp->rows.push_back(ids);
    }

    ggml_tensor * x = build_inp_embd(model.tok_embd);
    x = gated_norm(x, model.tok_norm, model.token_embd_norm_down, model.token_embd_norm_up, -1);
    x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);

    // River uses simplex read weights and an algebraic soft cap on the write gates.
    auto mix = [&](ggml_tensor * fn, ggml_tensor * scale, ggml_tensor * base,
                   ggml_tensor ** post, ggml_tensor ** comb) {
        const int64_t nt = x->ne[2];
        ggml_tensor * flat = ggml_reshape_2d(ctx0, x, n_embd*hc, nt);
        ggml_tensor * logits = build_lora_mm(fn, ggml_rms_norm(ctx0, flat, norm_rms_eps));
        auto affine = [&](int part) {
            ggml_tensor * a = ggml_view_2d(ctx0, logits, hc, nt, logits->nb[1], part*hc*logits->nb[0]);
            ggml_tensor * b = ggml_view_1d(ctx0, base, hc, part*hc*base->nb[0]);
            ggml_tensor * s = ggml_view_1d(ctx0, scale, 1, part*scale->nb[0]);
            return ggml_add(ctx0, ggml_mul(ctx0, ggml_cont(ctx0, a), s), b);
        };
        if (post) {
            ggml_tensor * z = affine(1);
            ggml_tensor * d = ggml_scale_bias(ctx0, ggml_sqr(ctx0, z), 1.0f/9.0f, 1.0f);
            *post = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_div(ctx0, z, ggml_sqrt(ctx0, d))), 2.0f);
            *comb = ggml_dsv4_hc_comb(ctx0, logits, scale, base, hparams.dsv4_hc_eps, hparams.dsv4_hc_sinkhorn_iters);
        }
        return ggml_dsv4_hc_pre(ctx0, x, ggml_soft_max(ctx0, affine(0)));
    };

    size_t module = 0;
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        const int64_t d = hparams.n_embd_head_k(il);
        const int64_t heads = hparams.n_head(il);
        const int64_t kv = hparams.n_head_kv(il);
        const int64_t hist = hparams.n_shortconv_l_cache - 1;
        auto * state = mem->get_recr()->get_r_l(il);
        auto * history = build_rs(hybrid->get_recr(), state, hparams.n_embd_r(), ubatch.n_seqs);
        history = ggml_reshape_3d(ctx0, history, hist, hparams.n_sconv_channels, ubatch.n_seqs);

        auto convolve = [&](ggml_tensor * cur, ggml_tensor * taps, int64_t offset) {
            const int64_t channels = cur->ne[0];
            auto * past = ggml_view_3d(ctx0, history, hist, channels, ubatch.n_seqs,
                    history->nb[1], history->nb[2], offset*history->nb[1]);
            auto * frames = ggml_reshape_3d(ctx0, cur, channels, ubatch.n_seq_tokens, ubatch.n_seqs);
            auto * window = ggml_concat(ctx0, past, ggml_transpose(ctx0, frames), 0);
            build_conv_state_store(hybrid->get_recr(), state, window, hist, offset*hist*ggml_element_size(state));
            return ggml_reshape_2d(ctx0, ggml_ssm_conv(ctx0, window, taps), channels, n_tokens);
        };

        if (l.engram_table) {
            x = engram(x, inp->rows[module++], il);
        }
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;
        ggml_tensor * cur = mix(l.hc_attn_fn, l.hc_attn_scale, l.hc_attn_base, &post, &comb);
        cur = gated_norm(cur, l.attn_norm, l.attn_norm_down, l.attn_norm_up, il);

        ggml_tensor * q = build_lora_mm(l.wq, cur);
        ggml_tensor * k;
        ggml_tensor * v;
        if (hparams.is_swa(il)) {
            k = convolve(build_lora_mm(l.wk, cur), l.attn_k_conv, 0);
            v = build_lora_mm(l.wv, cur);
        } else {
            auto * latent = convolve(build_lora_mm(l.wkv_a_mqa, cur), l.attn_k_conv, 0);
            k = build_lora_mm(l.wk, latent);
            v = build_lora_mm(l.wv, latent);
        }

        q = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, q, d, heads, n_tokens), hparams.f_xsa_eps);
        k = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, k, d, kv, n_tokens), hparams.f_xsa_eps);
        v = ggml_reshape_3d(ctx0, v, d, kv, n_tokens);
        if (hparams.is_swa(il)) {
            q = build_rope(q, inp_pos, il);
            k = build_rope(k, inp_pos, il);
        } else {
            q = ggml_mul(ctx0, q, inp->ssmax);
        }
        ggml_tensor * y = build_attn(hybrid->get_attn(), nullptr, nullptr,
                q, k, v, nullptr, nullptr, nullptr, hparams.f_attention_scale, il);

        // Remove the component along this token's own value before gating each query head.
        y = ggml_reshape_4d(ctx0, y, d, heads/kv, kv, n_tokens);
        auto * own = ggml_reshape_4d(ctx0, v, d, 1, kv, n_tokens);
        auto * dot = ggml_sum_rows(ctx0, ggml_mul(ctx0, y, own));
        auto * norm = ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, own)), 1.0f, hparams.f_xsa_eps);
        auto * proj = ggml_mul(ctx0, ggml_repeat(ctx0, own, y), ggml_div(ctx0, dot, norm));
        y = ggml_reshape_3d(ctx0, ggml_sub(ctx0, y, proj), d, heads, n_tokens);
        auto * gate = ggml_scale(ctx0, ggml_sigmoid(ctx0, build_lora_mm(l.wqkv_gate, cur)), 2.0f);
        y = ggml_mul(ctx0, y, ggml_reshape_3d(ctx0, gate, 1, heads, n_tokens));
        y = build_lora_mm(l.wo, ggml_reshape_2d(ctx0, y, n_embd, n_tokens));
        y = convolve(y, l.attn_post_conv, l.attn_k_conv->ne[1]);
        x = ggml_dsv4_hc_post(ctx0, y, x, post, comb);

        cur = mix(l.hc_ffn_fn, l.hc_ffn_scale, l.hc_ffn_base, &post, &comb);
        cur = gated_norm(cur, l.ffn_norm, l.ffn_norm_down, l.ffn_norm_up, il);
        cur = convolve(moe(cur, il), l.ffn_post_conv, l.attn_k_conv->ne[1] + n_embd);
        x = ggml_dsv4_hc_post(ctx0, cur, x, post, comb);
        cb(x, "l_out", il);
    }
    res->add_input(std::move(inp));
    if (inp_out_ids) {
        x = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, x, hc*n_embd, n_tokens), inp_out_ids);
        x = ggml_reshape_3d(ctx0, x, n_embd, hc, n_outputs);
    }
    ggml_tensor * cur = mix(model.hc_head_fn, model.hc_head_scale, model.hc_head_base, nullptr, nullptr);
    cur = gated_norm(cur, model.output_norm, model.output_norm_down, model.output_norm_up, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
