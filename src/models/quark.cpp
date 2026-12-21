#include "models.h"

#include "../llama-memory-hybrid-iswa.h"

void llama_model_quark::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);

    hparams.rope_freq_scale_train_swa = 1.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa);

    // the local layers run the short conv next to the attention, so they keep a conv state too
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.is_recr_impl[il] = hparams.is_swa(il);
    }

    // the value residual mixes the values of layer 0 into every layer, so all layers share one head size
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.n_embd_head_k(il) != hparams.n_embd_head_k(0) || hparams.n_embd_head_v(il) != hparams.n_embd_head_k(0)) {
            throw std::runtime_error("quark: all layers need the same key and value head size");
        }
    }

    switch (hparams.n_layer()) {
        case 16: type = LLM_TYPE_160M; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_quark::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    // the anchor values come from layer 0
    const int64_t n_head_kv_0 = hparams.n_head_kv(0);

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"), {n_embd, n_vocab}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    bool has_rope_freqs = false;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        const int64_t n_head_kv_i = hparams.n_head_kv(i);

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_head * n_embd_head_k, hparams.n_embd_k_gqa(i), hparams.n_embd_v_gqa(i), 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head * n_embd_head_v, n_embd}, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        if (i > 0) {
            layer.attn_value_res_z      = create_tensor(tn(LLM_TENSOR_ATTN_VALUE_RES_Z,      "weight", i), {n_embd, n_head_kv_i * (1 + n_head_kv_0)}, 0);
            layer.attn_value_res_lambda = create_tensor(tn(LLM_TENSOR_ATTN_VALUE_RES_LAMBDA, "weight", i), {n_head_kv_0, n_head_kv_i}, 0);
        }

        if (hparams.is_swa(i)) {
            layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), {n_head}, 0);

            layer.shortconv.conv     = create_tensor(tn(LLM_TENSOR_SHORTCONV_CONV,    "weight", i), {hparams.n_shortconv_l_cache, n_embd}, 0);
            layer.shortconv.in_proj  = create_tensor(tn(LLM_TENSOR_SHORTCONV_INPROJ,  "weight", i), {n_embd, 3 * n_embd}, 0);
            layer.shortconv.out_proj = create_tensor(tn(LLM_TENSOR_SHORTCONV_OUTPROJ, "weight", i), {n_embd, n_embd}, 0);

            layer.local_mix = create_tensor(tn(LLM_TENSOR_LOCAL_MIX, "weight", i), {n_embd}, 0);
        } else {
            // YaRN frequencies of the global layers
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_rot/2}, TENSOR_NOT_REQUIRED | (has_rope_freqs ? TENSOR_DUPLICATED : 0));
            has_rope_freqs = has_rope_freqs || layer.rope_freqs != nullptr;
        }

        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
    }
}

llama_rope_params llama_model_quark::get_rope_params(const llama_cparams & cparams, int il) const {
    auto res = llama_model::get_rope_params(cparams, il);

    if (hparams.is_swa(il)) {
        // the local layers use plain RoPE
        res.ext_factor  = 0.0f;
        res.freq_scale  = 1.0f;
        res.attn_factor = 1.0f;
        res.factors     = nullptr;
    } else if (layers[il].rope_freqs != nullptr) {
        // the YaRN frequencies of the global layers are in rope_freqs
        res.ext_factor = 0.0f;
        res.freq_scale = 1.0f;
    }

    return res;
}

llama_model::memory_layers llama_model_quark::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    // the local layers keep a SWA KV cache and a conv state, the global layers a full KV cache
    res.attn = [](uint32_t) { return true; };
    res.recr = [this](uint32_t il) { return hparams.is_recr(il); };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_quark::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

ggml_tensor * llama_model_quark::graph::build_value_residual(ggml_tensor * x, ggml_tensor * v, ggml_tensor * v0_t, int il) {
    const auto & layer = model.layers[il];

    const int64_t n_kv   = hparams.n_head_kv(il);
    const int64_t n_kv_0 = hparams.n_head_kv(0);

    // z = W_z x / sqrt(n_embd): n_kv gate logits, then n_kv x n_kv_0 mixing logits
    ggml_tensor * z = build_lora_mm(layer.attn_value_res_z, x);
    z = ggml_scale(ctx0, z, 1.0f / sqrtf(float(n_embd)));
    cb(z, "vres_z", il);

    ggml_tensor * gate = ggml_cont(ctx0, ggml_view_2d(ctx0, z, n_kv, n_tokens, z->nb[1], 0));
    gate = ggml_scale(ctx0, ggml_sigmoid(ctx0, gate), 2.0f);
    gate = ggml_reshape_3d(ctx0, gate, 1, n_kv, n_tokens);

    ggml_tensor * mix = ggml_cont(ctx0, ggml_view_2d(ctx0, z, n_kv * n_kv_0, n_tokens, z->nb[1], n_kv * ggml_element_size(z)));
    mix = ggml_reshape_3d(ctx0, ggml_tanh(ctx0, mix), n_kv_0, n_kv, n_tokens);
    mix = ggml_add(ctx0, mix, layer.attn_value_res_lambda);
    cb(mix, "vres_mix", il);

    // v'[g] = gate[g] v[g] + sum_h mix[g, h] v0[h], per token
    ggml_tensor * v_res = ggml_mul_mat(ctx0, v0_t, mix);
    v = ggml_add(ctx0, ggml_mul(ctx0, v, gate), v_res);
    cb(v, "vres_out", il);

    return v;
}

llama_model_quark::graph::graph(const llm_graph_params & params) : llm_build_lfm_base(params) {
    // checked in load_arch_hparams: the same for keys and values in every layer
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    cur = build_norm(cur, model.tok_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "inp_norm", -1);

    auto * inp_hybrid = build_inp_mem_hybrid_iswa();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const auto * mctx_recr = static_cast<const llama_memory_hybrid_iswa_context *>(mctx)->get_recr();

    // values of layer 0, the anchor of the value residuals: [n_head_kv(0), n_embd_head, n_tokens]
    ggml_tensor * v0_t = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        res->t_layer_inp[il] = cur;

        // the normed embedding is write 1 of the residual, the layer writes 2*il + 2 and 2*il + 3
        const float n_mix = 2.0f * il + 2.0f;
        const float n_mlp = n_mix + 1.0f;

        ggml_tensor * x = build_norm(cur, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(x, "attn_norm", il);

        auto [Qcur, Kcur, Vcur] = build_qkv(layer, x, n_embd_head, n_head, hparams.n_head_kv(il), il);

        if (il == 0) {
            v0_t = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 1, 0, 2, 3));
        } else {
            Vcur = build_value_residual(x, Vcur, v0_t, il);
        }

        Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);

        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        ggml_tensor * y = build_attn(inp_hybrid->get_attn(),
                layer.wo, NULL,
                Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        cb(y, "attn_out", il);

        if (hparams.is_swa(il)) {
            ggml_tensor * y_conv = build_lfm_shortconv(mctx_recr, inp_hybrid->get_recr(), x, il);

            // lerp(y_conv, y_attn, local_mix)
            y = ggml_add(ctx0, y_conv, ggml_mul(ctx0, ggml_sub(ctx0, y, y_conv), layer.local_mix));
            cb(y, "local_mix_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            y   = ggml_get_rows(ctx0,   y, inp_out_ids);
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }

        y = build_norm(y, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(y, "attn_post_norm", il);

        cur = ggml_add(ctx0, ggml_scale(ctx0, cur, sqrtf((n_mix - 1.0f) / n_mix)), ggml_scale(ctx0, y, 1.0f / sqrtf(n_mix)));
        cb(cur, "ffn_inp", il);

        ggml_tensor * h = build_norm(cur, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(h, "ffn_norm", il);

        h = build_ffn(h,
                layer.ffn_up,   NULL,
                layer.ffn_gate, NULL,
                layer.ffn_down, NULL,
                NULL, LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
        cb(h, "ffn_out", il);

        h = build_norm(h, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(h, "ffn_post_norm", il);

        cur = ggml_add(ctx0, ggml_scale(ctx0, cur, sqrtf((n_mlp - 1.0f) / n_mlp)), ggml_scale(ctx0, h, 1.0f / sqrtf(n_mlp)));

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
