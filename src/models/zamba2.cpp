#include "models.h"

void llama_model_zamba2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // all layers have Mamba-2
    std::fill(hparams.is_recr_impl.begin(), hparams.is_recr_impl.end(), true);

    switch (hparams.n_layer()) {
        case 38: type = LLM_TYPE_1B; break;
        case 54: type = LLM_TYPE_3B; break;
        case 76: type = LLM_TYPE_7B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    // Zamba2 uses (head_dim/2)^(-0.5) attention scaling
    hparams.f_attention_scale = 1.0f / sqrtf(float(hparams.n_embd_head_v_full) / 2.0f);
}

void llama_model_zamba2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t d_conv     = hparams.ssm_d_conv;
    const int64_t d_inner    = hparams.ssm_d_inner;
    const int64_t d_state    = hparams.ssm_d_state;
    const int64_t n_head_ssm = hparams.ssm_dt_rank;
    const int64_t n_group    = hparams.ssm_n_group;
    const int64_t d_conv_dim = d_inner + 2*n_group*d_state;
    const int64_t d_proj     = d_inner + d_conv_dim + n_head_ssm;

    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        const int64_t n_head_kv_i = hparams.n_head_kv(i);
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // SSM tensors (all layers)
        layer.ssm_in      = create_tensor(tn(LLM_TENSOR_SSM_IN,     "weight", i), {n_embd, d_proj}, 0);
        layer.ssm_conv1d   = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", i), {d_conv, d_conv_dim}, 0);
        layer.ssm_conv1d_b = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "bias",   i), {d_conv_dim}, 0);
        layer.ssm_dt_b     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   i), {n_head_ssm}, 0);
        layer.ssm_a        = create_tensor(tn(LLM_TENSOR_SSM_A,               i), {1, n_head_ssm}, 0);
        layer.ssm_d        = create_tensor(tn(LLM_TENSOR_SSM_D,               i), {1, n_head_ssm}, 0);
        layer.ssm_norm     = create_tensor(tn(LLM_TENSOR_SSM_NORM,  "weight", i), {d_inner/n_group, n_group}, TENSOR_NOT_REQUIRED);
        layer.ssm_out      = create_tensor(tn(LLM_TENSOR_SSM_OUT,   "weight", i), {d_inner, n_embd}, 0);

        if (n_head_kv_i > 0) {
            // hybrid layer: attention + FFN + linear mixing
            const int64_t attn_hidden = 2 * n_embd;

            layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {attn_hidden}, 0);

            create_tensor_qkv(layer, i, attn_hidden, attn_hidden, attn_hidden, attn_hidden, 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {attn_hidden, n_embd}, 0);

            layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, 2*n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);

            layer.ssm_mix = create_tensor(tn(LLM_TENSOR_SSM_MIX, "weight", i), {n_embd, n_embd}, 0);
        }
    }
}

llama_model::memory_layers llama_model_zamba2::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    // recurrent state on all layers (all have Mamba-2)
    res.recr = [](uint32_t) { return true; };

    // attention KV only on hybrid layers
    res.attn = [this](uint32_t il) { return hparams.n_head_kv(il) > 0; };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_zamba2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_zamba2::graph::graph(const llm_graph_params & params) :
    llm_build_mamba_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    // Zamba2 config: time_step_min = 0.001, enforced at runtime by HF reference
    const float dt_min = 0.001f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // original embeddings for concat at hybrid layers
    ggml_tensor * inpOrig = ggml_cast(ctx0, inpL, GGML_TYPE_F32);
    cb(inpOrig, "inpOrig", -1);

    ggml_tensor * inp_pos = (n_rot > 0) ? build_inp_pos() : nullptr;

    auto * inp = build_inp_mem_hybrid();

    const float kq_scale = hparams.f_attention_scale;

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const int64_t n_head_kv_il = hparams.n_head_kv(il);
        const bool is_hybrid = (n_head_kv_il > 0);

        ggml_tensor * residual = inpL;

        if (is_hybrid) {
            // concat current hidden states with original embeddings
            cur = ggml_concat(ctx0, inpL, inpOrig, 0);
            cb(cur, "attn_concat", il);

            cur = build_norm(cur, model.layers[il].attn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "attn_norm_concat", il);

            const int64_t n_head_il = hparams.n_head(il);
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head_il, n_head_kv_il, il);

            if (n_rot > 0) {
                Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr,
                    n_rot, hparams.rope_type, n_ctx_orig,
                    freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
                Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr,
                    n_rot, hparams.rope_type, n_ctx_orig,
                    freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            }

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp->get_attn(),
                    model.layers[il].wo, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            // FFN with GEGLU
            cur = build_norm(cur, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL,
                    NULL,                      NULL,
                    model.layers[il].ffn_down, NULL,
                    NULL, LLM_FFN_GEGLU_ERF, LLM_FFN_SEQ, il);
            cb(cur, "ffn_out", il);

            // linear mixing
            cur = build_lora_mm(model.layers[il].ssm_mix, cur);
            cb(cur, "ssm_mix", il);

            // Mamba-2 with transformer residual
            ggml_tensor * mamba_input = ggml_add(ctx0, inpL, cur);
            cb(mamba_input, "mamba_input", il);

            cur = build_norm(mamba_input, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "mamba_norm", il);

            cur = build_mamba2_layer(inp->get_recr(), cur, ubatch, il, dt_min);
            cb(cur, "mamba_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur, inp_out_ids);
                residual = ggml_get_rows(ctx0, residual, inp_out_ids);
            }

            cur = ggml_add(ctx0, residual, cur);

        } else {
            // pure Mamba layer
            cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            cur = build_mamba2_layer(inp->get_recr(), cur, ubatch, il, dt_min);
            cb(cur, "mamba_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur, inp_out_ids);
                residual = ggml_get_rows(ctx0, residual, inp_out_ids);
            }

            cur = ggml_add(ctx0, residual, cur);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
