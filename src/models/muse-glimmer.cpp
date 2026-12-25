#include "models.h"
#include "llama-impl.h"

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    // Loyal Puli files: each matrix W = (M H) diag(d), with M ternary and H a 512-point Hadamard
    const int64_t n_had = 512;
    const int64_t n_q   = n_embd_head_k * n_head;
    tok_embd_in  = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "in_scale"), {n_embd},       TENSOR_NOT_REQUIRED);
    tok_embd_rot = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "hadamard"), {n_had, n_had}, TENSOR_NOT_REQUIRED);
    output_in    = create_tensor(tn(LLM_TENSOR_OUTPUT,     "in_scale"), {n_embd},       TENSOR_NOT_REQUIRED);
    output_rot   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "hadamard"), {n_had, n_had}, TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches).
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);

        const int R = TENSOR_NOT_REQUIRED;
        layer.rot           = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "hadamard",  i), {n_had, n_had}, R);
        layer.wq_in         = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "in_scale",  i), {n_embd}, R);
        layer.wq_out        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "out_scale", i), {n_q},    R);
        layer.wk_in         = create_tensor(tn(LLM_TENSOR_ATTN_K,    "in_scale",  i), {n_embd}, R);
        layer.wv_in         = create_tensor(tn(LLM_TENSOR_ATTN_V,    "in_scale",  i), {n_embd}, R);
        layer.wo_in         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "in_scale",  i), {n_q},    R);
        layer.wo_out        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "out_scale", i), {n_embd}, R);
        layer.wqkv_gate_in  = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "in_scale",  i), {n_embd}, R);
        layer.wqkv_gate_out = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "out_scale", i), {n_q},    R);
        layer.ffn_gate_in   = create_tensor(tn(LLM_TENSOR_FFN_GATE,  "in_scale",  i), {n_embd}, R);
        layer.ffn_gate_out  = create_tensor(tn(LLM_TENSOR_FFN_GATE,  "out_scale", i), {n_ff},   R);
        layer.ffn_up_in     = create_tensor(tn(LLM_TENSOR_FFN_UP,    "in_scale",  i), {n_embd}, R);
        layer.ffn_up_out    = create_tensor(tn(LLM_TENSOR_FFN_UP,    "out_scale", i), {n_ff},   R);
        layer.ffn_down_in   = create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "in_scale",  i), {n_ff},   R);
        layer.ffn_down_out  = create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "out_scale", i), {n_embd}, R);
    }
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // y = W x for a Loyal Puli matrix: scale the input channels, rotate, multiply, scale the rows
    auto rmm = [&](ggml_tensor * w, ggml_tensor * in_s, ggml_tensor * out_s, ggml_tensor * rot, ggml_tensor * x) {
        if (in_s) {
            x = ggml_mul(ctx0, x, in_s);
            x = llama_mul_mat_hadamard(ctx0, x, rot);
        }
        x = build_lora_mm(w, x);
        if (out_s) {
            x = ggml_mul(ctx0, x, out_s);
        }
        return x;
    };

    inpL = build_inp_embd(model.tok_embd);
    if (model.tok_embd_in) {
        // an embedding row is (M H) diag(d): rotate the looked-up row, then scale it
        inpL = llama_mul_mat_hadamard(ctx0, inpL, model.tok_embd_rot);
        inpL = ggml_mul(ctx0, inpL, model.tok_embd_in);
    }
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            const auto & L = model.layers[il];
            ggml_tensor * Qcur;
            ggml_tensor * Kcur;
            ggml_tensor * Vcur;
            if (L.wq_in) {
                Qcur = ggml_reshape_3d(ctx0, rmm(L.wq, L.wq_in, L.wq_out, L.rot, cur), n_embd_head, n_head,    n_tokens);
                Kcur = ggml_reshape_3d(ctx0, rmm(L.wk, L.wk_in, nullptr,  L.rot, cur), n_embd_head, n_head_kv, n_tokens);
                Vcur = ggml_reshape_3d(ctx0, rmm(L.wv, L.wv_in, nullptr,  L.rot, cur), n_embd_head, n_head_kv, n_tokens);
            } else {
                const auto qkv = build_qkv(L, cur, n_embd_head, n_head, n_head_kv, il);
                Qcur = qkv.q; Kcur = qkv.k; Vcur = qkv.v;
            }

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            cur = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
            }

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            ggml_tensor * gate = rmm(L.wqkv_gate, L.wqkv_gate_in, L.wqkv_gate_out, L.rot, attn_inp);
            cb(gate, "attn_gate_proj", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = rmm(L.wo, L.wo_in, L.wo_out, L.rot, cur);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        if (model.layers[il].ffn_up_in) {
            const auto & L = model.layers[il];
            ggml_tensor * g = rmm(L.ffn_gate, L.ffn_gate_in, L.ffn_gate_out, L.rot, cur);
            ggml_tensor * u = rmm(L.ffn_up,   L.ffn_up_in,   L.ffn_up_out,   L.rot, cur);
            cur = ggml_swiglu_split(ctx0, g, u);
            cur = rmm(L.ffn_down, L.ffn_down_in, L.ffn_down_out, L.rot, cur);
        } else {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL,
                    model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    cur = rmm(model.output, model.output_in, nullptr, model.output_rot, cur);
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
