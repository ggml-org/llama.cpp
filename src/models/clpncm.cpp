#include "models.h"

#include <algorithm>
#include <cmath>

void llama_model_clpncm::load_arch_hparams(llama_model_loader & ml) {
    hparams.f_norm_rms_eps = 1e-6f;
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps, false);

    ml.get_key(LLM_KV_CLPNCM_D_ENC,        d_enc,         false);
    ml.get_key(LLM_KV_CLPNCM_D_DEC,        d_dec,         false);
    ml.get_key(LLM_KV_CLPNCM_ENC_LAYERS,   n_enc_layers,  false);
    ml.get_key(LLM_KV_CLPNCM_ENC_HEADS,    n_enc_heads,   false);
    ml.get_key(LLM_KV_CLPNCM_ENC_KV_HEADS, n_enc_kv,      false);
    ml.get_key(LLM_KV_CLPNCM_ENC_FF,       n_enc_ff,      false);
    ml.get_key(LLM_KV_CLPNCM_LOOP_LAYERS,  n_loop_layers, false);
    ml.get_key(LLM_KV_CLPNCM_LOOP_HEADS,   n_loop_heads,  false);
    ml.get_key(LLM_KV_CLPNCM_DEC_LAYERS,   n_dec_layers,  false);
    ml.get_key(LLM_KV_CLPNCM_DEC_HEADS,    n_dec_heads,   false);
    ml.get_key(LLM_KV_CLPNCM_DEC_FF,       n_dec_ff,      false);
    ml.get_key(LLM_KV_CLPNCM_MAX_LOOPS,      n_max_loops,    false);
    ml.get_key(LLM_KV_CLPNCM_TAU_LOW,        tau_low,        false);
    ml.get_key(LLM_KV_CLPNCM_TAU_HIGH,       tau_high,       false);
    ml.get_key(LLM_KV_CLPNCM_N_COARSE_CODES, n_coarse_codes, false);

    switch (hparams.n_layer()) {
        case 20: type = LLM_TYPE_3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_clpncm::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t enc_head_dim  = d_enc / std::max<uint32_t>(1, n_enc_heads);
    const int64_t enc_kv_dim    = enc_head_dim * n_enc_kv;
    const int64_t loop_head_dim = d_dec / std::max<uint32_t>(1, n_loop_heads);
    const int64_t dec_head_dim  = d_dec / std::max<uint32_t>(1, n_dec_heads);

    // Tower 1: Token Embedding + Local Causal GQA Encoder + Isometric Bridge
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {d_enc, n_vocab}, 0);

    enc_layers.resize(n_enc_layers);
    for (uint32_t i = 0; i < n_enc_layers; ++i) {
        auto & l = enc_layers[i];
        l.attn_norm = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_ATTN_NORM,   "weight", i), {d_enc}, 0);
        l.wq        = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_ATTN_Q,      "weight", i), {d_enc, d_enc}, 0);
        l.wk        = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_ATTN_K,      "weight", i), {d_enc, enc_kv_dim}, 0);
        l.wv        = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_ATTN_V,      "weight", i), {d_enc, enc_kv_dim}, 0);
        l.wo        = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_ATTN_OUT,    "weight", i), {d_enc, d_enc}, 0);
        l.q_norm    = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_ATTN_Q_NORM, "weight", i), {enc_head_dim}, TENSOR_NOT_REQUIRED);
        l.k_norm    = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_ATTN_K_NORM, "weight", i), {enc_head_dim}, TENSOR_NOT_REQUIRED);
        l.ffn_norm  = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_FFN_NORM,    "weight", i), {d_enc}, 0);
        l.ffn_gate  = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_FFN_GATE,    "weight", i), {d_enc, n_enc_ff}, 0);
        l.ffn_up    = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_FFN_UP,      "weight", i), {d_enc, n_enc_ff}, 0);
        l.ffn_down  = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_FFN_DOWN,    "weight", i), {n_enc_ff, d_enc}, 0);
    }
    enc_out_norm     = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_OUT_NORM,     "weight"), {d_enc}, 0);
    vq_codebook      = create_tensor(tn(LLM_TENSOR_CLPNCM_ENC_VQ_CODEBOOK),            {d_enc,  n_coarse_codes}, TENSOR_NOT_REQUIRED);
    vq_to_core       = create_tensor(tn(LLM_TENSOR_CLPNCM_VQ_TO_CORE,       "weight"), {d_enc,  n_embd}, 0);
    core_codebook    = create_tensor(tn(LLM_TENSOR_CLPNCM_CORE_CODEBOOK,    "weight"), {n_embd, n_coarse_codes}, TENSOR_NOT_REQUIRED);
    core_policy_head = create_tensor(tn(LLM_TENSOR_CLPNCM_CORE_POLICY_HEAD, "weight"), {n_embd, n_coarse_codes}, TENSOR_NOT_REQUIRED);

    // Tower 2: Calibrated Latent Core (KV-cached GQA backbone)
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        layer.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM,   "weight", i), {n_embd}, 0);
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), {n_embd_head_k * n_head, n_embd}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, TENSOR_NOT_REQUIRED);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, TENSOR_NOT_REQUIRED);
        layer.ffn_norm    = create_tensor(tn(LLM_TENSOR_FFN_NORM,    "weight", i), {n_embd}, 0);
        layer.ffn_gate    = create_tensor(tn(LLM_TENSOR_FFN_GATE,    "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up      = create_tensor(tn(LLM_TENSOR_FFN_UP,      "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down    = create_tensor(tn(LLM_TENSOR_FFN_DOWN,    "weight", i), {n_ff, n_embd}, 0);
    }
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    // Tower 3: Weight-Tied Equilibrium Looped Refiner
    ref_concept_proj = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CONCEPT_PROJ, "weight"), {n_embd, d_dec}, 0);
    ref_anchor_inj   = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ANCHOR_INJ,   "weight"), {d_dec, d_dec}, 0);
    ref_pos_queries  = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_POS_QUERIES),            {d_dec, 8, 1, 1}, TENSOR_NOT_REQUIRED);
    ref_out_norm     = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_OUT_NORM,     "weight"), {d_dec}, 0);

    ref_layers.resize(n_loop_layers);
    for (uint32_t i = 0; i < n_loop_layers; ++i) {
        auto & r = ref_layers[i];
        r.attn_norm    = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_NORM,   "weight", i), {d_dec}, 0);
        r.wq           = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_Q,      "weight", i), {d_dec, d_dec}, 0);
        r.wk           = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_K,      "weight", i), {d_dec, d_dec}, 0);
        r.wv           = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_V,      "weight", i), {d_dec, d_dec}, 0);
        r.wo           = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_OUT,    "weight", i), {d_dec, d_dec}, 0);
        r.q_norm       = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_Q_NORM, "weight", i), {loop_head_dim}, TENSOR_NOT_REQUIRED);
        r.k_norm       = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_K_NORM, "weight", i), {loop_head_dim}, TENSOR_NOT_REQUIRED);
        r.attn_gate_w  = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_GATE,   "weight", i), {d_dec, n_loop_heads}, TENSOR_NOT_REQUIRED);
        r.attn_gate_b  = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_ATTN_GATE,   "bias",   i), {n_loop_heads}, TENSOR_NOT_REQUIRED);

        r.cross_norm   = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_NORM,   "weight", i), {d_dec}, 0);
        r.cross_q      = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_Q,      "weight", i), {d_dec, d_dec}, 0);
        r.cross_k      = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_K,      "weight", i), {n_embd, d_dec}, 0);
        r.cross_v      = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_V,      "weight", i), {n_embd, d_dec}, 0);
        r.cross_o      = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_OUT,    "weight", i), {d_dec, d_dec}, 0);
        r.cross_q_norm = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_Q_NORM, "weight", i), {loop_head_dim}, TENSOR_NOT_REQUIRED);
        r.cross_k_norm = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_K_NORM, "weight", i), {loop_head_dim}, TENSOR_NOT_REQUIRED);
        r.cross_gate_w = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_GATE,   "weight", i), {d_dec, n_loop_heads}, TENSOR_NOT_REQUIRED);
        r.cross_gate_b = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_CROSS_GATE,   "bias",   i), {n_loop_heads}, TENSOR_NOT_REQUIRED);

        r.ffn_norm     = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_FFN_NORM,     "weight", i), {d_dec}, 0);
        r.ffn_gate     = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_FFN_GATE,     "weight", i), {d_dec, n_dec_ff}, 0);
        r.ffn_up       = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_FFN_UP,       "weight", i), {d_dec, n_dec_ff}, 0);
        r.ffn_down     = create_tensor(tn(LLM_TENSOR_CLPNCM_REF_FFN_DOWN,     "weight", i), {n_dec_ff, d_dec}, 0);
    }

    // Tower 4: Parallel Surface Decoder + Vocab Projection Head
    dec_layers.resize(n_dec_layers);
    for (uint32_t i = 0; i < n_dec_layers; ++i) {
        auto & d = dec_layers[i];
        d.attn_norm = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_ATTN_NORM,   "weight", i), {d_dec}, 0);
        d.wq        = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_ATTN_Q,      "weight", i), {d_dec, d_dec}, 0);
        d.wk        = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_ATTN_K,      "weight", i), {d_dec, d_dec}, 0);
        d.wv        = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_ATTN_V,      "weight", i), {d_dec, d_dec}, 0);
        d.wo        = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_ATTN_OUT,    "weight", i), {d_dec, d_dec}, 0);
        d.q_norm    = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_ATTN_Q_NORM, "weight", i), {dec_head_dim}, TENSOR_NOT_REQUIRED);
        d.k_norm    = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_ATTN_K_NORM, "weight", i), {dec_head_dim}, TENSOR_NOT_REQUIRED);
        d.ffn_norm  = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_FFN_NORM,    "weight", i), {d_dec}, 0);
        d.ffn_gate  = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_FFN_GATE,    "weight", i), {d_dec, n_dec_ff}, 0);
        d.ffn_up    = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_FFN_UP,      "weight", i), {d_dec, n_dec_ff}, 0);
        d.ffn_down  = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_FFN_DOWN,    "weight", i), {n_dec_ff, d_dec}, 0);
    }
    dec_out_norm = create_tensor(tn(LLM_TENSOR_CLPNCM_DEC_OUT_NORM, "weight"), {d_dec}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,              "weight"), {d_dec, n_vocab}, 0);
}

std::unique_ptr<llm_graph_context> llama_model_clpncm::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_clpncm::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_clpncm &>(model);
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const float eps = hparams.f_norm_rms_eps > 0.0f ? hparams.f_norm_rms_eps : 1e-6f;

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    // Helper: local causal/bidirectional self-attention (no KV cache, used in Tower 1 / 3 / 4)
    auto run_local_attn = [&](ggml_tensor * x,
                              ggml_tensor * wq, ggml_tensor * wk, ggml_tensor * wv, ggml_tensor * wo,
                              ggml_tensor * q_norm, ggml_tensor * k_norm,
                              int64_t n_h, int64_t n_h_kv, bool causal,
                              ggml_tensor * gate_w = nullptr, ggml_tensor * gate_b = nullptr) -> ggml_tensor * {
        const int64_t t_len = x->ne[1];
        const int64_t d_dim = x->ne[0];
        const int64_t h_dim = d_dim / n_h;

        ggml_tensor * Q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, wq, x), h_dim, n_h,    t_len);
        ggml_tensor * K = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, wk, x), h_dim, n_h_kv, t_len);
        ggml_tensor * V = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, wv, x), h_dim, n_h_kv, t_len);

        if (q_norm) {
            Q = ggml_mul(ctx0, ggml_rms_norm(ctx0, Q, eps), q_norm);
        }
        if (k_norm) {
            K = ggml_mul(ctx0, ggml_rms_norm(ctx0, K, eps), k_norm);
        }

        // [h_dim, t_len, n_h] — ggml_mul_mat requires non-transposed src0 (K)
        Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
        K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
        V = ggml_cont(ctx0, ggml_permute(ctx0, V, 1, 2, 0, 3)); // [t_len, h_dim, n_h_kv]

        ggml_tensor * KQ = ggml_mul_mat(ctx0, K, Q); // [t_len, t_len, n_h]
        KQ = ggml_scale(ctx0, KQ, 1.0f / sqrtf(float(h_dim)));
        if (causal && t_len > 1) {
            ggml_tensor * causal_bias = ggml_tri(ctx0, ggml_scale_bias(ctx0, KQ, 0.0f, -1e9f), GGML_TRI_TYPE_UPPER);
            KQ = ggml_add(ctx0, KQ, causal_bias);
        }
        KQ = ggml_soft_max(ctx0, KQ);

        ggml_tensor * KQV = ggml_mul_mat(ctx0, V, KQ); // [h_dim, t_len, n_h]
        KQV = ggml_cont(ctx0, ggml_permute(ctx0, KQV, 0, 2, 1, 3)); // [h_dim, n_h, t_len]

        if (gate_w) {
            ggml_tensor * g = ggml_mul_mat(ctx0, gate_w, x); // [n_h, t_len]
            if (gate_b) {
                g = ggml_add(ctx0, g, gate_b);
            }
            g = ggml_sigmoid(ctx0, g);
            g = ggml_reshape_3d(ctx0, g, 1, n_h, t_len);
            KQV = ggml_mul(ctx0, KQV, g);
        }

        ggml_tensor * merged = ggml_reshape_2d(ctx0, KQV, d_dim, t_len);
        return ggml_mul_mat(ctx0, wo, merged);
    };

    // Helper: cross-attention from Refiner query [d_dec, n_q] to Core memory [d_core, n_kv]
    auto run_cross_attn = [&](ggml_tensor * q_in, ggml_tensor * kv_in,
                              const llama_model_clpncm::refiner_layer & r,
                              int64_t n_h) -> ggml_tensor * {
        const int64_t t_q  = q_in->ne[1];
        const int64_t t_kv = kv_in->ne[1];
        const int64_t d_q  = q_in->ne[0];
        const int64_t h_dim = d_q / n_h;

        ggml_tensor * Q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, r.cross_q, q_in),  h_dim, n_h, t_q);
        ggml_tensor * K = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, r.cross_k, kv_in), h_dim, n_h, t_kv);
        ggml_tensor * V = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, r.cross_v, kv_in), h_dim, n_h, t_kv);

        if (r.cross_q_norm) {
            Q = ggml_mul(ctx0, ggml_rms_norm(ctx0, Q, eps), r.cross_q_norm);
        }
        if (r.cross_k_norm) {
            K = ggml_mul(ctx0, ggml_rms_norm(ctx0, K, eps), r.cross_k_norm);
        }

        Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
        K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
        V = ggml_cont(ctx0, ggml_permute(ctx0, V, 1, 2, 0, 3));

        ggml_tensor * KQ = ggml_scale(ctx0, ggml_mul_mat(ctx0, K, Q), 1.0f / sqrtf(float(h_dim)));
        KQ = ggml_soft_max(ctx0, KQ);

        ggml_tensor * KQV = ggml_mul_mat(ctx0, V, KQ);
        KQV = ggml_cont(ctx0, ggml_permute(ctx0, KQV, 0, 2, 1, 3));

        if (r.cross_gate_w) {
            ggml_tensor * g = ggml_mul_mat(ctx0, r.cross_gate_w, q_in);
            if (r.cross_gate_b) {
                g = ggml_add(ctx0, g, r.cross_gate_b);
            }
            g = ggml_sigmoid(ctx0, g);
            g = ggml_reshape_3d(ctx0, g, 1, n_h, t_q);
            KQV = ggml_mul(ctx0, KQV, g);
        }

        ggml_tensor * merged = ggml_reshape_2d(ctx0, KQV, d_q, t_q);
        return ggml_mul_mat(ctx0, r.cross_o, merged);
    };

    // Helper: SwiGLU FFN block
    auto run_swiglu = [&](ggml_tensor * x, ggml_tensor * norm_w,
                          ggml_tensor * w_gate, ggml_tensor * w_up, ggml_tensor * w_down) -> ggml_tensor * {
        ggml_tensor * h = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), norm_w);
        ggml_tensor * g = ggml_silu(ctx0, ggml_mul_mat(ctx0, w_gate, h));
        ggml_tensor * u = ggml_mul_mat(ctx0, w_up, h);
        return ggml_add(ctx0, x, ggml_mul_mat(ctx0, w_down, ggml_mul(ctx0, g, u)));
    };

    // =========================================================================
    // Tower 1: Token Embedding + 6-Layer Local Causal GQA Encoder + Bridge
    // =========================================================================
    ggml_tensor * x_enc = build_inp_embd(model.tok_embd);
    for (uint32_t i = 0; i < m.n_enc_layers; ++i) {
        const auto & l = m.enc_layers[i];
        ggml_tensor * h = ggml_mul(ctx0, ggml_rms_norm(ctx0, x_enc, eps), l.attn_norm);
        h = run_local_attn(h, l.wq, l.wk, l.wv, l.wo, l.q_norm, l.k_norm, m.n_enc_heads, m.n_enc_kv, /*causal=*/true);
        x_enc = ggml_add(ctx0, x_enc, h);
        x_enc = run_swiglu(x_enc, l.ffn_norm, l.ffn_gate, l.ffn_up, l.ffn_down);
    }
    x_enc = ggml_mul(ctx0, ggml_rms_norm(ctx0, x_enc, eps), m.enc_out_norm);

    // VQ Concept Quantization + Isometric Bridge d_enc (1536) -> d_core (3072)
    ggml_tensor * inpL = nullptr;
    if (m.vq_codebook && m.core_codebook) {
        ggml_tensor * x_norm = ggml_l2_norm(ctx0, x_enc, 1e-6f);
        ggml_tensor * sim    = ggml_mul_mat(ctx0, m.vq_codebook, x_norm);    // [n_codes, n_tokens]
        ggml_tensor * z1_in  = ggml_argmax(ctx0, sim);                       // [n_tokens] (I32)
        ggml_tensor * vq_in  = ggml_get_rows(ctx0, m.vq_codebook, z1_in);    // [d_enc, n_tokens]
        ggml_tensor * c_emb  = ggml_get_rows(ctx0, m.core_codebook, z1_in);  // [d_core, n_tokens]
        inpL = ggml_add(ctx0, c_emb, ggml_mul_mat(ctx0, m.vq_to_core, vq_in));
    } else {
        inpL = ggml_mul_mat(ctx0, m.vq_to_core, x_enc);
    }

    // =========================================================================
    // Tower 2: 20-Layer Calibrated Latent Core (KV-Cached GQA + ABF/YaRN RoPE)
    // =========================================================================
    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        ggml_tensor * cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);

            if (model.layers[il].attn_q_norm) {
                Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            }
            Qcur = build_rope(Qcur, inp_pos, il);

            if (model.layers[il].attn_k_norm) {
                Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            }
            Kcur = build_rope(Kcur, inp_pos, il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        inpL = ggml_add(ctx0, cur, ffn_inp);
    }

    ggml_tensor * h_core = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(h_core, "h_core", -1);

    // =========================================================================
    // Tower 3: Weight-Tied Adaptive Equilibrium Refiner (4 layers x loops)
    // =========================================================================
    ggml_tensor * z1_for_ref = h_core;
    if (m.core_policy_head && m.vq_codebook) {
        ggml_tensor * z1_logits = ggml_mul_mat(ctx0, m.core_policy_head, h_core); // [n_codes, n_outputs]
        ggml_tensor * z1_next   = ggml_argmax(ctx0, z1_logits);                   // [n_outputs] (I32)
        ggml_tensor * vq_next   = ggml_get_rows(ctx0, m.vq_codebook, z1_next);    // [d_enc, n_outputs]
        z1_for_ref = ggml_mul_mat(ctx0, m.vq_to_core, vq_next);                   // [d_core, n_outputs]
    }
    ggml_tensor * u0 = ggml_mul_mat(ctx0, m.ref_concept_proj, z1_for_ref); // [d_dec, n_outputs]
    if (m.ref_pos_queries) {
        ggml_tensor * pq0 = ggml_view_1d(ctx0, m.ref_pos_queries, m.d_dec, 0);
        if (pq0->type != GGML_TYPE_F32) {
            pq0 = ggml_cast(ctx0, pq0, GGML_TYPE_F32);
        }
        u0 = ggml_add(ctx0, u0, pq0);
    }

    ggml_tensor * h_ref = u0;
    const uint32_t active_loops = std::max<uint32_t>(1, std::min<uint32_t>(m.n_max_loops, 4));
    for (uint32_t k = 0; k < active_loops; ++k) {
        // Anchor Injection: RMSNorm(h^(k-1) + W_anchor * u0)
        ggml_tensor * anchored = ggml_add(ctx0, h_ref, ggml_mul_mat(ctx0, m.ref_anchor_inj, u0));
        h_ref = ggml_rms_norm(ctx0, anchored, eps);

        for (uint32_t i = 0; i < m.n_loop_layers; ++i) {
            const auto & r = m.ref_layers[i];

            ggml_tensor * sa_in = ggml_mul(ctx0, ggml_rms_norm(ctx0, h_ref, eps), r.attn_norm);
            ggml_tensor * sa    = run_local_attn(sa_in, r.wq, r.wk, r.wv, r.wo, r.q_norm, r.k_norm,
                                                 m.n_loop_heads, m.n_loop_heads, /*causal=*/false,
                                                 r.attn_gate_w, r.attn_gate_b);
            h_ref = ggml_add(ctx0, h_ref, sa);

            ggml_tensor * ca_in = ggml_mul(ctx0, ggml_rms_norm(ctx0, h_ref, eps), r.cross_norm);
            ggml_tensor * ca    = run_cross_attn(ca_in, h_core, r, m.n_loop_heads);
            h_ref = ggml_add(ctx0, h_ref, ca);

            h_ref = run_swiglu(h_ref, r.ffn_norm, r.ffn_gate, r.ffn_up, r.ffn_down);
        }
    }
    h_ref = ggml_mul(ctx0, ggml_rms_norm(ctx0, h_ref, eps), m.ref_out_norm);

    // =========================================================================
    // Tower 4: 6-Layer Surface Decoder + Vocab Projection Head
    // =========================================================================
    ggml_tensor * h_dec = h_ref;
    for (uint32_t i = 0; i < m.n_dec_layers; ++i) {
        const auto & d = m.dec_layers[i];
        ggml_tensor * h = ggml_mul(ctx0, ggml_rms_norm(ctx0, h_dec, eps), d.attn_norm);
        h = run_local_attn(h, d.wq, d.wk, d.wv, d.wo, d.q_norm, d.k_norm, m.n_dec_heads, m.n_dec_heads, /*causal=*/true);
        h_dec = ggml_add(ctx0, h_dec, h);
        h_dec = run_swiglu(h_dec, d.ffn_norm, d.ffn_gate, d.ffn_up, d.ffn_down);
    }
    h_dec = ggml_mul(ctx0, ggml_rms_norm(ctx0, h_dec, eps), m.dec_out_norm);

    ggml_tensor * logits = build_lora_mm(model.output, h_dec);
    cb(logits, "result_output", -1);
    res->t_logits = logits;
}
