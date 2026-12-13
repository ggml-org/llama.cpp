#include "models.h"
#include "llama-memory-recurrent.h"

float llama_model_gigachat35::get_yarn_attn_factor(const llama_cparams & cparams) const {
    if (cparams.yarn_ext_factor == 0.0f || hparams.rope_yarn_log_mul == 0.0f) {
        return llama_model::get_yarn_attn_factor(cparams);
    }

    const float factor = 1.0f / cparams.rope_freq_scale;
    if (factor <= 1.0f) {
        return 1.0f;
    }

    // The converter includes the 0.1 factor in the GGUF value of mscale_all_dim.
    const float log_factor = logf(factor);
    return (1.0f + 0.1f * log_factor) / (1.0f + hparams.rope_yarn_log_mul * log_factor);
}

void llama_model_gigachat35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_NORM_GATE_RANK, hparams.n_norm_gate_rank);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT, hparams.n_layer_dense_lead, false);

    if (hparams.n_layer_nextn >= hparams.n_layer_all) {
        throw std::runtime_error("GigaChat35: nextn_predict_layers must be smaller than block_count");
    }

    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,      hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,     hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl);
    if (hparams.n_embd_head_k_mla_impl == 0 || hparams.n_embd_head_v_mla_impl == 0) {
        throw std::runtime_error("GigaChat35: MLA key and value lengths must be positive");
    }
    if (hparams.n_embd_head_k() != uint64_t(hparams.n_lora_kv) + hparams.n_rot()) {
        throw std::runtime_error("GigaChat35: cache key length must equal KV LoRA rank plus rotary dimensions");
    }

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func);
    if (hparams.expert_gating_func < LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX ||
        hparams.expert_gating_func > LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        throw std::runtime_error("GigaChat35: unsupported expert gating function");
    }
    // the reference router runs in FP32 and normalizes the weights with sum + 1e-20
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;
    for (uint32_t il = hparams.n_layer_dense_lead; il < hparams.n_layer(); ++il) {
        if (hparams.n_expert_used(il) == 0 || hparams.n_expert_used(il) > hparams.n_expert) {
            throw std::runtime_error("GigaChat35: active expert count must be positive and not exceed expert count");
        }
    }

    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,   hparams.swiglu_clamp_exp,   hparams.n_layer_all);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP, hparams.swiglu_clamp_shexp, hparams.n_layer_all);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    if (hparams.ssm_n_group == 0 || hparams.ssm_dt_rank == 0 || hparams.ssm_dt_rank % hparams.ssm_n_group != 0) {
        throw std::runtime_error("GigaChat35: SSM head counts must be positive and value heads divisible by key heads");
    }
    if (hparams.ssm_d_conv < 2) {
        throw std::runtime_error("GigaChat35: SSM convolution kernel must be at least 2");
    }
    if (hparams.ssm_d_state == 0 || hparams.ssm_d_inner == 0) {
        throw std::runtime_error("GigaChat35: SSM dimensions must be positive");
    }
    if (hparams.ssm_d_inner != uint64_t(hparams.ssm_d_state) * hparams.ssm_dt_rank) {
        throw std::runtime_error("GigaChat35: SSM inner size must match the value head dimensions");
    }
    const uint64_t conv_dim = hparams.ssm_d_inner + 2 * uint64_t(hparams.ssm_n_group) * hparams.ssm_d_state;
    if (conv_dim > UINT32_MAX || (hparams.ssm_d_conv - 1) * conv_dim > UINT32_MAX ||
        uint64_t(hparams.ssm_d_state) * hparams.ssm_d_inner > UINT32_MAX) {
        throw std::runtime_error("GigaChat35: SSM cache dimensions exceed uint32 range");
    }

    ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all);

    ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL, hparams.rope_yarn_log_mul, false);

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_432B_A28B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_gigachat35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp | (ml.load_mtp ? 0 : TENSOR_SKIP_IF_VIRTUAL);

    const int64_t norm_gate_rank = hparams.n_norm_gate_rank;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    output_norm           = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,           "weight"), { n_embd }, 0);
    output_norm_gate_up   = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM_GATE_UP,   "weight"), { n_embd, norm_gate_rank }, 0);
    output_norm_gate_down = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM_GATE_DOWN, "weight"), { norm_gate_rank, n_embd }, 0);
    // try to load output.weight, if not found, use token_embd (tied embeddings)
    output                = create_tensor(tn(LLM_TENSOR_OUTPUT,                "weight"), { n_embd, n_vocab }, trunk_flags | TENSOR_NOT_REQUIRED);
    if (output == nullptr) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    const int64_t n_ff_shexp = hparams.n_ff_shexp;

    const int64_t n_embd_head_k_mla      = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla      = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_rope    = hparams.n_rot();
    const int64_t n_embd_head_qk_nope    = n_embd_head_k_mla - n_embd_head_qk_rope;
    const int64_t q_lora_rank            = hparams.n_lora_q;
    const int64_t kv_lora_rank           = hparams.n_lora_kv;

    if (n_embd_head_qk_nope < 1) {
        throw std::runtime_error("GigaChat35: MLA key length must exceed rotary dimensions");
    }
    if (kv_lora_rank <= 0) {
        throw std::runtime_error("GigaChat35: KV LoRA rank must be positive");
    }

    const int64_t head_k_dim = hparams.ssm_d_state;
    const int64_t head_v_dim = hparams.ssm_d_state;
    const int64_t n_k_heads  = hparams.ssm_n_group;
    const int64_t n_v_heads  = hparams.ssm_dt_rank;
    const int64_t key_dim    = head_k_dim * n_k_heads;
    const int64_t value_dim  = head_v_dim * n_v_heads;
    const int64_t conv_dim   = 2 * key_dim + value_dim;

    for (int il = 0; il < n_layer_all; ++il) {
        auto & layer = layers[il];
        const bool is_mtp = il >= n_layer;
        const int flags = is_mtp ? mtp_flags : trunk_flags;
        const int64_t n_head_l = hparams.n_head(il);

        layer.attn_norm           = create_tensor(tn(LLM_TENSOR_ATTN_NORM,           "weight", il), { n_embd }, flags);
        layer.attn_norm_gate_up   = create_tensor(tn(LLM_TENSOR_ATTN_NORM_GATE_UP,   "weight", il), { n_embd, norm_gate_rank }, flags);
        layer.attn_norm_gate_down = create_tensor(tn(LLM_TENSOR_ATTN_NORM_GATE_DOWN, "weight", il), { norm_gate_rank, n_embd }, flags);

        layer.attn_post_norm           = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM,           "weight", il), { n_embd }, flags);
        layer.attn_post_norm_gate_up   = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM_GATE_UP,   "weight", il), { n_embd, norm_gate_rank }, flags);
        layer.attn_post_norm_gate_down = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM_GATE_DOWN, "weight", il), { norm_gate_rank, n_embd }, flags);

        layer.ffn_norm           = create_tensor(tn(LLM_TENSOR_FFN_NORM,           "weight", il), { n_embd }, flags);
        layer.ffn_norm_gate_up   = create_tensor(tn(LLM_TENSOR_FFN_NORM_GATE_UP,   "weight", il), { n_embd, norm_gate_rank }, flags);
        layer.ffn_norm_gate_down = create_tensor(tn(LLM_TENSOR_FFN_NORM_GATE_DOWN, "weight", il), { norm_gate_rank, n_embd }, flags);

        layer.ffn_post_norm           = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,           "weight", il), { n_embd }, flags);
        layer.ffn_post_norm_gate_up   = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_GATE_UP,   "weight", il), { n_embd, norm_gate_rank }, flags);
        layer.ffn_post_norm_gate_down = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_GATE_DOWN, "weight", il), { norm_gate_rank, n_embd }, flags);

        if (is_mtp || !hparams.is_recr(il)) {
            if (hparams.n_head_kv(il) != 1) {
                throw std::runtime_error("GigaChat35: MLA requires one KV head");
            }
            if (q_lora_rank > 0) {
                layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", il), { n_embd, q_lora_rank }, flags);
                layer.attn_q_a_norm           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,           "weight", il), { q_lora_rank }, flags);
                layer.attn_q_a_norm_gate_up   = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM_GATE_UP,   "weight", il), { q_lora_rank, norm_gate_rank }, flags);
                layer.attn_q_a_norm_gate_down = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM_GATE_DOWN, "weight", il), { norm_gate_rank, q_lora_rank }, flags);
                layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", il), { q_lora_rank, n_head_l * n_embd_head_k_mla }, flags);
            } else {
                layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", il), { n_embd, n_head_l * n_embd_head_k_mla }, flags);
            }

            layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", il), { n_embd, kv_lora_rank + n_embd_head_qk_rope }, flags);
            layer.attn_kv_a_norm           = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM,           "weight", il), { kv_lora_rank }, flags);
            layer.attn_kv_a_norm_gate_up   = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM_GATE_UP,   "weight", il), { kv_lora_rank, norm_gate_rank }, flags);
            layer.attn_kv_a_norm_gate_down = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM_GATE_DOWN, "weight", il), { norm_gate_rank, kv_lora_rank }, flags);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", il), { n_embd_head_qk_nope, kv_lora_rank, n_head_l }, flags);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", il), { kv_lora_rank, n_embd_head_v_mla, n_head_l }, flags);
            layer.wo   = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_head_l * n_embd_head_v_mla, n_embd }, flags);

            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, n_head_l * n_embd_head_v_mla }, flags);
        } else {
            layer.wqkv       = create_tensor(tn(LLM_TENSOR_ATTN_QKV,   "weight", il), { n_embd, conv_dim }, flags);
            layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,  "weight", il), { n_embd, value_dim }, flags);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,   "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,  "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (il < (int) hparams.n_layer_dense_lead || is_mtp) {
            const int64_t n_ff = hparams.n_ff(il);
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, n_ff }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, n_ff }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { n_ff,   n_embd }, flags);
        } else {
            const int64_t n_ff_exp = hparams.n_ff_exp(il);
            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", il), { n_embd, n_expert }, flags);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   il), { n_expert }, flags);
            layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

            // Shared expert branch
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", il), { n_embd,    n_ff_shexp }, flags);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", il), { n_embd,    n_ff_shexp }, flags);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", il), { n_ff_shexp, n_embd }, flags);
        }

        // NextN/MTP tensors
        if (is_mtp) {
            layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, flags);
            layer.nextn.enorm           = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,           "weight", il), { n_embd }, flags);
            layer.nextn.enorm_gate_up   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM_GATE_UP,   "weight", il), { n_embd, norm_gate_rank }, flags);
            layer.nextn.enorm_gate_down = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM_GATE_DOWN, "weight", il), { norm_gate_rank, n_embd }, flags);
            layer.nextn.hnorm           = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,           "weight", il), { n_embd }, flags);
            layer.nextn.hnorm_gate_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM_GATE_UP,   "weight", il), { n_embd, norm_gate_rank }, flags);
            layer.nextn.hnorm_gate_down = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM_GATE_DOWN, "weight", il), { norm_gate_rank, n_embd }, flags);
            layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_norm           = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM,           "weight", il), { n_embd }, TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_norm_gate_up   = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM_GATE_UP,   "weight", il), { n_embd, norm_gate_rank }, TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_norm_gate_down = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM_GATE_DOWN, "weight", il), { norm_gate_rank, n_embd }, TENSOR_NOT_REQUIRED | flags);
            if (bool(layer.nextn.shared_head_norm) != bool(layer.nextn.shared_head_norm_gate_up) ||
                bool(layer.nextn.shared_head_norm) != bool(layer.nextn.shared_head_norm_gate_down)) {
                throw std::runtime_error("GigaChat35: incomplete MTP shared head norm in layer " + std::to_string(il));
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_gigachat35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }

    return std::make_unique<graph>(params);
}

llama_model_gigachat35::graph::graph(const llm_graph_params & params) : llm_build_delta_net_base(params) {
    const float kq_scale = get_kq_scale();

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid_k();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;

        // norm
        ggml_tensor * cur = build_zero_centered_gated_norm(
                inpL, layer.attn_norm, layer.attn_norm_gate_up, layer.attn_norm_gate_down, il);
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);

        // self-attention
        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn_mla(inp->get_attn(), cur, inp_pos, kq_scale, il);
        }
        cb(cur, "attn_out", il);

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur      = ggml_get_rows(ctx0, cur, inp_out_ids);
            residual = ggml_get_rows(ctx0, residual, inp_out_ids);
        }

        cur = build_zero_centered_gated_norm(
                cur, layer.attn_post_norm, layer.attn_post_norm_gate_up, layer.attn_post_norm_gate_down, il);
        cb(cur, "attn_post_norm", il);

        cur = ggml_add(ctx0, residual, cur);
        cb(cur, "attn_residual", il);

        residual = cur;
        cur = build_zero_centered_gated_norm(
                cur, layer.ffn_norm, layer.ffn_norm_gate_up, layer.ffn_norm_gate_down, il);
        cb(cur, "ffn_norm", il);

        // feed-forward network
        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        cur = build_zero_centered_gated_norm(
                cur, layer.ffn_post_norm, layer.ffn_post_norm_gate_up, layer.ffn_post_norm_gate_down, il);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, residual, cur);
        cb(cur, "ffn_residual", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    // keep the last l_out name; MTP reads this pre-norm tensor by pointer
    res->t_h_nextn = inpL;

    ggml_tensor * cur = build_zero_centered_gated_norm(
            inpL, model.output_norm, model.output_norm_gate_up, model.output_norm_gate_down, -1);

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_gigachat35::graph_mtp::graph_mtp(const llm_graph_params & params) : graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "GigaChat35 MTP requires n_layer_nextn > 0");

    const int il = hparams.n_layer() + cparams.nextn_layer_offset;
    GGML_ASSERT(cparams.nextn_layer_offset >= 0 &&
                cparams.nextn_layer_offset < (int) hparams.n_layer_nextn &&
                "nextn_layer_offset out of range [0, n_layer_nextn)");
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    const float kq_scale = get_kq_scale();

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;
    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    auto        * inp_attn    = build_attn_inp_k();

    ggml_tensor * h_norm = build_zero_centered_gated_norm(
            h_embd, layer.nextn.hnorm, layer.nextn.hnorm_gate_up, layer.nextn.hnorm_gate_down, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_zero_centered_gated_norm(
            tok_embd, layer.nextn.enorm, layer.nextn.enorm_gate_up, layer.nextn.enorm_gate_down, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * residual = cur;
    cur = build_zero_centered_gated_norm(
            cur, layer.attn_norm, layer.attn_norm_gate_up, layer.attn_norm_gate_down, il);
    cb(cur, "mtp_attn_norm", il);

    cur = build_layer_attn_mla(inp_attn, cur, inp_pos, kq_scale, il);
    cb(cur, "mtp_attn_out", il);

    cur = build_zero_centered_gated_norm(
            cur, layer.attn_post_norm, layer.attn_post_norm_gate_up, layer.attn_post_norm_gate_down, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = ggml_add(ctx0, residual, cur);
    cb(cur, "mtp_attn_residual", il);

    residual = cur;
    cur = build_zero_centered_gated_norm(
            cur, layer.ffn_norm, layer.ffn_norm_gate_up, layer.ffn_norm_gate_down, il);
    cb(cur, "mtp_ffn_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr,
            layer.ffn_gate, nullptr,
            layer.ffn_down, nullptr,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = build_zero_centered_gated_norm(
            cur, layer.ffn_post_norm, layer.ffn_post_norm_gate_up, layer.ffn_post_norm_gate_down, il);
    cb(cur, "mtp_ffn_post_norm", il);

    cur = ggml_add(ctx0, residual, cur);
    cb(cur, "mtp_ffn_residual", il);

    if (crop_before_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    // pre-norm hidden state is the input of the next MTP step
    res->t_h_nextn = cur;

    if (layer.nextn.shared_head_norm) {
        cur = build_zero_centered_gated_norm(
                cur, layer.nextn.shared_head_norm, layer.nextn.shared_head_norm_gate_up, layer.nextn.shared_head_norm_gate_down, -1);
    } else {
        cur = build_zero_centered_gated_norm(
                cur, model.output_norm, model.output_norm_gate_up, model.output_norm_gate_down, -1);
    }

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "GigaChat35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}

float llama_model_gigachat35::graph::get_kq_scale() const {
    GGML_ASSERT(ext_factor >= 0.0f);
    const float log_factor = logf(1.0f / freq_scale);
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        // llama_context compensates for ggml's YaRN multiplier only during extrapolation.
        mscale *= 1.0f + 0.1f * log_factor;
    }
    if (freq_scale < 1.0f) {
        mscale *= 1.0f + hparams.rope_yarn_log_mul * log_factor;
    }
    return mscale * mscale / sqrtf(float(hparams.n_embd_head_k_mla()));
}

ggml_tensor * llama_model_gigachat35::graph::build_zero_centered_gated_norm(
        ggml_tensor * input,
        ggml_tensor * weight,
        ggml_tensor * gate_up,
        ggml_tensor * gate_down,
        int           il) {
    ggml_tensor * cur = build_norm(input, weight, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * gate = build_lora_mm(gate_up, cur);
    gate = ggml_silu(ctx0, gate);
    gate = build_lora_mm(gate_down, gate);
    gate = ggml_sigmoid(ctx0, gate);

    cur = ggml_mul(ctx0, cur, gate);
    cur = ggml_scale(ctx0, cur, 2.0f);

    return cur;
}

ggml_tensor * llama_model_gigachat35::graph::build_linear_output_norm(
        ggml_tensor * input,
        ggml_tensor * weight,
        ggml_tensor * gate,
        int           il) {
    ggml_tensor * cur = build_norm(input, weight, nullptr, LLM_NORM_RMS, il);
    gate = ggml_sigmoid(ctx0, gate);
    cur = ggml_mul(ctx0, cur, gate);
    cur = ggml_scale(ctx0, cur, 2.0f);

    return cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_gigachat35::graph::build_qkvz(
        ggml_tensor * input,
        int           il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * qkv = build_lora_mm(model.layers[il].wqkv, input);
    qkv = ggml_reshape_3d(ctx0, qkv, qkv->ne[0], n_seq_tokens, n_seqs);
    cb(qkv, "linear_attn_qkv", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "linear_attn_z", il);

    return { qkv, z };
}

ggml_tensor * llama_model_gigachat35::graph::build_conv_input(
        llm_graph_input_rs * inp,
        ggml_tensor *        state,
        ggml_tensor *        qkv,
        int                  il) {
    const int64_t channels = qkv->ne[0];
    const int64_t n_conv   = hparams.ssm_d_conv - 1;
    if (!cparams.rs_replay) {
        return build_conv_state(inp, state, qkv, hparams.ssm_d_conv, channels, il);
    }

    const int64_t n_seqs   = ubatch.n_seqs;
    const int64_t n_tokens = ubatch.n_seq_tokens;
    const int64_t n_pend   = int64_t(cparams.n_rs_seq) + 1;
    const int64_t n_hist   = n_conv + n_pend;
    GGML_ASSERT(state->ne[0] == channels*n_hist);

    // Keep each channel's history together so tensor split assigns whole GDN heads.
    ggml_tensor * hist = build_rs(inp, state, state->ne[0], n_seqs);
    hist = ggml_reshape_3d(ctx0, hist, n_hist, channels, n_seqs);
    hist = ggml_cont(ctx0, ggml_transpose(ctx0, hist));
    cb(hist, "conv_hist", il);

    ggml_tensor * cols = ggml_concat(ctx0, ggml_get_rows(ctx0, hist, inp->rep_cols_r), qkv, 1);
    ggml_tensor * conv_input = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
    cb(conv_input, "conv_input", il);

    // A short ubatch stays pending for partial rollback. [TAG_RECURRENT_REPLAY]
    const int64_t n_dst = n_tokens >= 2 && n_tokens <= n_pend ? n_conv + n_tokens : n_conv;
    ggml_tensor * tail = ggml_view_3d(ctx0, cols, channels, n_dst, n_seqs, cols->nb[1], cols->nb[2],
            (n_conv + n_tokens - n_dst)*cols->nb[1]);
    ggml_tensor * dst = ggml_view_3d(ctx0, state, n_dst, channels, n_seqs,
            ggml_row_size(state->type, n_hist), state->nb[1], inp->mctx->get_head()*state->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_transpose(ctx0, tail), dst));

    return conv_input;
}

llm_graph_qkv llama_model_gigachat35::graph::build_recurrent_qkv(
        ggml_tensor * conv_qkv_mix,
        int           il) {
    const float eps_norm = 1e-6f; // fixed in the reference GDN
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    const int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && num_k_heads == 1 && num_v_heads > 1) {
        // Expand the single head before normalizing: the one-token view otherwise looks split inside the head.
        auto repeat_head = [&](ggml_tensor * x) {
            x = ggml_repeat_4d(ctx0, x, head_k_dim*num_v_heads, 1, n_seq_tokens, n_seqs);
            x = ggml_reshape_4d(ctx0, x, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
            return build_gdn_l2_norm(ctx0, x, eps_norm);
        };
        return { repeat_head(q_conv), repeat_head(k_conv), v_conv };
    }

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    // TODO: avoid repeats for fused GDN, needs broadcast configuration for GDN op [TAG_GGML_GDN_BCAST]
    if (num_k_heads != num_v_heads) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        const int64_t repeat_factor = num_v_heads / num_k_heads;

        // Insert the repeat dimension before the head index to keep each group together.
        ggml_tensor * q_reshaped = ggml_reshape_4d(ctx0, q_conv, head_k_dim, 1, num_k_heads, n_seq_tokens * n_seqs);
        ggml_tensor * k_reshaped = ggml_reshape_4d(ctx0, k_conv, head_k_dim, 1, num_k_heads, n_seq_tokens * n_seqs);

        ggml_tensor * q_repeated =
            ggml_repeat_4d(ctx0, q_reshaped, head_k_dim, repeat_factor, num_k_heads, n_seq_tokens * n_seqs);
        ggml_tensor * k_repeated =
            ggml_repeat_4d(ctx0, k_reshaped, head_k_dim, repeat_factor, num_k_heads, n_seq_tokens * n_seqs);

        q_conv = ggml_reshape_4d(ctx0, q_repeated, head_k_dim, num_k_heads * repeat_factor, n_seq_tokens, n_seqs);
        k_conv = ggml_reshape_4d(ctx0, k_repeated, head_k_dim, num_k_heads * repeat_factor, n_seq_tokens, n_seqs);
    }

    return { q_conv, k_conv, v_conv };
}

ggml_tensor * llama_model_gigachat35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv = qkvz.first;
    ggml_tensor * z   = qkvz.second;

    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "linear_attn_beta", il);

    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    alpha = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    alpha = ggml_softplus(ctx0, alpha);
    cb(alpha, "linear_attn_alpha", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(gate, "linear_attn_gate", il);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_input = build_conv_input(inp, conv_states_all, qkv, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "linear_attn_state", il);

    ggml_tensor * conv = ggml_ssm_conv(ctx0, conv_input, model.layers[il].ssm_conv1d);
    conv = ggml_silu(ctx0, conv);
    cb(conv, "linear_attn_conv", il);

    auto [q, k, v] = build_recurrent_qkv(conv, il);

    cb(q, "linear_attn_q", il);
    cb(k, "linear_attn_k", il);
    cb(v, "linear_attn_v", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q, k, v, gate, beta, state, il);

    z = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
    output = build_linear_output_norm(output, model.layers[il].ssm_norm, z, il);
    cb(output, "linear_attn_norm", il);

    output = ggml_reshape_3d(ctx0, output, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cur = build_lora_mm(model.layers[il].ssm_out, output);
    cur = ggml_reshape_2d(ctx0, cur, hparams.n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_gigachat35::graph::build_layer_attn_mla(
        llm_graph_input_attn_k * inp_attn,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        float                   kq_scale,
        int                     il) {
    const auto & layer = model.layers[il];

    const int64_t n_head_l              = hparams.n_head(il);
    const int64_t n_embd_head_k_mla     = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_rope   = hparams.n_rot();
    const int64_t n_embd_head_qk_nope   = n_embd_head_k_mla - n_embd_head_qk_rope;
    const int64_t q_lora_rank           = hparams.n_lora_q;
    const int64_t kv_lora_rank          = hparams.n_lora_kv;

    ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, cur);
    cb(gate, "attn_gate", il);

    ggml_tensor * q = nullptr;
    if (q_lora_rank > 0) {
        const float alpha_q = sqrtf(float(hparams.n_embd) / float(q_lora_rank));
        q = build_lora_mm(layer.wq_a, cur);
        q = build_zero_centered_gated_norm(q, layer.attn_q_a_norm, layer.attn_q_a_norm_gate_up, layer.attn_q_a_norm_gate_down, il);
        q = ggml_scale(ctx0, q, alpha_q);
        q = build_lora_mm(layer.wq_b, q);
    } else {
        q = build_lora_mm(layer.wq, cur);
    }
    cb(q, "q", il);

    // split into {n_embd_head_qk_nope, n_head, n_tokens}
    ggml_tensor * q_nope = ggml_view_3d(ctx0, q,
            n_embd_head_qk_nope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k_mla),
            ggml_row_size(q->type, n_embd_head_k_mla) * n_head_l,
            0);
    // and {n_embd_head_qk_rope, n_head, n_tokens}
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q,
            n_embd_head_qk_rope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k_mla),
            ggml_row_size(q->type, n_embd_head_k_mla) * n_head_l,
            ggml_row_size(q->type, n_embd_head_qk_nope));

    ggml_tensor * kv = build_lora_mm(layer.wkv_a_mqa, cur);
    cb(kv, "kv_cmpr_pe", il);

    // split into {kv_lora_rank, n_tokens}
    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv,
            kv_lora_rank, n_tokens,
            ggml_row_size(kv->type, kv_lora_rank + n_embd_head_qk_rope),
            0);
    // and {n_embd_head_qk_rope, 1, n_tokens}
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv,
            n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv->type, kv_lora_rank));

    q_pe = build_rope(q_pe, inp_pos, il);
    k_pe = build_rope(k_pe, inp_pos, il);
    cb(q_pe, "q_pe", il);
    cb(k_pe, "k_pe", il);

    const float alpha_kv = sqrtf(float(hparams.n_embd) / float(kv_lora_rank));
    kv_cmpr = build_zero_centered_gated_norm(kv_cmpr,
            layer.attn_kv_a_norm, layer.attn_kv_a_norm_gate_up, layer.attn_kv_a_norm_gate_down, il);
    kv_cmpr = ggml_scale(ctx0, kv_cmpr, alpha_kv);
    cb(kv_cmpr, "kv_cmpr", il);

    // {n_embd_head_qk_nope, n_tokens, n_head}
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    // {n_embd_head_qk_nope, kv_lora_rank, n_head} x {n_embd_head_qk_nope, n_tokens, n_head}
    ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
    // {kv_lora_rank, n_head, n_tokens}
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
    cb(q_nope_absorbed, "q_nope_absorbed", il);

    // {n_embd_head_qk_rope + kv_lora_rank, n_head, n_tokens}
    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
    cb(Qcur, "Qcur", il);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    // {n_embd_head_qk_rope + kv_lora_rank, 1, n_tokens}
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    // {kv_lora_rank, 1, n_tokens}
    ggml_tensor * Vcur = kv_cmpr;
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // note: MLA with the absorption optimization converts into MQA (ie: GQA with 1 group)
    cur = build_attn(inp_attn,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, layer.wv_b, kq_scale, il);
    cb(cur, "attn_pregate", il);

    gate = ggml_sigmoid(ctx0, gate);
    cur = ggml_mul(ctx0, cur, gate);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(layer.wo, cur);
    return cur;
}

ggml_tensor * llama_model_gigachat35::graph::build_layer_ffn(ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    if (il < int(hparams.n_layer_dense_lead)) {
        return build_ffn(cur,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
    }

    // MoE branch
    ggml_tensor * moe_out = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            n_expert, hparams.n_expert_used(il),
            LLM_FFN_SILU,
            hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            static_cast<llama_expert_gating_func_type>(hparams.expert_gating_func),
            il,
            nullptr,
            layer.ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // FFN shared expert
    ggml_tensor * shared = build_ffn(cur,
            layer.ffn_up_shexp,   nullptr,
            layer.ffn_gate_shexp, nullptr,
            layer.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(shared, "ffn_shared", il);

    return ggml_add(ctx0, moe_out, shared);
}
