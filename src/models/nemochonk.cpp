#include "models.h"
#include "llama-memory-recurrent.h"

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
    hparams.n_ctx_train = std::min(hparams.n_ctx_train, hparams.indexer_top_k);
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];
        auto weight = [&](llm_tensor id, std::initializer_list<int64_t> shape, const char * suffix = "weight") {
            return create_tensor(tn(id, suffix, i), shape, 0);
        };

        l.attn_norm     = weight(LLM_TENSOR_ATTN_NORM,     {n_embd});
        l.hc_attn_read  = weight(LLM_TENSOR_HC_ATTN_READ,  {n_stream});
        l.hc_attn_write = weight(LLM_TENSOR_HC_ATTN_WRITE, {n_stream});
        l.hc_attn_mix   = weight(LLM_TENSOR_HC_ATTN_MIX,   {n_stream, n_stream});

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = weight(LLM_TENSOR_ATTN_Q,       {n_embd, d});
            l.wk         = weight(LLM_TENSOR_ATTN_K,       {n_embd, d*r});
            l.wv         = weight(LLM_TENSOR_ATTN_V,       {n_embd, v*r});
            l.wo         = weight(LLM_TENSOR_ATTN_OUT,     {v, n_embd});
            l.wg         = weight(LLM_TENSOR_ATTN_GATE,    {n_embd, v});
            l.ssm_q_conv = weight(LLM_TENSOR_SSM_CONV1D_Q, {k, d});
            l.ssm_k_conv = weight(LLM_TENSOR_SSM_CONV1D_K, {k, d*r});
            l.ssm_v_conv = weight(LLM_TENSOR_SSM_CONV1D_V, {k, v*r});
            l.ssm_alpha  = weight(LLM_TENSOR_SSM_ALPHA,    {n_embd, h});
            l.ssm_beta   = weight(LLM_TENSOR_SSM_BETA,     {n_embd, h*r});
            l.ssm_a      = weight(LLM_TENSOR_SSM_A_NOSCAN, {h});
            l.ssm_dt_b   = weight(LLM_TENSOR_SSM_DT,       {h}, "bias");
            l.ssm_norm   = weight(LLM_TENSOR_SSM_NORM,     {v});
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = weight(LLM_TENSOR_ATTN_Q,   {n_embd, n_embd_head_k*n_head});
            l.wk = weight(LLM_TENSOR_ATTN_K,   {n_embd, hparams.n_embd_k_gqa(i)});
            l.wv = weight(LLM_TENSOR_ATTN_V,   {n_embd, hparams.n_embd_v_gqa(i)});
            l.wo = weight(LLM_TENSOR_ATTN_OUT, {n_embd_head_v*n_head, n_embd});

            l.indexer_q_norm   = weight(LLM_TENSOR_INDEXER_Q_NORM,   {n_embd});
            l.indexer_q_norm_b = weight(LLM_TENSOR_INDEXER_Q_NORM,   {n_embd}, "bias");
            l.indexer_k_norm   = weight(LLM_TENSOR_INDEXER_K_NORM,   {d});
            l.indexer_k_norm_b = weight(LLM_TENSOR_INDEXER_K_NORM,   {d}, "bias");
            l.indexer_attn_q_b = weight(LLM_TENSOR_INDEXER_ATTN_Q_B, {n_embd, d*h});
            l.indexer_attn_k   = weight(LLM_TENSOR_INDEXER_ATTN_K,   {n_embd, d});
            l.indexer_proj     = weight(LLM_TENSOR_INDEXER_PROJ,     {n_embd, h});
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = weight(LLM_TENSOR_FFN_NORM,     {n_embd});
        l.hc_ffn_read  = weight(LLM_TENSOR_HC_FFN_READ,  {n_stream});
        l.hc_ffn_write = weight(LLM_TENSOR_HC_FFN_WRITE, {n_stream});
        l.hc_ffn_mix   = weight(LLM_TENSOR_HC_FFN_MIX,   {n_stream, n_stream});

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = weight(LLM_TENSOR_FFN_UP,   {n_embd, hparams.n_ff(i)});
            l.ffn_down = weight(LLM_TENSOR_FFN_DOWN, {hparams.n_ff(i), n_embd});
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            l.hc_moe_read      = weight(LLM_TENSOR_HC_MOE_READ,      {n_stream});
            l.ffn_pre_exp_norm = weight(LLM_TENSOR_FFN_PRE_EXP_NORM, {n_embd});
            l.ffn_gate_inp     = weight(LLM_TENSOR_FFN_GATE_INP,     {n_embd, n_expert});
            l.ffn_exp_probs_b  = weight(LLM_TENSOR_FFN_EXP_PROBS_B,  {n_expert}, "bias");
            l.ffn_latent_down  = weight(LLM_TENSOR_FFN_LATENT_DOWN,  {n_embd, d});
            l.ffn_latent_up    = weight(LLM_TENSOR_FFN_LATENT_UP,    {d, n_embd});
            l.ffn_routed_norm  = weight(LLM_TENSOR_FFN_ROUTED_NORM,  {d});
            l.ffn_up_exps      = weight(LLM_TENSOR_FFN_UP_EXPS,      {d, f, n_expert});
            l.ffn_down_exps    = weight(LLM_TENSOR_FFN_DOWN_EXPS,    {f, d, n_expert});
            l.ffn_up_shexp     = weight(LLM_TENSOR_FFN_UP_SHEXP,     {n_embd, f});
            l.ffn_down_shexp   = weight(LLM_TENSOR_FFN_DOWN_SHEXP,   {f, n_embd});
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    if (cparams.n_ctx_seq > hparams.indexer_top_k) {
        throw std::runtime_error(format("NemoChonk: sparse attention is not implemented, use -c %u or less", hparams.indexer_top_k));
    }

    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x   = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cur), n_embd_head_k, n_head, n_tokens);
            auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
            auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
            cur = build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                auto * logits = build_lora_mm(l.ffn_gate_inp, shortcut);
                auto * latent = build_lora_mm(l.ffn_latent_down, shortcut);
                latent = build_moe_ffn(latent,
                        l.ffn_gate_inp,
                        l.ffn_up_exps,
                        nullptr,
                        l.ffn_down_exps,
                        l.ffn_exp_probs_b,
                        hparams.n_expert, hparams.n_expert_used(il),
                        LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                        hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func,
                        il, logits);
                latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);

                cur = build_ffn(cur,
                        l.ffn_up_shexp,   nullptr,
                        nullptr,          nullptr,
                        l.ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
                cur = ggml_add(ctx0, cur, build_lora_mm(l.ffn_latent_up, latent));
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    x = read(model.hc_head_read, model.output_norm, -1);
    if (ids) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * kernel = ggml_concat(ctx0, ggml_concat(ctx0, l.ssm_q_conv, l.ssm_k_conv, 1), l.ssm_v_conv, 1);
    auto * conv   = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed  = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, kernel));

    // move the updates next to the tokens so each update is one delta-net step
    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        auto * a = ggml_view_4d(ctx0, mixed, width, steps, h, n_tokens, width*mixed->nb[0],
                width*steps*mixed->nb[0], channels*mixed->nb[0], offset*mixed->nb[0]);
        return ggml_cont(ctx0, ggml_permute(ctx0, a, 0, 2, 1, 3));
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_reshape_3d(ctx0, build_lora_mm(l.ssm_beta, x), r, h, n_tokens);
    beta = ggml_sigmoid(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, beta)));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
