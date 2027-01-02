#include "models.h"
#include "llama-memory-recurrent.h"

void llama_model_olmicro::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_EMBEDDING_SCALE,             hparams.f_embedding_scale);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_NORM_EPS,       hparams.ssm_norm_eps);

    ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all);

    // the value heads are split into heads of the key size, so the op on a square state can run them
    if (hparams.ssm_d_state == 0 || hparams.ssm_dt_rank == 0 || hparams.ssm_d_inner == 0 || hparams.ssm_n_group != hparams.ssm_dt_rank ||
        hparams.ssm_d_inner % hparams.ssm_dt_rank != 0 ||
        (hparams.ssm_d_inner / hparams.ssm_dt_rank) % hparams.ssm_d_state != 0 ||
        hparams.ssm_d_conv == 0) {
        throw std::runtime_error("unsupported Olmicro configuration");
    }

    switch (hparams.n_embd) {
        case 640:  type = LLM_TYPE_270M; break;
        case 768:  type = LLM_TYPE_450M; break;
        case 1024: type = LLM_TYPE_0_8B; break;
        case 1280: type = LLM_TYPE_1_4B; break;
        default:   type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_olmicro::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab}, 0);
    tok_norm    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,     "weight"),    {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,          "weight"),    {n_embd, n_vocab}, 0);

    const int64_t d_conv  = hparams.ssm_d_conv;
    const int64_t n_k     = hparams.ssm_n_group;
    const int64_t n_v     = hparams.ssm_dt_rank;
    const int64_t d_k     = hparams.ssm_d_state;
    const int64_t d_inner = hparams.ssm_d_inner;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_FFN_NORM,       "weight", i), {n_embd}, 0);
        layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,  "weight", i), {n_embd}, 0);

        if (hparams.is_recr(i)) {
            layer.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, n_k * d_k}, 0);
            layer.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, n_k * d_k}, 0);
            layer.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, d_inner}, 0);
            layer.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {d_inner, n_embd}, 0);
            layer.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, d_inner}, 0);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,    "weight", i), {d_conv, 2 * n_k * d_k + d_inner}, 0);
            layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,     "weight", i), {n_embd, n_v}, 0);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,      "weight", i), {n_embd, n_v}, 0);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,            i), {n_v}, 0);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,        "bias",   i), {n_v}, 0);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,      "weight", i), {d_inner / n_v}, 0);
        } else {
            const int64_t n_head_i    = hparams.n_head(i);
            const int64_t n_head_kv_i = hparams.n_head_kv(i);

            layer.wq          = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), {n_embd, n_embd_head_k * n_head_i}, 0);
            layer.wk          = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), {n_embd, n_embd_head_k * n_head_kv_i}, 0);
            layer.wv          = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), {n_embd, n_embd_head_v * n_head_kv_i}, 0);
            layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), {n_embd_head_v * n_head_i, n_embd}, 0);
            layer.wg          = create_tensor(tn(LLM_TENSOR_ATTN_GATE,   "weight", i), {n_embd, n_embd_head_v * n_head_i}, 0);
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_olmicro::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_olmicro::graph::graph(const llm_graph_params & params) : llm_build_delta_net_base(params) {
    ggml_tensor * cur;
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    // the RMS norm cancels the scale except through its epsilon, so it is still applied
    inpL = ggml_scale(ctx0, inpL, hparams.f_embedding_scale);
    inpL = build_norm(inpL, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "inp_norm", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * residual = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recr(il)) {
            cur = build_gdn_layer(inp->get_recr(), cur, il);
        } else {
            cur = build_attn_layer(inp->get_attn(), cur, il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
            residual = ggml_get_rows(ctx0, residual, inp_out_ids);
        }

        cur = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        cur = ggml_add(ctx0, cur, residual);
        cb(cur, "attn_residual", il);

        residual = cur;

        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   nullptr,
                model.layers[il].ffn_gate, nullptr,
                model.layers[il].ffn_down, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = build_norm(cur, model.layers[il].ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, residual);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

ggml_tensor * llama_model_olmicro::graph::build_attn_layer(llm_graph_input_attn_kv * inp, ggml_tensor * x, int il) {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head   = hparams.n_embd_head_k();
    const int64_t n_embd_head_v = hparams.n_embd_head_v();
    const int64_t n_head_i      = hparams.n_head(il);
    const int64_t n_head_kv_i   = hparams.n_head_kv(il);

    ggml_tensor * Qcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, x), n_embd_head,   n_head_i,    n_tokens);
    ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, x), n_embd_head,   n_head_kv_i, n_tokens);
    ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, x), n_embd_head_v, n_head_kv_i, n_tokens);

    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // NoPE: no rotary embedding
    ggml_tensor * cur = build_attn(inp,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
    cb(cur, "attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(layer.wg, x)));
    cb(cur, "attn_gated", il);

    return build_lora_mm(layer.wo, cur);
}

ggml_tensor * llama_model_olmicro::graph::build_gdn_layer(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & layer = model.layers[il];

    const int64_t d_k     = hparams.ssm_d_state;
    const int64_t n_k     = hparams.ssm_n_group;
    const int64_t n_v     = hparams.ssm_dt_rank;
    const int64_t d_v     = hparams.ssm_d_inner / n_v;
    const int64_t n_split = d_v / d_k;
    const int64_t n_heads = n_split * n_v;
    const int64_t t       = ubatch.n_seq_tokens;
    const int64_t s       = ubatch.n_seqs;
    const int64_t qk_dim  = n_k * d_k;
    const int64_t chans   = 2 * qk_dim + hparams.ssm_d_inner;
    GGML_ASSERT(ubatch.equal_seqs() && t * s == n_tokens);

    ggml_tensor * qkv = ggml_concat(ctx0, build_lora_mm(layer.wq, x), build_lora_mm(layer.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(layer.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, chans, t, s);

    ggml_tensor * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, chans, il);
    ggml_tensor * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, layer.ssm_conv1d));
    cb(mixed, "conv_out", il);

    ggml_tensor * q = ggml_view_3d(ctx0, mixed, d_k, n_k, n_tokens, d_k * mixed->nb[0], mixed->nb[1], 0);
    ggml_tensor * k = ggml_view_3d(ctx0, mixed, d_k, n_k, n_tokens, d_k * mixed->nb[0], mixed->nb[1], qk_dim * mixed->nb[0]);
    ggml_tensor * v = ggml_view_4d(ctx0, mixed, d_k, n_split, n_v, n_tokens, d_k * mixed->nb[0], d_v * mixed->nb[0], mixed->nb[1], 2 * qk_dim * mixed->nb[0]);

    q = build_gdn_l2_norm(ctx0, q, 1e-6f);
    k = build_gdn_l2_norm(ctx0, k, 1e-6f);

    // allow_neg_eigval: beta in (0, 2)
    ggml_tensor * beta = ggml_scale(ctx0, ggml_sigmoid(ctx0, build_lora_mm(layer.ssm_beta, x)), 2.0f);
    ggml_tensor * g    = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(layer.ssm_alpha, x), layer.ssm_dt));
    g = ggml_mul(ctx0, g, layer.ssm_a);

    // the op needs a square state: each value column is updated on its own, so a value head is split into n_split heads of d_k that share q, k, g and beta
    // the op maps value head j to key head j % n_k, so the split heads are ordered [part][head]
    v = ggml_cont_4d(ctx0, ggml_permute(ctx0, v, 0, 2, 1, 3), d_k, n_heads, t, s);
    beta = ggml_repeat_4d(ctx0, beta, n_heads, n_tokens, 1, 1);
    g    = ggml_repeat_4d(ctx0, g,    n_heads, n_tokens, 1, 1);

    ggml_tensor * states = inp->mctx->get_s_l(il);
    ggml_tensor * state  = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d_k, d_k, n_heads, s);

    ggml_tensor * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,    d_k, n_k,     t, s),
            ggml_reshape_4d(ctx0, k,    d_k, n_k,     t, s),
            v,
            ggml_reshape_4d(ctx0, g,    1,   n_heads, t, s),
            ggml_reshape_4d(ctx0, beta, 1,   n_heads, t, s), state, il);
    cb(out, "gdn_out", il);

    // join the parts back into the value heads: [d_k, n_v, n_split] -> [d_k, n_split, n_v]
    out = ggml_reshape_4d(ctx0, out, d_k, n_v, n_split, n_tokens);
    out = ggml_cont_3d(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3), d_v, n_v, n_tokens);

    // gated RMS norm per value head: norm, weight, then silu(gate)
    out = ggml_rms_norm(ctx0, out, hparams.ssm_norm_eps);
    out = ggml_mul(ctx0, out, layer.ssm_norm);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, ggml_reshape_3d(ctx0, build_lora_mm(layer.wg, x), d_v, n_v, n_tokens)));
    out = ggml_reshape_2d(ctx0, out, hparams.ssm_d_inner, n_tokens);

    return build_lora_mm(layer.wo, out);
}
