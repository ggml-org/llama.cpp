#include "models.h"

#include "llama-impl.h"

#include <cmath>
#include <cstring>

// Adapted from the MIT-licensed ArifiLabs Hy4 DFly graph (bf66cda8).
// The external B6 adds latent routed experts and attentive block correction.
void llama_model_dflash::load_hparams_dfly2_hy4(llama_model_loader & ml) {
    auto & hp = hparams;
    std::vector<int32_t> kv, index;
    uint32_t n_kv, n_index;
    ml.get_arr_n(LLM_KV_DFLASH_TARGET_KV_LAYERS, n_kv);
    ml.get_arr_n(LLM_KV_DFLASH_TARGET_INDEX_LAYERS, n_index);
    if (n_kv != 3 || n_index != 3) {
        throw std::runtime_error("expected three DFly2 target KV and index layers");
    }
    ml.get_arr(LLM_KV_DFLASH_TARGET_KV_LAYERS, kv);
    ml.get_arr(LLM_KV_DFLASH_TARGET_INDEX_LAYERS, index);
    if (kv != std::vector<int32_t>({33, 37, 41}) || kv != index || hp.n_layer() != kv.size() ||
            hp.dflash_block_size != 6 || hp.n_embd != 3072 || hp.n_head() != 32 || hp.n_rot() != 64) {
        throw std::runtime_error("unsupported DFly2 layout (expected Hy4-flash B6)");
    }
    hp.n_dflash_target_kv_layers = kv.size();
    std::copy(kv.begin(), kv.end(), hp.dflash_target_kv_layers.begin());
    bool causal, sample_from_anchor, has_confidence;
    ml.get_key(LLM_KV_ATTENTION_CAUSAL, causal);
    ml.get_key(LLM_KV_DFLASH_SAMPLE_FROM_ANCHOR, sample_from_anchor);
    ml.get_key(LLM_KV_DFLASH_HAS_CONFIDENCE_HEAD, has_confidence);
    if (causal || sample_from_anchor || has_confidence) {
        throw std::runtime_error("incompatible DFly2 block or correction head");
    }
    uint32_t mask = 0;
    ml.get_key(LLM_KV_TOKENIZER_MASK_ID, mask);
    hp.dflash_mask_token_id = mask;
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hp.dflash_target_index_topk);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA, hp.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hp.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK, hp.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK, hp.n_lora_kv);
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH, hp.n_expert_latent);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hp.n_ff_exp_arr, hp.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT, hp.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hp.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM, hp.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hp.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hp.swiglu_clamp_exp, hp.n_layer_all);
    // AngelSpec clamps the routed expert inputs only for this checkpoint.
    if (hp.n_lora_q != 1024 || hp.n_lora_kv != 512 || hp.n_embd_head_k_mla() != 256 ||
            hp.n_embd_head_v_mla() != 256 || hp.n_expert != 128 || hp.n_expert_used() != 3 ||
            hp.n_expert_latent != 1536 || hp.n_expert_shared != 1 || hp.dflash_target_index_topk != 2048 ||
            hp.n_ff_exp() != 1536 || hp.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID || mask != 120009) {
        throw std::runtime_error("incompatible Hy4-flash B6 dimensions");
    }
}

void llama_model_dflash::load_tensors_dfly2_hy4() {
    LLAMA_LOAD_LOCALS;

    if (n_vocab != 120832) {
        throw std::runtime_error("DFly2 requires the Hy4-flash vocabulary");
    }

    const int64_t q_lora_rank       = hparams.n_lora_q;
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t qk_nope_head_dim  = n_embd_head_k_mla - n_rot;
    const int64_t latent = hparams.n_expert_latent;
    const int64_t ff = hparams.n_ff_exp();
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    dfly_mtp_enorm = create_tensor(tn(LLM_TENSOR_DFLY_MTP_ENORM, "weight"), {n_embd}, 0);
    dfly_mtp_hnorm = create_tensor(tn(LLM_TENSOR_DFLY_MTP_HNORM, "weight"), {n_embd}, 0);
    dfly_mtp_eh_proj = create_tensor(tn(LLM_TENSOR_DFLY_MTP_EH_PROJ, "weight"), {2*n_embd, n_embd}, 0);
    dfly_mtp_gate = create_tensor(tn(LLM_TENSOR_DFLY_MTP_GATE, "weight"), {n_embd}, 0);
    dfly_hc_hnorm = create_tensor(tn(LLM_TENSOR_DFLY_HC_HNORM, "weight"), {n_embd}, 0);
    dfly_hc_enorm = create_tensor(tn(LLM_TENSOR_DFLY_HC_ENORM, "weight"), {n_embd}, 0);
    dfly_hc_gate = create_tensor(tn(LLM_TENSOR_DFLY_HC_GATE, "weight"), {2*n_embd, n_embd}, 0);
    dfly_hc_up = create_tensor(tn(LLM_TENSOR_DFLY_HC_UP, "weight"), {2*n_embd, n_embd}, 0);
    dfly_hc_down = create_tensor(tn(LLM_TENSOR_DFLY_HC_DOWN, "weight"), {n_embd, n_embd}, 0);
    dfly_corr_qa = create_tensor(tn(LLM_TENSOR_DFLY_CORR_QA, "weight"), {2*n_embd, q_lora_rank}, 0);
    dfly_corr_qnorm = create_tensor(tn(LLM_TENSOR_DFLY_CORR_QNORM, "weight"), {q_lora_rank}, 0);
    dfly_corr_qb = create_tensor(tn(LLM_TENSOR_DFLY_CORR_QB, "weight"), {q_lora_rank, n_head * n_embd_head_k_mla}, 0);
    dfly_corr_kv = create_tensor(tn(LLM_TENSOR_DFLY_CORR_KV, "weight"), {2*n_embd, kv_lora_rank + n_rot}, 0);
    dfly_corr_knorm = create_tensor(tn(LLM_TENSOR_DFLY_CORR_KNORM, "weight"), {kv_lora_rank}, 0);
    dfly_corr_kvb = create_tensor(tn(LLM_TENSOR_DFLY_CORR_KVB, "weight"), {kv_lora_rank, n_head*(qk_nope_head_dim+n_embd_head_v_mla)}, 0);
    dfly_corr_out = create_tensor(tn(LLM_TENSOR_DFLY_CORR_OUT, "weight"), {n_head*n_embd_head_v_mla, n_embd}, 0);
    dfly_corr_sinks = create_tensor(tn(LLM_TENSOR_DFLY_CORR_SINKS, "weight"), {n_head}, 0);
    dfly_block_sinks = create_tensor(tn(LLM_TENSOR_DFLY_BLOCK_SINKS, "weight"), {n_head}, 0);
    dfly_block_gate = create_tensor(tn(LLM_TENSOR_DFLY_BLOCK_GATE, "weight"), {2*n_embd, n_head}, 0);
    dfly_block_rel_bias = create_tensor(tn(LLM_TENSOR_DFLY_BLOCK_REL_BIAS, "weight"), {16, n_head}, 0);
    dfly_block_gate_bias = create_tensor(tn(LLM_TENSOR_DFLY_BLOCK_GATE_BIAS, "weight"), {16, n_head}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, 0);
        layer.wq_a           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,       "weight", i), { n_embd, q_lora_rank }, 0);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), { q_lora_rank }, 0);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,       "weight", i), { q_lora_rank, n_head * n_embd_head_k_mla }, 0);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), { n_embd, kv_lora_rank + n_rot }, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { kv_lora_rank }, 0);
        layer.wkv_b = create_tensor(tn(LLM_TENSOR_DFLY_KV_B, "weight", i), {kv_lora_rank, n_head*(qk_nope_head_dim+n_embd_head_v_mla)}, 0);
        layer.attn_sinks     = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,     "weight", i), { n_head }, 0);
        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), { n_embd, n_head * n_embd_head_v_mla }, 0);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), { n_head * n_embd_head_v_mla, n_embd }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, 0);

        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_FFN_NORM,       "weight", i), { n_embd }, 0);
        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, 0);
        layer.ffn_routed_up = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_UP, "weight", i), {latent, n_embd}, 0);
        layer.ffn_routed_down = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_DOWN, "weight", i), {n_embd, latent}, 0);
        layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i), {latent, ff, n_expert}, 0);
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {latent, ff, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {ff, latent, n_expert}, 0);
        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, ff}, 0);
        layer.ffn_up_shexp = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", i), {n_embd, ff}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {ff, n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_DFLY_COMBINE_NORM, "weight", i), {n_embd}, 0);
    }
}

namespace {

// Host input data is owned by the graph until the scheduler copies it.
struct dfly_hy4_raw_input : public llm_graph_input_i {
    struct item {
        ggml_tensor * t;
        std::vector<uint8_t> bytes;
    };
    std::vector<item> items;

    template<class T>
    void add(ggml_tensor * t, const T * src, size_t n) {
        item it { t, std::vector<uint8_t>(n * sizeof(T)) };
        if (src) {
            std::memcpy(it.bytes.data(), src, it.bytes.size());
        }
        items.push_back(std::move(it));
    }

    void set_input(const llama_ubatch * /*ubatch*/) override {
        for (const auto & it : items) {
            ggml_backend_tensor_set(it.t, it.bytes.data(), 0, it.bytes.size());
        }
    }

    bool can_reuse(const llm_graph_params & /*params*/) override {
        return false;
    }
};

// Reorder interleaved norm_adjacent RoPE pairs into NeoX halves when paired with an M-RoPE Hy4-Flash target
// (whose cached k_pe rows were stored in NeoX-reordered layout by hy-v4-flash.cpp).
static ggml_tensor * dfly_hy4_rope_to_neox(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_rot = x->ne[0];
    x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot / 2, x->ne[1], x->ne[2]);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, x, n_rot, x->ne[2], x->ne[3]);
}

static ggml_tensor * dfly_hy4_gather_tgt_k(
        ggml_context * ctx0,
        ggml_tensor * k_tgt_storage,
        ggml_tensor * inp_idxs,
        int64_t k_dim) {
    // k_tgt_storage is [kv_lora_rank + n_rot, kv_size, n_stream] (1 KV head for MLA; k_dim = 576)
    GGML_ASSERT(k_tgt_storage->ne[0] == k_dim);
    const int64_t total_rows = k_tgt_storage->ne[1] * k_tgt_storage->ne[2];
    ggml_tensor * k_2d = ggml_reshape_2d(ctx0, k_tgt_storage, k_dim, total_rows);
    return ggml_get_rows(ctx0, k_2d, inp_idxs); // [k_dim, n_ctx_sel] F32
}

} // namespace

llama_model_dflash::graph_dfly2_hy4::graph_dfly2_hy4(const llm_graph_params & params) :
    llm_graph_context(params) {

    const int64_t kv_lora_rank       = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla  = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla  = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_rot;
    const int64_t k_dim              = kv_lora_rank + n_rot;
    const float   kq_scale           = 1.0f / sqrtf((float) n_embd_head_k_mla);

    ggml_tensor * tok_embd = get_tok_embd(*this, model);
    ggml_tensor * lm_head  = get_lm_head(*this, model);

    // Match target KV cache k_pe layout: text-only Hy4-Flash stores NORM-adjacent k_pe,
    // while M-RoPE VL Hy4-Flash reorders k_pe via rope_to_neox before IMROPE.
    const llama_model * model_tgt = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    const bool tgt_mrope = model_tgt != nullptr && model_tgt->hparams.use_mrope();
    const int  eff_rope_type = tgt_mrope ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL;

    auto raw_inp = std::make_unique<dfly_hy4_raw_input>();

    // During sched_reserve (dfly_step == nullptr), reserve worst-case fused backbone + unrolled correction graph
    const bool is_reserve = (dfly_step == nullptr);
    const int32_t n_draft = is_reserve
        ? std::min<int32_t>(hparams.dflash_block_size - 1, n_tokens - 1)
        : std::min<int32_t>(dfly_step->n_draft, std::max<int32_t>(0, (int32_t) n_tokens - 1));
    ggml_tensor * correction_context = nullptr;
    auto split_kv = [&](ggml_tensor * fused, ggml_tensor *& wk, ggml_tensor *& wv) {
        fused = ggml_cast(ctx0, fused, GGML_TYPE_F32);
        const size_t head_stride = (n_embd_head_qk_nope + n_embd_head_v_mla) * fused->nb[1];
        auto * k = ggml_view_3d(ctx0, fused, kv_lora_rank, n_embd_head_qk_nope, n_head, fused->nb[1], head_stride, 0);
        wk = ggml_cont(ctx0, ggml_transpose(ctx0, k));
        wv = ggml_view_3d(ctx0, fused, kv_lora_rank, n_embd_head_v_mla, n_head, fused->nb[1], head_stride,
                n_embd_head_qk_nope * fused->nb[1]);
    };

    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    res->t_inp_tokens = inp_tokens;
    {
        auto inp_tok = std::make_unique<llm_graph_input_embd>(n_embd);
        inp_tok->tokens = inp_tokens;
        res->add_input(std::move(inp_tok));
    }

    // Explicit draft block positions: [a, a + 1, ..., a + w - 1]
    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_pos);
    {
        const int32_t a0 = is_reserve ? 0 : (int32_t) dfly_step->anchor_pos;
        std::vector<int32_t> pos_data((size_t) n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            pos_data[(size_t) i] = a0 + (int32_t) i;
        }
        raw_inp->add(inp_pos, pos_data.data(), (size_t) n_tokens);
    }

    ggml_tensor * raw_emb = ggml_get_rows(ctx0, tok_embd, inp_tokens); // [n_embd, n_tokens]
    ggml_tensor * inpL = raw_emb;
    cb(inpL, "dfly_inp_embd", -1);

    // Slot-0 MTPFusion: x[0] += (dfly_fusion_eh @ [RMSNorm(E(anchor), f_enorm); RMSNorm(h_prev, f_hnorm)]) * f_gate
    {
        ggml_tensor * inp_h_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, 1);
        ggml_set_input(inp_h_prev);
        raw_inp->add(inp_h_prev, is_reserve ? nullptr : dfly_step->h_prev, (size_t) n_embd);

        ggml_tensor * anchor_emb = ggml_cont(ctx0, ggml_view_2d(ctx0, raw_emb, n_embd, 1, raw_emb->nb[1], 0));
        ggml_tensor * en = build_norm(anchor_emb, model.dfly_mtp_enorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * hn = build_norm(inp_h_prev, model.dfly_mtp_hnorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * cat = ggml_concat(ctx0, en, hn, 0); // [2*n_embd, 1]
        ggml_tensor * fused = build_lora_mm(model.dfly_mtp_eh_proj, cat);
        fused = ggml_mul(ctx0, fused, model.dfly_mtp_gate);
        if (n_tokens > 1) {
            fused = ggml_pad_ext(ctx0, fused, 0, 0, 0, n_tokens - 1, 0, 0, 0, 0);
        }
        inpL = ggml_add(ctx0, inpL, fused);
        cb(inpL, "dfly_mtp_fused", -1);
    }

    // Each draft layer reads the selected latent rows of its paired target layer.
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // Pre-attention RMSNorm (kept as `u` for attn_gate)
        ggml_tensor * u = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(u, "attn_norm", il);

        // Q projection + Q LoRA norm + split [q_nope(192), q_pe(64)]
        ggml_tensor * qr = build_lora_mm(layer.wq_a, u);
        qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
        ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens,
                ggml_row_size(q->type, n_embd_head_k_mla),
                ggml_row_size(q->type, n_embd_head_k_mla) * n_head, 0);
        ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot, n_head, n_tokens,
                ggml_row_size(q->type, n_embd_head_k_mla),
                ggml_row_size(q->type, n_embd_head_k_mla) * n_head,
                ggml_row_size(q->type, n_embd_head_qk_nope));

        // Draft KV projection + split [draft_kv_cmpr(512), draft_k_pe(64)]
        ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, u);
        ggml_tensor * draft_kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, k_dim), 0);
        ggml_tensor * draft_k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, k_dim),
                ggml_row_size(kv_cmpr_pe->type, k_dim),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

        draft_kv_cmpr = build_norm(draft_kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

        // RoPE at positions a..a+w-1 (freq_base = 10000000.0 from GGUF)
        q_pe       = tgt_mrope ? dfly_hy4_rope_to_neox(ctx0, q_pe)       : ggml_cont(ctx0, q_pe);
        draft_k_pe = tgt_mrope ? dfly_hy4_rope_to_neox(ctx0, draft_k_pe) : ggml_cont(ctx0, draft_k_pe);
        q_pe = ggml_rope_ext(ctx0, q_pe, inp_pos, nullptr, n_rot, eff_rope_type,
                n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        draft_k_pe = ggml_rope_ext(ctx0, draft_k_pe, inp_pos, nullptr, n_rot, eff_rope_type,
                n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);

        // Absorb wk_b into q_nope: [192, 512, 32] x [192, w, 32] -> [512, w, 32]
        ggml_tensor * wk, * wv;
        split_kv(layer.wkv_b, wk, wv);
        ggml_tensor * q_nope_abs = build_lora_mm(wk, ggml_permute(ctx0, q_nope, 0, 2, 1, 3));
        ggml_tensor * q_pe_t     = ggml_cont(ctx0, ggml_permute(ctx0, q_pe, 0, 2, 1, 3)); // [64, w, 32]
        ggml_tensor * Qcur       = ggml_concat(ctx0, q_nope_abs, q_pe_t, 0);              // [576, w, 32]

        // Draft K = [draft_kv_cmpr(512) | draft_k_pe(64)] -> [576, w]
        ggml_tensor * draft_k = ggml_concat(ctx0, draft_kv_cmpr,
                ggml_reshape_2d(ctx0, draft_k_pe, n_rot, n_tokens), 0);

        // Read-only gather of target's cached MLA KV latents [576, n_ctx_sel] + concat with draft_k
        int64_t n_ctx_sel = 0;
        ggml_tensor * k_all = draft_k;
        if (!is_reserve) {
            n_ctx_sel = (int64_t) dfly_step->ctx_cells[il].size();
            ggml_tensor * inp_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_ctx_sel);
            ggml_set_input(inp_idxs);
            raw_inp->add(inp_idxs, dfly_step->ctx_cells[il].data(), (size_t) n_ctx_sel);

            ggml_tensor * k_ctx = dfly_hy4_gather_tgt_k(ctx0, dfly_step->k_tgt_storage[il], inp_idxs, k_dim);
            correction_context = k_ctx;
            k_all = ggml_concat(ctx0, k_ctx, draft_k, 1); // [576, n_ctx_sel + w]
        } else {
            const int64_t reserve_ctx = std::min<int64_t>(
                    hparams.dflash_target_index_topk, n_ctx);
            n_ctx_sel = reserve_ctx;
            ggml_tensor * k_ctx = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, k_dim, n_ctx_sel), 0.0f);
            correction_context = k_ctx;
            k_all = ggml_concat(ctx0, k_ctx, draft_k, 1);
        }

        const int64_t n_kv_all = n_ctx_sel + n_tokens;
        ggml_tensor * kqv = nullptr;
        if (cparams.flash_attn) {
            ggml_tensor * k_all_f16 = ggml_cast(ctx0, ggml_reshape_4d(ctx0, k_all, k_dim, n_kv_all, 1, 1), GGML_TYPE_F16);
            ggml_tensor * v_all_f16 = ggml_view_4d(ctx0, k_all_f16, kv_lora_rank, n_kv_all, 1, 1,
                    k_all_f16->nb[1], k_all_f16->nb[2], k_all_f16->nb[3], 0);
            ggml_tensor * q_fa = ggml_reshape_4d(ctx0, Qcur, k_dim, n_tokens, n_head, 1);

            ggml_tensor * fa = ggml_flash_attn_ext(ctx0, q_fa, k_all_f16, v_all_f16, nullptr, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_sinks(fa, layer.attn_sinks);
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            // fa is [kv_lora, n_head, n_tokens, 1] -> permute to [kv_lora, n_tokens, n_head]
            kqv = ggml_permute(ctx0, fa, 0, 2, 1, 3);
        } else {
            ggml_tensor * k_all_3d = ggml_reshape_3d(ctx0, k_all, k_dim, n_kv_all, 1);
            ggml_tensor * v_all_3d = ggml_view_3d(ctx0, k_all_3d, kv_lora_rank, n_kv_all, 1,
                    k_all_3d->nb[1], k_all_3d->nb[2], 0);
            ggml_tensor * kq = ggml_mul_mat(ctx0, k_all_3d, Qcur); // [n_kv_all, n_tokens, n_head]

            kq = ggml_soft_max_ext(ctx0, kq, nullptr, kq_scale, 0.0f);
            ggml_soft_max_add_sinks(kq, layer.attn_sinks);

            ggml_tensor * v_t = ggml_cont(ctx0, ggml_transpose(ctx0, v_all_3d)); // [n_kv_all, kv_lora, 1]
            kqv = ggml_mul_mat(ctx0, v_t, kq);                                   // [kv_lora, n_tokens, n_head]
        }

        // Decompress V latent via wv_b: [512, 256, 32] x [512, w, 32] -> [256, w, 32]
        kqv = build_lora_mm(wv, kqv);
        kqv = ggml_cont_2d(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3), n_embd_head_v_mla * n_head, n_tokens); // [8192, w]

        // Gated MLA output: sigmoid(attn_gate(u)) * kqv -> wo -> post_attention_norm -> residual
        ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, u));
        kqv = ggml_mul(ctx0, kqv, gate);

        ggml_tensor * attn_out = build_lora_mm(layer.wo, kqv);
        attn_out = build_norm(attn_out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_out, "attn_out", il);

        inpL = ggml_add(ctx0, inpL, attn_out);

        auto * ffn_in = build_norm(inpL, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        auto * router = build_lora_mm(layer.ffn_gate_inp, ffn_in);
        auto * routed = build_moe_ffn(build_lora_mm(layer.ffn_routed_down, ffn_in), nullptr,
                layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_exp_probs_b,
                n_expert, n_expert_used, LLM_FFN_SILU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func, il, router);
        routed = build_lora_mm(layer.ffn_routed_up, routed);
        auto * shared = build_ffn(ffn_in, layer.ffn_up_shexp, nullptr, layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        auto * ffn_out = build_norm(ggml_add(ctx0, routed, shared), layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(ffn_out, "ffn_out", il);

        inpL = ggml_add(ctx0, inpL, ffn_out);
        cb(inpL, "l_out", il);
    }

    // Final backbone RMSNorm -> [n_embd, w]
    ggml_tensor * out_h = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(out_h, "dfly_backbone_norm", -1);

    if (n_draft <= 0) {
        res->t_embd = out_h;
        ggml_build_forward_expand(gf, out_h);
        res->add_input(std::move(raw_inp));
        return;
    }

    // Each corrected slot uses the token selected at the preceding slot.
    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();
    const bool need_probs = is_reserve || dfly_step->need_probs;

    ggml_tensor * e_anchor      = ggml_cont(ctx0, ggml_view_2d(ctx0, raw_emb, n_embd, 1, raw_emb->nb[1], 0));
    ggml_tensor * e_anchor_norm = build_norm(e_anchor, model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);
    ggml_tensor * h_norm_all    = build_norm(out_h,    model.dfly_hc_hnorm, nullptr, LLM_NORM_RMS, -1); // [n_embd, w]

    ggml_tensor * corr_wk, * corr_wv;
    split_kv(model.dfly_corr_kvb, corr_wk, corr_wv);
    auto rotate_at = [&](ggml_tensor * x, int slot) {
        auto * pos = ggml_view_1d(ctx0, inp_pos, 1, slot * inp_pos->nb[0]);
        x = tgt_mrope ? dfly_hy4_rope_to_neox(ctx0, x) : ggml_cont(ctx0, x);
        return ggml_rope_ext(ctx0, x, pos, nullptr, n_rot, eff_rope_type,
                n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    };
    auto block_key = [&](ggml_tensor * input, int slot) {
        auto * kv = build_lora_mm(model.dfly_corr_kv, input);
        auto * k = build_norm(ggml_view_1d(ctx0, kv, kv_lora_rank, 0), model.dfly_corr_knorm, nullptr, LLM_NORM_RMS, -1);
        auto * pe = rotate_at(ggml_view_1d(ctx0, kv, n_rot, kv_lora_rank * kv->nb[0]), slot);
        return ggml_concat(ctx0, k, pe, 0);
    };
    auto * h0 = ggml_view_1d(ctx0, h_norm_all, n_embd, 0);
    auto * block_keys = block_key(ggml_concat(ctx0, h0, e_anchor_norm, 0), 0);
    ggml_tensor * prev_tok_t  = nullptr;
    ggml_tensor * draft_toks  = nullptr;
    ggml_tensor * draft_probs = nullptr;

    for (int32_t j = 1; j <= n_draft; ++j) {
        ggml_tensor * h_j      = ggml_cont(ctx0, ggml_view_2d(ctx0, out_h,      n_embd, 1, out_h->nb[1],      (size_t) j * out_h->nb[1]));
        ggml_tensor * h_j_norm = ggml_cont(ctx0, ggml_view_2d(ctx0, h_norm_all, n_embd, 1, h_norm_all->nb[1], (size_t) j * h_norm_all->nb[1]));

        ggml_tensor * e_j_norm = nullptr;
        if (j == 1) {
            e_j_norm = e_anchor_norm;
        } else {
            ggml_tensor * prev_e = ggml_get_rows(ctx0, tok_embd, prev_tok_t); // [n_embd, 1]
            e_j_norm = build_norm(prev_e, model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);
        }

        // The correction projections take hidden state before token embedding.
        ggml_tensor * c_in = ggml_concat(ctx0, h_j_norm, e_j_norm, 0); // [2*n_embd, 1]

        ggml_tensor * cg      = ggml_silu(ctx0, build_lora_mm(model.dfly_hc_gate, c_in));
        ggml_tensor * cu      = build_lora_mm(model.dfly_hc_up, c_in);
        ggml_tensor * c_delta = build_lora_mm(model.dfly_hc_down, ggml_mul(ctx0, cg, cu));
        auto * q = build_lora_mm(model.dfly_corr_qb, build_norm(build_lora_mm(model.dfly_corr_qa, c_in),
                    model.dfly_corr_qnorm, nullptr, LLM_NORM_RMS, -1));
        const size_t stride = n_embd_head_k_mla * q->nb[0];
        auto * qn = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, 1, n_head, stride, stride, 0);
        auto * qp = ggml_view_3d(ctx0, q, n_rot, n_head, 1, stride, n_head * stride, n_embd_head_qk_nope*q->nb[0]);
        qp = ggml_cont(ctx0, ggml_permute(ctx0, rotate_at(qp, j), 0, 2, 1, 3));
        auto * query = ggml_concat(ctx0, build_lora_mm(corr_wk, qn), qp, 0);
        auto attend = [&](ggml_tensor * keys, ggml_tensor * bias, ggml_tensor * sink) {
            auto * scores = ggml_scale(ctx0, ggml_mul_mat(ctx0, keys, query), kq_scale);
            if (bias) {
                scores = ggml_add(ctx0, scores, bias);
            }
            auto * probs = ggml_soft_max(ctx0, scores);
            ggml_soft_max_add_sinks(probs, sink);
            auto * values = ggml_view_2d(ctx0, keys, kv_lora_rank, keys->ne[1], keys->nb[1], 0);
            return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, values)), probs);
        };
        auto * read = attend(correction_context, nullptr, model.dfly_corr_sinks);
        block_keys = ggml_concat(ctx0, block_keys, block_key(c_in, j), 1);
        auto * distances = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, j+1);
        ggml_set_input(distances);
        std::vector<int32_t> distance(j+1);
        for (int k = 0; k <= j; ++k) {
            distance[k] = j-k;
        }
        raw_inp->add(distances, distance.data(), distance.size());
        auto * rel = ggml_get_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, model.dfly_block_rel_bias)), distances);
        rel = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, rel)), j+1, 1, n_head);
        auto * prefix = attend(block_keys, rel, model.dfly_block_sinks);
        auto * gb = ggml_view_2d(ctx0, model.dfly_block_gate_bias, 1, n_head,
                model.dfly_block_gate_bias->nb[1], j*model.dfly_block_gate_bias->nb[0]);
        auto * gate = ggml_tanh(ctx0, ggml_add(ctx0, build_lora_mm(model.dfly_block_gate, c_in),
                    ggml_reshape_1d(ctx0, ggml_cont(ctx0, gb), n_head)));
        read = ggml_add(ctx0, read, ggml_mul(ctx0, prefix, ggml_reshape_3d(ctx0, gate, 1, 1, n_head)));
        auto * proj = ggml_reshape_1d(ctx0, build_lora_mm(corr_wv, read), n_head*n_embd_head_v_mla);
        auto * h_corr = ggml_add(ctx0, h_j, ggml_add(ctx0, c_delta, build_lora_mm(model.dfly_corr_out, proj)));
        auto * logits = build_lora_mm(lm_head, h_corr);
        auto * tok_j = ggml_argmax(ctx0, logits);

        prev_tok_t  = tok_j;
        draft_toks  = draft_toks  ? ggml_concat(ctx0, draft_toks,  tok_j,  0) : tok_j;
        if (need_probs) {
            auto * prob_j = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, ggml_soft_max(ctx0, logits), 1, n_vocab), tok_j);
            draft_probs = draft_probs ? ggml_concat(ctx0, draft_probs, prob_j, 0) : prob_j;
        }
    }

    cb(draft_toks, "dfly_draft_toks", -1);
    ggml_set_output(draft_toks);
    res->t_dfly_tokens = draft_toks;
    ggml_build_forward_expand(gf, draft_toks);

    if (draft_probs) {
        cb(draft_probs, "dfly_draft_probs", -1);
        ggml_set_output(draft_probs);
        res->t_dfly_probs = draft_probs;
        ggml_build_forward_expand(gf, draft_probs);
    }

    res->add_input(std::move(raw_inp));
}
