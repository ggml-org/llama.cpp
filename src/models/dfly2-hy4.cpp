#include "models.h"

#include "llama-context.h"
#include "llama-impl.h"

#include <cmath>
#include <cstring>
#include <numeric>

ggml_tensor * llm_graph_result::add_dfly_output(ggml_tensor * logits, bool need_probs) {
    auto * ctx = get_ctx();
    auto * token = ggml_argmax(ctx, logits);
    t_dfly_tokens = t_dfly_tokens ? ggml_concat(ctx, t_dfly_tokens, token, 0) : token;
    if (need_probs) {
        auto * probs = ggml_reshape_2d(ctx, ggml_soft_max(ctx, logits), 1, logits->ne[0]);
        auto * prob = ggml_get_rows(ctx, probs, token);
        t_dfly_probs = t_dfly_probs ? ggml_concat(ctx, t_dfly_probs, prob, 0) : prob;
    }
    return token;
}

// Adapted from the MIT-licensed ArifiLabs Hy4 DFly graph (bf66cda8).
// The external B6 adds latent routed experts and attentive block correction.
void llama_model_dflash::load_hparams_dfly2_hy4(llama_model_loader & ml) {
    auto & hp = hparams;
    std::vector<int32_t> index;
    uint32_t n_kv, n_index;
    ml.get_arr_n(LLM_KV_DFLASH_TARGET_KV_LAYERS, n_kv);
    ml.get_arr_n(LLM_KV_DFLASH_TARGET_INDEX_LAYERS, n_index);
    if (n_kv != 3 || n_index != 3) {
        throw std::runtime_error("expected three DFly2 target KV and index layers");
    }
    ml.get_arr(LLM_KV_DFLASH_TARGET_KV_LAYERS, target_layer_ids);
    ml.get_arr(LLM_KV_DFLASH_TARGET_INDEX_LAYERS, index);
    if (target_layer_ids != std::vector<int32_t>({33, 37, 41}) || target_layer_ids != index || hp.n_layer_all != n_kv || hp.n_layer_nextn != 0 ||
            hp.dflash_block_size != 6 || hp.n_embd != 3072) {
        throw std::runtime_error("unsupported DFly2 layout (expected Hy4-flash B6)");
    }
    bool causal, sample_from_anchor, has_confidence;
    ml.get_key(LLM_KV_ATTENTION_CAUSAL, causal);
    ml.get_key(LLM_KV_DFLASH_SAMPLE_FROM_ANCHOR, sample_from_anchor);
    ml.get_key(LLM_KV_DFLASH_HAS_CONFIDENCE_HEAD, has_confidence);
    if (causal || sample_from_anchor || has_confidence) {
        throw std::runtime_error("incompatible DFly2 block or correction head");
    }
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hp.indexer_top_k);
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
            hp.n_embd_head_v_mla() != 256 || hp.n_expert != 128 ||
            hp.n_expert_latent != 1536 || hp.n_expert_shared != 1 || hp.indexer_top_k != 2048 ||
            hp.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) {
        throw std::runtime_error("incompatible Hy4-flash B6 dimensions");
    }
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (hp.n_head(il) != 32 || hp.n_rot(il) != 64 || hp.n_ff_exp(il) != 1536 || hp.n_expert_used(il) != 3) {
            throw std::runtime_error(format("incompatible Hy4-flash B6 dimensions in layer %u", il));
        }
    }
}

void llama_model_dflash::load_tensors_dfly2_hy4() {
    LLAMA_LOAD_LOCALS;

    if (n_vocab != 120832 || vocab.token_mask() != 120009) {
        throw std::runtime_error("DFly2 requires the Hy4-flash vocabulary");
    }

    auto load_sink = [&](const LLM_TN_IMPL & name) {
        ggml_tensor * sink = create_tensor(name, {n_head}, 0);
        if (sink->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("DFly2 attention sink %s must be F32", sink->name));
        }
        return sink;
    };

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
    dfly_corr_sinks = load_sink(tn(LLM_TENSOR_DFLY_CORR_SINKS, "weight"));
    dfly_block_sinks = load_sink(tn(LLM_TENSOR_DFLY_BLOCK_SINKS, "weight"));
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
        layer.attn_sinks     = load_sink(tn(LLM_TENSOR_ATTN_SINKS,     "weight", i));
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

bool llama_model_dflash::load_tensors(llama_model_loader & ml) {
    if (!llama_model_base::load_tensors(ml)) {
        return false;
    }
    if (variant == VARIANT_DFLY2) {
        for (auto & layer : layers) {
            split_mla_kv_b(layer.wkv_b, layer.wk_b, layer.wv_b);
        }
        split_mla_kv_b(dfly_corr_kvb, dfly_corr_wk, dfly_corr_wv);
    }
    return true;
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
};

} // namespace

llama_rope_params llama_model_dflash::get_rope_params(const llama_cparams & cparams, int il) const {
    if (variant != VARIANT_DFLY2) {
        return llama_model::get_rope_params(cparams, il);
    }
    const auto & target = *cparams.ctx_other;
    auto rp = target.get_model().get_rope_params(target.get_cparams(), target_layer_ids[il]);
    // Text positions are equal across the target's IMRoPE axes.
    if (rp.type == LLAMA_ROPE_TYPE_IMROPE) {
        rp.type = LLAMA_ROPE_TYPE_NEOX;
    }
    return rp;
}

llama_model_dflash::graph_dfly2_hy4::graph_dfly2_hy4(const llama_model_dflash & model, const llm_graph_params & params) :
    llm_graph_context(params) {

    const auto * dfly_step = params.dfly_step;
    const int64_t kv_lora_rank       = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla  = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla  = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_rot;
    const int64_t k_dim              = kv_lora_rank + n_rot;
    const float   kq_scale           = 1.0f / sqrtf((float) n_embd_head_k_mla);

    ggml_tensor * tok_embd = get_tok_embd(*this, model);
    ggml_tensor * lm_head  = get_lm_head(*this, model);

    const bool tgt_mrope = cparams.ctx_other->get_model().hparams.use_mrope();
    const int il_corr = n_layer - 1; // correction_context comes from the last target layer

    auto raw_inp = std::make_unique<dfly_hy4_raw_input>();

    const bool is_reserve = dfly_step == nullptr;
    const int32_t n_draft = std::min<int32_t>(is_reserve ? hparams.dflash_block_size - 1 : dfly_step->n_draft, n_tokens - 1);
    ggml_tensor * correction_context = nullptr;

    auto * inp_tokens = build_inp_tokens();
    // The microbatch stores text positions in its first coordinate.
    auto * inp_pos = ggml_view_1d(ctx0, build_inp_pos(), n_tokens, 0);
    auto rotate = [&](ggml_tensor * x, ggml_tensor * pos, int il) {
        x = tgt_mrope ? hy_v4_flash_rope_to_neox(ctx0, x) : ggml_cont(ctx0, x);
        return build_rope(x, pos, il);
    };

    // Fold the key projection into the non-rotary part of each query.
    auto build_query = [&](ggml_tensor * q, ggml_tensor * wk, ggml_tensor * pos, int il) {
        const size_t stride = n_embd_head_k_mla * q->nb[0];
        auto * nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, q->ne[1], stride, n_head * stride, 0);
        auto * pe = ggml_view_3d(ctx0, q, n_rot, n_head, q->ne[1], stride, n_head * stride, n_embd_head_qk_nope * q->nb[0]);
        nope = build_lora_mm(wk, ggml_permute(ctx0, nope, 0, 2, 1, 3));
        pe = ggml_cont(ctx0, ggml_permute(ctx0, rotate(pe, pos, il), 0, 2, 1, 3));
        return ggml_concat(ctx0, nope, pe, 0);
    };

    ggml_tensor * raw_emb = ggml_get_rows(ctx0, tok_embd, inp_tokens); // [n_embd, n_tokens]
    auto * anchor_emb = ggml_view_1d(ctx0, raw_emb, n_embd, 0);
    ggml_tensor * inpL = raw_emb;
    cb(inpL, "dfly_inp_embd", -1);

    // Slot-0 MTPFusion: x[0] += (dfly_fusion_eh @ [RMSNorm(E(anchor), f_enorm); RMSNorm(h_prev, f_hnorm)]) * f_gate
    {
        ggml_tensor * inp_h_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, 1);
        ggml_set_input(inp_h_prev);
        raw_inp->add(inp_h_prev, is_reserve ? nullptr : dfly_step->h_prev, (size_t) n_embd);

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
        // Draft KV projection + split [draft_kv_cmpr(512), draft_k_pe(64)]
        ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, u);
        ggml_tensor * draft_kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, k_dim), 0);
        ggml_tensor * draft_k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, k_dim),
                ggml_row_size(kv_cmpr_pe->type, k_dim),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

        draft_kv_cmpr = build_norm(draft_kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

        draft_k_pe = rotate(draft_k_pe, inp_pos, il);

        auto * Qcur = build_query(q, layer.wk_b, inp_pos, il);

        // Draft K = [draft_kv_cmpr(512) | draft_k_pe(64)] -> [576, w]
        ggml_tensor * draft_k = ggml_concat(ctx0, draft_kv_cmpr,
                ggml_reshape_2d(ctx0, draft_k_pe, n_rot, n_tokens), 0);

        if (dfly_step) {
            const auto & cells = dfly_step->ctx_cells[il];
            auto * indices = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, cells.size());
            ggml_set_input(indices);
            raw_inp->add(indices, cells.data(), cells.size());
            auto * storage = dfly_step->k_tgt_storage[il];
            GGML_ASSERT(storage->ne[0] == k_dim);
            correction_context = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, storage, k_dim, ggml_nrows(storage)), indices);
        } else {
            const int64_t capacity = std::min<int64_t>(hparams.indexer_top_k, n_ctx);
            correction_context = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, k_dim, capacity);
        }
        auto * keys = ggml_concat(ctx0, correction_context, draft_k, 1);
        keys = ggml_reshape_3d(ctx0, keys, k_dim, 1, keys->ne[1]);
        auto * values = ggml_view_3d(ctx0, keys, kv_lora_rank, 1, keys->ne[2], keys->nb[1], keys->nb[2], 0);
        auto * kqv = build_attn_mha(ggml_permute(ctx0, Qcur, 0, 2, 1, 3), keys, values,
                nullptr, nullptr, nullptr, nullptr, layer.attn_sinks, layer.wv_b, 0, kq_scale, il);

        // Gated MLA output: sigmoid(attn_gate(u)) * kqv -> wo -> post_attention_norm -> residual
        ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, u));
        kqv = ggml_mul(ctx0, kqv, gate);

        ggml_tensor * attn_out = build_lora_mm(layer.wo, kqv);
        attn_out = build_norm(attn_out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_out, "attn_out", il);

        inpL = ggml_add(ctx0, inpL, attn_out);

        auto * ffn_in = build_norm(inpL, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        auto * ffn_out = build_norm(build_hy4_latent_moe(model, ffn_in, il), layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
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
    const bool need_probs = is_reserve || dfly_step->need_probs;

    ggml_tensor * e_anchor_norm = build_norm(anchor_emb, model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);
    ggml_tensor * h_norm_all    = build_norm(out_h,    model.dfly_hc_hnorm, nullptr, LLM_NORM_RMS, -1); // [n_embd, w]

    auto slot_pos = [&](int slot) {
        return ggml_view_1d(ctx0, inp_pos, 1, slot * inp_pos->nb[0]);
    };
    auto block_key = [&](ggml_tensor * input, int slot) {
        auto * kv = build_lora_mm(model.dfly_corr_kv, input);
        auto * k = build_norm(ggml_view_1d(ctx0, kv, kv_lora_rank, 0), model.dfly_corr_knorm, nullptr, LLM_NORM_RMS, -1);
        auto * pe = rotate(ggml_view_1d(ctx0, kv, n_rot, kv_lora_rank * kv->nb[0]), slot_pos(slot), il_corr);
        return ggml_concat(ctx0, k, pe, 0);
    };
    auto * h0 = ggml_view_1d(ctx0, h_norm_all, n_embd, 0);
    auto * block_keys = block_key(ggml_concat(ctx0, h0, e_anchor_norm, 0), 0);
    ggml_tensor * prev_tok_t  = nullptr;

    for (int32_t j = 1; j <= n_draft; ++j) {
        ggml_tensor * h_j      = ggml_cont(ctx0, ggml_view_2d(ctx0, out_h,      n_embd, 1, out_h->nb[1],      (size_t) j * out_h->nb[1]));
        ggml_tensor * h_j_norm = ggml_cont(ctx0, ggml_view_2d(ctx0, h_norm_all, n_embd, 1, h_norm_all->nb[1], (size_t) j * h_norm_all->nb[1]));

        auto * e_j_norm = j == 1 ? e_anchor_norm :
            build_norm(ggml_get_rows(ctx0, tok_embd, prev_tok_t), model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);

        // The correction projections take hidden state before token embedding.
        ggml_tensor * c_in = ggml_concat(ctx0, h_j_norm, e_j_norm, 0); // [2*n_embd, 1]

        ggml_tensor * cg      = ggml_silu(ctx0, build_lora_mm(model.dfly_hc_gate, c_in));
        ggml_tensor * cu      = build_lora_mm(model.dfly_hc_up, c_in);
        ggml_tensor * c_delta = build_lora_mm(model.dfly_hc_down, ggml_mul(ctx0, cg, cu));
        auto * q = build_lora_mm(model.dfly_corr_qb, build_norm(build_lora_mm(model.dfly_corr_qa, c_in),
                    model.dfly_corr_qnorm, nullptr, LLM_NORM_RMS, -1));
        auto * query = build_query(q, model.dfly_corr_wk, slot_pos(j), il_corr);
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
        std::vector<int32_t> distance(j + 1);
        std::iota(distance.rbegin(), distance.rend(), 0);
        raw_inp->add(distances, distance.data(), distance.size());
        auto * rel = ggml_get_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, model.dfly_block_rel_bias)), distances);
        rel = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, rel)), j+1, 1, n_head);
        auto * prefix = attend(block_keys, rel, model.dfly_block_sinks);
        auto * gb = ggml_view_2d(ctx0, model.dfly_block_gate_bias, 1, n_head,
                model.dfly_block_gate_bias->nb[1], j*model.dfly_block_gate_bias->nb[0]);
        auto * gate = ggml_tanh(ctx0, ggml_add(ctx0, build_lora_mm(model.dfly_block_gate, c_in),
                    ggml_reshape_1d(ctx0, ggml_cont(ctx0, gb), n_head)));
        read = ggml_add(ctx0, read, ggml_mul(ctx0, prefix, ggml_reshape_3d(ctx0, gate, 1, 1, n_head)));
        auto * proj = ggml_reshape_1d(ctx0, build_lora_mm(model.dfly_corr_wv, read), n_head*n_embd_head_v_mla);
        auto * h_corr = ggml_add(ctx0, h_j, ggml_add(ctx0, c_delta, build_lora_mm(model.dfly_corr_out, proj)));
        auto * logits = build_lora_mm(lm_head, h_corr);
        prev_tok_t = res->add_dfly_output(logits, need_probs);
    }

    cb(res->t_dfly_tokens, "dfly_draft_toks", -1);
    ggml_set_output(res->t_dfly_tokens);
    ggml_build_forward_expand(gf, res->t_dfly_tokens);

    if (res->t_dfly_probs) {
        cb(res->t_dfly_probs, "dfly_draft_probs", -1);
        ggml_set_output(res->t_dfly_probs);
        ggml_build_forward_expand(gf, res->t_dfly_probs);
    }

    res->add_input(std::move(raw_inp));
}
