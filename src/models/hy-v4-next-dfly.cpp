#include "models.h"

#include <algorithm>
#include <cmath>

void llama_model_hy_v4_next_dfly::load_arch_hparams(llama_model_loader & ml) {
    uint32_t version;
    uint32_t correction = 0;
    bool has_confidence;
    std::string fusion, layout;
    std::vector<int32_t> index_layers, sections;

    ml.get_key(LLM_KV_DFLY_SCHEMA_VERSION,           version);
    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,             hparams.dflash_block_size);
    ml.get_key(LLM_KV_DFLY_HIDDEN_CORRECTION_LENGTH, correction,      version == 1);
    ml.get_key(LLM_KV_DFLY_LOGIT_CORRECTION_RANK,    correction_rank, version == 2);
    ml.get_key(LLM_KV_DFLY_HAS_CONFIDENCE_HEAD,      has_confidence);
    ml.get_key(LLM_KV_DFLY_MTP_FUSION,               fusion);
    ml.get_key(LLM_KV_DFLY_ROPE_LAYOUT,              layout);
    ml.get_key(LLM_KV_DFLY_TARGET_INDEX_TOP_K,       hparams.indexer_top_k);
    ml.get_arr(LLM_KV_DFLY_TARGET_KV_LAYERS,         target_layer_ids);
    ml.get_arr(LLM_KV_DFLY_TARGET_INDEX_LAYERS,      index_layers);
    ml.get_arr(LLM_KV_DFLY_SOURCE_MROPE_SECTIONS,    sections);

    ml.get_key(LLM_KV_ATTENTION_CAUSAL,            hparams.causal_attn);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);

    const bool v1 = version == 1 && fusion == "slot0"   && correction == hparams.n_embd;
    const bool v2 = version == 2 && fusion == "fuse012" && correction_rank > 0;

    // the schemas that the graph implements
    if ((!v1 && !v2) || !has_confidence || layout != "norm_adjacent" || sections.size() != 3 ||
        hparams.dflash_block_size < 2 || hparams.dflash_block_size > GGML_DEFAULT_GRAPH_SIZE ||
        !hparams.causal_attn || hparams.n_layer_nextn != 0 ||
        !(hparams.f_norm_rms_eps > 0.0f) || !std::isfinite(hparams.f_norm_rms_eps)) {
        throw std::runtime_error("unsupported HY4 Flash DFly2 configuration");
    }

    // each draft layer attends to the rows that the indexer of one target layer selects
    if (target_layer_ids.empty() || target_layer_ids.size() != hparams.n_layer() || index_layers != target_layer_ids ||
        target_layer_ids.front() < 0 || hparams.indexer_top_k == 0 ||
        std::adjacent_find(target_layer_ids.begin(), target_layer_ids.end(), std::greater_equal<>()) != target_layer_ids.end()) {
        throw std::runtime_error("invalid DFly2 target layer map");
    }

    // MLA with one latent KV head, a cached row is the latent followed by the rotated dims
    if (hparams.n_lora_q == 0 || hparams.n_lora_kv == 0 || hparams.n_rot() == 0 || hparams.n_rot() % 2 != 0 ||
        hparams.n_embd_head_k_mla_impl <= hparams.n_rot() || hparams.n_embd_head_v_mla_impl == 0) {
        throw std::runtime_error("invalid DFly2 attention dimensions");
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.n_head(il) == 0 || hparams.n_head_kv(il) != 1 || hparams.n_ff(il) == 0 ||
            hparams.n_embd_head_k(il) != hparams.n_lora_kv + hparams.n_rot() ||
            hparams.n_embd_head_v(il) != hparams.n_lora_kv) {
            throw std::runtime_error("invalid DFly2 attention or feed-forward dimensions");
        }
    }

    // the target has to rotate with the sections that the draft was trained with, see llama_context::dfly_init()
    hparams.rope_sections = { sections[0], sections[1], sections[2], 0 };
}

void llama_model_hy_v4_next_dfly::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (vocab.token_mask() < 0 || (uint32_t) vocab.token_mask() >= vocab.n_tokens()) {
        throw std::runtime_error("HY4 Flash DFly2 requires a valid mask token");
    }

    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla   = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t kv_lora_rank    = hparams.n_lora_kv;

    fusion_enorm     = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_ENORM,       "weight"), {n_embd}, 0);
    fusion_hnorm     = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_HNORM,       "weight"), {n_embd}, 0);
    fusion_eh        = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_EH,          "weight"), {2*n_embd, n_embd}, 0);
    fusion_gate      = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_GATE,        "weight"), {n_embd}, 0);
    correction_enorm = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_ENORM,   "weight"), {n_embd}, 0);
    correction_hnorm = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_HNORM,   "weight"), {n_embd}, 0);
    correction_gate  = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_GATE,    "weight"), {2*n_embd, n_embd}, 0);
    correction_up    = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_UP,      "weight"), {2*n_embd, n_embd}, 0);
    correction_down  = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_DOWN,    "weight"), {n_embd, correction_rank > 0 ? correction_rank : n_embd}, 0);
    if (correction_rank > 0) {
        fusion_gate1     = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_GATE1,     "weight"), {n_embd}, 0);
        fusion_gate2     = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_GATE2,     "weight"), {n_embd}, 0);
        correction_scale = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_SCALE, "weight"), {hparams.dflash_block_size - 1}, 0);
        correction_out   = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_OUT,   "weight"), {correction_rank, n_vocab}, 0);
    }
    confidence       = create_tensor(tn(LLM_TENSOR_DFLY_CONFIDENCE,         "weight"), {n_embd + correction_rank, 1}, 0);
    confidence_b     = create_tensor(tn(LLM_TENSOR_DFLY_CONFIDENCE,         "bias"), {1}, 0);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,             "weight"), {n_embd}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int64_t n_head_l = hparams.n_head(i);

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_sinks     = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,     "weight", i), {n_head_l}, 0);

        layer.wq_a           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,       "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), {q_lora_rank}, 0);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,       "weight", i), {q_lora_rank, n_head_l * n_embd_head_k_mla}, 0);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), {n_embd, kv_lora_rank + n_embd_head_qk_rope}, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, 0);
        layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), {n_embd_head_qk_nope, kv_lora_rank, n_head_l}, 0);
        layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), {kv_lora_rank, n_embd_head_v_mla, n_head_l}, 0);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), {n_head_l * n_embd_head_v_mla, n_embd}, 0);
        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), {n_embd, n_head_l * n_embd_head_v_mla}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }
}

namespace {

struct dfly_input : llm_graph_input_i {
    const llama_dfly_inputs & data;
    const llama_model_hy_v4_next_dfly & model;
    const llama_token mask_id;
    const int64_t n_layer;
    ggml_tensor * tokens;
    ggml_tensor * positions;
    ggml_tensor * hidden;
    ggml_tensor * indices;
    ggml_tensor * mask;

    int64_t width() const {
        return model.draft_width(data.n_draft);
    }

    // A common padded length lets the active sequences use separate attention streams.
    int64_t length() const {
        size_t count = 0;
        for (const auto & row : data.rows) {
            count = std::max(count, row.cells[0].size());
        }
        return GGML_PAD(count + width(), 256);
    }

    dfly_input(ggml_context * ctx, const llama_cparams & cp, const llama_model_hy_v4_next_dfly & model) :
        data(*cp.dfly), model(model), mask_id(model.vocab.token_mask()), n_layer(data.keys.size()) {
        // without rows this is the worst case graph: a full block for every sequence, each attending to top_k cells
        const bool reserve = data.rows.empty();
        const int64_t n = reserve ? std::min(cp.n_seq_max, cp.n_ubatch) : data.rows.size();
        const int64_t width = reserve ? model.draft_width(model.hparams.dflash_block_size - 1) : this->width();
        const int64_t len = reserve ? GGML_PAD(model.hparams.indexer_top_k + width, 256) : length();
        tokens    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width*n);
        positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width*n);
        hidden    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model.hparams.n_embd, n);
        indices   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, (len - width)*n, n_layer);
        mask      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, len, width, 1, n);
        for (auto * t : {tokens, positions, hidden, indices, mask}) {
            ggml_set_input(t);
        }
    }

    bool can_reuse(const llm_graph_params &) override {
        return mask->ne[0] == length() && mask->ne[1] == width() && mask->ne[3] == (int64_t) data.rows.size();
    }

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t width = this->width();
        const int64_t cap = mask->ne[0] - width;
        std::vector<llama_token> ids(ggml_nelements(tokens), mask_id);
        std::vector<llama_pos> pos(ggml_nelements(positions));
        std::vector<float> h(ggml_nelements(hidden));
        std::vector<int32_t> rows(ggml_nelements(indices));
        std::vector<ggml_fp16_t> causal(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
        GGML_ASSERT(ubatch->n_tokens == data.rows.size());
        for (size_t s = 0; s < data.rows.size(); ++s) {
            const auto & state = data.rows[s];
            ids[s*width] = ubatch->token[s];
            std::copy(state.hidden.begin(), state.hidden.end(), h.begin() + s*hidden->ne[0]);
            for (int64_t i = 0; i < n_layer; ++i) {
                auto first = rows.begin() + i*indices->ne[0] + s*cap;
                auto end = std::copy(state.cells[i].begin(), state.cells[i].end(), first);
                std::fill(end, first + cap, state.cells[i].front());
            }
            for (int j = 0; j < width; ++j) {
                pos[s*width + j] = ubatch->pos[s] + j;
                auto row = causal.begin() + (s*width + j)*mask->ne[0];
                std::fill_n(row, state.cells[0].size(), 0);
                std::fill_n(row + cap, j + 1, 0);
            }
        }
        ggml_backend_tensor_set(tokens,    ids.data(),    0, ggml_nbytes(tokens));
        ggml_backend_tensor_set(positions, pos.data(),    0, ggml_nbytes(positions));
        ggml_backend_tensor_set(hidden,    h.data(),      0, ggml_nbytes(hidden));
        ggml_backend_tensor_set(indices,   rows.data(),   0, ggml_nbytes(indices));
        ggml_backend_tensor_set(mask,      causal.data(), 0, ggml_nbytes(mask));
    }
};

} // namespace

llama_rope_params llama_model_hy_v4_next_dfly::get_rope_params(const llama_cparams & cparams, int il) const {
    // the block rotates like the target layer whose rows it attends to
    const auto & target = *llama_get_model(cparams.ctx_other);
    auto rp = target.get_rope_params(*cparams.dfly->cparams_tgt, target_layer_ids.at(il));
    // Text positions are identical on all M-RoPE planes.
    if (target.hparams.use_mrope()) {
        rp.type = LLAMA_ROPE_TYPE_NEOX;
    }
    return rp;
}

std::unique_ptr<llm_graph_context> llama_model_hy_v4_next_dfly::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_hy_v4_next_dfly::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & draft = static_cast<const llama_model_hy_v4_next_dfly &>(*params.model);
    const auto & target = *llama_get_model(cparams.ctx_other);
    auto input = std::make_unique<dfly_input>(ctx0, cparams, draft);
    auto * inp = input.get();
    res->add_input(std::move(input));

    auto norm = [&](ggml_tensor * x, ggml_tensor * w) {
        return build_norm(x, w, nullptr, LLM_NORM_RMS, -1);
    };
    auto rotate = [&](ggml_tensor * x, int il) {
        if (target.hparams.use_mrope()) {
            x = llama_model_hy_v4_flash::rope_to_neox(ctx0, x);
        }
        return build_rope(x, inp->positions, il);
    };

    const int64_t width = inp->mask->ne[1];
    const int64_t n = inp->mask->ne[3];
    const int64_t nt = n*width;
    auto column = [&](ggml_tensor * x, int j) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_embd, n, width*x->nb[1], j*x->nb[1]));
    };

    // The anchor receives the target's normalized hidden state, and so do the two positions after it in DFly2.1.
    auto * emb = ggml_get_rows(ctx0, target.tok_embd, inp->tokens);
    auto * anchor = column(emb, 0);
    auto * joined = ggml_concat(ctx0, norm(anchor, draft.fusion_enorm), norm(inp->hidden, draft.fusion_hnorm), 0);
    auto * fused = build_lora_mm(draft.fusion_eh, joined);
    ggml_tensor * x = nullptr;
    int64_t n_fused = 0;
    for (auto * gate : {draft.fusion_gate, draft.fusion_gate1, draft.fusion_gate2}) {
        if (!gate || n_fused == width) {
            break;
        }
        auto * cur = ggml_add(ctx0, column(emb, n_fused), ggml_mul(ctx0, fused, gate));
        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n);
        x = x ? ggml_concat(ctx0, x, cur, 1) : cur;
        n_fused++;
    }
    if (n_fused < width) {
        auto * noise = ggml_view_3d(ctx0, emb, n_embd, width - n_fused, n, emb->nb[1], width*emb->nb[1], n_fused*emb->nb[1]);
        x = ggml_concat(ctx0, x, noise, 1);
    }
    x = ggml_reshape_2d(ctx0, x, n_embd, nt);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = draft.layers[il];
        auto * cur = norm(x, layer.attn_norm);
        const int64_t heads = hparams.n_head(il);
        const int64_t rank  = hparams.n_lora_kv;
        const int64_t rot   = hparams.n_rot();
        const int64_t dim   = hparams.n_embd_head_k_mla();

        auto * qr = norm(build_lora_mm(layer.wq_a, cur), layer.attn_q_a_norm);
        auto * q = build_lora_mm(layer.wq_b, qr);
        const size_t stride = ggml_row_size(q->type, dim);
        auto * q_nope = ggml_view_3d(ctx0, q, dim - rot, heads, nt, stride, q->nb[1], 0);
        auto * q_pe = ggml_view_3d(ctx0, q, rot, heads, nt, stride, q->nb[1], ggml_row_size(q->type, dim - rot));
        auto * absorbed = build_lora_mm(layer.wk_b, ggml_permute(ctx0, q_nope, 0, 2, 1, 3));
        auto * query = ggml_concat(ctx0, ggml_permute(ctx0, absorbed, 0, 2, 1, 3), rotate(q_pe, il), 0);

        auto * kv = build_lora_mm(layer.wkv_a_mqa, cur);
        auto * latent = ggml_view_2d(ctx0, kv, rank, nt, kv->nb[1], 0);
        auto * k_pe = ggml_view_3d(ctx0, kv, rot, 1, nt, kv->nb[1], kv->nb[1], ggml_row_size(kv->type, rank));
        auto * local = ggml_concat(ctx0, norm(latent, layer.attn_kv_a_norm), ggml_reshape_2d(ctx0, rotate(k_pe, il), rot, nt), 0);

        // Read the selected target rows without appending the temporary block to its cache.
        auto * storage = inp->data.keys[il];
        auto * ids = ggml_view_1d(ctx0, inp->indices, inp->indices->ne[0], il*inp->indices->nb[1]);
        auto * past = ggml_get_rows(ctx0, storage, ids);
        if (inp->data.k_rot[il]) {
            past = llama_mul_mat_hadamard(ctx0, past, inp->data.k_rot[il]);
        }
        past = ggml_reshape_3d(ctx0, past, rank + rot, inp->mask->ne[0] - width, n);
        auto * keys = ggml_concat(ctx0, past, ggml_reshape_3d(ctx0, local, rank + rot, width, n), 1);
        keys = ggml_reshape_4d(ctx0, keys, rank + rot, 1, keys->ne[1], n);
        auto * values = ggml_view_4d(ctx0, keys, rank, 1, keys->ne[2], n, keys->nb[1], keys->nb[2], keys->nb[3], 0);
        auto * attn = build_attn_mha(query, keys, values, inp->mask, nullptr, nullptr, nullptr,
                layer.attn_sinks, layer.wv_b, 0, 1.0f / sqrtf(float(dim)), il);
        auto * gated = ggml_mul(ctx0, attn, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, cur)));
        x = ggml_add(ctx0, x, norm(build_lora_mm(layer.wo, gated), layer.attn_post_norm));
        cur = build_ffn(norm(x, layer.ffn_norm), layer.ffn_up, nullptr, layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        x = ggml_add(ctx0, x, cur);
    }

    // Each corrected position depends on the preceding greedy token. The first proposal comes from the anchor in DFly2.1, from the next position in DFly2.
    const int64_t first = draft.logit_correction() ? 0 : 1;
    x = norm(x, draft.output_norm);
    ggml_tensor * ids = nullptr;
    ggml_tensor * conf = nullptr;
    auto * previous = anchor;
    for (int64_t j = first; j < width; ++j) {
        auto * h = column(x, j);
        auto * pair = ggml_concat(ctx0, norm(h, draft.correction_hnorm), norm(previous, draft.correction_enorm), 0);
        auto * delta = build_ffn(pair, draft.correction_up, nullptr, draft.correction_gate, nullptr,
                draft.correction_down, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, -1);
        ggml_tensor * logits;
        ggml_tensor * features;
        if (draft.logit_correction()) {
            auto * scale = ggml_view_1d(ctx0, draft.correction_scale, 1, j*draft.correction_scale->nb[0]);
            delta = ggml_mul(ctx0, delta, scale);
            logits = ggml_add(ctx0, build_lora_mm(target.output, h), build_lora_mm(draft.correction_out, delta));
            features = ggml_concat(ctx0, h, delta, 0);
        } else {
            features = ggml_add(ctx0, h, delta);
            logits = build_lora_mm(target.output, features);
        }
        auto * id = ggml_argmax(ctx0, logits);
        auto * p = ggml_add(ctx0, build_lora_mm(draft.confidence, features), draft.confidence_b);
        p = ggml_reshape_1d(ctx0, p, n);
        ids  = ids  ? ggml_concat(ctx0, ids,  id, 0) : id;
        conf = conf ? ggml_concat(ctx0, conf, p,  0) : p;
        if (j + 1 < width) {
            previous = ggml_get_rows(ctx0, target.tok_embd, id);
        }
    }
    res->t_dfly_tokens = ids;
    res->t_dfly_conf = ggml_sigmoid(ctx0, conf);
    for (auto * t : {res->t_dfly_tokens, res->t_dfly_conf}) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }
}
