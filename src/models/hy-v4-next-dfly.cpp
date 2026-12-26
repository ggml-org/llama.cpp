#include "models.h"

#include "llama-batch.h"
#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"

#include <algorithm>
#include <cmath>

void llama_model_hy_v4_next_dfly::load_arch_hparams(llama_model_loader & ml) {
    uint32_t version, correction;
    bool has_confidence;
    std::string fusion, layout;
    std::vector<int32_t> index_layers, sections;

    ml.get_key(LLM_KV_DFLY_SCHEMA_VERSION,           version);
    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,             hparams.dflash_block_size);
    ml.get_key(LLM_KV_DFLY_HIDDEN_CORRECTION_LENGTH, correction);
    ml.get_key(LLM_KV_DFLY_HAS_CONFIDENCE_HEAD,      has_confidence);
    ml.get_key(LLM_KV_DFLY_MTP_FUSION,               fusion);
    ml.get_key(LLM_KV_DFLY_ROPE_LAYOUT,              layout);
    ml.get_key(LLM_KV_DFLY_TARGET_INDEX_TOP_K,       hparams.indexer_top_k);
    uint32_t n_kv, n_index, n_sections;
    ml.get_arr_n(LLM_KV_DFLY_TARGET_KV_LAYERS,      n_kv);
    ml.get_arr_n(LLM_KV_DFLY_TARGET_INDEX_LAYERS,   n_index);
    ml.get_arr_n(LLM_KV_DFLY_SOURCE_MROPE_SECTIONS, n_sections);
    if (n_kv != llama_dfly_inputs::n_layer || n_index != n_kv || n_sections != 3) {
        throw std::runtime_error("invalid DFly2 target layer map or RoPE sections");
    }
    ml.get_arr(LLM_KV_DFLY_TARGET_KV_LAYERS,         target_layer_ids);
    ml.get_arr(LLM_KV_DFLY_TARGET_INDEX_LAYERS,      index_layers);
    ml.get_arr(LLM_KV_DFLY_SOURCE_MROPE_SECTIONS,    sections);

    ml.get_key(LLM_KV_ATTENTION_CAUSAL,             hparams.causal_attn);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);

    if (version != 1 || hparams.dflash_block_size < 2 || hparams.dflash_block_size > GGML_DEFAULT_GRAPH_SIZE ||
        !has_confidence || fusion != "slot0" ||
        layout != "norm_adjacent" || sections != std::vector<int32_t>{12, 10, 10} ||
        !std::equal(target_layer_ids.begin(), target_layer_ids.end(),
                    std::begin(llama_dfly_inputs::layers), std::end(llama_dfly_inputs::layers)) ||
        index_layers != target_layer_ids ||
        hparams.n_layer() != llama_dfly_inputs::n_layer || hparams.indexer_top_k != llama_dfly_inputs::top_k ||
        !hparams.causal_attn || hparams.n_embd != 3072 || correction != hparams.n_embd ||
        hparams.n_lora_kv != 512 || hparams.n_rot() != 64 || hparams.n_embd_head_k_mla_impl != 256 ||
        hparams.n_embd_head_v_mla_impl != 256 || hparams.n_lora_q != 1024 ||
        hparams.n_layer_nextn != 0 || !(hparams.f_norm_rms_eps > 0.0f) || !std::isfinite(hparams.f_norm_rms_eps)) {
        throw std::runtime_error("unsupported HY4 Flash DFly2 configuration");
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.n_head(il) != 32 || hparams.n_head_kv(il) != 1 || hparams.n_ff(il) != 9216 ||
            hparams.n_embd_head_k(il) != 576 || hparams.n_embd_head_v(il) != 512) {
            throw std::runtime_error("invalid DFly2 attention or feed-forward dimensions");
        }
    }
}

void llama_model_hy_v4_next_dfly::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (vocab.token_mask() != 120009 || (uint32_t) vocab.token_mask() >= vocab.n_tokens()) {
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
    correction_down  = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_DOWN,    "weight"), {n_embd, n_embd}, 0);
    confidence       = create_tensor(tn(LLM_TENSOR_DFLY_CONFIDENCE,         "weight"), {n_embd, 1}, 0);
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
    const llama_token mask_id;
    ggml_tensor * tokens;
    ggml_tensor * positions;
    ggml_tensor * hidden;
    ggml_tensor * indices;
    ggml_tensor * mask;

    // A common padded length lets the active sequences use separate attention streams.
    int64_t length() const {
        size_t count = 0;
        for (const auto & row : data.rows) {
            count = std::max(count, row.cells[0].size());
        }
        return GGML_PAD(count + data.width, 256);
    }

    dfly_input(ggml_context * ctx, const llama_cparams & cp, const llama_model & model) :
        data(*cp.dfly), mask_id(model.vocab.token_mask()) {
        const bool reserve = data.rows.empty();
        const int64_t n = reserve ? std::min(cp.n_seq_max, cp.n_ubatch) : data.rows.size();
        const int64_t width = reserve ? model.hparams.dflash_block_size : data.width;
        const int64_t len = reserve ? GGML_PAD(llama_dfly_inputs::top_k + width, 256) : length();
        tokens    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width*n);
        positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width*n);
        hidden    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model.hparams.n_embd, n);
        indices   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, (len - width)*n, llama_dfly_inputs::n_layer);
        mask      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, len, width, 1, n);
        for (auto * t : {tokens, positions, hidden, indices, mask}) {
            ggml_set_input(t);
        }
    }

    bool can_reuse(const llm_graph_params &) override {
        return mask->ne[0] == length() && mask->ne[1] == data.width && mask->ne[3] == (int64_t) data.rows.size();
    }

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t width = data.width;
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
            for (int i = 0; i < llama_dfly_inputs::n_layer; ++i) {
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

llama_kv_cache * dfly_cache(llama_context * target) {
    return static_cast<llama_kv_cache_dsa_iswa *>(target->get_memory())->get_dsa()->get_mla();
}

} // namespace

void llama_context::validate_dfly_target(llama_context * ctx) const {
    if (!ctx || ctx->get_model().arch != LLM_ARCH_HY_V4_FLASH ||
            !dynamic_cast<llama_kv_cache_dsa_iswa *>(ctx->get_memory())) {
        throw std::runtime_error("DFly2 requires a paired HY4 Flash target with a DSA cache");
    }
    const auto & target = ctx->get_model();
    const auto & hp = target.hparams;
    const auto & draft = model.hparams;
    if (ctx->get_cparams().kv_quantized || !ctx->get_cparams().causal_attn) {
        throw std::runtime_error("DFly2 requires causal attention and an unquantized KV cache");
    }
    if (hp.n_embd != draft.n_embd || hp.n_lora_kv != draft.n_lora_kv || hp.n_rot() != draft.n_rot() ||
        hp.indexer_top_k != draft.indexer_top_k || hp.indexer_kpool != 4 || !hp.indexer_kpool_select_tail ||
        hp.rope_freq_base_train != draft.rope_freq_base_train ||
        (hp.use_mrope() && hp.rope_sections != std::array<int, 4>{12, 10, 10, 0})) {
        throw std::runtime_error("incompatible HY4 Flash DFly2 target geometry");
    }
    for (int il : model.target_layer_ids) {
        if ((uint32_t) il >= hp.n_layer() || !hp.is_indexer_full(il) || hp.is_swa(il)) {
            throw std::runtime_error("DFly2 requires sparse target layers");
        }
        auto * k = dfly_cache(ctx)->get_k_storage(il);
        if (!k || (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) ||
            k->ne[0] != hp.n_lora_kv + hp.n_rot() || !ggml_is_matrix(k) || !ggml_is_contiguous(k)) {
            throw std::runtime_error("DFly2 requires contiguous F16, BF16 or F32 MLA keys");
        }
        if (target.get_rope_params(ctx->get_cparams(), il).n_rot != (int32_t) draft.n_rot()) {
            throw std::runtime_error("DFly2 requires matching rotary dimensions on every target layer");
        }
    }

    // Only the mask ID comes from the draft. All other IDs and both matrices belong to the target.
    const llama_token mask = model.vocab.token_mask();
    if (target.vocab.n_tokens() != model.vocab.n_tokens() || target.vocab.get_type() != model.vocab.get_type() ||
        target.vocab.get_token_data(mask).text != model.vocab.get_token_data(mask).text) {
        throw std::runtime_error("incompatible DFly2 target vocabulary or mask token");
    }
}

llama_rope_params llama_model_hy_v4_next_dfly::get_rope_params(const llama_cparams & cparams, int il) const {
    const auto & ctx = *cparams.ctx_other;
    const auto & target = ctx.get_model();
    auto rp = target.get_rope_params(ctx.get_cparams(), target_layer_ids.at(il));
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
    const auto & target = cparams.ctx_other->get_model();
    auto * cache = dfly_cache(cparams.ctx_other);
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

    // Only the anchor receives the target's normalized hidden state.
    auto * emb = ggml_get_rows(ctx0, target.tok_embd, inp->tokens);
    auto * anchor = column(emb, 0);
    auto * joined = ggml_concat(ctx0, norm(anchor, draft.fusion_enorm), norm(inp->hidden, draft.fusion_hnorm), 0);
    auto * fused = ggml_add(ctx0, anchor, ggml_mul(ctx0, build_lora_mm(draft.fusion_eh, joined), draft.fusion_gate));
    auto * noise = ggml_view_3d(ctx0, emb, n_embd, width - 1, n, emb->nb[1], width*emb->nb[1], emb->nb[1]);
    auto * x = ggml_concat(ctx0, ggml_reshape_3d(ctx0, fused, n_embd, 1, n), noise, 1);
    x = ggml_reshape_2d(ctx0, x, n_embd, nt);

    for (int il = 0; il < llama_dfly_inputs::n_layer; ++il) {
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
        auto * storage = cache->get_k_storage(draft.target_layer_ids[il]);
        auto * ids = ggml_view_1d(ctx0, inp->indices, inp->indices->ne[0], il*inp->indices->nb[1]);
        auto * past = ggml_get_rows(ctx0, storage, ids);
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

    // Each corrected position depends on the preceding greedy token.
    x = norm(x, draft.output_norm);
    ggml_tensor * ids = nullptr;
    ggml_tensor * conf = nullptr;
    auto * previous = anchor;
    for (int j = 1; j < width; ++j) {
        auto * h = column(x, j);
        auto * pair = ggml_concat(ctx0, norm(h, draft.correction_hnorm), norm(previous, draft.correction_enorm), 0);
        auto * delta = build_ffn(pair, draft.correction_up, nullptr, draft.correction_gate, nullptr,
                draft.correction_down, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, -1);
        auto * corrected = ggml_add(ctx0, h, delta);
        auto * id = ggml_argmax(ctx0, build_lora_mm(target.output, corrected));
        auto * p = ggml_add(ctx0, build_lora_mm(draft.confidence, corrected), draft.confidence_b);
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

// The verifier can reject a different suffix for each sequence. Keep the
// output rows by position until the next draft sees the rolled-back cache.
void llama_context::dfly_capture(const llama_ubatch & ubatch, const llm_graph_result & res) {
    int64_t out = 0;
    for (uint32_t t = 0; t < ubatch.n_tokens; ++t) {
        if (!ubatch.output[t]) {
            continue;
        }
        for (int j = 0; j < ubatch.n_seq_id[t]; ++j) {
            auto & state = dfly_outputs[ubatch.seq_id[t][j]][ubatch.pos[t]];
            auto copy = [&](ggml_tensor * src, auto & dst, int64_t idx) {
                GGML_ASSERT(idx < src->ne[1]);
                dst.resize(src->ne[0]);
                auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), src);
                ggml_backend_tensor_get_async(backend, src, dst.data(), idx*src->nb[1], dst.size()*sizeof(dst[0]));
            };
            const auto * h = res.t_h_nextn;
            GGML_ASSERT(h && h->type == GGML_TYPE_F32 && h->ne[0] == model.hparams.n_embd);
            const int64_t row = h->ne[1] == ubatch.n_tokens ? t : out;
            copy(res.t_h_nextn, state.hidden, row);
            if (ubatch.pos[t] < llama_dfly_inputs::top_k) {
                continue;
            }
            for (int i = 0; i < llama_dfly_inputs::n_layer; ++i) {
                auto it = res.t_dfly_cells.find(llama_dfly_inputs::layers[i]);
                if (it != res.t_dfly_cells.end()) {
                    copy(it->second, state.cells[i], out);
                }
            }
        }
        ++out;
    }
}

static bool dfly_select(llama_kv_cache * kv, const llama_dfly_request & req, llama_dfly_inputs::row & state) {
    const auto & cells = kv->get_cells(req.seq_id);
    const auto & ordered = cells.seq_pos_get(req.seq_id);
    if (ordered.empty() || ordered.rbegin()->first != req.pos - 1) {
        return false;
    }

    const size_t top_k = llama_dfly_inputs::top_k;
    if (ordered.size() <= top_k) {
        auto & rows = state.cells[0];
        rows.clear();
        for (const auto & cell : ordered) {
            rows.push_back(cell.second);
        }
        for (int i = 1; i < llama_dfly_inputs::n_layer; ++i) {
            state.cells[i] = rows;
        }
    } else {
        for (auto & rows : state.cells) {
            if (rows.size() != top_k) {
                return false;
            }
            // The last pool repeats the boundary cell in its unused slots.
            rows.resize(top_k - 4 + (ordered.size() - 1)%4 + 1);
            for (int32_t row : rows) {
                if ((uint32_t) row >= kv->get_size() || cells.is_empty(row) ||
                        !cells.seq_has(row, req.seq_id) || cells.pos_get(row) >= req.pos) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool llama_context::dfly_draft(std::vector<llama_dfly_request> & requests, int32_t n_draft) {
    if (!dfly_inputs || n_draft <= 0 || (uint32_t) n_draft >= model.hparams.dflash_block_size) {
        return false;
    }
    auto * target = cparams.ctx_other;
    target->synchronize();
    auto * kv = dfly_cache(target);
    dfly_inputs->width = n_draft + 1;
    llama_batch_ext batch(this);
    std::vector<llama_dfly_request *> active;
    auto run = [&]() {
        const int status = encode(batch);
        dfly_inputs->rows.clear();
        if (status != 0 || !gf_res_prev_active || !gf_res_prev_active->t_dfly_tokens || !gf_res_prev_active->t_dfly_conf) {
            return false;
        }
        synchronize();
        const size_t n = active.size();
        std::vector<llama_token> ids(n*n_draft);
        std::vector<float> confidence(n*n_draft);
        ggml_backend_tensor_get(gf_res_prev_active->t_dfly_tokens, ids.data(), 0, ids.size()*sizeof(llama_token));
        ggml_backend_tensor_get(gf_res_prev_active->t_dfly_conf, confidence.data(), 0, confidence.size()*sizeof(float));
        for (size_t s = 0; s < n; ++s) {
            for (int j = 0; j < n_draft; ++j) {
                active[s]->tokens.push_back(ids[j*n + s]);
                active[s]->confidence.push_back(confidence[j*n + s]);
            }
        }
        batch.clear();
        active.clear();
        return true;
    };

    for (auto & r : requests) {
        r.tokens.clear();
        r.confidence.clear();
        if (r.seq_id < 0 || (uint32_t) r.seq_id >= n_seq_max() || (uint32_t) r.seq_id >= target->n_seq_max() ||
            r.pos <= 0 || r.pos > INT32_MAX - n_draft || r.anchor < 0 || (uint32_t) r.anchor >= model.vocab.n_tokens()) {
            continue;
        }
        auto seq = target->dfly_outputs.find(r.seq_id);
        if (seq == target->dfly_outputs.end()) {
            continue;
        }
        auto it = seq->second.find(r.pos - 1);
        if (it != seq->second.end() && dfly_select(kv, r, it->second)) {
            const int idx = llama_batch_ext_add_token(&batch, r.seq_id, r.anchor);
            if (idx < 0 || !batch.set_token_pos(idx, &r.pos) || !batch.set_output(idx, true)) {
                dfly_inputs->rows.clear();
                return false;
            }
            dfly_inputs->rows.emplace_back(std::move(it->second));
            active.push_back(&r);
        }
        target->dfly_outputs.erase(seq);
        if (active.size() == n_ubatch() && !run()) {
            return false;
        }
    }
    return active.empty() || run();
}

bool llama_dfly_draft(llama_context * ctx, std::vector<llama_dfly_request> & requests, int32_t n_draft) {
    return ctx && ctx->dfly_draft(requests, n_draft);
}
