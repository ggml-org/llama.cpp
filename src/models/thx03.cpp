#include "models.h"

#include "llama-ext.h"

#include <cmath>

// roles of the head, one vector each per option
static const int64_t N_ROLES = 4;

void llama_model_thx03::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_hparams(ml);

    ml.get_key(LLM_KV_DECISION_BLOCK_COUNT, n_layer_head);
    if (n_layer_head > LLAMA_MAX_LAYERS) {
        throw std::runtime_error("invalid size of the decision head");
    }

    // used by the head
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);

    // the output is one score per span, see llama_batch_ext_set_pool_span_type()
    hparams.n_embd_out_impl = 1;
}

void llama_model_thx03::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_tensors(ml);

    LLAMA_LOAD_LOCALS;

    const auto * w_proj = ml.get_weight(tn(LLM_TENSOR_DECISION_ROLE_PROJ, "weight").str().c_str());
    if (w_proj == nullptr) {
        throw std::runtime_error("the decision head is missing");
    }
    const int64_t n_embd_h = w_proj->tensor->ne[1];

    role_norm   = create_tensor(tn(LLM_TENSOR_DECISION_ROLE_NORM, "weight"), {n_embd}, 0);
    role_norm_b = create_tensor(tn(LLM_TENSOR_DECISION_ROLE_NORM, "bias"),   {n_embd}, 0);
    role_proj   = create_tensor(tn(LLM_TENSOR_DECISION_ROLE_PROJ, "weight"), {n_embd, n_embd_h}, 0);
    role_proj_b = create_tensor(tn(LLM_TENSOR_DECISION_ROLE_PROJ, "bias"),   {n_embd_h}, 0);
    role_embd   = create_tensor(tn(LLM_TENSOR_DECISION_ROLE_EMBD, "weight"), {n_embd_h, N_ROLES}, 0);

    head_layers.resize(n_layer_head);
    for (int il = 0; il < (int) n_layer_head; ++il) {
        auto & layer = head_layers[il];

        const auto * w_token = ml.get_weight(tn(LLM_TENSOR_DEC_TOKEN_MIX_UP, "weight", il).str().c_str());
        const auto * w_ffn   = ml.get_weight(tn(LLM_TENSOR_DEC_FFN_UP,       "weight", il).str().c_str());
        if (w_token == nullptr || w_ffn == nullptr) {
            throw std::runtime_error("the decision head is incomplete");
        }
        const int64_t n_token_h = w_token->tensor->ne[1];
        const int64_t n_ff_h    = w_ffn->tensor->ne[1];

        layer.token_norm   = create_tensor(tn(LLM_TENSOR_DEC_TOKEN_MIX_NORM, "weight", il), {n_embd_h}, 0);
        layer.token_norm_b = create_tensor(tn(LLM_TENSOR_DEC_TOKEN_MIX_NORM, "bias",   il), {n_embd_h}, 0);
        layer.token_up     = create_tensor(tn(LLM_TENSOR_DEC_TOKEN_MIX_UP,   "weight", il), {N_ROLES, n_token_h}, 0);
        layer.token_up_b   = create_tensor(tn(LLM_TENSOR_DEC_TOKEN_MIX_UP,   "bias",   il), {n_token_h}, 0);
        layer.token_down   = create_tensor(tn(LLM_TENSOR_DEC_TOKEN_MIX_DOWN, "weight", il), {n_token_h, N_ROLES}, 0);
        layer.token_down_b = create_tensor(tn(LLM_TENSOR_DEC_TOKEN_MIX_DOWN, "bias",   il), {N_ROLES}, 0);

        layer.ffn_norm   = create_tensor(tn(LLM_TENSOR_DEC_FFN_NORM, "weight", il), {n_embd_h}, 0);
        layer.ffn_norm_b = create_tensor(tn(LLM_TENSOR_DEC_FFN_NORM, "bias",   il), {n_embd_h}, 0);
        layer.ffn_up     = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,   "weight", il), {n_embd_h, n_ff_h}, 0);
        layer.ffn_up_b   = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,   "bias",   il), {n_ff_h}, 0);
        layer.ffn_down   = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN, "weight", il), {n_ff_h, n_embd_h}, 0);
        layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN, "bias",   il), {n_embd_h}, 0);
    }

    option_norm   = create_tensor(tn(LLM_TENSOR_DECISION_OPTION_NORM, "weight"), {n_embd_h}, 0);
    option_norm_b = create_tensor(tn(LLM_TENSOR_DECISION_OPTION_NORM, "bias"),   {n_embd_h}, 0);
    scorer_out    = create_tensor(tn(LLM_TENSOR_DECISION_SCORER_OUT,  "weight"), {n_embd_h, 1}, 0);
    scorer_out_b  = create_tensor(tn(LLM_TENSOR_DECISION_SCORER_OUT,  "bias"),   {1}, 0);
}

std::unique_ptr<llm_graph_context> llama_model_thx03::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// for the attention mask: the state sees itself, the shared text sees the state and itself, the questions see all
class llm_graph_input_attn_thx03 : public llm_graph_input_attn_no_cache {
public:
    using llm_graph_input_attn_no_cache::llm_graph_input_attn_no_cache;

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n_kv     = self_attn_mask.raw->ne[0];
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<int32_t> level(n_tokens, 2);
        for (const auto & span : llama_ubatch_get_spans(*ubatch)) {
            if (span.type == LLAMA_POOL_SPAN_TYPE_DECISION_STATE || span.type == LLAMA_POOL_SPAN_TYPE_DECISION_SHARED) {
                std::fill(level.begin() + span.start, level.begin() + span.end, span.type == LLAMA_POOL_SPAN_TYPE_DECISION_STATE ? 0 : 1);
            }
        }

        const auto fill_mask = [&](auto * data, auto zero, auto ninf) {
            for (int64_t i1 = 0; i1 < n_tokens; ++i1) {
                for (int64_t i0 = 0; i0 < n_kv; ++i0) {
                    const bool visible = i0 < n_tokens && level[i0] <= level[i1] && ubatch->seq_id[i0][0] == ubatch->seq_id[i1][0];
                    data[i1 * n_kv + i0] = visible ? zero : ninf;
                }
            }
        };

        GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask.raw->buffer));
        if (self_attn_mask.raw->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_attn_mask.raw->data, ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY));
        } else {
            fill_mask((float *) self_attn_mask.raw->data, 0.0f, -INFINITY);
        }
    }
};

// pooling matrix of the spans, and the spans that give the roles of each option
class llama_model_thx03::input_decision : public llm_graph_input_i {
public:
    input_decision(const llama_ubatch & ubatch, uint32_t n_spans) : n_tokens(ubatch.n_tokens), n_spans(n_spans) {}

    void set_input(const llama_ubatch * ubatch) override {
        const auto spans = llama_ubatch_get_spans(*ubatch);

        int32_t state = -1;
        std::vector<int32_t> questions;
        std::vector<int32_t> readouts;
        std::vector<int32_t> owner(n_spans, -1); // question of each option span

        // TODO: support multiple sequences
        bool ok = !spans.empty() && ubatch->n_seqs_unq == 1 && spans.size() <= (size_t) n_spans;

        for (int32_t i = 0; ok && i < (int32_t) spans.size(); i++) {
            switch (spans[i].type) {
                case LLAMA_POOL_SPAN_TYPE_DECISION_STATE:
                    ok = state < 0;
                    state = i;
                    break;
                case LLAMA_POOL_SPAN_TYPE_DECISION_SHARED:
                    break;
                case LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL:
                case LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE:
                case LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE:
                    questions.push_back(i);
                    break;
                case LLAMA_POOL_SPAN_TYPE_DECISION_OPTION:
                    ok = !questions.empty();
                    owner[i] = (int32_t) questions.size() - 1;
                    break;
                case LLAMA_POOL_SPAN_TYPE_DECISION_READOUT:
                    readouts.push_back(i);
                    break;
                default:
                    ok = false;
            }
        }
        ok = ok && state >= 0 && questions.size() == readouts.size();

        // a row per span: the mean over its tokens, the last token of a readout
        std::vector<float> pool_data(n_tokens * n_spans, 0.0f);
        for (size_t i = 0; ok && i < spans.size(); i++) {
            const int32_t start = spans[i].type == LLAMA_POOL_SPAN_TYPE_DECISION_READOUT ? spans[i].end - 1 : spans[i].start;
            for (int32_t j = start; j < spans[i].end; j++) {
                pool_data[i * n_tokens + j] = 1.0f / (spans[i].end - start);
            }
        }

        // the score of a span that is not an option is not used
        std::vector<int32_t> roles_data(N_ROLES * n_spans, 0);
        for (int64_t i = 0; ok && i < n_spans; i++) {
            if (owner[i] >= 0) {
                roles_data[i * N_ROLES + 0] = state;
                roles_data[i * N_ROLES + 1] = questions[owner[i]];
                roles_data[i * N_ROLES + 2] = i;
                roles_data[i * N_ROLES + 3] = readouts[owner[i]];
            }
        }

        // scores are NaN if the spans cannot be used
        const float status_data = ok || ubatch->span == nullptr ? 0.0f : NAN;

        ggml_backend_tensor_set(pool,   pool_data.data(),  0, ggml_nbytes(pool));
        ggml_backend_tensor_set(roles,  roles_data.data(), 0, ggml_nbytes(roles));
        ggml_backend_tensor_set(status, &status_data,      0, ggml_nbytes(status));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // the values are computed again in set_input(), only the shapes must match
        return params.ubatch.n_tokens == (uint32_t) n_tokens;
    }

    ggml_tensor * pool   = nullptr; // F32 [n_tokens, n_spans]
    ggml_tensor * roles  = nullptr; // I32 [N_ROLES * n_spans], spans read for each option: state, question, option, readout
    ggml_tensor * status = nullptr; // F32 [1], added to the scores: 0, or NaN on invalid input

    const int64_t n_tokens;
    const int64_t n_spans;
};

llama_model_thx03::graph::graph(const llm_graph_params & params) : llama_model_clef::graph(params, no_build{}) {
    const auto & model_thx03 = static_cast<const llama_model_thx03 &>(*params.model);

    auto inp_attn = std::make_unique<llm_graph_input_attn_thx03>(hparams, cparams);
    inp_attn->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, GGML_PAD(n_tokens, 256), n_tokens, 1, 1);
    ggml_set_input(inp_attn->self_attn_mask.raw);
    cb(inp_attn->self_attn_mask.raw, "self_kq_mask", -1);

    auto inp_decision_ptr = std::make_unique<input_decision>(ubatch, llm_graph_n_spans(cparams, ubatch.n_tokens));
    auto * inp_decision   = inp_decision_ptr.get();
    inp_decision->pool   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, inp_decision->n_tokens, inp_decision->n_spans);
    inp_decision->roles  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, N_ROLES * inp_decision->n_spans);
    inp_decision->status = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    for (ggml_tensor * t : { inp_decision->pool, inp_decision->roles, inp_decision->status }) {
        ggml_set_input(t);
    }
    res->add_input(std::move(inp_decision_ptr));

    ggml_tensor * cur = build_backbone((llm_graph_input_attn_no_cache *) res->add_input(std::move(inp_attn)));

    // the head is always evaluated, so that the graph has the same nodes for every batch
    cur = build_head(model_thx03, cur, inp_decision);
    cb(cur, "result_decision", -1);

    res->t_embd_span = cur;
    ggml_build_forward_expand(gf, cur);

    // unused without spans, kept so the graph is never empty
    res->t_embd = ggml_pad(ctx0, cur, 0, n_tokens - cur->ne[1], 0, 0);
}

// ref: MixerHead in thx03/core/heads.py of the model repo
ggml_tensor * llama_model_thx03::graph::build_head(const llama_model_thx03 & model, ggml_tensor * hidden, input_decision * inp) {
    const int64_t n_spans = inp->n_spans;

    ggml_tensor * cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, hidden)), inp->pool); // [n_embd, n_spans]
    cb(cur, "decision_pooled", -1);

    cur = build_norm(cur, model.role_norm, model.role_norm_b, LLM_NORM, -1);
    cur = ggml_add(ctx0, build_lora_mm(model.role_proj, cur), model.role_proj_b); // [n_embd_h, n_spans]

    const int64_t n_embd_h = cur->ne[0];

    cur = ggml_get_rows(ctx0, cur, inp->roles);
    cur = ggml_reshape_3d(ctx0, cur, n_embd_h, N_ROLES, n_spans);
    cur = ggml_add(ctx0, cur, model.role_embd);

    for (const auto & layer : model.head_layers) {
        // mix the roles of an option
        ggml_tensor * tmp = build_norm(cur, layer.token_norm, layer.token_norm_b, LLM_NORM, -1);
        tmp = ggml_cont(ctx0, ggml_transpose(ctx0, tmp)); // [N_ROLES, n_embd_h, n_spans]
        tmp = ggml_add(ctx0, build_lora_mm(layer.token_up, tmp), layer.token_up_b);
        tmp = ggml_gelu_erf(ctx0, tmp);
        tmp = ggml_add(ctx0, build_lora_mm(layer.token_down, tmp), layer.token_down_b);
        cur = ggml_add(ctx0, cur, ggml_cont(ctx0, ggml_transpose(ctx0, tmp)));

        tmp = build_norm(cur, layer.ffn_norm, layer.ffn_norm_b, LLM_NORM, -1);
        tmp = ggml_add(ctx0, build_lora_mm(layer.ffn_up, tmp), layer.ffn_up_b);
        tmp = ggml_gelu_erf(ctx0, tmp);
        tmp = ggml_add(ctx0, build_lora_mm(layer.ffn_down, tmp), layer.ffn_down_b);
        cur = ggml_add(ctx0, cur, tmp);
    }

    // the score is read from the option role
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, n_embd_h, n_spans, cur->nb[2], 2 * cur->nb[1]));
    cur = build_norm(cur, model.option_norm, model.option_norm_b, LLM_NORM, -1);
    cur = ggml_add(ctx0, build_lora_mm(model.scorer_out, cur), model.scorer_out_b); // [1, n_spans]

    return ggml_add(ctx0, cur, inp->status);
}
