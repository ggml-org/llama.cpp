#include "models.h"

#include "llama-ext.h"

#include <cmath>

void llama_model_vllm_decision2::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen3::load_arch_hparams(ml);

    // used by the head
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);

    // the output is one score per span, see llama_batch_ext_set_pool_span_type()
    hparams.n_embd_out_impl = 1;
}

void llama_model_vllm_decision2::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen3::load_arch_tensors(ml);

    LLAMA_LOAD_LOCALS;

    const auto * w_key = ml.get_weight(tn(LLM_TENSOR_DECISION_KEY, "weight").str().c_str());
    if (w_key == nullptr) {
        throw std::runtime_error("the decision head is missing");
    }
    const int64_t n_embd_h = w_key->tensor->ne[1];

    option_norm   = create_tensor(tn(LLM_TENSOR_DECISION_OPTION_NORM, "weight"), {n_embd}, 0);
    option_norm_b = create_tensor(tn(LLM_TENSOR_DECISION_OPTION_NORM, "bias"),   {n_embd}, 0);
    query_norm    = create_tensor(tn(LLM_TENSOR_DECISION_QUERY_NORM,  "weight"), {n_embd}, 0);
    query_norm_b  = create_tensor(tn(LLM_TENSOR_DECISION_QUERY_NORM,  "bias"),   {n_embd}, 0);

    key          = create_tensor(tn(LLM_TENSOR_DECISION_KEY,        "weight"), {n_embd, n_embd_h}, 0);
    query        = create_tensor(tn(LLM_TENSOR_DECISION_QUERY,      "weight"), {n_embd, n_embd_h}, 0);
    option_mlp   = create_tensor(tn(LLM_TENSOR_DECISION_OPTION_MLP, "weight"), {n_embd, n_embd_h}, 0);
    option_mlp_b = create_tensor(tn(LLM_TENSOR_DECISION_OPTION_MLP, "bias"),   {n_embd_h}, 0);
    query_mlp    = create_tensor(tn(LLM_TENSOR_DECISION_QUERY_MLP,  "weight"), {n_embd, n_embd_h}, 0);
    scorer_out   = create_tensor(tn(LLM_TENSOR_DECISION_SCORER_OUT, "weight"), {n_embd_h, 1}, 0);
}

std::unique_ptr<llm_graph_context> llama_model_vllm_decision2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// output rows read by the head: the last token of each option span and the last token of the question span
struct decision2_rows {
    std::vector<int32_t> options;
    std::vector<int32_t> span_option; // option index of each span, -1 if not an option
    int32_t query = 0;
    bool valid = false;
};

// see llama_batch_ext_set_pool_span_type()
// if no usable spans, return one option at row 0
static decision2_rows decision2_get_rows(const llama_ubatch & ubatch) {
    decision2_rows res;

    const int32_t n_tokens = ubatch.n_tokens;
    const auto spans = llama_ubatch_get_spans(ubatch);
    bool ok = !spans.empty() && ubatch.n_seqs_unq == 1;

    // output row of each token, -1 if the token has no output
    std::vector<int32_t> rows(n_tokens, -1);
    for (int32_t i = 0, n = 0; i < n_tokens; i++) {
        if (ubatch.output[i]) {
            rows[i] = n++;
        }
    }

    int32_t n_questions = 0;
    for (const auto & span : spans) {
        const int32_t row = rows[span.end - 1];
        switch (span.type) {
            case LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL:
            case LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE:
            case LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE:
                res.query = row;
                res.span_option.push_back(-1);
                n_questions++;
                break;
            case LLAMA_POOL_SPAN_TYPE_DECISION_OPTION:
                res.span_option.push_back(res.options.size());
                res.options.push_back(row);
                break;
            default:
                ok = false;
        }
        ok = ok && row >= 0;
    }

    res.valid = ok && n_questions == 1 && !res.options.empty();
    if (!res.valid) {
        res.options.assign(1, 0);
        res.span_option.assign(spans.size(), -1);
        res.query = 0;
    }
    return res;
}

// no decision order (e.g. reserve): use the max number of options
static size_t decision2_n_options(const llama_ubatch & ubatch, uint32_t n_outputs, uint32_t n_spans) {
    return ubatch.span ? decision2_get_rows(ubatch).options.size() : std::max<uint32_t>(std::min(n_outputs, n_spans), 1);
}

class llama_model_vllm_decision2::input_decision : public llm_graph_input_i {
public:
    input_decision(const llama_ubatch & ubatch, uint32_t n_outputs, uint32_t n_spans) :
        n_tokens(ubatch.n_tokens), n_options(decision2_n_options(ubatch, n_outputs, n_spans)) {}

    void set_input(const llama_ubatch * ubatch) override {
        auto rows = decision2_get_rows(*ubatch);
        GGML_ASSERT(rows.options.size() <= n_options && rows.span_option.size() <= (size_t) n_tokens);
        rows.options.resize(n_options, 0);

        // scores are NaN if the spans cannot be used
        const float status_data = rows.valid || ubatch->span == nullptr ? 0.0f : NAN;

        ggml_backend_tensor_set(options, rows.options.data(), 0, ggml_nbytes(options));
        ggml_backend_tensor_set(query,   &rows.query,         0, ggml_nbytes(query));
        ggml_backend_tensor_set(status,  &status_data,        0, ggml_nbytes(status));

        // row n_options is 0, used by non-option and padding spans
        std::vector<int32_t> span_option_data(n_tokens, n_options);
        for (size_t i = 0; i < rows.span_option.size(); i++) {
            span_option_data[i] = rows.span_option[i] < 0 ? n_options : rows.span_option[i];
        }
        ggml_backend_tensor_set(span_option, span_option_data.data(), 0, ggml_nbytes(span_option));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // the values are computed again in set_input(), only the shapes must match
        const uint32_t n_spans = llm_graph_n_spans(params.cparams, params.ubatch.n_tokens);
        return params.ubatch.n_tokens == (uint32_t) n_tokens && decision2_n_options(params.ubatch, params.n_outputs, n_spans) == n_options;
    }

    ggml_tensor * options     = nullptr; // I32 [n_options]
    ggml_tensor * query       = nullptr; // I32 [1]
    ggml_tensor * status      = nullptr; // F32 [1], added to the scores: 0, or NaN on invalid input
    ggml_tensor * span_option = nullptr; // I32 [n_tokens], n_tokens is the max number of spans

    const int64_t n_tokens;
    const size_t  n_options;
};

llama_model_vllm_decision2::graph::graph(const llm_graph_params & params) :
    llama_model_qwen3::graph(params, no_build()), model(static_cast<const llama_model_vllm_decision2 &>(*params.model)) {
    auto inp_decision_ptr = std::make_unique<input_decision>(ubatch, n_outputs, llm_graph_n_spans(cparams, ubatch.n_tokens));
    auto * inp_decision   = inp_decision_ptr.get();
    res->add_input(std::move(inp_decision_ptr));

    ggml_tensor * cur = build_backbone();

    // the head is always evaluated, so that the graph has the same nodes for every batch
    cur = build_head(cur, inp_decision);

    // one row per span: the score of an option, 0 for a question
    {
        ggml_tensor * span = ggml_pad(ctx0, cur, 0, 1, 0, 0);
        span = ggml_get_rows(ctx0, span, inp_decision->span_option);
        span = ggml_add(ctx0, span, inp_decision->status);
        cb(span, "result_decision", -1);

        res->t_embd_span = span;

        ggml_build_forward_expand(gf, span);
    }

    // unused without spans, kept so the graph is never empty
    cur = ggml_pad(ctx0, cur, 0, n_outputs - cur->ne[1], 0, 0);
    cur = ggml_add(ctx0, cur, inp_decision->status);

    res->t_embd = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llama_model_vllm_decision2::graph::build_head(ggml_tensor * hidden, input_decision * inp) {
    inp->options = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, inp->n_options);
    inp->query   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    inp->status  = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    for (ggml_tensor * t : { inp->options, inp->query, inp->status }) {
        ggml_set_input(t);
    }
    inp->span_option = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, inp->n_tokens);
    ggml_set_input(inp->span_option);

    ggml_tensor * options = ggml_get_rows(ctx0, hidden, inp->options); // [n_embd, n_options]
    ggml_tensor * query   = ggml_get_rows(ctx0, hidden, inp->query);   // [n_embd, 1]

    options = build_norm(options, model.option_norm, model.option_norm_b, LLM_NORM, -1);
    query   = build_norm(query,   model.query_norm,  model.query_norm_b,  LLM_NORM, -1);

    // scaled dot product of the option key and the query
    ggml_tensor * k = build_lora_mm(model.key,   options); // [n_embd_h, n_options]
    ggml_tensor * q = build_lora_mm(model.query, query);   // [n_embd_h, 1]
    ggml_tensor * bilinear = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, q));
    bilinear = ggml_scale(ctx0, bilinear, 1.0f / sqrtf((float) k->ne[0])); // [1, n_options]

    ggml_tensor * mlp = ggml_add(ctx0, build_lora_mm(model.option_mlp, options), model.option_mlp_b);
    mlp = ggml_add(ctx0, mlp, build_lora_mm(model.query_mlp, query));
    mlp = ggml_gelu_erf(ctx0, mlp);
    ggml_tensor * nonlinear = build_lora_mm(model.scorer_out, mlp); // [1, n_options]

    ggml_tensor * scores = ggml_add(ctx0, bilinear, nonlinear);
    cb(scores, "decision_scores", -1);
    return scores;
}
