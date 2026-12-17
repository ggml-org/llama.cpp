#include "models.h"

#include "llama-ext.h"

#include <algorithm>
#include <cmath>

// sizes of the readouts, ref: ClairicHead in clairic_runtime/model.py of the model repo
static const int64_t CLAIRIC_N_FIXED      = LLAMA_EXTRACT_ROW_DIGITS; // linear readouts of the state of a field
static const int64_t CLAIRIC_N_GROUP_RANK = 256;
static const int64_t CLAIRIC_N_GROUP      = 10 * 1000;
static const int64_t CLAIRIC_N_SLOT       = LLAMA_EXTRACT_ROW_GROUPS - LLAMA_EXTRACT_ROW_DIGITS; // classes of the digits, month and sign
static const int64_t CLAIRIC_N_READOUT    = CLAIRIC_N_FIXED + CLAIRIC_N_GROUP_RANK;
static const int64_t CLAIRIC_N_KIND       = 10; // kinds of query, see clairic_get_spans()

void llama_clairic_head::load_hparams(llama_model_loader & ml, llama_hparams & hparams) {
    ml.get_key(LLM_KV_DECISION_BLOCK_COUNT, n_layer_head);
    ml.get_key(LLM_KV_DECISION_HEAD_COUNT,  n_head_decision);

    if (n_head_decision == 0 || n_layer_head > LLAMA_MAX_LAYERS) {
        throw std::runtime_error("invalid size of the extraction head");
    }

    // used by the head
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
}

void llama_model_clairic::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_hparams(ml);
    head.load_hparams(ml, hparams);
}

void llama_clairic_head::load_tensors(llama_model_loader & ml, llama_model_base & model) {
    const auto & tn = model.tn;
    const int64_t n_embd = model.hparams.n_embd;

    auto create_tensor = [&](const LLM_TN_IMPL & name, const std::initializer_list<int64_t> & ne, int flags) {
        return model.create_tensor(ml, name, ne, flags);
    };

    const auto * w_memory = ml.get_weight(tn(LLM_TENSOR_DECISION_PROJ_MEMORY, "weight").str().c_str());
    const auto * w_ffn    = ml.get_weight(tn(LLM_TENSOR_DEC_FFN_UP, "weight", 0).str().c_str());
    const auto * w_kind   = ml.get_weight(tn(LLM_TENSOR_TOKEN_TYPES, "weight").str().c_str());
    if (w_memory == nullptr || w_ffn == nullptr || w_kind == nullptr) {
        throw std::runtime_error("the extraction head is missing");
    }
    const int64_t n_embd_h = w_memory->tensor->ne[1];
    const int64_t n_ff_h   = w_ffn->tensor->ne[1];
    const int64_t n_kind   = w_kind->tensor->ne[1];

    if (n_embd_h % n_head_decision != 0 || n_kind < CLAIRIC_N_KIND) {
        throw std::runtime_error("invalid size of the extraction head");
    }

    auto load_norm = [&](llama_clef_head::norm & n, llm_tensor type, int64_t size, int il = -1) {
        n.w = il < 0 ? create_tensor(tn(type, "weight"), {size}, 0) : create_tensor(tn(type, "weight", il), {size}, 0);
        n.b = il < 0 ? create_tensor(tn(type, "bias"),   {size}, 0) : create_tensor(tn(type, "bias",   il), {size}, 0);
    };

    auto load_attn = [&](llama_clef_head::attn & a, llm_tensor q, llm_tensor k, llm_tensor v, llm_tensor o, int il) {
        a.wq = create_tensor(tn(q, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bq = create_tensor(tn(q, "bias",   il), {n_embd_h}, 0);
        a.wk = create_tensor(tn(k, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bk = create_tensor(tn(k, "bias",   il), {n_embd_h}, 0);
        a.wv = create_tensor(tn(v, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bv = create_tensor(tn(v, "bias",   il), {n_embd_h}, 0);
        a.wo = create_tensor(tn(o, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bo = create_tensor(tn(o, "bias",   il), {n_embd_h}, 0);
    };

    head_layers.resize(n_layer_head);
    for (int il = 0; il < (int) head_layers.size(); ++il) {
        auto & layer = head_layers[il];

        load_norm(layer.self_norm, LLM_TENSOR_DEC_ATTN_NORM, n_embd_h, il);
        load_attn(layer.self_attn, LLM_TENSOR_DEC_ATTN_Q, LLM_TENSOR_DEC_ATTN_K, LLM_TENSOR_DEC_ATTN_V, LLM_TENSOR_DEC_ATTN_OUT, il);

        load_norm(layer.cross_norm, LLM_TENSOR_DEC_CROSS_ATTN_NORM, n_embd_h, il);
        load_attn(layer.cross_attn, LLM_TENSOR_DEC_CROSS_ATTN_Q, LLM_TENSOR_DEC_CROSS_ATTN_K, LLM_TENSOR_DEC_CROSS_ATTN_V, LLM_TENSOR_DEC_CROSS_ATTN_OUT, il);

        load_norm(layer.ffn_norm, LLM_TENSOR_DEC_FFN_NORM, n_embd_h, il);
        layer.ffn_up     = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,   "weight", il), {n_embd_h, n_ff_h}, 0);
        layer.ffn_up_b   = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,   "bias",   il), {n_ff_h}, 0);
        layer.ffn_down   = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN, "weight", il), {n_ff_h, n_embd_h}, 0);
        layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN, "bias",   il), {n_embd_h}, 0);
    }

    load_norm(hidden_norm, LLM_TENSOR_DECISION_HIDDEN_NORM, n_embd);
    load_norm(query_norm,  LLM_TENSOR_DECISION_QUERY_NORM,  n_embd);
    load_norm(route_norm,  LLM_TENSOR_DEC_OUTPUT_NORM,      n_embd_h);

    proj_memory = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_MEMORY,   "weight"), {n_embd, n_embd_h}, 0);
    proj_query  = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_QUESTION, "weight"), {n_embd, n_embd_h}, 0);
    kind_embd   = create_tensor(tn(LLM_TENSOR_TOKEN_TYPES,            "weight"), {n_embd_h, n_kind}, 0);
    route_out   = create_tensor(tn(LLM_TENSOR_DECISION_ROUTE_OUT,     "weight"), {n_embd_h, n_embd}, 0);
    route_out_b = create_tensor(tn(LLM_TENSOR_DECISION_ROUTE_OUT,     "bias"),   {n_embd}, 0);

    readout         = create_tensor(tn(LLM_TENSOR_DECISION_READOUT,       "weight"), {n_embd, CLAIRIC_N_READOUT}, 0);
    readout_b       = create_tensor(tn(LLM_TENSOR_DECISION_READOUT,       "bias"),   {CLAIRIC_N_READOUT}, 0);
    group_up        = create_tensor(tn(LLM_TENSOR_DECISION_GROUP_UP,      "weight"), {CLAIRIC_N_GROUP_RANK, CLAIRIC_N_GROUP}, 0);
    group_up_b      = create_tensor(tn(LLM_TENSOR_DECISION_GROUP_UP,      "bias"),   {CLAIRIC_N_GROUP}, 0);
    slot            = create_tensor(tn(LLM_TENSOR_DECISION_SLOT,          "weight"), {n_embd, CLAIRIC_N_SLOT}, 0);
    slot_residual   = create_tensor(tn(LLM_TENSOR_DECISION_SLOT_RESIDUAL, "weight"), {n_embd_h, CLAIRIC_N_SLOT}, 0);
    slot_residual_b = create_tensor(tn(LLM_TENSOR_DECISION_SLOT_RESIDUAL, "bias"),   {CLAIRIC_N_SLOT}, 0);
    lexical         = create_tensor(tn(LLM_TENSOR_DECISION_LEXICAL,       "weight"), {n_embd, CLAIRIC_N_SLOT}, 0);
}

void llama_model_clairic::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_tensors(ml);
    head.load_tensors(ml, *this);
}

std::unique_ptr<llm_graph_context> llama_model_clairic::build_arch_graph(const llm_graph_params & params) const {
    // the head reads the whole prompt in one batch, without memory
    if (params.gtype == LLM_GRAPH_TYPE_ENCODER) {
        return std::make_unique<graph_head>(params);
    }
    return llama_model_qwen35::build_arch_graph(params);
}

llama_model_clairic::graph_head::graph_head(const llm_graph_params & params) : llm_build_qwen35_no_cache(params) {
    ggml_tensor * cur = build_backbone();

    static_cast<const llama_model_clairic &>(*params.model).head.build(*this, cur);

    res->t_embd = cur;
}

// what the head reads, from the spans of the batch
struct clairic_spans {
    struct query {
        int32_t kind; // index of the kind embedding
        int32_t pos;  // last token of the span
    };
    std::vector<query>   queries;
    std::vector<int32_t> span_query; // query index of each span, -1 if not a query
    int32_t stop  = 0;               // the head reads the tokens before this one
    bool    valid = false;
};

// see llama_batch_ext_set_pool_span_type()
static clairic_spans clairic_get_spans(const llama_ubatch & ubatch) {
    clairic_spans res;

    const auto spans = llama_ubatch_get_spans(ubatch);

    // TODO: support multiple sequences
    bool ok = !spans.empty() && ubatch.n_seqs_unq == 1;
    bool has_input = false;

    for (size_t i = 0; ok && i < spans.size(); i++) {
        const auto & span = spans[i];
        int32_t kind = -1;
        switch (span.type) {
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_INPUT:
                ok = !has_input;
                has_input = true;
                res.stop  = span.end;
                break;
            // the kinds follow ROUTE_KINDS of the reference, a datetime field has the kind of a time
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_NUMBER:    kind = 2; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE:      kind = 3; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_TIME:      kind = 4; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_ESTIMATE:  kind = 5; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE_LIST: kind = 7; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE_ITEM: kind = 9; break;
            default:
                ok = false;
        }
        if (kind >= 0) {
            // a query comes after the tokens that the head reads
            ok = ok && has_input;
            res.span_query.push_back(res.queries.size());
            res.queries.push_back({ kind, span.end - 1 });
        } else {
            res.span_query.push_back(-1);
        }
    }

    res.valid = ok && has_input && !res.queries.empty();
    if (!res.valid) {
        res.queries.clear();
        res.span_query.assign(spans.size(), -1);
        res.stop = ubatch.n_tokens;
    }
    return res;
}

// indices and masks computed from the spans
class llama_clairic_head::input_extract : public llm_graph_input_i {
public:
    // sized for the max number of spans like clef, so the graph depends only on n_tokens
    input_extract(const llama_ubatch & ubatch, uint32_t n_spans) : n_tokens(ubatch.n_tokens), n_spans(n_spans) {}

    void set_input(const llama_ubatch * ubatch) override {
        auto spans = clairic_get_spans(*ubatch);
        GGML_ASSERT(spans.span_query.size() <= n_spans);

        // the rows are NaN if the spans cannot be used
        const float status_data = spans.valid || ubatch->span == nullptr ? 0.0f : NAN;
        ggml_backend_tensor_set(status, &status_data, 0, ggml_nbytes(status));

        // the queries do not read the padding queries
        const size_t n_used = std::max<size_t>(spans.queries.size(), 1);
        std::vector<float> q_mask(n_spans * n_spans, 0.0f);
        for (size_t i = 0; i < n_spans; i++) {
            std::fill(q_mask.begin() + i * n_spans + n_used, q_mask.begin() + (i + 1) * n_spans, -INFINITY);
        }
        ggml_backend_tensor_set(query_mask, q_mask.data(), 0, ggml_nbytes(query_mask));

        spans.queries.resize(n_spans, { 0, 0 });
        spans.span_query.resize(n_spans, -1);

        std::vector<int32_t> pos(n_spans);
        std::vector<int32_t> kind(n_spans);
        for (size_t i = 0; i < n_spans; i++) {
            pos[i]  = spans.queries[i].pos;
            kind[i] = spans.queries[i].kind;
        }
        ggml_backend_tensor_set(query_pos,  pos.data(),  0, ggml_nbytes(query_pos));
        ggml_backend_tensor_set(query_kind, kind.data(), 0, ggml_nbytes(query_kind));

        // the queries read the prompt up to the end of the input text
        std::vector<float> mask(n_tokens * n_spans, -INFINITY);
        for (size_t i = 0; i < n_spans; i++) {
            std::fill(mask.begin() + i * n_tokens, mask.begin() + i * n_tokens + spans.stop, 0.0f);
        }
        ggml_backend_tensor_set(memory_mask, mask.data(), 0, ggml_nbytes(memory_mask));

        // row n_spans is 0, used by the spans that are not a query
        std::vector<int32_t> row(n_spans);
        for (size_t i = 0; i < n_spans; i++) {
            row[i] = spans.span_query[i] < 0 ? n_spans : spans.span_query[i];
        }
        ggml_backend_tensor_set(span_row, row.data(), 0, ggml_nbytes(span_row));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // the values are computed again in set_input(), only the shapes must match
        return params.ubatch.n_tokens == (uint32_t) n_tokens;
    }

    ggml_tensor * query_pos   = nullptr; // I32 [n_spans], the input span is not a query, so there are always padding queries
    ggml_tensor * query_kind  = nullptr; // I32 [n_spans]
    ggml_tensor * query_mask  = nullptr; // F32 [n_spans, n_spans], -inf for the padding queries
    ggml_tensor * memory_mask = nullptr; // F32 [n_tokens, n_spans], 0 if the query reads the token, else -inf
    ggml_tensor * span_row    = nullptr; // I32 [n_spans]
    ggml_tensor * status      = nullptr; // F32 [1], added to the rows: 0, or NaN on invalid input

    const int64_t n_tokens;
    const size_t  n_spans;
};

// rows [first, first + n) of a [n_rows, n_cols] tensor
static ggml_tensor * clairic_rows(ggml_context * ctx0, ggml_tensor * cur, int64_t first, int64_t n) {
    return ggml_cont(ctx0, ggml_view_2d(ctx0, cur, n, cur->ne[1], cur->nb[1], first * cur->nb[0]));
}

// ref: ClairicHead.forward_lexical in clairic_runtime/model.py of the model repo
void llama_clairic_head::build(const llm_graph_context & ctx, ggml_tensor * hidden) const {
    ggml_context * ctx0 = ctx.ctx0;

    const int64_t n_tokens = hidden->ne[1];

    auto inp_ptr = std::make_unique<input_extract>(ctx.ubatch, llm_graph_n_spans(ctx.cparams, ctx.ubatch.n_tokens));
    auto * inp   = inp_ptr.get();
    ctx.res->add_input(std::move(inp_ptr));

    const int64_t n_spans = inp->n_spans;

    inp->query_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_spans);
    inp->query_kind  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_spans);
    inp->query_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_spans, n_spans);
    inp->memory_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, n_spans);
    inp->span_row    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_spans);
    inp->status      = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    for (ggml_tensor * t : { inp->query_pos, inp->query_kind, inp->query_mask, inp->memory_mask, inp->span_row, inp->status }) {
        ggml_set_input(t);
    }

    ggml_tensor * tokens = llama_clef_head::build_head_norm(ctx, hidden, hidden_norm);
    ggml_tensor * memory = ctx.build_lora_mm(proj_memory, tokens); // [n_embd_h, n_tokens]

    // one query per field: the hidden state of its query token and its kind
    ggml_tensor * raw   = ggml_get_rows(ctx0, hidden, inp->query_pos); // [n_embd, n_spans]
    ggml_tensor * state = llama_clef_head::build_head_norm(ctx, raw, query_norm);

    ggml_tensor * routed = ctx.build_lora_mm(proj_query, state);
    routed = ggml_add(ctx0, routed, ggml_get_rows(ctx0, kind_embd, inp->query_kind));

    // the queries read each other and the prompt
    for (const auto & layer : head_layers) {
        ggml_tensor * cur = llama_clef_head::build_head_norm(ctx, routed, layer.self_norm);
        routed = ggml_add(ctx0, routed, llama_clef_head::build_head_attn(ctx, cur, cur, layer.self_attn, n_head_decision, inp->query_mask));

        cur = llama_clef_head::build_head_norm(ctx, routed, layer.cross_norm);
        routed = ggml_add(ctx0, routed, llama_clef_head::build_head_attn(ctx, cur, memory, layer.cross_attn, n_head_decision, inp->memory_mask));

        routed = ggml_add(ctx0, routed, llama_clef_head::build_head_ffn(ctx, routed, layer));
    }
    routed = llama_clef_head::build_head_norm(ctx, routed, route_norm);
    ctx.cb(routed, "extract_routed", -1);

    state = ggml_add(ctx0, state, ggml_add(ctx0, ctx.build_lora_mm(route_out, routed), route_out_b));
    ctx.cb(state, "extract_state", -1);

    // linear readouts of the state
    ggml_tensor * read = ggml_add(ctx0, ctx.build_lora_mm(readout, state), readout_b); // [n_readout, n_spans]

    ggml_tensor * fixed = clairic_rows(ctx0, read, 0, CLAIRIC_N_FIXED);

    ggml_tensor * groups = ggml_gelu_erf(ctx0, clairic_rows(ctx0, read, CLAIRIC_N_FIXED, CLAIRIC_N_GROUP_RANK));
    groups = ggml_add(ctx0, ctx.build_lora_mm(group_up, groups), group_up_b); // [n_group, n_spans]

    // digits, month and sign: read from the hidden state, from its direction and from the routed query
    ggml_tensor * slots = ctx.build_lora_mm(slot, raw);
    slots = ggml_add(ctx0, slots, ctx.build_lora_mm(lexical, ggml_l2_norm(ctx0, raw, 1e-12f)));
    slots = ggml_add(ctx0, slots, ggml_add(ctx0, ctx.build_lora_mm(slot_residual, routed), slot_residual_b)); // [n_slot, n_spans]

    // one row per query, see llama_extract_row
    ggml_tensor * cur = fixed;
    cur = ggml_concat(ctx0, cur, slots,  0);
    cur = ggml_concat(ctx0, cur, groups, 0);
    GGML_ASSERT(cur->ne[0] == LLAMA_EXTRACT_ROW_SIZE);

    // one row per span: the readouts of a query, 0 for the other spans
    cur = ggml_pad(ctx0, cur, 0, 1, 0, 0);
    cur = ggml_get_rows(ctx0, cur, inp->span_row);
    cur = ggml_add(ctx0, cur, inp->status);
    ctx.cb(cur, "result_extract", -1);

    ctx.res->t_embd_span = cur;

    ggml_build_forward_expand(ctx.gf, cur);
}
