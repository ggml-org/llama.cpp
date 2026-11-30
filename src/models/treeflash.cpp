#include "models.h"
#include "llama-context.h"

#include <algorithm>
#include <stdexcept>

void llama_model_dflash::load_tensors_treeflash() {
    using namespace llama_treeflash;
    auto extent = [&](llm_tensor id, const char * suffix, int dim) {
        const auto name = tn(id, suffix).str();
        const auto * t = ml->get_tensor_meta(name.c_str());
        if (!t || t->ne[dim] <= 0) {
            throw std::runtime_error("invalid TreeFlash tensor " + name);
        }
        return t->ne[dim];
    };
    auto load = [&](llm_tensor id, const char * suffix, std::initializer_list<int64_t> shape, ggml_type type = GGML_TYPE_F32) {
        auto * t = create_tensor(tn(id, suffix), shape, 0);
        if (t->type != type) {
            throw std::runtime_error("invalid TreeFlash tensor type for " + tn(id, suffix).str());
        }
        return t;
    };
    const int64_t n_vocab = vocab.n_tokens();
    const int64_t rank = extent(LLM_TENSOR_TREEFLASH_EMBEDDING, "value", 0);
    const int64_t mh   = extent(LLM_TENSOR_TREEFLASH_WM, "weight", 1);
    const int64_t mlp  = extent(LLM_TENSOR_TREEFLASH_MLP_0, "weight", 1);

    auto & w = treeflash_weights;
    w.value  = load(LLM_TENSOR_TREEFLASH_EMBEDDING, "value",  {rank, n_vocab}, GGML_TYPE_F16);
    w.parent = load(LLM_TENSOR_TREEFLASH_EMBEDDING, "parent", {rank, n_vocab}, GGML_TYPE_F16);
    w.wh     = load(LLM_TENSOR_TREEFLASH_WH,    "weight", {hparams.n_embd, rank});
    w.wm     = load(LLM_TENSOR_TREEFLASH_WM,    "weight", {rank, mh});
    w.mlp0   = load(LLM_TENSOR_TREEFLASH_MLP_0, "weight", {feature_count + mh, mlp});
    w.mp     = load(LLM_TENSOR_TREEFLASH_M,     "weight", {rank, rank});
    w.g      = load(LLM_TENSOR_TREEFLASH_G,      nullptr, {rank, depth});
    w.gh     = load(LLM_TENSOR_TREEFLASH_GH,     nullptr, {rank, depth});
    w.mk     = load(LLM_TENSOR_TREEFLASH_MK_IN, "weight", {top_k, mlp});
    w.b0     = load(LLM_TENSOR_TREEFLASH_MLP_0, "bias",   {mlp});
    w.mlp2   = load(LLM_TENSOR_TREEFLASH_MLP_2, "weight", {mlp, top_k + 2});
    w.b2     = load(LLM_TENSOR_TREEFLASH_MLP_2, "bias",   {top_k + 2});

    auto & cal = treeflash_calibration;
    cal.token_bias = load(LLM_TENSOR_TREEFLASH_EMBEDDING, "bias", {n_vocab});
    cal.rank_bias  = load(LLM_TENSOR_TREEFLASH_Q, "weight", {2*(top_k + 1), 1});
    cal.offsets    = load(LLM_TENSOR_TREEFLASH_T,     nullptr, {top_k, slots, depth});
    cal.scale      = load(LLM_TENSOR_TREEFLASH_LOG_A, nullptr, {depth});
    cal.outside    = load(LLM_TENSOR_TREEFLASH_BN,    nullptr, {depth});
    cal.same       = load(LLM_TENSOR_TREEFLASH_EQ,    nullptr, {depth});
    cal.alpha      = load(LLM_TENSOR_TREEFLASH_ALPHA, nullptr, {depth});

    load_tensors_dflash2_conv();
}

llama_model_dflash::graph_treeflash::graph_treeflash(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        res->t_h_nextn = build_inject();
        return;
    }
    ggml_tensor * hidden = build_layers(build_inp_tokens());
    build_logits(hidden);
    build_shortlist(hidden);
}

bool llama_treeflash_get_calibration(const llama_model * model, float * token_bias, float * rank_bias,
        float * offsets, float * scale, float * outside, float * same, float * alpha) {
    if (llama_model_dflash_variant(model) != LLAMA_DFLASH_VARIANT_TREEFLASH ||
            !token_bias || !rank_bias || !offsets || !scale || !outside || !same || !alpha) {
        return false;
    }
    const auto & cal = static_cast<const llama_model_dflash *>(model)->treeflash_calibration;
    if (!cal.token_bias || !cal.token_bias->buffer) {
        return false;
    }
    auto read = [](const ggml_tensor * t, float * data) { ggml_backend_tensor_get(t, data, 0, ggml_nbytes(t)); };
    read(cal.token_bias, token_bias);
    read(cal.rank_bias, rank_bias);
    read(cal.offsets, offsets);
    read(cal.scale, scale);
    read(cal.outside, outside);
    read(cal.same, same);
    read(cal.alpha, alpha);
    return true;
}

bool llama_context::treeflash_score(const float * hidden, const llama_token * candidates, const llama_token * parents,
        const float * features, const float * historical, float * result) {
    using namespace llama_treeflash;
    if (llama_model_dflash_variant(&model) != LLAMA_DFLASH_VARIANT_TREEFLASH ||
            !hidden || !candidates || !parents || !features || !historical || !result) {
        return false;
    }
    const uint32_t vocab_size = model.vocab.n_tokens();
    const auto invalid = [vocab_size](llama_token token) { return uint32_t(token) >= vocab_size; };
    if (std::any_of(candidates, candidates + top_k*depth, invalid) || std::any_of(parents, parents + rows, invalid)) {
        return false;
    }
    if (!treeflash) {
        const auto & w = static_cast<const llama_model_dflash &>(model).treeflash_weights;
        if (!w.wh || !w.wh->buffer) {
            return false;
        }
        constexpr size_t n_nodes = 128;
        auto state = std::make_unique<treeflash_compute>();
        state->ctx.reset(ggml_init({n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false), nullptr, true}));
        if (!state->ctx) {
            return false;
        }
        auto * ctx = state->ctx.get();
        state->graph      = ggml_new_graph_custom(ctx, n_nodes, false);
        state->hidden     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.wh->ne[0], depth);
        state->candidates = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, top_k*depth);
        state->parents    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        state->features   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, feature_count, slots, depth);
        state->historical = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, top_k, rows);
        for (auto * input : {state->hidden, state->candidates, state->parents, state->features, state->historical}) {
            ggml_set_input(input);
        }
        state->result = build_scores(ctx, w, state->hidden, state->candidates, state->parents, state->features, state->historical);
        ggml_set_output(state->result);
        ggml_build_forward_expand(state->graph, state->result);
        state->sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                    n_nodes, false, cparams.op_offload));
        if (!state->sched) {
            return false;
        }
        // These inputs come from the proposal driver; upload directly to the scorer's device.
        const auto device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w.wh->buffer));
        if (auto * backend = backend_from_dev(device)) {
            for (auto * input : {state->hidden, state->candidates, state->parents, state->features, state->historical}) {
                ggml_backend_sched_set_tensor_backend(state->sched.get(), input, backend);
            }
        }
        if (!ggml_backend_sched_alloc_graph(state->sched.get(), state->graph)) {
            return false;
        }
        treeflash = std::move(state);
    }
    auto upload = [](ggml_tensor * t, const void * data) { ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t)); };
    upload(treeflash->hidden, hidden);
    upload(treeflash->candidates, candidates);
    upload(treeflash->parents, parents);
    upload(treeflash->features, features);
    upload(treeflash->historical, historical);
    if (ggml_backend_sched_graph_compute(treeflash->sched.get(), treeflash->graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(treeflash->result, result, 0, ggml_nbytes(treeflash->result));
    return true;
}

bool llama_treeflash_score(llama_context * ctx, const float * hidden, const llama_token * candidates,
        const llama_token * parents, const float * features, const float * historical, float * result) {
    try {
        return ctx && ctx->treeflash_score(hidden, candidates, parents, features, historical, result);
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
        return false;
    }
}
