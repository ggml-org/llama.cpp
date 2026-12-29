#include "models.h"
#include "llama-context.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace {
constexpr int depth = llama_model_dflash::litetree_depth;
constexpr int top_k = 20;
constexpr int slots = top_k + 1;
constexpr int rows = depth*slots;
constexpr int feature_count = 2*top_k + 1 + depth + slots + 1 + top_k + 1;
} // namespace

void llama_model_dflash::load_tensors_litetree() {
    const int flags = variant == VARIANT_LITETREE ? 0 : TENSOR_SKIP | TENSOR_SKIP_IF_VIRTUAL;
    auto extent = [&](llm_tensor id, const char * suffix, int dim) {
        const auto name = tn(id, suffix).str();
        const auto * t = ml->get_tensor_meta(name.c_str());
        if (!t || t->ne[dim] <= 0) {
            throw std::runtime_error("invalid LiteTree tensor " + name);
        }
        return t->ne[dim];
    };
    auto load = [&](llm_tensor id, const char * suffix, std::initializer_list<int64_t> shape, ggml_type type = GGML_TYPE_F32) {
        auto * t = create_tensor(tn(id, suffix), shape, flags);
        if (t && t->type != type) {
            throw std::runtime_error("invalid LiteTree tensor type for " + tn(id, suffix).str());
        }
        return t;
    };
    const int64_t n_vocab = vocab.n_tokens();
    const int64_t rank = extent(LLM_TENSOR_LITETREE_EMBEDDING, "value", 0);
    const int64_t mh   = extent(LLM_TENSOR_LITETREE_WM, "weight", 1);
    const int64_t mlp  = extent(LLM_TENSOR_LITETREE_MLP_0, "weight", 1);

    auto & w = litetree_weights;
    w.value  = load(LLM_TENSOR_LITETREE_EMBEDDING, "value",  {rank, n_vocab}, GGML_TYPE_F16);
    w.parent = load(LLM_TENSOR_LITETREE_EMBEDDING, "parent", {rank, n_vocab}, GGML_TYPE_F16);
    w.wh     = load(LLM_TENSOR_LITETREE_WH,    "weight", {hparams.n_embd, rank});
    w.wm     = load(LLM_TENSOR_LITETREE_WM,    "weight", {rank, mh});
    w.mlp0   = load(LLM_TENSOR_LITETREE_MLP_0, "weight", {feature_count + mh, mlp});
    w.mp     = load(LLM_TENSOR_LITETREE_M,     "weight", {rank, rank});
    w.g      = load(LLM_TENSOR_LITETREE_G,      nullptr, {rank, depth});
    w.gh     = load(LLM_TENSOR_LITETREE_GH,     nullptr, {rank, depth});
    w.mk     = load(LLM_TENSOR_LITETREE_MK_IN, "weight", {top_k, mlp});
    w.b0     = load(LLM_TENSOR_LITETREE_MLP_0, "bias",   {mlp});
    w.mlp2   = load(LLM_TENSOR_LITETREE_MLP_2, "weight", {mlp, top_k + 2});
    w.b2     = load(LLM_TENSOR_LITETREE_MLP_2, "bias",   {top_k + 2});

    auto & cal = litetree_calibration;
    cal.token_bias = load(LLM_TENSOR_LITETREE_EMBEDDING, "bias", {n_vocab});
    cal.rank_bias  = load(LLM_TENSOR_LITETREE_Q, "weight", {2*(top_k + 1), 1});
    cal.offsets    = load(LLM_TENSOR_LITETREE_T,     nullptr, {top_k, slots, depth});
    cal.scale      = load(LLM_TENSOR_LITETREE_LOG_A, nullptr, {depth});
    cal.outside    = load(LLM_TENSOR_LITETREE_BN,    nullptr, {depth});
    cal.same       = load(LLM_TENSOR_LITETREE_EQ,    nullptr, {depth});
    cal.alpha      = load(LLM_TENSOR_LITETREE_ALPHA, nullptr, {depth});
}

bool llama_litetree_set_shortlist(llama_context * draft, int32_t k) {
    if (!draft || k < 0) {
        return false;
    }
    if (k > 0) {
        const auto & model = draft->get_model();
        const auto & hp = model.hparams;
        const uint32_t n_vocab = model.vocab.n_tokens();
        // The anchor row holds one float ID and one log probability per candidate.
        if (llama_model_dflash_variant(&model) != LLAMA_DFLASH_VARIANT_LITETREE ||
                !draft->get_cparams().embeddings_nextn || hp.dflash_block_size < 2 ||
                uint32_t(k) > n_vocab || n_vocab > (1u << 24) ||
                int64_t(k) * 2 * (hp.dflash_block_size - 1) > hp.n_embd) {
            return false;
        }
    }
    draft->set_draft_shortlist(k);
    return true;
}

void llama_model_dflash::graph_litetree::build_shortlist(ggml_tensor * hidden) {
    if (!cparams.draft_shortlist || ubatch.n_seqs_unq != 1 || n_tokens != hparams.dflash_block_size) {
        return;
    }
    const int32_t k = cparams.draft_shortlist;
    ggml_tensor * logits = res->t_logits;
    const int64_t d = hidden->ne[1] - 1;
    const int64_t width = hidden->ne[0];
    const int64_t vocab = logits->ne[0];
    logits = ggml_view_2d(ctx0, logits, vocab, d, logits->nb[1], logits->nb[1]);
    auto gather = [&](ggml_tensor * values, ggml_tensor * ids) {
        auto * by_id = ggml_reshape_3d(ctx0, values, 1, values->ne[0], d);
        return ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, by_id, ids), ids->ne[0], d);
    };

    // Any top-k gives the same cutoff score. Keep all tokens above it, then the lowest token IDs tied at the cutoff.
    auto * top = gather(logits, ggml_top_k(ctx0, logits, k));
    auto * cutoff = gather(top, ggml_top_k(ctx0, ggml_neg(ctx0, top), 1));
    auto * group = ggml_sgn(ctx0, ggml_sub(ctx0, logits, cutoff));
    auto * token_ids = ggml_arange(ctx0, 0, vocab, 1);
    auto * ids = ggml_top_k(ctx0, ggml_sub(ctx0, ggml_scale(ctx0, group, vocab), token_ids), k);

    // Count strictly lower scores among the selected tokens. The position in ID order breaks ties.
    ids = gather(ids, ggml_argsort(ctx0, ggml_cast(ctx0, ids, GGML_TYPE_F32), GGML_SORT_ORDER_ASC));
    auto * values = ggml_reshape_3d(ctx0, gather(logits, ids), 1, k, d);
    auto * pairs = ggml_repeat_4d(ctx0, values, k, k, d, 1);
    auto * lower = ggml_step(ctx0, ggml_sub(ctx0, pairs, ggml_transpose(ctx0, pairs)));
    auto * ranks = ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, lower), k, d);
    auto * keys = ggml_sub(ctx0, ggml_scale(ctx0, ranks, k), ggml_arange(ctx0, 0, k, 1));
    ids = gather(ids, ggml_argsort(ctx0, keys, GGML_SORT_ORDER_DESC));
    auto * selected = gather(logits, ids);
    auto * max_id = ggml_view_2d(ctx0, ids, 1, d, ids->nb[1], 0);
    auto * probs = ggml_reshape_3d(ctx0, ggml_soft_max(ctx0, logits), 1, vocab, d);
    auto * max_p = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, probs, max_id), 1, d);
    auto * max_logit = ggml_view_2d(ctx0, selected, 1, d, selected->nb[1], 0);
    // log p(i) = logit(i) - max(logit) + log p(max). Works even when p(i) underflows.
    auto * lp = ggml_add(ctx0, ggml_sub(ctx0, selected, max_logit), ggml_log(ctx0, max_p));
    auto * info = ggml_concat(ctx0, ggml_cast(ctx0, ids, GGML_TYPE_F32), lp, 0);
    auto * anchor = ggml_pad(ctx0, ggml_reshape_2d(ctx0, info, 2 * k * d, 1), width - 2 * k * d, 0, 0, 0);
    auto * states = ggml_view_2d(ctx0, hidden, width, d, hidden->nb[1], hidden->nb[1]);
    res->t_h_nextn = ggml_concat(ctx0, anchor, states, 1);
    ggml_build_forward_expand(gf, res->t_h_nextn);
    res->t_logits = nullptr;
}

llama_model_dflash::graph_litetree::graph_litetree(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        res->t_h_nextn = build_inject();
        return;
    }
    ggml_tensor * hidden = build_layers(build_inp_tokens());
    build_logits(hidden);
    build_shortlist(hidden);
}

bool llama_litetree_get_calibration(const llama_model * model, float * token_bias, float * rank_bias,
        float * offsets, float * scale, float * outside, float * same, float * alpha) {
    if (llama_model_dflash_variant(model) != LLAMA_DFLASH_VARIANT_LITETREE ||
            !token_bias || !rank_bias || !offsets || !scale || !outside || !same || !alpha) {
        return false;
    }
    const auto & cal = static_cast<const llama_model_dflash *>(model)->litetree_calibration;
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

static ggml_tensor * build_scores(ggml_context * ctx, const llama_model_dflash::litetree_weights_t & w, ggml_tensor * hidden,
        ggml_tensor * candidates, ggml_tensor * parents, ggml_tensor * feature_tensor, ggml_tensor * historical) {
    const int64_t rank = w.value->ne[0];
    const int64_t mh = w.wm->ne[1];
    auto * h = ggml_norm(ctx, ggml_mul_mat(ctx, w.wh, ggml_rms_norm(ctx, hidden, 1e-5f)), 1e-5f);
    auto * hsmall = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w.wm, h), mh, 1, depth);
    auto * features = ggml_concat(ctx, feature_tensor, ggml_repeat_4d(ctx, hsmall, mh, slots, depth, 1), 0);
    auto * first = ggml_mul_mat(ctx, w.mlp0, ggml_reshape_2d(ctx, features, feature_count + mh, rows));
    first = ggml_silu(ctx, ggml_add(ctx, ggml_add(ctx, first, w.b0), ggml_mul_mat(ctx, w.mk, historical)));
    auto * logits = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w.mlp2, first), w.b2), top_k+2, slots, depth);

    auto * pv = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w.parent, parents), rank, slots, depth);
    auto * cv = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w.value, candidates), rank, top_k, depth);
    auto * interaction = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w.mp, h), w.g), rank, 1, depth);
    auto * hquery = ggml_reshape_3d(ctx, ggml_mul(ctx, h, w.gh), rank, 1, depth);
    auto * query = ggml_add(ctx, ggml_mul(ctx, pv, interaction), hquery);
    auto * pairs = ggml_scale(ctx, ggml_mul_mat(ctx, cv, query), 1.0f/std::sqrt(float(rank)));
    return ggml_concat(ctx, pairs, logits, 0);
}

struct llama_litetree_scorer {
    uint32_t vocab_size;
    ggml_context_ptr ctx;
    ggml_backend_sched_ptr sched;
    ggml_backend_t async_backend = nullptr;
    ggml_backend_buffer_ptr staging;
    ggml_cgraph * graph;
    ggml_tensor * hidden, * candidates, * parents, * features, * historical, * result;
};

llama_litetree_scorer * llama_litetree_scorer_init(llama_context * draft) {
    if (!draft || !draft->get_sched() || llama_model_dflash_variant(&draft->get_model()) != LLAMA_DFLASH_VARIANT_LITETREE) {
        return nullptr;
    }
    const auto & model = static_cast<const llama_model_dflash &>(draft->get_model());
    const auto & w = model.litetree_weights;
    if (!w.wh || !w.wh->buffer) {
        return nullptr;
    }

    // Keep the scorer graph allocated independently of the DFlash backbone graph.
    constexpr size_t n_nodes = 128;
    auto state = std::make_unique<llama_litetree_scorer>();
    state->vocab_size = model.vocab.n_tokens();
    state->ctx.reset(ggml_init({n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false), nullptr, true}));
    if (!state->ctx) {
        return nullptr;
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
    state->sched = draft->create_scheduler(n_nodes, false, draft->get_cparams().op_offload);
    if (!state->sched) {
        return nullptr;
    }
    // Upload the proposal inputs directly to the scorer's device.
    const auto device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w.wh->buffer));
    auto * backend = draft->backend_from_dev(device);
    if (backend) {
        for (auto * input : {state->hidden, state->candidates, state->parents, state->features, state->historical}) {
            ggml_backend_sched_set_tensor_backend(state->sched.get(), input, backend);
        }
    }
    if (!ggml_backend_sched_alloc_graph(state->sched.get(), state->graph)) {
        return nullptr;
    }

    // The scorer keeps this allocation for its lifetime. Order transfers and computation on one
    // backend only if the entire graph, including tables and directly transferred tensors, is local.
    if (backend && ggml_backend_sched_get_n_splits(state->sched.get()) == 1 &&
            ggml_backend_sched_get_tensor_backend(state->sched.get(), state->result) == backend) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        const auto buft = ggml_backend_get_default_buffer_type(backend);
        const auto local = [buft](const ggml_tensor * t) {
            const auto buf = t->view_src ? t->view_src->buffer : t->buffer;
            return buf && ggml_backend_buffer_get_type(buf) == buft;
        };
        const auto weights = {w.wh, w.wm, w.mlp0, w.b0, w.mk, w.mlp2, w.b2, w.parent, w.value, w.mp, w.g, w.gh};
        const auto io = {state->hidden, state->candidates, state->parents, state->features, state->historical, state->result};
        if (props.caps.async && props.caps.host_buffer && props.caps.fast_async_host_input &&
                std::all_of(weights.begin(), weights.end(), local) &&
                std::all_of(io.begin(), io.end(), [&](ggml_tensor * t) {
                    return local(t) && ggml_backend_sched_get_tensor_backend(state->sched.get(), t) == backend;
                })) {
            // The caller's small arrays usually live on the stack. Stage them in
            // host memory supplied by this backend so the transfers can queue.
            if (auto * host = ggml_backend_dev_host_buffer_type(device)) {
                size_t bytes = 0;
                for (auto * t : io) {
                    bytes += ggml_nbytes(t);
                }
                state->staging.reset(ggml_backend_buft_alloc_buffer(host, bytes));
                if (state->staging && ggml_backend_buffer_get_type(state->staging.get()) == host &&
                        ggml_backend_buffer_is_host(state->staging.get())) {
                    state->async_backend = backend;
                } else {
                    // The device may have returned ordinary CPU memory instead.
                    state->staging.reset();
                }
            }
        }
    }
    return state.release();
}

void llama_litetree_scorer_free(llama_litetree_scorer * scorer) {
    delete scorer;
}

bool llama_litetree_score(llama_litetree_scorer * scorer, const float * hidden, const llama_token * candidates,
        const llama_token * parents, const float * features, const float * historical, float * result) {
    if (!scorer || !hidden || !candidates || !parents || !features || !historical || !result) {
        return false;
    }
    const auto invalid = [scorer](llama_token token) { return uint32_t(token) >= scorer->vocab_size; };
    if (std::any_of(candidates, candidates + top_k*depth, invalid) || std::any_of(parents, parents + rows, invalid)) {
        return false;
    }
    const auto backend = scorer->async_backend;
    auto * cursor = backend ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(scorer->staging.get())) : nullptr;
    const auto upload = [&](ggml_tensor * t, const void * data) {
        if (backend) {
            std::memcpy(cursor, data, ggml_nbytes(t));
            ggml_backend_tensor_set_async(backend, t, cursor, 0, ggml_nbytes(t));
            cursor += ggml_nbytes(t);
        } else {
            ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        }
    };
    const auto upload_inputs = [&]() {
        upload(scorer->hidden, hidden);
        upload(scorer->candidates, candidates);
        upload(scorer->parents, parents);
        upload(scorer->features, features);
        upload(scorer->historical, historical);
    };
    if (backend) {
        // Keep the staging area alive until the stream is drained on all paths,
        // including allocation failures during graph submission.
        struct stream_guard {
            ggml_backend_t backend;
            ~stream_guard() { ggml_backend_synchronize(backend); }
        };
        {
            const stream_guard guard{backend};
            upload_inputs();
            if (ggml_backend_sched_graph_compute_async(scorer->sched.get(), scorer->graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_tensor_get_async(backend, scorer->result, cursor, 0, ggml_nbytes(scorer->result));
        }
        std::memcpy(result, cursor, ggml_nbytes(scorer->result));
        return true;
    }
    upload_inputs();
    if (ggml_backend_sched_graph_compute(scorer->sched.get(), scorer->graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(scorer->result, result, 0, ggml_nbytes(scorer->result));
    return true;
}
