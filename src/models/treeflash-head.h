#pragma once

#include "ggml.h"

#include <cmath>

namespace llama_treeflash {

constexpr int depth = 7, top_k = 20, slots = top_k + 1;
constexpr int rows = depth*slots;
constexpr int feature_count = 2*top_k + 1 + depth + slots + 1 + top_k + 1;

struct weights {
    ggml_tensor * value, * parent, * wh, * wm, * mlp0, * mp, * g, * gh, * mk, * b0, * mlp2, * b2;
};

inline ggml_tensor * build_scores(ggml_context * ctx, const weights & w, ggml_tensor * hidden,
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

} // namespace llama_treeflash
