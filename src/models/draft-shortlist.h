#pragma once

#include "ggml.h"

namespace llama_draft {

inline ggml_tensor * treeflash_draft_rows(ggml_context * ctx, ggml_tensor * logits, ggml_tensor * hidden, int32_t k) {
    const int64_t d = hidden->ne[1] - 1;
    const int64_t width = hidden->ne[0];
    const int64_t vocab = logits->ne[0];
    logits = ggml_view_2d(ctx, logits, vocab, d, logits->nb[1], logits->nb[1]);
    auto gather = [&](ggml_tensor * values, ggml_tensor * ids) {
        auto * by_id = ggml_reshape_3d(ctx, values, 1, values->ne[0], d);
        return ggml_reshape_2d(ctx, ggml_get_rows(ctx, by_id, ids), ids->ne[0], d);
    };

    // Any top-k gives the same cutoff score. Keep all tokens above it, then the lowest token IDs tied at the cutoff.
    auto * top = gather(logits, ggml_top_k(ctx, logits, k));
    auto * cutoff = gather(top, ggml_top_k(ctx, ggml_neg(ctx, top), 1));
    auto * group = ggml_sgn(ctx, ggml_sub(ctx, logits, cutoff));
    auto * token_ids = ggml_arange(ctx, 0, vocab, 1);
    auto * ids = ggml_top_k(ctx, ggml_sub(ctx, ggml_scale(ctx, group, vocab), token_ids), k);

    // Count strictly lower scores among the selected tokens. The position in ID order breaks ties.
    ids = gather(ids, ggml_argsort(ctx, ggml_cast(ctx, ids, GGML_TYPE_F32), GGML_SORT_ORDER_ASC));
    auto * values = ggml_reshape_3d(ctx, gather(logits, ids), 1, k, d);
    auto * pairs = ggml_repeat_4d(ctx, values, k, k, d, 1);
    auto * lower = ggml_step(ctx, ggml_sub(ctx, pairs, ggml_transpose(ctx, pairs)));
    auto * ranks = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, lower), k, d);
    auto * keys = ggml_sub(ctx, ggml_scale(ctx, ranks, k), ggml_arange(ctx, 0, k, 1));
    ids = gather(ids, ggml_argsort(ctx, keys, GGML_SORT_ORDER_DESC));
    auto * selected = gather(logits, ids);
    auto * max_id = ggml_view_2d(ctx, ids, 1, d, ids->nb[1], 0);
    auto * probs = ggml_reshape_3d(ctx, ggml_soft_max(ctx, logits), 1, vocab, d);
    auto * max_p = ggml_reshape_2d(ctx, ggml_get_rows(ctx, probs, max_id), 1, d);
    auto * max_logit = ggml_view_2d(ctx, selected, 1, d, selected->nb[1], 0);
    // log p(i) = logit(i) - max(logit) + log p(max). Works even when p(i) underflows.
    auto * lp = ggml_add(ctx, ggml_sub(ctx, selected, max_logit), ggml_log(ctx, max_p));
    auto * info = ggml_concat(ctx, ggml_cast(ctx, ids, GGML_TYPE_F32), lp, 0);
    auto * anchor = ggml_pad(ctx, ggml_reshape_2d(ctx, info, 2 * k * d, 1), width - 2 * k * d, 0, 0, 0);
    auto * states = ggml_view_2d(ctx, hidden, width, d, hidden->nb[1], hidden->nb[1]);
    return ggml_concat(ctx, anchor, states, 1);
}

} // namespace llama_draft
