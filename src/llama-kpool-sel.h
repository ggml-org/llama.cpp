#pragma once

// Which sequences' k-pools the QSA / k-pool block scorer sees for one ubatch, and how many pool slots the graph gets.
// Pure, so test-server-component can check it without a model.
//
// The scorer (ggml_lightning_indexer, then ggml_top_k) runs over every entry of the pool list for every token of the
// ubatch. Without the switch the list holds the pools of every sequence in the cache, and set_input_kpool masks the
// pools of the other sequences with -inf, so a prompt ubatch scores and ranks n_tokens x (all pools of all slots):
// the cost grows with the tokens other slots hold (B70-R44 / R46, B70-C36).
//
// LLAMA_KPOOL_OWN_SEQ=1 keeps only the pools of the sequences that have a token in the ubatch. A dropped pool has
// score -inf for every token of the ubatch (fill_mask keeps only the token's own sequence), so it can only be picked
// by top_k as a dead slot. The slot count is padded so that min(n_pool, top_k/kpool), the number of pools the graph
// selects, is the same as without the switch: the selected set of live pools is unchanged.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "ggml.h"

// The last padded pool is always unused.
inline uint32_t llama_kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

struct llama_kpool_sel_plan {
    uint32_t n_real = 0; // pools in the list (before padding)
    uint32_t n_pool = 0; // graph size of the list, llama_kpool_pad of the full list without the switch
};

// n_pools[s]: pools of sequence s in the layout; in_sel[s]: s has a token in the ubatch (only read when own_seq)
// n_top_cap: top_k / kpool, the cap on pools selected per token (0 = unknown, then the list is not restricted)
inline llama_kpool_sel_plan llama_kpool_sel_make(const uint32_t * n_pools, const uint8_t * in_sel, int n_seq,
                                                 bool own_seq, uint32_t n_top_cap) {
    llama_kpool_sel_plan res;

    uint32_t n_all = 0;
    uint32_t n_own = 0;
    for (int s = 0; s < n_seq; ++s) {
        n_all += n_pools[s];
        n_own += in_sel[s] ? n_pools[s] : 0;
    }

    if (!own_seq || n_top_cap == 0) {
        res.n_real = n_all;
        res.n_pool = llama_kpool_pad(n_all);
        return res;
    }

    // never larger than the full list, and never so small that min(n_pool, n_top_cap) changes
    res.n_real = n_own;
    res.n_pool = std::max(llama_kpool_pad(n_own), std::min(llama_kpool_pad(n_all), llama_kpool_pad(n_top_cap)));

    return res;
}

// LLAMA_KPOOL_OWN_SEQ (default off, 0): 1 = score only the pools of the ubatch's own sequences;
// 2 = as 1, and a ubatch holding several sequences scores each token only against its own sequence (B70-C38)
inline int llama_kpool_own_seq_mode() {
    const char * e = getenv("LLAMA_KPOOL_OWN_SEQ");
    const int v = e != nullptr ? atoi(e) : 0;
    return v <= 0 ? 0 : (v >= 2 ? 2 : 1);
}

inline bool llama_kpool_own_seq_env() {
    return llama_kpool_own_seq_mode() != 0;
}

//
// Per-sequence segments (LLAMA_KPOOL_OWN_SEQ=2, B70-C38)
//
// With mode 1 a ubatch that holds tokens of several sequences (a shared verify step of three conversations, or two
// prompts' chunks in one ubatch) still has ONE list with the pools of all of them, and every token is scored against
// the whole list, the other sequences' pools masked with -inf. In a non-unified cache split_equal puts each sequence's
// tokens in one contiguous group of n_tokens/n_seg rows (stream-major, the layout the attention already uses), so the
// list can be laid out as n_seg segments of n_row slots, segment g holding group g's sequence's pools (padded with
// unused slots), and the scorer runs as ggml_lightning_indexer over [n_row, n_tokens/n_seg, 1, n_seg] (its stream
// dimension): token i of group g reads only segment g. top_k then runs per token over n_row slots and returns
// segment-local indices, which the selection maps back through segment g of the pool_idxs list.
//
// n_row is the largest per-sequence padded size, never below min(pad(all pools of the cache), pad(top cap)), so
// min(n_row, cap) = min(release list size, cap): the number of pools selected per token is unchanged.

struct llama_kpool_seg_plan {
    uint32_t n_seg  = 1; // segments; 1 = one list (mode 1 or the release)
    uint32_t n_row  = 0; // slots per segment (= n_pool when n_seg == 1)
    uint32_t n_pool = 0; // graph size of the pool list, n_seg*n_row
    bool     by_cost = false; // eligible, but one list was cheaper
};

// n_pools[s]: pools of sequence s in the layout (all sequences of the cache); in_sel[s]: s has a token in the ubatch
// n_seg_ub: sequences in the ubatch when the ubatch is segmentable (one sequence per contiguous group of equal size),
// else 0; n_tokens: tokens in the ubatch
inline llama_kpool_seg_plan llama_kpool_seg_make(const uint32_t * n_pools, const uint8_t * in_sel, int n_seq,
                                                 uint32_t n_top_cap, uint32_t n_seg_ub, uint32_t n_tokens) {
    llama_kpool_seg_plan res;

    const auto flat = llama_kpool_sel_make(n_pools, in_sel, n_seq, true, n_top_cap);
    res.n_row  = flat.n_pool;
    res.n_pool = flat.n_pool;

    if (n_seg_ub < 2 || n_top_cap == 0 || n_tokens % n_seg_ub != 0) {
        return res;
    }

    uint32_t n_row = 0;
    uint32_t n_in  = 0;
    std::vector<uint8_t> one(n_seq, 0);
    for (int s = 0; s < n_seq; ++s) {
        if (!in_sel[s]) {
            continue;
        }
        ++n_in;
        one[s] = 1;
        n_row = std::max(n_row, llama_kpool_sel_make(n_pools, one.data(), n_seq, true, n_top_cap).n_pool);
        one[s] = 0;
    }
    if (n_in != n_seg_ub) {
        return res;
    }

    // scorer rows (each re-reads a pooled key per token) plus the gather of the list (one row per slot, x2 weight)
    const uint64_t cost_flat = (uint64_t) n_tokens*flat.n_pool + 2ull*flat.n_pool;
    const uint64_t cost_seg  = (uint64_t) n_tokens*n_row       + 2ull*n_seg_ub*n_row;
    if (cost_seg >= cost_flat) {
        res.by_cost = true;
        return res;
    }

    res.n_seg  = n_seg_ub;
    res.n_row  = n_row;
    res.n_pool = n_seg_ub*n_row;

    return res;
}

// The scorer over the list: q [d, h, n_tokens], pooled [d, 1, n_pool], weights [h, n_tokens], mask F16
// [n_pool/n_seg, n_tokens] -> score [n_pool/n_seg, n_tokens]. n_seg == 1 builds exactly the release op.
inline ggml_tensor * llama_kpool_build_score(ggml_context * ctx, ggml_tensor * q, ggml_tensor * pooled,
                                             ggml_tensor * weights, ggml_tensor * mask, int64_t n_seg) {
    if (n_seg <= 1) {
        return ggml_lightning_indexer(ctx, q, pooled, weights, mask);
    }
    const int64_t n_tokens = q->ne[2];
    const int64_t n_tok_s  = n_tokens/n_seg;
    const int64_t n_row    = pooled->ne[2]/n_seg;
    GGML_ASSERT(n_tok_s*n_seg == n_tokens && n_row*n_seg == pooled->ne[2]);
    GGML_ASSERT(mask->ne[0] == n_row && mask->ne[1] == n_tokens);

    q       = ggml_reshape_4d(ctx, q,       q->ne[0],      q->ne[1], n_tok_s, n_seg);
    pooled  = ggml_reshape_4d(ctx, pooled,  pooled->ne[0], 1,        n_row,   n_seg);
    weights = ggml_reshape_4d(ctx, weights, weights->ne[0], n_tok_s, 1,       n_seg);
    mask    = ggml_reshape_4d(ctx, mask,    n_row,          n_tok_s, 1,       n_seg);

    ggml_tensor * score = ggml_lightning_indexer(ctx, q, pooled, weights, mask); // [n_row, n_tok_s, 1, n_seg]
    return ggml_reshape_2d(ctx, score, n_row, n_tokens);
}

// The member cells of each pick: pool_idxs I32 [kpool, n_pool], top_k I32 [n_top, n_tokens] with segment-local
// picks -> I32 [kpool*n_top, n_tokens]. n_seg == 1 builds exactly the release ops.
inline ggml_tensor * llama_kpool_build_sel_idx(ggml_context * ctx, ggml_tensor * pool_idxs, ggml_tensor * top_k, int64_t n_seg) {
    const int64_t kpool    = pool_idxs->ne[0];
    const int64_t n_top    = top_k->ne[0];
    const int64_t n_tokens = top_k->ne[1];
    if (n_seg <= 1) {
        ggml_tensor * sel_idx = ggml_get_rows(ctx, pool_idxs, ggml_reshape_1d(ctx, top_k, n_top*n_tokens)); // [kpool, n_top*n_tokens]
        return ggml_reshape_2d(ctx, sel_idx, kpool*n_top, n_tokens);
    }
    const int64_t n_row   = pool_idxs->ne[1]/n_seg;
    const int64_t n_tok_s = n_tokens/n_seg;
    // segment g's picks index segment g's block of pool_idxs: a batched get_rows
    ggml_tensor * blocks  = ggml_reshape_3d(ctx, pool_idxs, kpool, n_row, n_seg);
    ggml_tensor * picks   = ggml_reshape_2d(ctx, top_k, n_top*n_tok_s, n_seg);
    ggml_tensor * sel_idx = ggml_get_rows(ctx, blocks, picks); // [kpool, n_top*n_tok_s, n_seg]
    return ggml_reshape_2d(ctx, sel_idx, kpool*n_top, n_tokens);
}

// The fused selection mask (ggml_top_k_mask) per segment: its blocks table has no batch dimension, so each segment
// gets its own call on views (the segment's picks, scores, block rows and tail rows), joined along the tokens.
// keep [n_kv], top_k [n_top, n_tokens], score [n_row, n_tokens], pool_idxs [kpool, n_pool], tail [kpool-1, n_tokens]
inline ggml_tensor * llama_kpool_build_top_k_mask(ggml_context * ctx, ggml_tensor * keep, ggml_tensor * top_k,
                                                  ggml_tensor * score, ggml_tensor * pool_idxs, ggml_tensor * tail,
                                                  int64_t n_seg) {
    if (n_seg <= 1) {
        return ggml_top_k_mask(ctx, keep, top_k, score, pool_idxs, tail);
    }
    const int64_t n_tokens = top_k->ne[1];
    const int64_t n_tok_s  = n_tokens/n_seg;
    const int64_t n_row    = score->ne[0];
    GGML_ASSERT(pool_idxs->ne[1] == n_row*n_seg);

    ggml_tensor * res = nullptr;
    for (int64_t g = 0; g < n_seg; ++g) {
        ggml_tensor * tk = ggml_view_2d(ctx, top_k, top_k->ne[0], n_tok_s, top_k->nb[1], g*n_tok_s*top_k->nb[1]);
        ggml_tensor * sc = ggml_view_2d(ctx, score, n_row,        n_tok_s, score->nb[1], g*n_tok_s*score->nb[1]);
        ggml_tensor * bl = ggml_view_2d(ctx, pool_idxs, pool_idxs->ne[0], n_row, pool_idxs->nb[1], g*n_row*pool_idxs->nb[1]);
        ggml_tensor * tl = ggml_view_2d(ctx, tail, tail->ne[0],   n_tok_s, tail->nb[1],  g*n_tok_s*tail->nb[1]);
        ggml_tensor * sg = ggml_top_k_mask(ctx, keep, tk, sc, bl, tl); // [n_kv, n_tok_s]
        res = res ? ggml_concat(ctx, res, sg, 1) : sg;
    }
    return res;
}
