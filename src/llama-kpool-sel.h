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

// LLAMA_KPOOL_OWN_SEQ=1: score only the pools of the ubatch's own sequences (default off)
inline bool llama_kpool_own_seq_env() {
    const char * e = getenv("LLAMA_KPOOL_OWN_SEQ");
    return e != nullptr && atoi(e) != 0;
}
