// Compare the suffix and skip-gram drafters with brute-force search.
#include "common.h"
#include "ngram-map.h"
#include "speculative.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int g_fail = 0;
static int g_printed = 0;

#define CHECK(cond, ...) do { if (!(cond)) { if (g_printed++ < 40) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } ++g_fail; } } while (0)

// Include matches at the live tail here, even when they have no successor.
static int brute_longest(const common_params_speculative_ngram_suffix & cfg,
                         const llama_tokens & tokens, llama_token sampled) {
    const size_t L = tokens.size();
    for (int len = std::min<int>(cfg.size_n, L + 1); len >= (int) cfg.min_len; --len) {
        llama_tokens pat(len);
        for (int i = 0; i < len - 1; ++i) pat[i] = tokens[L - (len - 1) + i];
        pat[len - 1] = sampled;
        for (int j = (int) L - len; j >= 0; --j) {
            bool m = true;
            for (int i = 0; i < len; ++i) if (tokens[j + i] != pat[i]) { m = false; break; }
            if (m) return len; // occurrence exists (end j+len-1 may be L-1 = live tail)
        }
    }
    return 0;
}

// brute force: closest occurrence (rightmost end <= L-2) of the length-len pattern
static int brute_end(const llama_tokens & tokens, llama_token sampled, int len) {
    const size_t L = tokens.size();
    llama_tokens pat(len);
    for (int i = 0; i < len - 1; ++i) pat[i] = tokens[L - (len - 1) + i];
    pat[len - 1] = sampled;
    for (int j = (int) L - len - 1 + 1; j >= 0; --j) {
        if (j + len > (int) L) continue;
        bool m = true;
        for (int i = 0; i < len; ++i) if (tokens[j + i] != pat[i]) { m = false; break; }
        if (m && j + len <= (int) L - 1) return j + len - 1;
    }
    return -1;
}

static void check_case(const common_params_speculative_ngram_suffix & cfg,
                       const llama_tokens & tokens, llama_token sampled) {
    common_suffix_automaton sam;
    sam.ingest(tokens, tokens.size());
    llama_tokens got = common_ngram_suffix_draft(cfg, sam, tokens, sampled);

    const int L = (int) tokens.size();
    int len = brute_longest(cfg, tokens, sampled);
    CHECK(got.size() <= (size_t) cfg.size_m, "draft too long");

    // Skip lengths that match only at the live tail.
    while (len >= (int) cfg.min_len && brute_end(tokens, sampled, len) == -1) {
        --len;
    }

    if (len < (int) cfg.min_len) {
        CHECK(got.empty(), "drafted without a draftable match (L=%d sampled=%d)", L, (int) sampled);
        return;
    }

    const int e_best = brute_end(tokens, sampled, len); // rightmost end <= L-2
    CHECK(!got.empty(), "no draft though a valid occurrence ends at %d", e_best);
    const int n = std::min<int>(cfg.size_m, L - 1 - e_best);
    CHECK((int) got.size() == n, "draft length %zu != %d (L=%d len=%d)", got.size(), n, L, len);
    for (int i = 0; i < n && i < (int) got.size(); ++i) {
        CHECK(got[i] == tokens[e_best + 1 + i], "draft token %d mismatch (L=%d len=%d e=%d)", i, L, len, e_best);
    }
}

static void check_skipgram(const llama_tokens & tokens, llama_token sampled) {
    common_skipgram_map map;
    map.ingest(tokens, tokens.size());
    llama_tokens got = common_ngram_skipgram_draft(map, tokens, sampled);

    const int L = (int) tokens.size();
    int j_found = -1;
    for (int j = L - 4; j >= 0; --j) {
        if (tokens[j] == tokens[L - 1] && tokens[j + 2] == sampled) { j_found = j; break; }
    }
    if (j_found < 0) {
        CHECK(got.empty(), "skipgram drafted without a pair (L=%d)", L);
    } else {
        CHECK(got.size() == 1 && got[0] == tokens[j_found + 3], "skipgram mismatch");
    }
}

// Chunked ingestion must produce the same index as a fresh rebuild.
static void check_incremental(std::mt19937 & rng, const common_params_speculative_ngram_suffix & cfg) {
    (void) cfg;
    std::uniform_int_distribution<int> tok(0, 9);
    std::uniform_int_distribution<int> chunk(1, 3);
    llama_tokens text;
    for (int i = 0; i < 400; ++i) text.push_back(tok(rng));

    common_suffix_automaton sam_inc;
    common_suffix_automaton sam_full;
    size_t built = 0;
    while (built < text.size()) {
        size_t upto = std::min(text.size(), built + (size_t) chunk(rng));
        sam_inc.ingest(text, upto);
        sam_full.reset();
        sam_full.ingest(text, upto);
        CHECK(sam_inc.states.size() == sam_full.states.size(), "incremental state count diverged");
        for (size_t s = 0; s < sam_inc.states.size() && s < sam_full.states.size(); ++s) {
            CHECK(sam_inc.states[s].last_pos == sam_full.states[s].last_pos &&
                  sam_inc.states[s].prev_pos == sam_full.states[s].prev_pos &&
                  sam_inc.states[s].len == sam_full.states[s].len &&
                  sam_inc.states[s].link == sam_full.states[s].link,
                  "incremental state %zu diverged at upto %zu", s, upto);
        }
        built = upto;
    }
}

// Simulate successive verification rounds with partial acceptance.
static void check_rounds(std::mt19937 & rng, const common_params_speculative_ngram_suffix & cfg) {
    std::uniform_int_distribution<int> tok(0, 12);
    llama_tokens prompt;
    for (int i = 0; i < 200; ++i) prompt.push_back(tok(rng));

    common_suffix_automaton sam;
    sam.reset();
    sam.ingest(prompt, prompt.size());

    llama_tokens text = prompt;
    size_t added = 0;
    for (int round = 0; round < 300; ++round) {
        llama_token sampled = tok(rng);
        llama_tokens got = common_ngram_suffix_draft(cfg, sam, text, sampled);
        // reference: fresh automaton over the same content
        common_suffix_automaton ref;
        ref.ingest(text, text.size());
        llama_tokens want = common_ngram_suffix_draft(cfg, ref, text, sampled);
        CHECK(got == want, "round %d draft diverged from fresh rebuild", round);

        // verify: accept k of the drafted tokens, then the sampled one
        size_t k = got.empty() ? 0 : (size_t) std::uniform_int_distribution<int>(0, (int) got.size())(rng);
        for (size_t i = 0; i < k; ++i) text.push_back(got[i]);
        text.push_back(sampled); // becomes the last history token of the next round
        added += k + 1;
    }
    CHECK(text.size() == prompt.size() + added, "text growth accounting");
    CHECK(sam.states.size() <= 2 * text.size() + 2, "automaton state blow-up");
}

static void check_tree() {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_TREE };
    common_speculative_ptr spec(common_speculative_init(params, 1));
    const llama_tokens prompt = { 1, 2, 3, 1, 4, 5, 1, 2, 3 };
    common_speculative_begin(spec.get(), 0, prompt);

    llama_tokens draft, hedge;
    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp.drafting = true;
    dp.id_last = 1;
    dp.prompt = &prompt;
    dp.result = &draft;
    dp.result_hedge = &hedge;
    common_speculative_draft(spec.get());
    CHECK(draft == llama_tokens{2} && hedge == llama_tokens{4}, "expected two distinct continuations in frequency order");

    // Without a spare sequence, continue the most frequent branch instead.
    draft.clear();
    dp.drafting = true;
    dp.result_hedge = nullptr;
    common_speculative_draft(spec.get());
    CHECK(draft == llama_tokens({2, 3}), "expected a linear draft without a sibling");
}

int main(int argc, char ** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 300;
    std::mt19937 rng(610719);

    common_params_speculative_ngram_suffix cfg;
    cfg.size_n = 8; cfg.size_m = 2; cfg.min_len = 2;

    // random histories over small and large alphabets
    for (int it = 0; it < iters; ++it) {
        for (int alpha : {2, 3, 5, 26, 128}) {
            std::uniform_int_distribution<int> tok(0, alpha - 1);
            std::uniform_int_distribution<int> unseen(alpha, alpha + 40);
            size_t L = std::uniform_int_distribution<size_t>(2, 300)(rng);
            llama_tokens text;
            for (size_t i = 0; i < L; ++i) text.push_back(tok(rng));
            llama_token sampled = (it % 3 == 0) ? unseen(rng) : tok(rng);
            check_case(cfg, text, sampled);
            check_skipgram(text, sampled);
        }
    }
    printf("random cases done, fails so far: %d\n", g_fail);

    // adversarial shapes
    {
        llama_tokens same(300, 7);                       // all identical
        llama_tokens period; for (int i = 0; i < 300; ++i) period.push_back(i % 3); // periodic
        llama_tokens fib{1, 1}; for (int i = 2; i < 300; ++i) fib.push_back((fib[i-1] + fib[i-2]) % 1000); // bounded growth
        llama_tokens nest; for (int i = 0; i < 150; ++i) { nest.push_back(i); nest.push_back(i); } // nested pairs
        llama_tokens warehouse;                          // structured like the bench prompts
        for (int i = 0; i < 60; ++i) { warehouse.push_back(100 + i); warehouse.push_back(10 + (i * 7) % 90); warehouse.push_back(200 + i); }
        for (const auto & t : {same, period, fib, nest, warehouse}) {
            for (int rep = 0; rep < 50; ++rep) {
                std::uniform_int_distribution<int> any(0, 260);
                check_case(cfg, t, any(rng));
                check_skipgram(t, any(rng));
            }
        }
    }
    printf("adversarial cases done, fails so far: %d\n", g_fail);

    // config sweep
    for (int n : {1, 2, 4, 8}) for (int m : {1, 2, 4}) for (int mn : {1, 2}) {
        common_params_speculative_ngram_suffix c2{(uint16_t) n, (uint16_t) m, (uint16_t) mn};
        std::uniform_int_distribution<int> tok(0, 4);
        for (int rep = 0; rep < 200; ++rep) {
            size_t L = std::uniform_int_distribution<size_t>(2, 120)(rng);
            llama_tokens text;
            for (size_t i = 0; i < L; ++i) text.push_back(tok(rng));
            check_case(c2, text, tok(rng));
        }
    }
    printf("config sweep done, fails so far: %d\n", g_fail);

    check_incremental(rng, cfg);
    printf("incremental ingest done, fails so far: %d\n", g_fail);

    check_rounds(rng, cfg);
    printf("round loop done, fails so far: %d\n", g_fail);

    check_tree();

    if (g_fail) { printf("RESULT: FAIL (%d)\n", g_fail); return 1; }
    printf("RESULT: OK\n");
    return 0;
}
