// tests the drafts of common_ngram_suffix against a brute-force search, at every position of random token streams

#include "ngram-suffix.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using tokens = std::vector<llama_token>;

// T = hist + [id_last], n = |T|. for each k, longest first: the largest e <= n-2 such that T[n-k..n) occurred ending at e,
// then draft[i] = T[e + 1 + i % (n - 1 - e)]; else the largest such e in shared, then the tokens after e up to a separator
static int32_t draft_ref(int32_t n_min_match, const tokens & hist, llama_token id_last, int32_t n_draft, tokens & out, const tokens & shared = {}) {
    std::vector<int32_t> ks;
    for (const int32_t k : { 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2 }) {
        if (k > n_min_match) {
            ks.push_back(k);
        }
    }
    ks.push_back(n_min_match);

    tokens t = hist;
    t.push_back(id_last);
    const int32_t n = (int32_t) t.size();

    out.clear();
    for (const int32_t k : ks) {
        auto ends_at = [&](const tokens & src, int32_t e) {
            for (int32_t i = 0; i < k; ++i) {
                if (src[e - i] != t[n - 1 - i]) {
                    return false;
                }
            }
            return true;
        };
        for (int32_t e = n - 2; e >= k - 1; --e) {
            if (!ends_at(t, e)) {
                continue;
            }
            const int32_t period = n - 1 - e;
            for (int32_t i = 0; i < n_draft; ++i) {
                out.push_back(t[e + 1 + i % period]);
            }
            return k;
        }
        if (n < k) {
            continue;
        }
        for (int32_t e = (int32_t) shared.size() - 1; e >= k - 1; --e) {
            if (!ends_at(shared, e)) {
                continue;
            }
            for (int32_t i = e + 1; i < (int32_t) shared.size() && shared[i] != LLAMA_TOKEN_NULL && (int32_t) out.size() < n_draft; ++i) {
                out.push_back(shared[i]);
            }
            if (!out.empty()) {
                return k;
            }
            break; // only the most recent occurrence is indexed
        }
    }

    return 0;
}

static void test_random(uint32_t seed, int32_t n_min_match, int32_t n_draft) {
    // random tokens, copies of earlier spans and short loops
    std::mt19937 rng(seed);
    tokens all;
    while (all.size() < 3000) {
        const int32_t mode = rng() % 4;
        if (mode == 0 || all.size() < 64) {
            const int32_t len = 1 + rng() % 40;
            for (int32_t i = 0; i < len; ++i) {
                all.push_back(rng() % 50);
            }
        } else if (mode == 1 || mode == 2) {
            const int32_t len = 8 + rng() % 120;
            const int32_t src = rng() % (all.size() - 1);
            for (int32_t i = 0; i < len && src + i < (int32_t) all.size(); ++i) {
                all.push_back(all[src + i]);
            }
        } else {
            const int32_t period = 1 + rng() % 9;
            const int32_t len    = 10 + rng() % 60;
            const size_t  base   = all.size();
            for (int32_t i = 0; i < period; ++i) {
                all.push_back(rng() % 50);
            }
            for (int32_t i = period; i < len; ++i) {
                all.push_back(all[base + i % period]);
            }
        }
    }

    // one token at a time as in generation, and in chunks
    common_ngram_suffix idx_inc(n_min_match);
    common_ngram_suffix idx_chunk(n_min_match);

    tokens hist;
    tokens out;
    tokens out_chunk;
    tokens out_ref;
    int32_t n_hits = 0;
    for (size_t p = 1; p < all.size(); ++p) {
        hist.assign(all.begin(), all.begin() + p - 1);
        idx_inc.sync(hist, false);
        if (p % 37 == 0) {
            idx_chunk.sync(hist);
        }

        const int32_t k = idx_inc.draft(all[p - 1], n_draft, out);
        assert(k == draft_ref(n_min_match, hist, all[p - 1], n_draft, out_ref));
        assert(out == out_ref);
        n_hits += k > 0;

        if (p % 37 == 0) {
            assert(idx_chunk.draft(all[p - 1], n_draft, out_chunk) == k);
            assert(out_chunk == out);
        }
    }
    assert(n_hits > 0);

    // a history edited in the middle is indexed again
    tokens edited = hist;
    edited[edited.size()/2] = 49 - edited[edited.size()/2];
    idx_inc.sync(edited);
    assert(idx_inc.tokens() == edited);
    assert(idx_inc.draft(all.back(), n_draft, out) == draft_ref(n_min_match, edited, all.back(), n_draft, out_ref));
    assert(out == out_ref);

    // a shorter history (context shift) is indexed again, also with the check of the end only
    const tokens shifted(edited.begin() + 100, edited.end());
    idx_inc.sync(shifted, false);
    assert(idx_inc.tokens() == shifted);

    // another conversation, the first one with every 97th token changed: drafts also copy from the first one, shared
    common_ngram_suffix shared(n_min_match);
    tokens shared_ref;
    for (const llama_token t : all) {
        shared.push_back(t);
        shared_ref.push_back(t);
    }
    shared.push_back(LLAMA_TOKEN_NULL);
    shared_ref.push_back(LLAMA_TOKEN_NULL);

    tokens other = all;
    for (size_t i = 0; i < other.size(); i += 97) {
        other[i] = 49 - other[i];
    }

    common_ngram_suffix idx_other(n_min_match);
    int32_t n_from_shared = 0;
    for (size_t p = 1; p < other.size(); ++p) {
        hist.assign(other.begin(), other.begin() + p - 1);
        idx_other.sync(hist, false);

        const int32_t k = idx_other.draft(other[p - 1], n_draft, out, &shared);
        assert(k == draft_ref(n_min_match, hist, other[p - 1], n_draft, out_ref, shared_ref));
        assert(out == out_ref);
        n_from_shared += k > 0 && idx_other.draft(other[p - 1], n_draft, out_chunk) == 0;
    }
    assert(n_from_shared > 0);

    printf("  seed %u, min match %d, n_draft %d: %d drafts, %d from the shared history\n", seed, n_min_match, n_draft, n_hits, n_from_shared);
}

int main() {
    test_random(1, 16, 32); // default
    test_random(2,  4,  7); // short matches: many hits and loops
    test_random(3, 20, 16); // min match between two of the fixed lengths

    printf("OK\n");

    return 0;
}
