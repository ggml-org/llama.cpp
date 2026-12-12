#include "ngram-suffix.h"

#include <algorithm>

// odd multiplier of the polynomial hash (mod 2^64); a table hit is compared token by token before it is used
static constexpr uint64_t NGRAM_SUFFIX_BASE = 0x9e3779b97f4a7c15ULL;

// the match lengths, descending; n_min_match and the larger ones are indexed
static constexpr int32_t NGRAM_SUFFIX_KS[] = { 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2 };

uint64_t common_ngram_suffix::mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x == 0 ? 1 : x;
}

void common_ngram_suffix::table::clear(size_t cap) {
    keys.assign(cap, 0);
    vals.assign(cap, -1);
    n_used = 0;
}

void common_ngram_suffix::table::insert(uint64_t key, int32_t val) {
    // keep the load factor <= 0.5
    if (2*(n_used + 1) > keys.size()) {
        std::vector<uint64_t> keys_old = std::move(keys);
        std::vector<int32_t>  vals_old = std::move(vals);
        clear(std::max<size_t>(1024, 2*keys_old.size()));
        for (size_t i = 0; i < keys_old.size(); ++i) {
            if (keys_old[i] != 0) {
                insert(keys_old[i], vals_old[i]);
            }
        }
    }

    const size_t mask = keys.size() - 1;
    for (size_t i = key & mask; ; i = (i + 1) & mask) {
        if (keys[i] == 0) {
            keys[i] = key;
            vals[i] = val;
            n_used++;
            return;
        }
        if (keys[i] == key) {
            vals[i] = val; // the most recent occurrence
            return;
        }
    }
}

int32_t common_ngram_suffix::table::find(uint64_t key) const {
    if (keys.empty()) {
        return -1;
    }
    const size_t mask = keys.size() - 1;
    for (size_t i = key & mask; ; i = (i + 1) & mask) {
        if (keys[i] == 0) {
            return -1;
        }
        if (keys[i] == key) {
            return vals[i];
        }
    }
}

common_ngram_suffix::common_ngram_suffix(int32_t n_min_match) {
    n_min_match = std::max(n_min_match, 1);

    for (const int32_t k : NGRAM_SUFFIX_KS) {
        if (k > n_min_match) {
            ks.push_back(k);
        }
    }
    ks.push_back(n_min_match);

    for (const int32_t k : ks) {
        uint64_t p = 1;
        for (int32_t i = 0; i < k; ++i) {
            p *= NGRAM_SUFFIX_BASE;
        }
        pw.push_back(p);
    }

    tbls.resize(ks.size());

    reset();
}

void common_ngram_suffix::reset() {
    hist.clear();
    h.assign(1, 0);
    for (auto & t : tbls) {
        t.clear(1024);
    }
}

void common_ngram_suffix::push_back(llama_token t) {
    hist.push_back(t);
    h.push_back(h.back()*NGRAM_SUFFIX_BASE + (uint64_t) (uint32_t) t + 1);

    // the k-grams that end at the new token
    const int32_t n = (int32_t) hist.size();
    for (size_t j = 0; j < ks.size(); ++j) {
        const int32_t k = ks[j];
        if (n < k) {
            continue;
        }
        tbls[j].insert(mix(h[n] - h[n - k]*pw[j]), n - 1);
    }
}

bool common_ngram_suffix::is_prefix_of(const std::vector<llama_token> & tokens, bool full) const {
    const size_t n  = hist.size();
    const size_t i0 = full ? 0 : n - std::min<size_t>(n, ks[0]);

    return n <= tokens.size() && std::equal(hist.begin() + i0, hist.end(), tokens.begin() + i0);
}

void common_ngram_suffix::sync(const std::vector<llama_token> & tokens, bool full) {
    if (!is_prefix_of(tokens, full)) {
        reset();
    }

    // a new history: size the tables for it at once, with room to grow
    if (hist.empty() && tokens.size() > 1024) {
        size_t cap = 1024;
        while (cap < 2*(tokens.size() + 8192)) {
            cap *= 2;
        }
        for (auto & t : tbls) {
            t.clear(cap);
        }
        hist.reserve(tokens.size() + 8192);
        h.reserve(tokens.size() + 8193);
    }

    for (size_t i = hist.size(); i < tokens.size(); ++i) {
        push_back(tokens[i]);
    }
}

int32_t common_ngram_suffix::draft(llama_token id_last, int32_t n_draft, std::vector<llama_token> & out, const common_ngram_suffix * shared, bool * from_shared) const {
    out.clear();
    if (from_shared) {
        *from_shared = false;
    }

    if (n_draft <= 0) {
        return 0;
    }

    // T = hist + [id_last] has n tokens; its suffix of k tokens is looked up among the k-grams of hist, then of shared
    const int32_t n = (int32_t) hist.size() + 1;

    auto tok = [&](int32_t i) { return i == n - 1 ? id_last : hist[i]; };

    // a hash collision is a miss at this length
    auto same = [&](const std::vector<llama_token> & src, int32_t e, int32_t k) {
        for (int32_t i = 0; i < k; ++i) {
            if (src[e - i] != tok(n - 1 - i)) {
                return false;
            }
        }
        return true;
    };

    const uint64_t h_n = h.back()*NGRAM_SUFFIX_BASE + (uint64_t) (uint32_t) id_last + 1;

    for (size_t j = 0; j < ks.size(); ++j) {
        const int32_t k = ks[j];
        if (n < k) {
            continue;
        }

        const uint64_t key = mix(h_n - h[n - k]*pw[j]);

        const int32_t e = n - 1 >= k ? tbls[j].find(key) : -1;
        if (e >= 0 && same(hist, e, k)) {
            const int32_t period = n - 1 - e;
            out.resize(n_draft);
            for (int32_t i = 0; i < n_draft; ++i) {
                out[i] = tok(e + 1 + i % period);
            }
            return k;
        }

        // the copy from another history stops at its end
        const int32_t es = shared ? shared->tbls[j].find(key) : -1;
        if (es >= 0 && same(shared->hist, es, k)) {
            const auto & src = shared->hist;
            for (int32_t i = es + 1; i < (int32_t) src.size() && src[i] != LLAMA_TOKEN_NULL && (int32_t) out.size() < n_draft; ++i) {
                out.push_back(src[i]);
            }
            if (!out.empty()) {
                if (from_shared) {
                    *from_shared = true;
                }
                return k;
            }
        }
    }

    return 0;
}
