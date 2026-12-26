#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

//
// common_ngram_suffix
//

// hashed suffix index over a token history (prompt + generated tokens)
//
// for each match length k (64, 48, 32, 24, 16, ... down to n_min_match) a hash table maps every k-gram of the history
// to the end of its most recent occurrence. a draft after history + [id_last] takes the longest k whose suffix occurred
// before and copies what followed it. when the copy reaches the current position, it repeats with the period of the match
struct common_ngram_suffix {
    explicit common_ngram_suffix(int32_t n_min_match = 16);

    void reset();

    // full == false: compare only the end of the history that the next draft reads (for tokens that only grew)
    bool is_prefix_of(const std::vector<llama_token> & tokens, bool full = true) const;

    // append the new tokens if the history is a prefix of tokens, else index all of them again
    void sync(const std::vector<llama_token> & tokens, bool full = true);

    void push_back(llama_token t);

    // the draft of n_draft tokens after history + [id_last]
    // shared: other histories separated by LLAMA_TOKEN_NULL, same n_min_match; at each match length it is searched after this history
    // returns the length of the match, 0 if there is no draft (out is cleared); from_shared: the draft is a copy from shared
    int32_t draft(llama_token id_last, int32_t n_draft, std::vector<llama_token> & out, const common_ngram_suffix * shared = nullptr, bool * from_shared = nullptr) const;

    size_t size() const { return hist.size(); }

    const std::vector<llama_token> & tokens() const { return hist; }

private:
    // open addressing with linear probing: key = mixed hash of a k-gram (never 0), val = index of its last token
    struct table {
        std::vector<uint64_t> keys;
        std::vector<int32_t>  vals;
        size_t n_used = 0;

        void    clear(size_t cap);
        void    insert(uint64_t key, int32_t val);
        int32_t find(uint64_t key) const; // -1 if not found
    };

    std::vector<int32_t>  ks;   // match lengths, descending
    std::vector<uint64_t> pw;   // BASE^k for each k
    std::vector<table>    tbls; // one per k

    std::vector<llama_token> hist;
    std::vector<uint64_t>    h; // h[i] = polynomial hash of hist[0..i)

    static uint64_t mix(uint64_t x);
};
