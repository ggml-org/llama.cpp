#pragma once

#include <cstdint>
#include <vector>
#include <cstddef>

//
// common_ngram_mod
// ref: https://github.com/ggml-org/llama.cpp/pull/19164
//

// fixed-size n-gram table with a 32-bit hash tag per slot (~2^-32 tag collision per occupied slot, full key is not stored)
struct common_ngram_mod {
    using entry_t = int32_t;

    static constexpr entry_t EMPTY = -1;

    common_ngram_mod(uint16_t n, size_t size);

    size_t  idx(const entry_t * tokens) const;
    void    add(const entry_t * tokens);
    entry_t get(const entry_t * tokens) const; // return EMPTY if slot is empty or tag does not match

    void reset();

    size_t get_n()    const;
    size_t get_used() const;

    size_t size()       const;
    size_t size_bytes() const;

private:
    struct slot {
        uint32_t check; // upper 32 bits of the mixed 64-bit n-gram hash
        entry_t  token;
    };

    uint64_t hash(const entry_t * tokens) const;

    size_t n; // ngram size to hash

    size_t used;

    std::vector<slot> entries;
};
