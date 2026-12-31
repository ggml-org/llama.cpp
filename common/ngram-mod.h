#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <cstddef>

//
// common_ngram_mod
// ref: https://github.com/ggml-org/llama.cpp/pull/19164
//

// basic n-gram hasher
struct common_ngram_mod {
    using entry_t = int32_t;

    static constexpr entry_t EMPTY = -1;
    static constexpr double f_thold = 0.25;

    common_ngram_mod(uint16_t n, size_t size);

    size_t  idx(const entry_t * tokens) const;
    void    add(const entry_t * tokens);
    entry_t get(const entry_t * tokens) const; // return -1 if not found

    void reset();
    bool reset_if_full();

    size_t get_n()    const;
    size_t get_used() const;

    size_t size()       const;
    size_t size_bytes() const;

private:
    size_t n; // ngram size to hash

    size_t used;

    std::vector<entry_t> entries;
};

// Track generated text only. A quoted object value with an escape can use the shadow table.
struct common_ngram_mod_json {
    void feed(const std::string & piece);
    bool active() const;

private:
    size_t depth = 0;
    bool after_colon = false;
    bool in_string = false;
    bool escape = false;
    bool escaped_value = false;
};
