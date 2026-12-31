#include "ngram-mod.h"

#include <algorithm>

//
// common_ngram_mod
//

common_ngram_mod::common_ngram_mod(uint16_t n, size_t size) : n(n), used(0) {
    entries.resize(size);

    reset();
}

size_t common_ngram_mod::idx(const entry_t * tokens) const {
    size_t res = 0;

    for (size_t i = 0; i < n; ++i) {
        res = res*6364136223846793005ULL + tokens[i];
    }

    res = res % entries.size();

    return res;
}

void common_ngram_mod::add(const entry_t * tokens) {
    const size_t i = idx(tokens);

    if (entries[i] == EMPTY) {
        used++;
    }

    entries[i] = tokens[n];
}

common_ngram_mod::entry_t common_ngram_mod::get(const entry_t * tokens) const {
    const size_t i = idx(tokens);

    return entries[i];
}

void common_ngram_mod::reset() {
    std::fill(entries.begin(), entries.end(), EMPTY);
    used = 0;
}

size_t common_ngram_mod::get_n() const {
    return n;
}

size_t common_ngram_mod::get_used() const {
    return used;
}

size_t common_ngram_mod::size() const {
    return entries.size();
}

size_t common_ngram_mod::size_bytes() const {
    return entries.size() * sizeof(entries[0]);
}

bool common_ngram_mod::reset_if_full() {
    if (used <= entries.size() * f_thold) {
        return false;
    }
    reset();
    return true;
}

void common_ngram_mod_json::feed(const std::string & piece) {
    for (char c : piece) {
        if (in_string) {
            if (escape) {
                escape = false;
                escaped_value = after_colon;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"' || c == '\n' || c == '\r') {
                in_string = false;
                after_colon = false;
                escaped_value = false;
            }
        } else if (c == '{') {
            ++depth;
            after_colon = false;
        } else if (depth > 0) {
            if (c == '"') {
                in_string = true;
            } else if (c == '}') {
                --depth;
                after_colon = false;
            } else if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                after_colon = c == ':';
            }
        }
    }
}

bool common_ngram_mod_json::active() const {
    return escaped_value;
}
