#include "ngram-mod.h"

#include <algorithm>

//
// common_ngram_mod
//

common_ngram_mod::common_ngram_mod(uint16_t n, size_t size) : n(n), used(0) {
    entries.resize(size);

    reset();
}

uint64_t common_ngram_mod::hash(const entry_t * tokens) const {
    uint64_t res = 0;

    for (size_t i = 0; i < n; ++i) {
        res = res*6364136223846793005ULL + (uint32_t) tokens[i];
    }

    // mix all tokens (including tokens[n - 1]) into both the slot index and the upper 32-bit check tag
    res ^= res >> 30;
    res *= 0xbf58476d1ce4e5b9ULL;
    res ^= res >> 27;
    res *= 0x94d049bb133111ebULL;
    res ^= res >> 31;

    return res;
}

size_t common_ngram_mod::idx(const entry_t * tokens) const {
    return hash(tokens) % entries.size();
}

void common_ngram_mod::add(const entry_t * tokens) {
    const uint64_t h = hash(tokens);

    slot & s = entries[h % entries.size()];

    if (s.token == EMPTY) {
        used++;
    }

    s.check = (uint32_t) (h >> 32);
    s.token = tokens[n];
}

common_ngram_mod::entry_t common_ngram_mod::get(const entry_t * tokens) const {
    const uint64_t h = hash(tokens);

    const slot & s = entries[h % entries.size()];

    // 32-bit tag check, not full key equality: another n-gram with the same index and tag still matches (~2^-32)
    if (s.check != (uint32_t) (h >> 32)) {
        return EMPTY;
    }

    return s.token;
}

void common_ngram_mod::reset() {
    std::fill(entries.begin(), entries.end(), slot{0, EMPTY});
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
