// common_ngram_mod: regression tests against a reference map (exact n-gram -> newest continuation)

#include "ngram-mod.h"

#include <cstdio>
#include <map>
#include <random>
#include <vector>

using entry_t = common_ngram_mod::entry_t;

// n-gram windows of a token stream with repeated passages (like a prompt that contains text it later quotes)
static std::vector<entry_t> make_stream(std::mt19937 & rng, size_t len, int vocab) {
    std::vector<entry_t> s;
    s.reserve(len);
    while (s.size() < len) {
        if (s.size() > 1000 && rng() % 4 == 0) {
            const size_t from = rng() % (s.size() - 500);
            const size_t cnt  = 50 + rng() % 300;
            for (size_t i = 0; i < cnt && s.size() < len; ++i) {
                s.push_back(s[from + i]);
            }
        } else {
            for (size_t i = 0; i < 100 && s.size() < len; ++i) {
                s.push_back((entry_t) (rng() % vocab));
            }
        }
    }
    return s;
}

// 1) Same n-gram updated with a new continuation: newest value wins, used does not grow
static bool test_same_key_update() {
    const size_t n = 8;
    common_ngram_mod mod(n, 4096);

    std::vector<entry_t> tok(n + 1, 7);
    tok[n] = 10;
    mod.add(tok.data());

    tok[n] = 20;
    mod.add(tok.data());

    const entry_t got = mod.get(tok.data());
    const bool ok = (got == 20 && mod.get_used() == 1);
    printf("[1] same_key_update: %s | get=%d (expect 20), used=%zu (expect 1)\n",
            ok ? "PASS" : "FAIL", got, mod.get_used());
    return ok;
}

// 2) Two n-grams in one slot: the newer one takes the slot, and a lookup of the other one returns EMPTY when tags differ
static bool test_slot_collision() {
    const size_t n = 24;
    const size_t table_size = 4096;
    common_ngram_mod mod(n, table_size);

    std::vector<entry_t> a(n + 1, 1);
    a[n] = 100;
    mod.add(a.data());

    const size_t target_idx = mod.idx(a.data());

    // without a hash finalizer, shifting tokens[n - 1] by table_size keeps both h % table_size and h >> 32 unchanged
    std::vector<entry_t> a_shifted = a;
    a_shifted[n - 1] += (entry_t) table_size;
    a_shifted[n] = 150;
    const bool ok_last_tok = (mod.get(a_shifted.data()) == common_ngram_mod::EMPTY);

    // pick a colliding n-gram b whose 32-bit tag differs from a's tag
    std::vector<entry_t> b(n + 1, 2);
    b[n] = 200;
    size_t n_idx = 0;
    bool found = false;
    for (entry_t last = 0; last < (entry_t) (table_size * 16); ++last) {
        b[n - 1] = last;
        if (mod.idx(b.data()) == target_idx) {
            n_idx++;
            if (mod.get(b.data()) == common_ngram_mod::EMPTY) {
                found = true;
                break;
            }
        }
    }

    if (!found) {
        fprintf(stderr, "[2] slot_collision: FAIL | %zu colliding-index candidates tested, none rejected by tag\n", n_idx);
        return false;
    }

    const entry_t b_before = mod.get(b.data());

    mod.add(b.data());
    const entry_t a_after = mod.get(a.data());
    const entry_t b_after = mod.get(b.data());

    const bool ok = (ok_last_tok && b_before == common_ngram_mod::EMPTY && a_after == common_ngram_mod::EMPTY && b_after == 200 && mod.get_used() == 1);
    printf("[2] slot_collision: %s | last_tok=%s, after add(a): get(b)=%d (expect -1), after add(b): get(a)=%d (expect -1), get(b)=%d (expect 200), used=%zu (expect 1)\n",
            ok ? "PASS" : "FAIL", ok_last_tok ? "ok" : "fail", b_before, a_after, b_after, mod.get_used());
    return ok;
}

// 3) Light load (200k tokens in 4 Mi slots): ~2^-32 tag collision probability per occupied slot (~1e-6 expected across 200k queries; 0 with seed 1234)
static bool test_light_load(std::mt19937 & rng) {
    const size_t n = 24;
    common_ngram_mod mod(n, 4 * 1024 * 1024);
    const auto s = make_stream(rng, 200000, 150000);

    std::map<std::vector<entry_t>, entry_t> ref;
    for (size_t i = 0; i + n < s.size(); ++i) {
        mod.add(s.data() + i);
        ref[std::vector<entry_t>(s.begin() + i, s.begin() + i + n)] = s[i + n];
    }

    size_t wrong = 0;
    size_t missing = 0;
    for (const auto & kv : ref) {
        const entry_t v = mod.get(kv.first.data());
        if (v == common_ngram_mod::EMPTY) {
            missing++;
        } else if (v != kv.second) {
            wrong++;
        }
    }

    size_t foreign = 0;
    std::vector<entry_t> q(n);
    for (int t = 0; t < 200000; ++t) {
        for (auto & x : q) {
            x = (entry_t) (rng() % 150000) + 200000; // ids never used in the stream
        }
        if (mod.get(q.data()) != common_ngram_mod::EMPTY) {
            foreign++;
        }
    }

    const size_t used_before_reset = mod.get_used();
    mod.reset();
    const bool reset_ok = (mod.get_used() == 0 && mod.get(s.data()) == common_ngram_mod::EMPTY);

    const bool ok = (wrong == 0 && missing < ref.size() && used_before_reset + missing == ref.size() && foreign == 0 && reset_ok);
    printf("[3] light_load: %s | distinct=%zu, used=%zu, missing=%zu, wrong=%zu, foreign=%zu/200000, reset=%s\n",
            ok ? "PASS" : "FAIL", ref.size(), used_before_reset, missing, wrong, foreign, reset_ok ? "ok" : "fail");
    return ok;
}

// 4) Heavy load (58k distinct keys in 4096 slots): overwritten entries return EMPTY unless 32-bit tags also collide (~1.3e-5 expected; 0 with seed 1234)
static bool test_heavy_load(std::mt19937 & rng) {
    const size_t n = 8;
    common_ngram_mod mod(n, 4096);
    const auto s = make_stream(rng, 100000, 1000);

    std::map<std::vector<entry_t>, entry_t> ref;
    for (size_t i = 0; i + n < s.size(); ++i) {
        mod.add(s.data() + i);
        ref[std::vector<entry_t>(s.begin() + i, s.begin() + i + n)] = s[i + n];
    }

    size_t wrong = 0;
    size_t found = 0;
    for (const auto & kv : ref) {
        const entry_t v = mod.get(kv.first.data());
        if (v != common_ngram_mod::EMPTY) {
            found++;
            if (v != kv.second) {
                wrong++;
            }
        }
    }

    const bool ok = (wrong == 0 && mod.get_used() <= mod.size() && found > 0);
    printf("[4] heavy_load: %s | distinct=%zu in %zu slots, found=%zu, wrong=%zu, used=%zu\n",
            ok ? "PASS" : "FAIL", ref.size(), mod.size(), found, wrong, mod.get_used());
    return ok;
}

int main() {
    std::mt19937 rng(1234);

    bool all_ok = true;
    all_ok &= test_same_key_update();
    all_ok &= test_slot_collision();
    all_ok &= test_light_load(rng);
    all_ok &= test_heavy_load(rng);

    printf("Summary: %s\n", all_ok ? "OK" : "FAILED");
    return all_ok ? 0 : 1;
}
