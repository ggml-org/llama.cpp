#pragma once

#include "ngram-mod.h"

#include <algorithm>
#include <cstdint>
#include <vector>

//
// common_ngram_resync
//
// LLAMA_NGRAM_MOD_RESYNC (opt-in, used by the ngram-mod drafter): copy drafting across edit points.
//
// The ngram-mod drafter continues the text when its last n tokens (n = n_match, 24 by default) were seen before. When
// a model copies text and changes something on the way (an edit: a renamed symbol, a changed argument), the tokens it
// wrote in place of the source differ from the source, so the next n keys contain them and miss: for n tokens after
// every edit point nothing is drafted from the source, although the copy resumes right after the change.
//
// This keeps a second key for that stretch: the "shadow", the source tokens up to the point the output has reached,
// i.e. what the text would end with had it been copied unchanged. Two states:
//   in step: the last shadow token is the source token that the last output token stands for; drafts continue the
//            shadow (the hash table knows the source: shadow tail -> next source token);
//   seeking: a draft was rejected at a token, so the source went on with that token (now the last one of the shadow)
//            and the output wrote something else. Nothing is drafted from the source until the output is seen to
//            join it again: its last tokens (at least 2, see rejoin()) equal a stretch of the next source tokens. That
//            covers a replacement of any length, an insertion and a deletion. Another drafter (the MTP head) drafts
//            meanwhile; after `tries` draft rounds without a join the shadow is dropped and the drafter waits for
//            the text itself to match again, as it does without this switch.
// Optionally (`blind` > 0) the first round after an edit point drafts `blind` tokens on the guess that exactly one
// token was replaced by one token.
// Drafts are verified by the model as always: a wrong shadow costs speed, never output.
//
struct common_ngram_resync {
    using token  = common_ngram_mod::entry_t;
    using tokens = std::vector<token>;

    enum event {
        EV_NONE = 0,    // nothing to tell the caller
        EV_EDIT,        // the draft ended at an edit point of a copy (not a sign of a bad table)
        EV_BLIND_MISS,  // a blind draft after an edit point was rejected at its first token
    };

    bool    active   = false; // the shadow is valid
    bool    seeking  = false; // see above
    tokens  shadow;           // source tokens (at least n of them while active)
    int     tries    = 0;     // draft rounds left for the output to join the source again
    int64_t out_base = -1;    // seeking: index in the caller's token list of the first token written at the edit point
    bool    step_one = false; // in step: the token sampled after a fully accepted draft has no shadow token yet

    // the draft in flight
    bool   in_flight = false;
    bool   probe     = false; // made from the shadow (else from the text itself)
    bool   blind     = false; // ... on the one-for-one guess
    tokens seed;              // the n tokens it continued (a draft from the text itself)
    tokens draft;

    size_t run   = 0;         // drafted tokens accepted in a row before the draft in flight
    size_t n_key = 0;         // n of the table (key length)

    void reset() {
        *this = common_ngram_resync();
    }

    // the drafter made `d` from the text itself, continuing the n tokens at `key`
    void on_draft(const token * key, size_t n, const tokens & d) {
        in_flight = true;
        probe     = false;
        blind     = false;
        n_key     = n;
        seed.assign(key, key + n);
        draft = d;
        // the text matches the source again: the shadow is not needed
        active  = false;
        seeking = false;
    }

    // no draft of this drafter in flight
    void on_no_draft() {
        in_flight = false;
        draft.clear();
    }

    // follow the source from `from` for up to n_max tokens
    static size_t chain(const common_ngram_mod & mod, const tokens & from, size_t n_max, tokens & out) {
        const size_t n = mod.get_n();
        out.clear();
        if (from.size() < n || n_max == 0) {
            return 0;
        }
        tokens w(from.end() - n, from.end());
        w.resize(n + n_max);
        size_t len = 0;
        for (; len < n_max; ++len) {
            const token t = mod.get(w.data() + len);
            if (t == common_ngram_mod::EMPTY) {
                break;
            }
            w[n + len] = t;
        }
        out.assign(w.begin() + n, w.begin() + n + len);
        return len;
    }

    // seeking: do the last tokens of `out` (what was written since the edit point) equal a stretch of the source
    // tokens `next` that follow the shadow? The longest such tail counts; 2 tokens are enough right behind the shadow,
    // further on (source tokens were left out) it takes 3. On success the shadow moves to the end of the stretch
    bool rejoin(const tokens & out, const tokens & next) {
        const size_t m_max = std::min<size_t>(out.size(), 6);
        for (size_t m = m_max; m >= 2; --m) {
            for (size_t b = 0; b + m <= next.size(); ++b) {
                if (m < 3 && b > 0) {
                    break;
                }
                if (std::equal(out.end() - m, out.end(), next.begin() + b)) {
                    shadow.insert(shadow.end(), next.begin(), next.begin() + b + m);
                    return true;
                }
            }
        }
        return false;
    }

    // the text itself gave no draft: try the shadow. toks[0..n_toks) + id_last = the text so far, n_cap = the draft
    // length, n_blind = length of the one-for-one guess right after an edit point (0 = none).
    // returns true with the draft in `out` (it is then the draft in flight)
    bool draft_probe(const common_ngram_mod & mod, const token * toks, size_t n_toks, token id_last, size_t n_cap, size_t n_blind, tokens & out) {
        out.clear();
        on_no_draft();
        if (!active) {
            return false;
        }
        const size_t n = mod.get_n();
        n_key = n;
        if (shadow.size() < n || n_cap == 0 || (!seeking && !step_one)) {
            // (in step without a verified draft before this round: the position in the source is not known)
            active = false;
            return false;
        }

        tokens next;

        if (!seeking) {
            // the token sampled after the last draft: the next source token, or an edit point right there
            step_one = false;
            if (chain(mod, shadow, 1, next) == 0) {
                active = false;
                return false;
            }
            shadow.push_back(next[0]);
            if (next[0] != id_last) {
                seeking  = true; // tries was set when that draft was accepted
                out_base = (int64_t) n_toks;
            }
        }

        bool guess = false;
        if (seeking) {
            if (out_base < 0) {
                out_base = (int64_t) n_toks; // id_last is the first token written at the edit point
            }
            if (tries <= 0 || (size_t) out_base > n_toks) {
                active = false;
                return false;
            }
            tokens written(toks + out_base, toks + n_toks);
            written.push_back(id_last);

            chain(mod, shadow, 16 + 6, next);
            if (rejoin(written, next)) {
                seeking = false;
            } else if (n_blind > 0 && written.size() == 1) {
                guess = true;
            } else {
                tries--;
                return false;
            }
        }

        if (chain(mod, shadow, guess ? std::min(n_cap, n_blind) : n_cap, next) == 0) {
            if (!guess) {
                active = false;
            }
            return false;
        }

        in_flight = true;
        probe     = true;
        blind     = guess;
        draft     = next;
        out       = next;
        return true;
    }

    // the draft in flight was verified: its first n_acc tokens were accepted. run_min = accepted tokens in a row that
    // make a rejection an edit point of a copy (and not a chance match), tries_max = draft rounds to wait for a join
    event on_accept(size_t n_acc, size_t run_min, int tries_max) {
        if (!in_flight || draft.empty()) {
            return EV_NONE;
        }
        in_flight = false;

        const size_t L = draft.size();
        n_acc = std::min(n_acc, L);

        event ev = EV_NONE;

        if (probe && blind && n_acc == 0) {
            // not one for one: keep seeking (the shadow still ends with the replaced source token)
            tries--;
            ev = EV_BLIND_MISS;
        } else if (n_acc == L) {
            run += L;
            if (probe) {
                shadow.insert(shadow.end(), draft.begin(), draft.end());
                seeking  = false;
                step_one = true;
                tries    = tries_max;
            }
        } else {
            // an edit point: the source went on with draft[n_acc], the output with another token in its place
            if (probe || run + n_acc >= run_min) {
                if (!probe) {
                    shadow = seed;
                }
                shadow.insert(shadow.end(), draft.begin(), draft.begin() + n_acc + 1);
                active   = true;
                seeking  = true;
                step_one = false;
                out_base = -1;
                tries    = tries_max;
                ev       = EV_EDIT;
            } else {
                active = false;
            }
            run = 0;
        }

        const size_t n_keep = 64 + n_key;
        if (shadow.size() > 8 * n_keep) {
            shadow.erase(shadow.begin(), shadow.end() - n_keep);
        }
        draft.clear();
        return ev;
    }
};
