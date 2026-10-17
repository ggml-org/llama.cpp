#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// regex engine for pre-tokenizer patterns
// - patterns are built in C++ with the functions in llama_vocab_regex_dsl
// - works on codepoints, no backtracking and no recursion on the text
// - leftmost-first matching, same as PCRE and Oniguruma

namespace llama_vocab_regex_dsl {

enum cat : uint32_t {
    CAT_N     = 1u << 0,
    CAT_LU    = 1u << 1,
    CAT_LL    = 1u << 2,
    CAT_LO    = 1u << 3,  // Lm and Lo are not told apart
    CAT_M     = 1u << 4,
    CAT_P     = 1u << 5,
    CAT_S     = 1u << 6,
    CAT_SPACE = 1u << 7,  // White_Space property
    CAT_DIGIT = 1u << 8,  // ASCII digits only
    CAT_WORD  = 1u << 9,  // letter, mark, number or '_', for \b
    CAT_HAN   = 1u << 10,
    CAT_LT    = 1u << 11,
};

uint32_t cats_from_cpt(uint32_t cpt);

// set of codepoints: (ranges or cats) minus (ex_ranges or ex_cats), then optionally negated
struct cset {
    std::vector<std::pair<uint32_t, uint32_t>> ranges; // inclusive, sorted, not overlapping
    uint32_t cats = 0;
    std::vector<std::pair<uint32_t, uint32_t>> ex_ranges;
    uint32_t ex_cats = 0;
    bool negated = false;

    cset() = default;
    cset(uint32_t cpt); // NOLINT: implicit, so a char can be used as a set

    bool match(uint32_t cpt, uint32_t cpt_cats) const;
};

cset range(uint32_t lo, uint32_t hi);
cset range(const std::string & lo, const std::string & hi); // each is one codepoint in UTF-8
cset cats(uint32_t mask);

// codepoints of a class body as in a regex: "a-z" is a range, other codepoints stand for themselves
// example: ranges("A-Za-z_")
cset ranges(const std::string & utf8);

cset operator|(const cset & a, const cset & b); // union
cset operator-(const cset & a, const cset & b); // difference
cset operator~(const cset & a);                 // complement

cset any_of (std::initializer_list<cset> sets);
cset none_of(std::initializer_list<cset> sets);

// \p{..} classes and \s \d
extern const cset L;
extern const cset Lu;
extern const cset Ll;
extern const cset Lt;
extern const cset Lm;
extern const cset Lo;
extern const cset M;
extern const cset N;
extern const cset P;
extern const cset S;
extern const cset space;
extern const cset digit;
extern const cset han;

struct node;

struct expr {
    std::shared_ptr<const node> n;

    expr();
    expr(const cset & set); // NOLINT: implicit, so a set matches one codepoint
    expr(uint32_t cpt);     // NOLINT: implicit, so a char matches itself
};

expr operator+(const expr & a, const expr & b); // a then b
expr operator|(const expr & a, const expr & b); // a, else b

expr lit(const std::string & utf8); // the codepoints of utf8, in order

// (?i:e), case-insensitive with Unicode simple case folding
// the categories (\p{Lu}, ...) are not changed
expr icase(const expr & e);

expr opt (const expr & e);
expr star(const expr & e);
expr plus(const expr & e);
expr rep (const expr & e, int32_t min, int32_t max); // max < 0: no limit

expr ahead    (const expr & e); // (?=e)
expr not_ahead(const expr & e); // (?!e)
expr eol();                     // $, end of the text
expr word_b();                  // \b

} // namespace llama_vocab_regex_dsl

// hand-written splitter, gives the same pieces as the regex but runs faster
using llama_vocab_regex_fast_fn = std::vector<size_t> (*)(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets);

class llama_vocab_regex {
public:
    // throws std::invalid_argument if the pattern is too large
    llama_vocab_regex(const llama_vocab_regex_dsl::expr & e, llama_vocab_regex_fast_fn fast = nullptr);
    llama_vocab_regex(const llama_vocab_regex_dsl::cset & s); // NOLINT: implicit, matches one codepoint of s

    // split each chunk of cpts given by offsets; each match and each gap between matches becomes one piece
    std::vector<size_t> split(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) const;

    // same as split, but always use the regex engine
    std::vector<size_t> split_slow(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) const;

    bool has_fast() const { return fast != nullptr; }

    struct program;

private:
    std::shared_ptr<const program> prog;
    llama_vocab_regex_fast_fn fast = nullptr;
};

// apply the regexes in order, each one splits the pieces of the previous one
std::vector<std::string> llama_vocab_regex_split(const std::string & text, const std::vector<llama_vocab_regex> & regexes, bool byte_encode = true);
std::vector<std::string> llama_vocab_regex_split(const std::vector<uint32_t> & cpts, const std::vector<llama_vocab_regex> & regexes, bool byte_encode = true);
