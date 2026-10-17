#include "llama-vocab-regex.h"
#include "unicode.h"
#include "unicode-data.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace llama_vocab_regex_dsl {

//
// codepoint sets
//

uint32_t cats_from_cpt(uint32_t cpt) {
    const auto flags = unicode_cpt_flags_from_cpt(cpt);

    uint32_t res = 0;
    if (flags.is_number)      { res |= CAT_N; }
    if (flags.is_letter)      { res |= flags.is_uppercase ? CAT_LU : flags.is_lowercase ? CAT_LL : flags.is_titlecase ? CAT_LT : CAT_LO; }
    if (flags.is_accent_mark) { res |= CAT_M; }
    if (flags.is_punctuation) { res |= CAT_P; }
    if (flags.is_symbol)      { res |= CAT_S; }
    if (flags.is_whitespace)  { res |= CAT_SPACE; }
    if ('0' <= cpt && cpt <= '9') { res |= CAT_DIGIT; }
    if (flags.is_letter || flags.is_accent_mark || flags.is_number || cpt == '_') { res |= CAT_WORD; }
    if (unicode_cpt_is_han(cpt)) { res |= CAT_HAN; }
    return res;
}

using range_list = std::vector<std::pair<uint32_t, uint32_t>>;

static bool ranges_contain(const range_list & ranges, uint32_t cpt) {
    auto it = std::upper_bound(ranges.begin(), ranges.end(), cpt,
        [](uint32_t v, const std::pair<uint32_t, uint32_t> & r) { return v < r.first; });
    return it != ranges.begin() && cpt <= std::prev(it)->second;
}

static range_list ranges_merge(range_list a, const range_list & b) {
    a.insert(a.end(), b.begin(), b.end());
    std::sort(a.begin(), a.end());
    range_list res;
    for (const auto & r : a) {
        if (!res.empty() && r.first <= res.back().second + 1) {
            res.back().second = std::max(res.back().second, r.second);
        } else {
            res.push_back(r);
        }
    }
    return res;
}

static bool is_plain(const cset & s) {
    return !s.negated && s.ex_ranges.empty() && s.ex_cats == 0;
}

cset::cset(uint32_t cpt) : ranges{{cpt, cpt}} {}

bool cset::match(uint32_t cpt, uint32_t cpt_cats) const {
    bool res = (cpt_cats & cats) || ranges_contain(ranges, cpt);
    if (res && ((cpt_cats & ex_cats) || ranges_contain(ex_ranges, cpt))) {
        res = false;
    }
    return res != negated;
}

cset range(uint32_t lo, uint32_t hi) {
    if (hi < lo) {
        throw std::invalid_argument("llama_vocab_regex: bad range");
    }
    cset res;
    res.ranges = {{lo, hi}};
    return res;
}

cset range(const std::string & lo, const std::string & hi) {
    const auto cpts_lo = unicode_cpts_from_utf8(lo);
    const auto cpts_hi = unicode_cpts_from_utf8(hi);
    if (cpts_lo.size() != 1 || cpts_hi.size() != 1) {
        throw std::invalid_argument("llama_vocab_regex: range needs one codepoint at each end");
    }
    return range(cpts_lo[0], cpts_hi[0]);
}

cset ranges(const std::string & utf8) {
    const auto cpts = unicode_cpts_from_utf8(utf8);
    cset res;
    for (size_t i = 0; i < cpts.size(); ++i) {
        if (i + 2 < cpts.size() && cpts[i + 1] == '-') {
            res = res | range(cpts[i], cpts[i + 2]);
            i += 2;
        } else {
            res = res | cset(cpts[i]);
        }
    }
    return res;
}

cset cats(uint32_t mask) {
    cset res;
    res.cats = mask;
    return res;
}

cset operator|(const cset & a, const cset & b) {
    if (!is_plain(a) || !is_plain(b)) {
        throw std::invalid_argument("llama_vocab_regex: union needs sets without difference or complement");
    }
    cset res;
    res.ranges = ranges_merge(a.ranges, b.ranges);
    res.cats   = a.cats | b.cats;
    return res;
}

cset operator-(const cset & a, const cset & b) {
    if (a.negated || !is_plain(b)) {
        throw std::invalid_argument("llama_vocab_regex: difference needs a set without complement");
    }
    cset res = a;
    res.ex_ranges = ranges_merge(a.ex_ranges, b.ranges);
    res.ex_cats   = a.ex_cats | b.cats;
    return res;
}

cset operator~(const cset & a) {
    cset res = a;
    res.negated = !a.negated;
    return res;
}

cset any_of(std::initializer_list<cset> sets) {
    cset res;
    for (const auto & s : sets) {
        res = res | s;
    }
    return res;
}

cset none_of(std::initializer_list<cset> sets) {
    return ~any_of(sets);
}

const cset L     = cats(CAT_LU | CAT_LL | CAT_LT | CAT_LO);
const cset Lu    = cats(CAT_LU);
const cset Ll    = cats(CAT_LL);
const cset Lt    = cats(CAT_LT);
const cset Lm    = cats(CAT_LO);
const cset Lo    = cats(CAT_LO);
const cset M     = cats(CAT_M);
const cset N     = cats(CAT_N);
const cset P     = cats(CAT_P);
const cset S     = cats(CAT_S);
const cset space = cats(CAT_SPACE);
const cset digit = cats(CAT_DIGIT);
const cset han   = cats(CAT_HAN);

//
// expressions
//

struct node {
    enum type_t { SET, CAT, ALT, REPEAT, LOOK, EOL, WORD_B };

    type_t type = CAT;
    cset set;
    std::vector<std::shared_ptr<const node>> kids;
    int32_t min = 0;
    int32_t max = 0; // -1: no limit
    bool negated = false;
};

static constexpr int32_t LLAMA_VOCAB_REGEX_MAX_REPEAT = 1000;

static expr make(node && n) {
    expr res;
    res.n = std::make_shared<const node>(std::move(n));
    return res;
}

expr::expr() : n(std::make_shared<const node>()) {}

expr::expr(const cset & set) {
    node res;
    res.type = node::SET;
    res.set  = set;
    n = std::make_shared<const node>(std::move(res));
}

expr::expr(uint32_t cpt) : expr(cset(cpt)) {}

// flatten nested CAT and ALT nodes, so long chains do not make deep trees
static void append_kids(node & res, const expr & e) {
    if (e.n->type == res.type) {
        res.kids.insert(res.kids.end(), e.n->kids.begin(), e.n->kids.end());
    } else {
        res.kids.push_back(e.n);
    }
}

expr operator+(const expr & a, const expr & b) {
    node res;
    res.type = node::CAT;
    append_kids(res, a);
    append_kids(res, b);
    return make(std::move(res));
}

expr operator|(const expr & a, const expr & b) {
    node res;
    res.type = node::ALT;
    append_kids(res, a);
    append_kids(res, b);
    return make(std::move(res));
}

expr lit(const std::string & utf8) {
    node res;
    res.type = node::CAT;
    for (uint32_t cpt : unicode_cpts_from_utf8(utf8)) {
        res.kids.push_back(expr(cpt).n);
    }
    return make(std::move(res));
}

// groups of codepoints that are equal with (?i), same as the C and S entries of CaseFolding.txt:
// the codepoints linked by the simple case mappings, without the Turkic i (U+0130, U+0131),
// plus the S entries that the case mappings do not link
struct case_groups {
    std::unordered_map<uint32_t, uint32_t> group_of;
    std::vector<std::vector<uint32_t>> groups;

    case_groups() {
        std::unordered_map<uint32_t, uint32_t> parent;
        auto find = [&](uint32_t x) {
            parent.emplace(x, x);
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        auto join = [&](uint32_t a, uint32_t b) {
            if (a == 0x0130 || a == 0x0131 || b == 0x0130 || b == 0x0131) {
                return;
            }
            parent[find(a)] = find(b);
        };
        for (const auto & p : unicode_map_lowercase) {
            join(p.first, p.second);
        }
        for (const auto & p : unicode_map_uppercase) {
            join(p.first, p.second);
        }
        join(0x1FD3, 0x0390);
        join(0x1FE3, 0x03B0);
        join(0xFB05, 0xFB06);

        std::unordered_map<uint32_t, uint32_t> root_to_group;
        std::vector<uint32_t> cpts;
        for (const auto & p : parent) {
            cpts.push_back(p.first);
        }
        std::sort(cpts.begin(), cpts.end());
        for (uint32_t cpt : cpts) {
            const uint32_t root = find(cpt);
            auto it = root_to_group.find(root);
            if (it == root_to_group.end()) {
                it = root_to_group.emplace(root, (uint32_t) groups.size()).first;
                groups.emplace_back();
            }
            groups[it->second].push_back(cpt);
            group_of[cpt] = it->second;
        }
    }
};

static range_list fold_ranges(const range_list & ranges) {
    static const case_groups cg;
    range_list extra;
    for (const auto & [cpt, g] : cg.group_of) {
        if (ranges_contain(ranges, cpt)) {
            for (uint32_t other : cg.groups[g]) {
                extra.emplace_back(other, other);
            }
        }
    }
    return ranges_merge(ranges, extra);
}

static std::shared_ptr<const node> fold_node(const std::shared_ptr<const node> & n) {
    node res = *n;
    if (res.type == node::SET) {
        res.set.ranges    = fold_ranges(res.set.ranges);
        res.set.ex_ranges = fold_ranges(res.set.ex_ranges);
    }
    for (auto & kid : res.kids) {
        kid = fold_node(kid);
    }
    return std::make_shared<const node>(std::move(res));
}

expr icase(const expr & e) {
    expr res;
    res.n = fold_node(e.n);
    return res;
}

expr rep(const expr & e, int32_t min, int32_t max) {
    if (min < 0 || min > LLAMA_VOCAB_REGEX_MAX_REPEAT || max > LLAMA_VOCAB_REGEX_MAX_REPEAT || (max >= 0 && max < min)) {
        throw std::invalid_argument("llama_vocab_regex: bad repeat range");
    }
    node res;
    res.type = node::REPEAT;
    res.min  = min;
    res.max  = max;
    res.kids.push_back(e.n);
    return make(std::move(res));
}

expr opt (const expr & e) { return rep(e, 0,  1); }
expr star(const expr & e) { return rep(e, 0, -1); }
expr plus(const expr & e) { return rep(e, 1, -1); }

static expr make_look(const expr & e, bool negated) {
    node res;
    res.type    = node::LOOK;
    res.negated = negated;
    res.kids.push_back(e.n);
    return make(std::move(res));
}

expr ahead    (const expr & e) { return make_look(e, false); }
expr not_ahead(const expr & e) { return make_look(e, true);  }

expr eol() {
    node res;
    res.type = node::EOL;
    return make(std::move(res));
}

expr word_b() {
    node res;
    res.type = node::WORD_B;
    return make(std::move(res));
}

} // namespace llama_vocab_regex_dsl

using llama_vocab_regex_dsl::cset;
using llama_vocab_regex_dsl::node;
using llama_vocab_regex_dsl::CAT_WORD;

//
// program
//

enum llama_vocab_regex_op : uint8_t {
    LLAMA_VOCAB_REGEX_OP_SET,    // x: set index
    LLAMA_VOCAB_REGEX_OP_MATCH,
    LLAMA_VOCAB_REGEX_OP_JMP,    // x: target
    LLAMA_VOCAB_REGEX_OP_SPLIT,  // x: preferred target, y: other target
    LLAMA_VOCAB_REGEX_OP_EOL,
    LLAMA_VOCAB_REGEX_OP_WORD_B,
    LLAMA_VOCAB_REGEX_OP_LOOK,   // x: lookahead index
};

struct llama_vocab_regex_inst {
    llama_vocab_regex_op op;
    int32_t x = 0;
    int32_t y = 0;
};

struct llama_vocab_regex_look {
    int32_t pc  = -1; // body is [pc, end), the last instruction is MATCH
    int32_t end = -1;
    int32_t set = -1; // body is a single set, check it directly
    bool negated = false;
};

struct llama_vocab_regex::program {
    std::vector<cset>                   sets;
    std::vector<llama_vocab_regex_inst> code;
    std::vector<llama_vocab_regex_look> looks;
};

static constexpr size_t LLAMA_VOCAB_REGEX_MAX_CODE = 100000;

//
// compiler (Thompson construction)
//

class llama_vocab_regex_compiler {
public:
    explicit llama_vocab_regex_compiler(llama_vocab_regex::program & prog) : prog(prog) {}

    void compile(const node & root) {
        gen(root);
        emit(LLAMA_VOCAB_REGEX_OP_MATCH);
        // lookahead bodies are placed after the main program
        for (size_t i = 0; i < pending.size(); ++i) {
            const auto [li, body] = pending[i];
            prog.looks[li].pc = here();
            if (body->type == node::SET) {
                prog.looks[li].set = add_set(body->set);
            }
            gen(*body);
            emit(LLAMA_VOCAB_REGEX_OP_MATCH);
            prog.looks[li].end = here();
        }
    }

private:
    llama_vocab_regex::program & prog;
    std::vector<std::pair<int32_t, const node *>> pending;

    int32_t emit(llama_vocab_regex_op op, int32_t x = 0, int32_t y = 0) {
        if (prog.code.size() >= LLAMA_VOCAB_REGEX_MAX_CODE) {
            throw std::invalid_argument("llama_vocab_regex: pattern is too large");
        }
        prog.code.push_back({op, x, y});
        return (int32_t) prog.code.size() - 1;
    }

    int32_t here() const {
        return (int32_t) prog.code.size();
    }

    int32_t add_set(const cset & s) {
        prog.sets.push_back(s);
        return (int32_t) prog.sets.size() - 1;
    }

    // the recursion only grows with the nesting of the pattern, not with the text
    void gen(const node & n) {
        switch (n.type) {
            case node::SET:
                emit(LLAMA_VOCAB_REGEX_OP_SET, add_set(n.set));
                break;
            case node::CAT:
                for (const auto & kid : n.kids) {
                    gen(*kid);
                }
                break;
            case node::ALT:
                {
                    std::vector<int32_t> jumps;
                    for (size_t i = 0; i < n.kids.size(); ++i) {
                        if (i + 1 < n.kids.size()) {
                            const int32_t split = emit(LLAMA_VOCAB_REGEX_OP_SPLIT);
                            gen(*n.kids[i]);
                            jumps.push_back(emit(LLAMA_VOCAB_REGEX_OP_JMP));
                            prog.code[split].x = split + 1;
                            prog.code[split].y = here();
                        } else {
                            gen(*n.kids[i]);
                        }
                    }
                    for (int32_t j : jumps) {
                        prog.code[j].x = here();
                    }
                }
                break;
            case node::REPEAT:
                {
                    for (int32_t i = 0; i < n.min; ++i) {
                        gen(*n.kids[0]);
                    }
                    if (n.max < 0) {
                        const int32_t split = emit(LLAMA_VOCAB_REGEX_OP_SPLIT);
                        gen(*n.kids[0]);
                        emit(LLAMA_VOCAB_REGEX_OP_JMP, split);
                        prog.code[split].x = split + 1;
                        prog.code[split].y = here();
                    } else {
                        // x{0,k} is (x(x(...)?)?)?
                        std::vector<int32_t> splits;
                        for (int32_t i = n.min; i < n.max; ++i) {
                            splits.push_back(emit(LLAMA_VOCAB_REGEX_OP_SPLIT));
                            gen(*n.kids[0]);
                        }
                        for (int32_t split : splits) {
                            prog.code[split].x = split + 1;
                            prog.code[split].y = here();
                        }
                    }
                }
                break;
            case node::LOOK:
                {
                    const int32_t li = (int32_t) prog.looks.size();
                    prog.looks.push_back({});
                    prog.looks[li].negated = n.negated;
                    pending.emplace_back(li, n.kids[0].get());
                    emit(LLAMA_VOCAB_REGEX_OP_LOOK, li);
                }
                break;
            case node::EOL:
                emit(LLAMA_VOCAB_REGEX_OP_EOL);
                break;
            case node::WORD_B:
                emit(LLAMA_VOCAB_REGEX_OP_WORD_B);
                break;
        }
    }
};

//
// matcher (Pike VM)
//

class llama_vocab_regex_matcher {
public:
    llama_vocab_regex_matcher(const llama_vocab_regex::program & prog, const uint32_t * cpts, const uint32_t * cats)
        : prog(prog), cpts(cpts), cats(cats) {
        mark.assign(prog.code.size(), 0);
        dead.assign(prog.code.size(), {});
        tried.assign(prog.code.size(), {});
    }

    // limit matching to the chunk [b, e)
    void set_chunk(size_t b, size_t e) {
        this->b = b;
        this->e = e;
        memo.assign(prog.looks.size() * (e - b + 1), -1);
        std::fill(dead.begin(), dead.end(), interval());
    }

    // find the leftmost-first match starting at or after `from`
    // an empty match at `no_empty_at` is not allowed
    bool search(size_t from, size_t no_empty_at, size_t & ms, size_t & me) {
        bool matched = false;

        clist.clear();
        next_gen();
        for (size_t i = from; ; ++i) {
            // clist holds the threads at position i
            if (!matched) {
                add_thread(clist, 0, i, i);
            }
            if (clist.empty() && (matched || i >= e)) {
                break;
            }
            nlist.clear();
            next_gen();
            for (const thread & t : clist) {
                const llama_vocab_regex_inst & in = prog.code[t.pc];
                if (in.op == LLAMA_VOCAB_REGEX_OP_MATCH) {
                    if (t.start == no_empty_at && i == no_empty_at) {
                        continue;
                    }
                    matched = true;
                    ms = t.start;
                    me = i;
                    // the threads tried after the previous match can still lead here
                    clear_tried();
                    // drop the threads with lower priority
                    break;
                }
                if (matched && i > me + DEAD_MIN_DIST) {
                    if (dead[t.pc].has(i)) {
                        continue;
                    }
                    add_tried(t.pc, i);
                }
                if (i < e && prog.sets[in.x].match(cpts[i], cats[i])) {
                    add_thread(nlist, t.pc + 1, t.start, i + 1);
                }
            }
            std::swap(clist, nlist);
            if (i >= e) {
                break;
            }
        }
        // no match after `me`, so the threads tried there cannot match from a later start either
        for (int32_t pc : tried_pcs) {
            dead[pc].add(tried[pc]);
        }
        clear_tried();
        return matched;
    }

private:
    struct thread {
        int32_t pc;
        size_t  start;
    };

    struct interval {
        size_t lo = 0;
        size_t hi = 0; // not included

        bool has(size_t i) const {
            return lo <= i && i < hi;
        }

        // keep only one interval, forget the old one if there is a gap
        void add(const interval & o) {
            if (lo < hi && o.lo <= hi && lo <= o.hi) {
                lo = std::min(lo, o.lo);
                hi = std::max(hi, o.hi);
            } else {
                *this = o;
            }
        }
    };

    // the scan after a match is short most of the time, do not record it
    static constexpr size_t DEAD_MIN_DIST = 16;

    const llama_vocab_regex::program & prog;
    const uint32_t * cpts;
    const uint32_t * cats;
    size_t b = 0;
    size_t e = 0;

    std::vector<thread>   clist;
    std::vector<thread>   nlist;
    std::vector<uint32_t> mark;
    std::vector<int32_t>  stack;
    uint32_t gen = 0;

    std::vector<int8_t> memo; // lookahead results, per lookahead and position

    // per instruction, the positions where a thread is known to not match
    // without this, a pattern like \s*[\r\n]+|\s{4} scans a long run of spaces again after each match
    std::vector<interval> dead;
    std::vector<interval> tried; // same, for the search in progress
    std::vector<int32_t>  tried_pcs;

    void add_tried(int32_t pc, size_t i) {
        if (tried[pc].lo == tried[pc].hi) {
            tried_pcs.push_back(pc);
        }
        tried[pc].add({i, i + 1});
    }

    void clear_tried() {
        for (int32_t pc : tried_pcs) {
            tried[pc] = {};
        }
        tried_pcs.clear();
    }

    void next_gen() {
        if (++gen == 0) {
            std::fill(mark.begin(), mark.end(), 0);
            gen = 1;
        }
    }

    bool is_word(size_t i) const {
        return i >= b && i < e && (cats[i] & CAT_WORD);
    }

    bool check_look(int32_t li, size_t i) {
        int8_t & res = memo[li * (e - b + 1) + (i - b)];
        if (res < 0) {
            const llama_vocab_regex_look & look = prog.looks[li];
            if (look.set >= 0) {
                const bool found = i < e && prog.sets[look.set].match(cpts[i], cats[i]);
                res = found != look.negated;
            } else {
                sweep_look(li);
            }
        }
        return res;
    }

    // find the result of a lookahead at all positions of the chunk, from right to left
    // ok[k] tells if the MATCH of the body can be reached from instruction pc+k at the current position
    // the cost is linear in the chunk length, a separate run at each position would be quadratic
    void sweep_look(int32_t li) {
        const llama_vocab_regex_look & look = prog.looks[li];
        const size_t n = look.end - look.pc;
        std::vector<uint8_t> ok(n);
        std::vector<uint8_t> ok_next(n, 0);
        for (size_t j = e + 1; j-- > b; ) {
            std::fill(ok.begin(), ok.end(), 0);
            // zero-width loops jump back, repeat until nothing changes
            for (bool changed = true; changed; ) {
                changed = false;
                for (size_t k = n; k-- > 0; ) {
                    if (ok[k]) {
                        continue;
                    }
                    const llama_vocab_regex_inst & in = prog.code[look.pc + k];
                    bool v = false;
                    switch (in.op) {
                        case LLAMA_VOCAB_REGEX_OP_MATCH:  v = true; break;
                        case LLAMA_VOCAB_REGEX_OP_SET:    v = j < e && ok_next[k + 1] && prog.sets[in.x].match(cpts[j], cats[j]); break;
                        case LLAMA_VOCAB_REGEX_OP_JMP:    v = ok[in.x - look.pc]; break;
                        case LLAMA_VOCAB_REGEX_OP_SPLIT:  v = ok[in.x - look.pc] || ok[in.y - look.pc]; break;
                        case LLAMA_VOCAB_REGEX_OP_EOL:    v = j == e && ok[k + 1]; break;
                        case LLAMA_VOCAB_REGEX_OP_WORD_B: v = is_word(j - 1) != is_word(j) && ok[k + 1]; break;
                        case LLAMA_VOCAB_REGEX_OP_LOOK:   v = ok[k + 1] && check_look(in.x, j); break;
                    }
                    if (v) {
                        ok[k] = 1;
                        changed = true;
                    }
                }
            }
            memo[li * (e - b + 1) + (j - b)] = (ok[0] != 0) != look.negated;
            std::swap(ok, ok_next);
        }
    }

    // follow the zero-width instructions from pc0, add the threads in priority order
    void add_thread(std::vector<thread> & list, int32_t pc0, size_t start, size_t i) {
        stack.clear();
        stack.push_back(pc0);
        while (!stack.empty()) {
            const int32_t pc = stack.back();
            stack.pop_back();
            if (mark[pc] == gen) {
                continue;
            }
            mark[pc] = gen;
            const llama_vocab_regex_inst & in = prog.code[pc];
            switch (in.op) {
                case LLAMA_VOCAB_REGEX_OP_JMP:
                    stack.push_back(in.x);
                    break;
                case LLAMA_VOCAB_REGEX_OP_SPLIT:
                    stack.push_back(in.y);
                    stack.push_back(in.x);
                    break;
                case LLAMA_VOCAB_REGEX_OP_EOL:
                    if (i == e) {
                        stack.push_back(pc + 1);
                    }
                    break;
                case LLAMA_VOCAB_REGEX_OP_WORD_B:
                    if (is_word(i - 1) != is_word(i)) {
                        stack.push_back(pc + 1);
                    }
                    break;
                case LLAMA_VOCAB_REGEX_OP_LOOK:
                    if (check_look(in.x, i)) {
                        stack.push_back(pc + 1);
                    }
                    break;
                case LLAMA_VOCAB_REGEX_OP_SET:
                case LLAMA_VOCAB_REGEX_OP_MATCH:
                    list.push_back({pc, start});
                    break;
            }
        }
    }
};

//
// interface
//

llama_vocab_regex::llama_vocab_regex(const llama_vocab_regex_dsl::expr & e, llama_vocab_regex_fast_fn fast) : fast(fast) {
    auto p = std::make_shared<program>();
    llama_vocab_regex_compiler compiler(*p);
    compiler.compile(*e.n);
    prog = std::move(p);
}

llama_vocab_regex::llama_vocab_regex(const llama_vocab_regex_dsl::cset & s) : llama_vocab_regex(llama_vocab_regex_dsl::expr(s)) {}

std::vector<size_t> llama_vocab_regex::split(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) const {
    if (fast) {
        return fast(cpts, offsets);
    }
    return split_slow(cpts, offsets);
}

std::vector<size_t> llama_vocab_regex::split_slow(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) const {
    std::vector<uint32_t> cats(cpts.size());
    for (size_t i = 0; i < cpts.size(); ++i) {
        cats[i] = llama_vocab_regex_dsl::cats_from_cpt(cpts[i]);
    }

    llama_vocab_regex_matcher matcher(*prog, cpts.data(), cats.data());

    std::vector<size_t> res;
    res.reserve(offsets.size());

    size_t start = 0;
    for (const size_t offset : offsets) {
        const size_t end = start + offset;
        matcher.set_chunk(start, end);

        size_t prev = start;
        size_t pos  = start;
        size_t no_empty_at = SIZE_MAX;
        size_t ms = pos;
        size_t me = pos;
        while (pos <= end && matcher.search(pos, no_empty_at, ms, me)) {
            if (ms > prev) {
                res.push_back(ms - prev);
            }
            if (me > ms) {
                res.push_back(me - ms);
            }
            prev = me;
            pos  = me;
            // after an empty match, the next match at the same position must not be empty
            no_empty_at = me == ms ? me : SIZE_MAX;
        }
        if (end > prev) {
            res.push_back(end - prev);
        }
        start = end;
    }

    return res;
}

static std::vector<std::string> byte_encode_words(const std::vector<std::string> & bpe_words) {
    std::vector<std::string> bpe_encoded_words;
    bpe_encoded_words.reserve(bpe_words.size());
    for (const auto & word : bpe_words) {
        auto & encoded_token = bpe_encoded_words.emplace_back();
        encoded_token.reserve(word.size() * 2);
        for (const char & c : word) {
            encoded_token += unicode_byte_to_utf8(c);
        }
    }
    return bpe_encoded_words;
}

std::vector<std::string> llama_vocab_regex_split(const std::string & text, const std::vector<llama_vocab_regex> & regexes, bool byte_encode) {
    if (text.empty()) {
        return {};
    }

    return llama_vocab_regex_split(unicode_cpts_from_utf8(text), regexes, byte_encode);
}

std::vector<std::string> llama_vocab_regex_split(const std::vector<uint32_t> & cpts, const std::vector<llama_vocab_regex> & regexes, bool byte_encode) {
    if (cpts.empty()) {
        return {};
    }

    std::vector<size_t> bpe_offsets = { cpts.size() };
    for (const auto & regex : regexes) {
        bpe_offsets = regex.split(cpts, bpe_offsets);
    }

    std::vector<std::string> bpe_words;
    bpe_words.reserve(bpe_offsets.size()); // reserve memory for the approximate size

    size_t start = 0;
    for (size_t & offset : bpe_offsets) {
        auto & word = bpe_words.emplace_back();
        for (size_t i = start; i < start + offset; ++i) {
            unicode_cpt_to_utf8(cpts[i], word);
        }
        start += offset;
    }

    if (byte_encode) {
        return byte_encode_words(bpe_words);
    }

    return bpe_words;
}
