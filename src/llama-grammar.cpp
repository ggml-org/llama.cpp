#include "llama-grammar.h"

#include "llama-impl.h"
#include "llama-vocab.h"
#include "llama-sampler.h"

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#define MAX_REPETITION_THRESHOLD 2000
#define GRAMMAR_RECURSIVE_LIMIT 256
//
// helpers
//

// NOTE: assumes valid utf8 (but checks for overrun)
static std::pair<uint32_t, const char *> decode_utf8(const char * src) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    uint8_t  first_byte = static_cast<uint8_t>(*src);
    uint8_t  highbits   = first_byte >> 4;
    int      len        = lookup[highbits];
    uint8_t  mask       = (1 << (8 - len)) - 1;
    uint32_t value      = first_byte & mask;
    const char * end    = src + len; // may overrun!
    const char * pos    = src + 1;
    for ( ; pos < end && *pos; pos++) {
        value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
    }
    return std::make_pair(value, pos);
}

std::pair<std::vector<uint32_t>, llama_partial_utf8> llama_grammar_decode_utf8(
        const std::string  & src,
        llama_partial_utf8   partial_start) {
    static const int      lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };
    const char          * pos      = src.c_str();
    std::vector<uint32_t> code_points;

    // common english strings have the same number of codepoints and bytes. `+ 1` for the terminating 0.
    code_points.reserve(src.size() + 1);
    uint32_t value    = partial_start.value;
    int      n_remain = partial_start.n_remain;

    // continue previous decode, if applicable
    while (*pos != 0 && n_remain > 0) {
        uint8_t next_byte = static_cast<uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            // invalid sequence, abort
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), llama_partial_utf8{ 0, -1 });
        }
        value = (value << 6) + (next_byte & 0x3F);
        ++pos;
        --n_remain;
    }

    if (partial_start.n_remain > 0 && n_remain == 0) {
        code_points.push_back(value);
    }

    // decode any subsequent utf-8 sequences, which may end in an incomplete one
    while (*pos != 0) {
        uint8_t first_byte = static_cast<uint8_t>(*pos);
        uint8_t highbits   = first_byte >> 4;
        n_remain   = lookup[highbits] - 1;

        if (n_remain < 0) {
            // invalid sequence, abort
            code_points.clear();
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), llama_partial_utf8{ 0, n_remain });
        }

        uint8_t mask  = (1 << (7 - n_remain)) - 1;
        value = first_byte & mask;

        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) {
            code_points.push_back(value);
        }
    }
    code_points.push_back(0);

    return std::make_pair(std::move(code_points), llama_partial_utf8{ value, n_remain });
}

static bool is_digit_char(char c) {
    return '0' <= c && c <= '9';
}

static bool is_word_char(char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

static std::pair<uint32_t, const char *> parse_hex(const char * src, int size) {
    const char * pos   = src;
    const char * end   = src + size;
    uint32_t     value = 0;
    for ( ; pos < end && *pos; pos++) {
        value <<= 4;
        char c = *pos;
        if ('a' <= c && c <= 'f') {
            value += c - 'a' + 10;
        } else if ('A' <= c && c <= 'F') {
            value += c - 'A' + 10;
        } else if ('0' <= c && c <= '9') {
            value += c - '0';
        } else {
            break;
        }
    }
    if (pos != end) {
        throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + src);
    }
    return std::make_pair(value, pos);
}

static const char * parse_space(const char * src, bool newline_ok) {
    const char * pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' ||
            (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') {
                pos++;
            }
        } else {
            pos++;
        }
    }
    return pos;
}

static const char * parse_name(const char * src) {
    const char * pos = src;
    while (is_word_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting name at ") + src);
    }
    return pos;
}

static const char * parse_int(const char * src) {
    const char * pos = src;
    while (is_digit_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting integer at ") + src);
    }
    return pos;
}

static std::pair<uint32_t, const char *> parse_char(const char * src) {
    if (*src == '\\') {
        switch (src[1]) {
            case 'x': return parse_hex(src + 2, 2);
            case 'u': return parse_hex(src + 2, 4);
            case 'U': return parse_hex(src + 2, 8);
            case 't': return std::make_pair('\t', src + 2);
            case 'r': return std::make_pair('\r', src + 2);
            case 'n': return std::make_pair('\n', src + 2);
            case '\\':
            case '"':
            case '[':
            case ']':
            case '-':
                      return std::make_pair(src[1], src + 2);
            default:
                      throw std::runtime_error(std::string("unknown escape at ") + src);
        }
    } else if (*src) {
        return decode_utf8(src);
    }
    throw std::runtime_error("unexpected end of input");
}

static std::pair<uint32_t, const char *> parse_token_id(const char * src) {
    const char * int_end = parse_int(src);
    unsigned long id = std::stoul(std::string(src, int_end - src));
    if (id > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("parsed token id is too big at ") + src);
    }
    return std::make_pair(static_cast<uint32_t>(id), int_end);
}

static const char * parse_token(const llama_vocab * vocab, const char * src, llama_gretype type, llama_grammar_rule & rule) {
    const char * pos = src;
    if (*pos != '<') {
        throw std::runtime_error(std::string("expecting '<' at ") + pos);
    }
    pos++;

    // Parse <[id,id-id,...]>
    if (*pos == '[') {
        pos++;
        const size_t start = rule.size();
        while (true) {
            auto id_pair = parse_token_id(pos);
            uint32_t token_id = id_pair.first;
            pos = id_pair.second;
            rule.push_back({rule.size() == start ? type : LLAMA_GRETYPE_TOKEN_ALT, token_id});
            if (*pos == '-') {
                pos++;
                auto end_pair = parse_token_id(pos);
                if (end_pair.first < token_id) {
                    throw std::runtime_error(std::string("invalid token range at ") + pos);
                }
                pos = end_pair.second;
                rule.push_back({LLAMA_GRETYPE_TOKEN_RNG_UPPER, end_pair.first});
            }
            if (*pos != ',') {
                break;
            }
            pos++;
        }
        if (*pos != ']') {
            throw std::runtime_error(std::string("expecting ']' at ") + pos);
        }
        pos++;
        if (*pos != '>') {
            throw std::runtime_error(std::string("expecting '>' at ") + pos);
        }
        pos++;
        return pos;
    }

    if (vocab == nullptr) {
        throw std::runtime_error(std::string("no vocab to parse token at ") + src);
    }

    // Parse <token> and tokenize to obtain the token id
    while (*pos != 0 && *pos != '>') {
        pos++;
    }
    if (*pos != '>') {
        throw std::runtime_error(std::string("expecting '>' at ") + pos);
    }
    pos++;

    llama_token tokens[2];
    int32_t n_tokens = vocab->tokenize(src, static_cast<int32_t>(pos - src), tokens, 2, false, true);
    if (n_tokens != 1) {
        // must tokenize to exactly 1 token
        throw std::runtime_error("invalid token '" + std::string(src, pos - src) + "'");
    }
    rule.push_back({type, static_cast<uint32_t>(tokens[0])});
    return pos;
}

static void print_grammar_char(FILE * file, uint32_t c) {
    if (0x20 <= c && c <= 0x7f) {
        fprintf(file, "%c", static_cast<char>(c));
    } else {
        // cop out of encoding UTF-8
        fprintf(file, "<U+%04X>", c);
    }
}

static bool is_token_element(llama_grammar_element elem) {
    switch (elem.type) {
        case LLAMA_GRETYPE_TOKEN:           return true;
        case LLAMA_GRETYPE_TOKEN_NOT:       return true;
        case LLAMA_GRETYPE_TOKEN_ALT:       return true;
        case LLAMA_GRETYPE_TOKEN_RNG_UPPER: return true;
        default:                            return false;
    }
}

static bool is_char_element(llama_grammar_element elem) {
    switch (elem.type) {
        case LLAMA_GRETYPE_CHAR:           return true;
        case LLAMA_GRETYPE_CHAR_NOT:       return true;
        case LLAMA_GRETYPE_CHAR_ALT:       return true;
        case LLAMA_GRETYPE_CHAR_RNG_UPPER: return true;
        case LLAMA_GRETYPE_CHAR_ANY:       return true;
        default:                           return false;
    }
}

static void print_rule_binary(FILE * file, const llama_grammar_rule & rule) {
    for (auto elem : rule) {
        switch (elem.type) {
            case LLAMA_GRETYPE_END:             fprintf(file, "END");             break;
            case LLAMA_GRETYPE_ALT:             fprintf(file, "ALT");             break;
            case LLAMA_GRETYPE_RULE_REF:        fprintf(file, "RULE_REF");        break;
            case LLAMA_GRETYPE_CHAR:            fprintf(file, "CHAR");            break;
            case LLAMA_GRETYPE_CHAR_NOT:        fprintf(file, "CHAR_NOT");        break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:  fprintf(file, "CHAR_RNG_UPPER");  break;
            case LLAMA_GRETYPE_CHAR_ALT:        fprintf(file, "CHAR_ALT");        break;
            case LLAMA_GRETYPE_CHAR_ANY:        fprintf(file, "CHAR_ANY");        break;
            case LLAMA_GRETYPE_TOKEN:           fprintf(file, "TOKEN");           break;
            case LLAMA_GRETYPE_TOKEN_NOT:       fprintf(file, "TOKEN_NOT");       break;
            case LLAMA_GRETYPE_TOKEN_RNG_UPPER: fprintf(file, "TOKEN_RNG_UPPER"); break;
            case LLAMA_GRETYPE_TOKEN_ALT:       fprintf(file, "TOKEN_ALT");       break;
        }
        switch (elem.type) {
            case LLAMA_GRETYPE_END:
            case LLAMA_GRETYPE_ALT:
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "(%u) ", elem.value);
                break;
            case LLAMA_GRETYPE_CHAR:
            case LLAMA_GRETYPE_CHAR_NOT:
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
            case LLAMA_GRETYPE_CHAR_ALT:
            case LLAMA_GRETYPE_CHAR_ANY:
                fprintf(file, "(\"");
                print_grammar_char(file, elem.value);
                fprintf(file, "\") ");
                break;
            case LLAMA_GRETYPE_TOKEN:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case LLAMA_GRETYPE_TOKEN_RNG_UPPER:
            case LLAMA_GRETYPE_TOKEN_ALT:
                fprintf(file, "(%u) ", elem.value);
                break;
        }
    }
    fprintf(file, "\n");
}

static void print_rule(
        FILE     * file,
        uint32_t   rule_id,
        const llama_grammar_rule & rule,
        const std::map<uint32_t, std::string> & symbol_id_names) {
    if (rule.empty() || rule.back().type != LLAMA_GRETYPE_END) {
        throw std::runtime_error(
            "malformed rule, does not end with LLAMA_GRETYPE_END: " + std::to_string(rule_id));
    }
    fprintf(file, "%s ::= ", symbol_id_names.at(rule_id).c_str());
    for (size_t i = 0, end = rule.size() - 1; i < end; i++) {
        llama_grammar_element elem = rule[i];
        switch (elem.type) {
            case LLAMA_GRETYPE_END:
                throw std::runtime_error(
                    "unexpected end of rule: " + std::to_string(rule_id) + "," +
                    std::to_string(i));
            case LLAMA_GRETYPE_ALT:
                fprintf(file, "| ");
                break;
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "%s ", symbol_id_names.at(elem.value).c_str());
                break;
            case LLAMA_GRETYPE_CHAR:
                fprintf(file, "[");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_NOT:
                fprintf(file, "[^");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_CHAR_RNG_UPPER without preceding char: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, "-");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ALT:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_CHAR_ALT without preceding char: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ANY:
                fprintf(file, ".");
                break;
            case LLAMA_GRETYPE_TOKEN:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                break;
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                break;
            case LLAMA_GRETYPE_TOKEN_RNG_UPPER:
                if (i == 0 || !is_token_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_TOKEN_RNG_UPPER without preceding token: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, "-%u", elem.value);
                break;
            case LLAMA_GRETYPE_TOKEN_ALT:
                if (i == 0 || !is_token_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_TOKEN_ALT without preceding token: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, ",%u", elem.value);
                break;
        }
        if (is_token_element(elem) &&
                rule[i + 1].type != LLAMA_GRETYPE_TOKEN_ALT && rule[i + 1].type != LLAMA_GRETYPE_TOKEN_RNG_UPPER) {
            fprintf(file, "]> ");
        }
        if (is_char_element(elem)) {
            switch (rule[i + 1].type) {
                case LLAMA_GRETYPE_CHAR_ALT:
                case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                case LLAMA_GRETYPE_CHAR_ANY:
                    break;
                default:
                    fprintf(file, "] ");
            }
        }
    }
    fprintf(file, "\n");
}

//
// Regex utilities
//

size_t llama_grammar_trigger_pattern::find(const std::string & input) const {
    auto find_start_pos = [](const std::smatch & match) {
        // get from the first matched capturing group to the end of the string
        size_t start = std::string::npos;
        for (auto i = 1u; i < match.size(); i++) {
            if (match.length(i) > 0) {
                start = match.position(i);
                break;
            }
        }
        if (start == std::string::npos) {
            start = match.position(0);
        }
        return start;
    };

    if (!pattern.empty() && pattern.front() == '^' && pattern.back() == '$') {
        // match against the entire input
        std::smatch match;
        if (std::regex_match(input, match, regex)) {
            return find_start_pos(match);
        }
        // some regex implementations match ^/$ at line breaks
        return std::string::npos;
    }

    // search anywhere
    std::smatch match;
    if (std::regex_search(input, match, regex)) {
        return find_start_pos(match);
    }

    return std::string::npos;
}


//
// implementation
//

uint32_t llama_grammar_parser::get_symbol_id(const char * src, size_t len) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    auto result = symbol_ids.emplace(std::string(src, len), next_id);
    return result.first->second;
}

uint32_t llama_grammar_parser::generate_symbol_id(const std::string & base_name) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
    return next_id;
}

void llama_grammar_parser::add_rule(uint32_t rule_id, const llama_grammar_rule & rule) {
    if (rules.size() <= rule_id) {
        rules.resize(rule_id + 1);
    }
    rules[rule_id] = rule;
}

const char * llama_grammar_parser::parse_alternates(
        const char        * src,
        const std::string & rule_name,
        uint32_t            rule_id,
        bool                is_nested,
        uint32_t            depth) {
    llama_grammar_rule rule;
    const char * pos = parse_sequence(src, rule_name, rule, is_nested, depth);
    while (*pos == '|') {
        rule.push_back({LLAMA_GRETYPE_ALT, 0});
        pos = parse_space(pos + 1, true);
        pos = parse_sequence(pos, rule_name, rule, is_nested, depth);
    }
    rule.push_back({LLAMA_GRETYPE_END, 0});
    add_rule(rule_id, rule);
    return pos;
}

const char * llama_grammar_parser::parse_sequence(
        const char         * src,
        const std::string  & rule_name,
        llama_grammar_rule & rule,
        bool               is_nested,
        uint32_t           depth) {
    size_t last_sym_start = rule.size();
    const char * pos = src;
    uint64_t n_prev_rules = 1;

    // use UINT64_MAX as the empty value because we aligned to the proper uint64_t type so -1 can't be used
    // (though it's technically the same as -1 now)
    auto handle_repetitions = [&](uint64_t min_times, uint64_t max_times) {
        if (min_times > max_times) {
            throw std::runtime_error("min_times cannot be greater than max_times");
        }
        bool no_max = max_times == UINT64_MAX;
        if (last_sym_start == rule.size()) {
            throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + pos);
        }

        // apply transformation to previous symbol (last_sym_start to end) according to
        // the following rewrite rules:
        // S{m,n} --> S S S (m times) S'(n-m)
        //            S'(x)   ::= S S'(x-1) |
        //            (... n-m definitions of these S' rules ...)
        //            S'(1)   ::= S |
        // S{m,} -->  S S S (m times) S'
        //            S'     ::= S S' |
        // S*     --> S{0,}
        //        --> S'     ::= S S' |
        // S+     --> S{1,}
        //        --> S S'
        //            S'     ::= S S' |
        // S?     --> S{0,1}
        //        --> S'
        //            S'     ::= S |

        llama_grammar_rule prev_rule(rule.begin() + last_sym_start, rule.end());
        // Calculate the total number of rules that will be generated by this repetition
        uint64_t total_rules = 1; // Start with 1 for the original rule
        if (!no_max && max_times > 0) {
            total_rules = max_times;
        } else if (min_times > 0) {
            total_rules = min_times;
        }

        if (n_prev_rules * total_rules > MAX_REPETITION_THRESHOLD) {
            throw std::runtime_error("number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the number of repetitions or rule complexity");
        }

        if (min_times == 0) {
            rule.resize(last_sym_start);
        } else {
            // Repeat the previous elements (min_times - 1) times
            for (uint64_t i = 1; i < min_times; i++) {
                rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
            }
        }

        uint32_t last_rec_rule_id = 0;
        auto n_opt = no_max ? 1 : max_times - min_times;

        llama_grammar_rule rec_rule(prev_rule);
        for (uint64_t i = 0; i < n_opt; i++) {
            rec_rule.resize(prev_rule.size());
            uint32_t rec_rule_id = generate_symbol_id( rule_name);
            if (i > 0 || no_max) {
                rec_rule.push_back({LLAMA_GRETYPE_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id});
            }
            rec_rule.push_back({LLAMA_GRETYPE_ALT, 0});
            rec_rule.push_back({LLAMA_GRETYPE_END, 0});
            add_rule( rec_rule_id, rec_rule);
            last_rec_rule_id = rec_rule_id;
        }
        if (n_opt > 0) {
            rule.push_back({LLAMA_GRETYPE_RULE_REF, last_rec_rule_id});
        }
        n_prev_rules *= total_rules;
        GGML_ASSERT(n_prev_rules >= 1);
    };

    while (*pos) {
        if (*pos == '"') { // literal string
            pos++;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != '"') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                rule.push_back({LLAMA_GRETYPE_CHAR, char_pair.first});
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') { // char range(s)
            pos++;
            enum llama_gretype start_type = LLAMA_GRETYPE_CHAR;
            if (*pos == '^') {
                pos++;
                start_type = LLAMA_GRETYPE_CHAR_NOT;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != ']') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                enum llama_gretype type = last_sym_start < rule.size()
                    ? LLAMA_GRETYPE_CHAR_ALT
                    : start_type;

                rule.push_back({type, char_pair.first});
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) {
                        throw std::runtime_error("unexpected end of input");
                    }
                    auto endchar_pair = parse_char(pos + 1);
                         pos          = endchar_pair.second;
                    rule.push_back({LLAMA_GRETYPE_CHAR_RNG_UPPER, endchar_pair.first});
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') { // token
            auto type = LLAMA_GRETYPE_TOKEN;
            if (*pos == '!') { // token inverse
                type = LLAMA_GRETYPE_TOKEN_NOT;
                pos++;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            const char * token_end = parse_token(vocab, pos, type, rule);
            pos = parse_space(token_end, is_nested);
        } else if (is_word_char(*pos)) { // rule reference
            const char * name_end    = parse_name(pos);
            uint32_t ref_rule_id = get_symbol_id(pos, name_end - pos);
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_RULE_REF, ref_rule_id});
        } else if (*pos == '(') { // grouping
            if (depth >= GRAMMAR_RECURSIVE_LIMIT) {
                throw std::runtime_error("grammar recursion depth limit exceeded (max " + std::to_string(GRAMMAR_RECURSIVE_LIMIT) + "), please reduce nesting depth");
            }
            // parse nested alternates into synthesized rule
            pos = parse_space(pos + 1, true);
            uint32_t n_rules_before = symbol_ids.size();
            uint32_t sub_rule_id = generate_symbol_id(rule_name);
            pos = parse_alternates(pos, rule_name, sub_rule_id, true, depth + 1);
            n_prev_rules = std::max(1u, (uint32_t)symbol_ids.size() - n_rules_before);
            last_sym_start = rule.size();
            // output reference to synthesized rule
            rule.push_back({LLAMA_GRETYPE_RULE_REF, sub_rule_id});
            if (*pos != ')') {
                throw std::runtime_error(std::string("expecting ')' at ") + pos);
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') { // any char
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_CHAR_ANY, 0});
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, -1);
        } else if (*pos == '+') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(1, -1);
        } else if (*pos == '?') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, 1);
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);

            if (!is_digit_char(*pos)) {
                throw std::runtime_error(std::string("expecting an int at ") + pos);
            }
            const char * int_end = parse_int(pos);
            uint64_t min_times = std::stoull(std::string(pos, int_end - pos));
            pos = parse_space(int_end, is_nested);

            uint64_t max_times = UINT64_MAX; // default: no max limit

            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);

                if (is_digit_char(*pos)) {
                    const char * int_end = parse_int(pos);
                    max_times = std::stoull(std::string(pos, int_end - pos));
                    pos = parse_space(int_end, is_nested);
                }

                if (*pos != '}') {
                    throw std::runtime_error(std::string("expecting '}' at ") + pos);
                }
                pos = parse_space(pos + 1, is_nested);
            } else {
                throw std::runtime_error(std::string("expecting ',' at ") + pos);
            }
            if (min_times > MAX_REPETITION_THRESHOLD) {
                throw std::runtime_error(std::string("number of repetitions exceeds sane defaults, please reduce the number of repetitions"));
            }
            if (max_times != UINT64_MAX && max_times > MAX_REPETITION_THRESHOLD) {
                max_times = UINT64_MAX;
            }
            if (max_times < min_times) {
                throw std::runtime_error(std::string("incorrect number of repetitions"));
            }
            handle_repetitions(min_times, max_times);
        } else {
            break;
        }
    }
    return pos;
}

const char * llama_grammar_parser::parse_rule(const char * src) {
    const char * name_end = parse_name(src);
    const char * pos      = parse_space(name_end, false);
    size_t       name_len = name_end - src;
    uint32_t     rule_id  = get_symbol_id(src, name_len);
    const std::string name(src, name_len);

    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
        throw std::runtime_error(std::string("expecting ::= at ") + pos);
    }
    pos = parse_space(pos + 3, true);

    pos = parse_alternates(pos, name, rule_id, false);

    if (*pos == '\r') {
        pos += pos[1] == '\n' ? 2 : 1;
    } else if (*pos == '\n') {
        pos++;
    } else if (*pos) {
        throw std::runtime_error(std::string("expecting newline or end at ") + pos);
    }
    return parse_space(pos, true);
}

bool llama_grammar_parser::parse(const char * src) {
    try {
        const char * pos = parse_space(src, true);
        while (*pos) {
            pos = parse_rule(pos);
        }
        // Validate the state to ensure that all rules are defined
        for (const auto & rule : rules) {
            if (rule.empty()) {
                throw std::runtime_error("Undefined rule");
            }
            for (const auto & elem : rule) {
                if (elem.type == LLAMA_GRETYPE_RULE_REF) {
                    // Ensure that the rule at that location exists
                    if (elem.value >= rules.size() || rules[elem.value].empty()) {
                        // Get the name of the rule that is missing
                        for (const auto & kv : symbol_ids) {
                            if (kv.second == elem.value) {
                                throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
                            }
                        }
                    }
                }
            }
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "%s: error parsing grammar: %s\n\n%s\n", __func__, err.what(), src);
        rules.clear();
        return false;
    }

    return true;
}

void llama_grammar_parser::print(FILE * file) {
    try {
        std::map<uint32_t, std::string> symbol_id_names;
        for (const auto & kv : symbol_ids) {
            symbol_id_names[kv.second] = kv.first;
        }
        for (size_t i = 0, end = rules.size(); i < end; i++) {
            // fprintf(file, "%zu: ", i);
            // print_rule_binary(file, rules[i]);
            print_rule(file, uint32_t(i), rules[i], symbol_id_names);
            // fprintf(file, "\n");
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "\n%s: error printing grammar: %s\n", __func__, err.what());
    }
}

llama_grammar_stack llama_grammar_parser::c_rules() const {
    llama_grammar_stack ret;
    ret.reserve(rules.size());
    for (const auto & rule : rules) {
        ret.push_back(rule.data());
    }
    return ret;
}

// returns true iff pos points to the end of one of the definitions of a rule
static bool llama_grammar_is_end_of_sequence(const llama_grammar_element * pos) {
    switch (pos->type) {
        case LLAMA_GRETYPE_END: return true;  // NOLINT
        case LLAMA_GRETYPE_ALT: return true;  // NOLINT
        default:                return false;
    }
}

// returns true iff chr satisfies the char range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static std::pair<bool, const llama_grammar_element *> llama_grammar_match_char(
        const llama_grammar_element * pos,
        const uint32_t                chr) {
    bool found            = false;
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;

    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT); // NOLINT

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            found = true;
            pos += 1;
        } else {
            // exact char match, e.g. [a] or "a"
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return std::make_pair(found == is_positive_char, pos);
}

// returns true iff some continuation of the given partial UTF-8 sequence could satisfy the char
// range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static bool llama_grammar_match_partial_char(
        const llama_grammar_element * pos,
        const llama_partial_utf8      partial_utf8) {
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;
    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT);

    uint32_t partial_value = partial_utf8.value;
    int      n_remain      = partial_utf8.n_remain;

    // invalid sequence or 7-bit char split across 2 bytes (overlong)
    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
        return false;
    }

    // range of possible code points this partial UTF-8 sequence could complete to
    uint32_t low  = partial_value << (n_remain * 6);
    uint32_t high = low | ((1 << (n_remain * 6)) - 1);

    if (low == 0) {
        if (n_remain == 2) {
            low = 1 << 11;
        } else if (n_remain == 3) {
            low = 1 << 16;
        }
    }

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            if (pos->value <= high && low <= pos[1].value) {
                return is_positive_char;
            }
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            return true;
        } else {
            // exact char match, e.g. [a] or "a"
            if (low <= pos->value && pos->value <= high) {
                return is_positive_char;
            }
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return !is_positive_char;
}

// returns true iff token matches the rule at pos (regular or inverse)
// asserts that pos is pointing to a token element
static std::pair<bool, const llama_grammar_element *> llama_grammar_match_token(
    const llama_grammar_element * pos,
    const llama_token             token) {
    bool is_positive_token = pos->type == LLAMA_GRETYPE_TOKEN;

    GGML_ASSERT(is_positive_token || pos->type == LLAMA_GRETYPE_TOKEN_NOT);

    const uint32_t id = static_cast<uint32_t>(token);

    bool found = false;
    do {
        if (pos[1].type == LLAMA_GRETYPE_TOKEN_RNG_UPPER) {
            // inclusive range, e.g. <[1-5]>
            found = found || (pos->value <= id && id <= pos[1].value);
            pos += 2;
        } else {
            found = found || pos->value == id;
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_TOKEN_ALT);

    return std::make_pair(found == is_positive_token, pos);
}

// every token id a token rule names, merged into sorted inclusive ranges
static std::vector<std::pair<uint32_t, uint32_t>> llama_grammar_opaque_tokens(const llama_grammar_rules & rules) {
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (const auto & rule : rules) {
        for (size_t i = 0; i < rule.size(); i++) {
            const auto type = rule[i].type;
            if (type == LLAMA_GRETYPE_TOKEN || type == LLAMA_GRETYPE_TOKEN_NOT || type == LLAMA_GRETYPE_TOKEN_ALT) {
                const bool is_range = i + 1 < rule.size() && rule[i + 1].type == LLAMA_GRETYPE_TOKEN_RNG_UPPER;
                ranges.emplace_back(rule[i].value, is_range ? rule[i + 1].value : rule[i].value);
            }
        }
    }
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    for (const auto & r : ranges) {
        if (!merged.empty() && r.first <= (uint64_t) merged.back().second + 1) {
            merged.back().second = std::max(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    return merged;
}

bool llama_grammar_is_opaque(const llama_grammar & grammar, llama_token token) {
    const auto id = static_cast<uint32_t>(token);
    auto it = std::upper_bound(grammar.opaque_tokens.begin(), grammar.opaque_tokens.end(), std::make_pair(id, UINT32_MAX));
    return it != grammar.opaque_tokens.begin() && std::prev(it)->second >= id;
}

// transforms a grammar pushdown stack into N possible stacks, all ending
// at a character range (terminal element)
static void llama_grammar_advance_stack(
        const llama_grammar_rules  & rules,
        const llama_grammar_stack  & stack,
        llama_grammar_stacks & new_stacks) {
    std::vector<llama_grammar_stack> todo;
    todo.push_back(stack);

    auto stack_cmp = [](const llama_grammar_stack & a, const llama_grammar_stack & b) {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
            [](const llama_grammar_element * pa, const llama_grammar_element * pb) {
                return pa < pb;  // Compare pointer addresses
            }
        );
    };

    std::set<llama_grammar_stack, decltype(stack_cmp)> seen(stack_cmp);

    while (!todo.empty()) {
        llama_grammar_stack curr_stack_candidate = std::move(todo.back());
        todo.pop_back();

        auto [curr_stack_it, inserted] = seen.insert(std::move(curr_stack_candidate));
        if (!inserted) {
            continue;
        }
        const llama_grammar_stack & curr_stack = *curr_stack_it;

        if (curr_stack.empty()) {
            if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
                new_stacks.emplace_back(curr_stack);
            }
            continue;
        }

        const llama_grammar_element * pos = curr_stack.back();

        switch (pos->type) {
        case LLAMA_GRETYPE_RULE_REF: {
            const size_t                  rule_id = static_cast<size_t>(pos->value);
            const llama_grammar_element * subpos  = rules[rule_id].data();
            do {
                // init new stack without the top (pos)
                llama_grammar_stack next_stack(curr_stack.begin(), curr_stack.end() - 1);
                if (!llama_grammar_is_end_of_sequence(pos + 1)) {
                    // if this rule ref is followed by another element, add that to stack
                    next_stack.push_back(pos + 1);
                }
                if (!llama_grammar_is_end_of_sequence(subpos)) {
                    // if alternate is nonempty, add to stack
                    next_stack.push_back(subpos);
                }
                todo.push_back(std::move(next_stack));
                while (!llama_grammar_is_end_of_sequence(subpos)) {
                    // scan to end of alternate def
                    subpos++;
                }
                if (subpos->type == LLAMA_GRETYPE_ALT) {
                    // there's another alternate def of this rule to process
                    subpos++;
                } else {
                    break;
                }
            } while (true);
            break;
        }
        case LLAMA_GRETYPE_CHAR:
        case LLAMA_GRETYPE_CHAR_NOT:
        case LLAMA_GRETYPE_CHAR_ANY:
        case LLAMA_GRETYPE_TOKEN:
        case LLAMA_GRETYPE_TOKEN_NOT:
            if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
                // only add the stack if it's not a duplicate of one we already have
                new_stacks.emplace_back(curr_stack);
            }
            break;
        default:
            // end of alternate (LLAMA_GRETYPE_END, LLAMA_GRETYPE_ALT) or middle of char range
            // (LLAMA_GRETYPE_CHAR_ALT, LLAMA_GRETYPE_CHAR_RNG_UPPER) or token set (LLAMA_GRETYPE_TOKEN_ALT, LLAMA_GRETYPE_TOKEN_RNG_UPPER); stack should never be left on those
            GGML_ABORT("fatal error");
        }
    }
}

// Left-factor grammar rules to reduce redundant parallel stacks.
//
// When a rule has many alternates (e.g. tool-choice ::= tc0 | tc1 | ... | tc119)
// and the referenced rules share a common element-content prefix, extract that
// prefix so the parser processes it once instead of N times.
//
// Handles two cases:
// 1. Inline common prefix: rule = "ab1" | "ab2" -> rule = "ab" rule', rule' = "1" | "2"
// 2. Cross-rule prefix: rule = A | B | C where A,B,C start with same elements
//    -> rule = common_prefix rule', rule' = A_suffix | B_suffix | C_suffix
static void llama_grammar_left_factor(llama_grammar_rules & rules) {
    auto elem_eq = [](const llama_grammar_element & a, const llama_grammar_element & b) {
        return a.type == b.type && a.value == b.value;
    };

    // Keep the prefix boundary outside character classes.
    auto trim_prefix = [](const llama_grammar_rule & rule, size_t start, size_t length) {
        while (length > 0) {
            const auto type = rule[start + length].type;
            if (type != LLAMA_GRETYPE_CHAR_ALT && type != LLAMA_GRETYPE_CHAR_RNG_UPPER) {
                break;
            }
            length--;
        }
        return length;
    };

    struct alt_info {
        size_t rule_idx;
        size_t start;
        size_t end;
    };

    const size_t n_rules_original = rules.size();
    // Original rules factor at most once; generated rules do not resolve references.
    // Each new suffix removes a non-empty prefix.
    bool changed = true;
    while (changed) {
        changed = false;
        const size_t n_rules = rules.size();

        for (size_t ri = 0; ri < n_rules; ri++) {
            const auto & rule = rules[ri];

            // Split rule into alternates
            std::vector<std::pair<size_t, size_t>> alt_ranges;
            size_t alt_start = 0;
            for (size_t j = 0; j < rule.size(); j++) {
                if (rule[j].type == LLAMA_GRETYPE_ALT || rule[j].type == LLAMA_GRETYPE_END) {
                    alt_ranges.push_back({alt_start, j});
                    alt_start = j + 1;
                }
            }

            if (alt_ranges.size() < 4) {
                continue;
            }

            // Resolve each alternate: if it's a single RULE_REF, follow it to get the
            // actual element sequence from the referenced rule.
            std::vector<alt_info> resolved;
            resolved.reserve(alt_ranges.size());
            bool all_single_refs = true;

            for (const auto & [astart, aend] : alt_ranges) {
                size_t len = aend - astart;
                // Resolving references in generated suffixes can expand recursive rules forever.
                if (ri < n_rules_original && len == 1 && rule[astart].type == LLAMA_GRETYPE_RULE_REF) {
                    size_t ref_id = static_cast<size_t>(rule[astart].value);
                    if (ref_id < rules.size()) {
                        size_t ref_end = 0;
                        for (size_t k = 0; k < rules[ref_id].size(); k++) {
                            if (rules[ref_id][k].type == LLAMA_GRETYPE_ALT ||
                                rules[ref_id][k].type == LLAMA_GRETYPE_END) {
                                ref_end = k;
                                break;
                            }
                        }
                        bool single_alt = (rules[ref_id][ref_end].type == LLAMA_GRETYPE_END);
                        if (single_alt) {
                            resolved.push_back({ref_id, 0, ref_end});
                            continue;
                        }
                    }
                }
                all_single_refs = false;
                resolved.push_back({ri, astart, aend});
            }

            if (!all_single_refs) {
                resolved.clear();
                for (const auto & [astart, aend] : alt_ranges) {
                    resolved.push_back({ri, astart, aend});
                }
            }

            size_t prefix_len = 0;
            bool prefix_match = true;
            while (prefix_match) {
                const auto & first = resolved[0];
                if (first.start + prefix_len >= first.end) {
                    break;
                }
                const auto & ref_elem = rules[first.rule_idx][first.start + prefix_len];

                for (size_t ai = 1; ai < resolved.size(); ai++) {
                    const auto & alt = resolved[ai];
                    if (alt.start + prefix_len >= alt.end ||
                        !elem_eq(rules[alt.rule_idx][alt.start + prefix_len], ref_elem)) {
                        prefix_match = false;
                        break;
                    }
                }
                if (prefix_match) {
                    prefix_len++;
                }
            }

            for (const auto & alt : resolved) {
                prefix_len = trim_prefix(rules[alt.rule_idx], alt.start, prefix_len);
            }
            if (prefix_len == 0) {
                continue;
            }

            uint32_t suffix_choice_id = static_cast<uint32_t>(rules.size());
            llama_grammar_rule suffix_choice;

            for (size_t ai = 0; ai < resolved.size(); ai++) {
                if (ai > 0) {
                    suffix_choice.push_back({LLAMA_GRETYPE_ALT, 0});
                }
                const auto & alt = resolved[ai];
                for (size_t j = alt.start + prefix_len; j < alt.end; j++) {
                    suffix_choice.push_back(rules[alt.rule_idx][j]);
                }
            }
            suffix_choice.push_back({LLAMA_GRETYPE_END, 0});

            llama_grammar_rule new_rule;
            const auto & first = resolved[0];
            for (size_t j = 0; j < prefix_len; j++) {
                new_rule.push_back(rules[first.rule_idx][first.start + j]);
            }
            new_rule.push_back({LLAMA_GRETYPE_RULE_REF, suffix_choice_id});
            new_rule.push_back({LLAMA_GRETYPE_END, 0});

            rules.push_back(std::move(suffix_choice));
            rules[ri] = std::move(new_rule);
            changed = true;
        }
    }
}

static bool llama_grammar_detect_left_recursion(
        const llama_grammar_rules & rules,
        size_t rule_index,
        std::vector<bool> * rules_visited,
        std::vector<bool> * rules_in_progress,
        std::vector<bool> * rules_may_be_empty,
        uint32_t depth = 0) {
    if ((*rules_in_progress)[rule_index]) {
        return true;
    }
    if (depth > GRAMMAR_RECURSIVE_LIMIT) {
        throw std::runtime_error("grammar rules are chained more than " + std::to_string(GRAMMAR_RECURSIVE_LIMIT) + " levels deep");
    }

    (*rules_in_progress)[rule_index] = true;

    const llama_grammar_rule & rule = rules[rule_index];

    // First check if the rule might produce the empty string. This could be done combined with the second
    // step but it's more readable as two steps.
    bool at_rule_start = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (llama_grammar_is_end_of_sequence(&rule[i])) {
            if (at_rule_start) {
                (*rules_may_be_empty)[rule_index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    // Second, recurse into leftmost nonterminals (or next-leftmost as long as the previous nonterminal may
    // be empty)
    bool recurse_into_nonterminal = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (rule[i].type == LLAMA_GRETYPE_RULE_REF && recurse_into_nonterminal) {
            if (llama_grammar_detect_left_recursion(rules, (size_t)rule[i].value, rules_visited, rules_in_progress, rules_may_be_empty, depth + 1)) {
                return true;
            }
            if (!((*rules_may_be_empty)[(size_t)rule[i].value])) {
                recurse_into_nonterminal = false;
            }
        } else if (llama_grammar_is_end_of_sequence(&rule[i])) {
            recurse_into_nonterminal = true;
        } else {
            recurse_into_nonterminal = false;
        }
    }

    (*rules_in_progress)[rule_index] = false;
    (*rules_visited)[rule_index] = true;

    return false;
}

const llama_grammar_rules & llama_grammar_get_rules(const struct llama_grammar * grammar) {
    return *grammar->rules;
}

llama_grammar_stacks & llama_grammar_get_stacks(struct llama_grammar * grammar) {
    return grammar->stacks;
}

static void llama_grammar_accept_chr(
        struct llama_grammar       & grammar,
        const llama_grammar_stack  & stack,
              uint32_t               chr,
              llama_grammar_stacks & new_stacks) {
    if (stack.empty()) {
        return;
    }

    const llama_grammar_element * pos = stack.back();

    // ignore if this turns into a token
    if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        return;
    }

    auto match = llama_grammar_match_char(pos, chr);
    if (match.first) {
        llama_grammar_stack new_stack(stack.begin(), stack.end() - 1);
        if (!llama_grammar_is_end_of_sequence(match.second)) {
            new_stack.push_back(match.second);
        }
        llama_grammar_advance_stack(*grammar.rules, new_stack, new_stacks);
    }
}

void llama_grammar_accept(struct llama_grammar * grammar, uint32_t chr) {
    llama_grammar_stacks stacks_new;
    stacks_new.reserve(grammar->stacks.size());

    for (const auto & stack : grammar->stacks) {
        llama_grammar_accept_chr(*grammar, stack, chr, stacks_new);
    }

    grammar->stacks = std::move(stacks_new);
}

// checks the code point at depth of each candidate (an index into the input) against the stack
// returns true when some match: they go to next, and the stacks that follow to next_stacks
static bool llama_grammar_reject_step(
        const llama_grammar_rules      & rules,
        const llama_grammar_stack      & stack,
        const llama_grammar_candidates & candidates,
        size_t                           depth,
        const std::vector<uint32_t>    & cur,
              std::vector<uint32_t>    & rejects,
              std::vector<uint32_t>    & next,
              llama_grammar_stacks     & next_stacks) {
    rejects.reserve(cur.size());

    if (stack.empty()) {
        for (const uint32_t i : cur) {
            const auto & tok = candidates[i];
            if (tok.code_points[depth] != 0 || tok.partial_utf8.n_remain != 0) {
                rejects.push_back(i);
            }
        }
        return false;
    }

    const llama_grammar_element * stack_pos = stack.back();

    // if the top of the stack is a token rule, then we only need to check the token id
    if (stack_pos->type == LLAMA_GRETYPE_TOKEN || stack_pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        for (const uint32_t i : cur) {
            const auto & tok = candidates[i];
            if (depth > 0) {
                // char rules already consumed part of this token, so it cannot match by id.
                // accept it only if they consumed all of it and did not end in a partial sequence.
                if (tok.code_points[depth] != 0 || tok.partial_utf8.n_remain != 0) {
                    rejects.push_back(i);
                }
            } else if (tok.partial_utf8.n_remain < 0 || !llama_grammar_match_token(stack_pos, tok.id).first) {
                rejects.push_back(i);
            }
        }
        return false;
    }

    next.reserve(cur.size());

    for (const uint32_t i : cur) {
        const auto & tok = candidates[i];
        if (tok.opaque) {
            // a token named by a token rule only matches token rules
            rejects.push_back(i);
        } else if (tok.code_points[depth] == 0) {
            // reached end of full codepoints in token, reject iff it ended in a partial sequence
            // that cannot satisfy this position in grammar
            if (tok.partial_utf8.n_remain != 0 &&
                    !llama_grammar_match_partial_char(stack_pos, tok.partial_utf8)) {
                rejects.push_back(i);
            }
        } else if (llama_grammar_match_char(stack_pos, tok.code_points[depth]).first) {
            next.push_back(i);
        } else {
            rejects.push_back(i);
        }
    }

    if (next.empty()) {
        return false;
    }

    const auto * stack_pos_after = llama_grammar_match_char(stack_pos, 0).second;

    // update top of stack to next element, if any
    llama_grammar_stack stack_after(stack.begin(), stack.end() - 1);
    if (!llama_grammar_is_end_of_sequence(stack_pos_after)) {
        stack_after.push_back(stack_pos_after);
    }
    llama_grammar_advance_stack(rules, stack_after, next_stacks);

    return true;
}

// the candidates that no stack accepts, each stack narrows the rejects of the previous one
// no recursion: a level per code point, a token from the GGUF can be long
static llama_grammar_candidates llama_grammar_reject_candidates(
        const llama_grammar_rules      & rules,
        const llama_grammar_stacks     & stacks,
        const llama_grammar_candidates & candidates) {
    GGML_ASSERT(!stacks.empty()); // REVIEW

    // a level checks the candidates that reach its code point against its stacks in turn
    struct level {
        llama_grammar_stacks  stacks;
        size_t                i;       // the stack in progress
        std::vector<uint32_t> cur;     // the candidates rejected by stacks[0, i)
        std::vector<uint32_t> rejects; // the rejects of stacks[i] at this code point
    };

    std::vector<uint32_t> all(candidates.size());
    std::iota(all.begin(), all.end(), 0u);

    std::vector<level> levels;
    levels.push_back({ stacks, 0, std::move(all), {} });

    while (true) {
        level & lv = levels.back();

        if (lv.i == lv.stacks.size() || lv.cur.empty()) {
            if (levels.size() == 1) {
                break;
            }
            // the rejects at the next code point belong to stacks[i] of the parent level
            level & parent = levels[levels.size() - 2];
            parent.rejects.insert(parent.rejects.end(), lv.cur.begin(), lv.cur.end());
            levels.pop_back();
            parent.cur = std::move(parent.rejects);
            parent.rejects = {};
            parent.i++;
            continue;
        }

        std::vector<uint32_t> rejects;
        std::vector<uint32_t> next;
        llama_grammar_stacks  next_stacks;

        if (!llama_grammar_reject_step(rules, lv.stacks[lv.i], candidates, levels.size() - 1, lv.cur, rejects, next, next_stacks)) {
            lv.cur = std::move(rejects);
            lv.i++;
            continue;
        }

        GGML_ASSERT(!next_stacks.empty());
        lv.rejects = std::move(rejects);
        levels.push_back({ std::move(next_stacks), 0, std::move(next), {} });
    }

    llama_grammar_candidates rejects;
    rejects.reserve(levels[0].cur.size());
    for (const uint32_t i : levels[0].cur) {
        rejects.push_back(candidates[i]);
    }
    return rejects;
}

llama_grammar_candidates llama_grammar_reject_candidates_for_stack(
        const llama_grammar_rules      & rules,
        const llama_grammar_stack      & stack,
        const llama_grammar_candidates & candidates) {
    return llama_grammar_reject_candidates(rules, llama_grammar_stacks{ stack }, candidates);
}

////////////////////

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
        const llama_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index) {
    const llama_grammar_element * pos;

    // copy rule definitions into vectors
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = rules[i]; pos->type != LLAMA_GRETYPE_END; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
    }

    // Validate that all rule references point to valid rules
    for (size_t i = 0; i < n_rules; i++) {
        for (const auto & elem : vec_rules[i]) {
            if (elem.type == LLAMA_GRETYPE_RULE_REF) {
                if (elem.value >= n_rules || vec_rules[elem.value].empty()) {
                    LLAMA_LOG_ERROR("invalid grammar: rule %zu references undefined rule %u\n", i, elem.value);
                    return nullptr;
                }
            }
        }
    }

    // Left-factor rules to reduce redundant parallel stacks
    llama_grammar_left_factor(vec_rules);

    // Check for left recursion (use post-factoring rule count)
    const size_t n_rules_total = vec_rules.size();
    std::vector<bool> rules_visited(n_rules_total);
    std::vector<bool> rules_in_progress(n_rules_total);
    std::vector<bool> rules_may_be_empty(n_rules_total);
    try {
        for (size_t i = 0; i < n_rules_total; i++) {
            if (rules_visited[i]) {
                continue;
            }
            if (llama_grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
                LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu", i);
                return nullptr;
            }
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("unsupported grammar: %s\n", err.what());
        return nullptr;
    }

    // loop over alternates of start rule to build initial stacks
    llama_grammar_stacks stacks;
    pos = vec_rules[start_rule_index].data();
    do {
        llama_grammar_stack stack;
        if (!llama_grammar_is_end_of_sequence(pos)) {
            // if alternate is nonempty, add to stack
            stack.push_back(pos);
        }
        llama_grammar_advance_stack(vec_rules, stack, stacks);
        while (!llama_grammar_is_end_of_sequence(pos)) {
            // scan to end of alternate def
            pos++;
        }
        if (pos->type == LLAMA_GRETYPE_ALT) {
            // there's another alternate def of this rule to process
            pos++;
        } else {
            break;
        }
    } while (true);

    auto opaque_tokens = llama_grammar_opaque_tokens(vec_rules);

    // Important: vec_rules has to be moved here, not copied, because stacks contains
    // pointers to elements of vec_rules. If vec_rules were copied into llama_grammar
    // then the pointers would be invalidated when the local vec_rules goes out of scope.
    return new llama_grammar {
        vocab,
        std::make_shared<const llama_grammar_rules>(std::move(vec_rules)),
        std::move(stacks),
        /* .partial_utf8 = */             {},
        /* .lazy = */                     false,
        /* .awaiting_trigger = */         false,
        /* .trigger_buffer = */           "",
        /* .trigger_buffer_positions = */ {},
        /* .trigger_tokens = */           {},
        /* .trigger_patterns = */         {},
        /* .opaque_tokens = */            std::move(opaque_tokens),
    };
}

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens) {
    llama_grammar_parser parser(vocab);

    // if there is a grammar, parse it
    // rules will be empty (default) if there are parse errors
    if (!parser.parse(grammar_str) || parser.rules.empty()) {
        LLAMA_LOG_ERROR("failed to parse grammar\n");
        return nullptr;
    }

    // Ensure that the grammar contains the start symbol
    if (parser.symbol_ids.find(grammar_root) == parser.symbol_ids.end()) {
        LLAMA_LOG_ERROR("grammar does not contain a '%s' symbol\n", grammar_root);
        return nullptr;
    }

    std::vector<const llama_grammar_element *> grammar_rules(parser.c_rules());

    const size_t n_rules = grammar_rules.size();
    const size_t start_rule_index = parser.symbol_ids.at(grammar_root);

    const llama_grammar_element * pos;

    // copy rule definitions into vectors
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = grammar_rules[i]; pos->type != LLAMA_GRETYPE_END; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
    }

    // Left-factor rules to reduce redundant parallel stacks
    llama_grammar_left_factor(vec_rules);

    // Check for left recursion (use post-factoring rule count)
    const size_t n_rules_total = vec_rules.size();
    std::vector<bool> rules_visited(n_rules_total);
    std::vector<bool> rules_in_progress(n_rules_total);
    std::vector<bool> rules_may_be_empty(n_rules_total);
    try {
        for (size_t i = 0; i < n_rules_total; i++) {
            if (rules_visited[i]) {
                continue;
            }
            if (llama_grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
                LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu\n", i);
                return nullptr;
            }
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("unsupported grammar: %s\n", err.what());
        return nullptr;
    }

    // loop over alternates of start rule to build initial stacks
    llama_grammar_stacks stacks;
    pos = vec_rules[start_rule_index].data();
    do {
        llama_grammar_stack stack;
        if (!llama_grammar_is_end_of_sequence(pos)) {
            // if alternate is nonempty, add to stack
            stack.push_back(pos);
        }
        llama_grammar_advance_stack(vec_rules, stack, stacks);
        while (!llama_grammar_is_end_of_sequence(pos)) {
            // scan to end of alternate def
            pos++;
        }
        if (pos->type == LLAMA_GRETYPE_ALT) {
            // there's another alternate def of this rule to process
            pos++;
        } else {
            break;
        }
    } while (true);

    std::vector<llama_token>    vec_trigger_tokens;
    std::vector<llama_grammar_trigger_pattern> vec_trigger_patterns;
    for (size_t i = 0; i < num_trigger_tokens; i++) {
        GGML_ASSERT(trigger_tokens != nullptr);
        vec_trigger_tokens.push_back(trigger_tokens[i]);
    }
    for (size_t i = 0; i < num_trigger_patterns; i++) {
        GGML_ASSERT(trigger_patterns != nullptr);
        auto & trigger = vec_trigger_patterns.emplace_back();
        trigger.pattern = trigger_patterns[i];
        trigger.regex = std::regex(trigger.pattern);
    }

    auto opaque_tokens = llama_grammar_opaque_tokens(vec_rules);

    // Important: vec_rules has to be moved here, not copied, because stacks contains
    // pointers to elements of vec_rules. If vec_rules were copied into llama_grammar
    // then the pointers would be invalidated when the local vec_rules goes out of scope.
    return new llama_grammar {
        vocab,
        std::make_shared<const llama_grammar_rules>(std::move(vec_rules)),
        std::move(stacks),
        /* .partial_utf8 = */             {},
        /* .lazy = */                     lazy,
        /* .awaiting_trigger = */         lazy,
        /* .trigger_buffer = */           "",
        /* .trigger_buffer_positions = */ {},
        std::move(vec_trigger_tokens),
        std::move(vec_trigger_patterns),
        std::move(opaque_tokens),
    };
}

void llama_grammar_free_impl(struct llama_grammar * grammar) {
    if (grammar == nullptr) {
        return;
    }

    delete grammar;
}

struct llama_grammar * llama_grammar_clone_impl(const struct llama_grammar & grammar) {
    return new llama_grammar(grammar);
}

//
// vocab-level decoded token cache and compact CSR codepoint prefix trie
//

struct llama_grammar_vocab_cache {
    static constexpr uint8_t FLAG_EOG          = 1u << 0;
    static constexpr uint8_t FLAG_EMPTY        = 1u << 1;
    static constexpr uint8_t FLAG_INVALID_UTF8 = 1u << 2;

    static constexpr uint8_t SUB_HAS_NON_ASCII = 1u << 0;
    static constexpr uint8_t SUB_HAS_PARTIAL   = 1u << 1;

    struct token_entry {
        uint32_t           cp_offset    = 0;
        llama_partial_utf8 partial_utf8 = { 0, 0 };
        uint8_t            flags        = 0;
    };

    struct partial_token {
        llama_token        id;
        llama_partial_utf8 partial_utf8;
    };

    struct trie_edge {
        uint32_t chr;
        uint32_t child;
    };

    struct trie_node {
        uint32_t edge_begin     = 0;
        uint32_t edge_end       = 0;
        uint32_t complete_begin = 0;
        uint32_t complete_end   = 0;
        uint32_t sub_end        = 0;
        uint32_t partial_begin  = 0;
        uint32_t partial_end    = 0;
        uint64_t sub_ascii_lo   = 0;
        uint64_t sub_ascii_hi   = 0;
        uint8_t  sub_flags      = 0;
    };

    uint32_t n_tokens = 0;

    std::vector<token_entry>   tokens;
    std::vector<uint32_t>      code_points_data;

    std::vector<trie_node>     nodes;
    std::vector<trie_edge>     edges;
    std::vector<llama_token>   trie_tokens;
    std::vector<partial_token> partial_tokens;

    uint32_t root_ascii_child[128];
};

static inline uint32_t ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0;
    while ((x & 1ULL) == 0) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

static inline uint32_t popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcountll(x));
#else
    uint32_t c = 0;
    while (x) {
        x &= x - 1;
        ++c;
    }
    return c;
#endif
}

struct llama_grammar_vocab_cache * llama_grammar_vocab_cache_init(const struct llama_vocab & vocab) {
    auto * cache = new llama_grammar_vocab_cache();
    const uint32_t n_tokens = vocab.n_tokens();
    cache->n_tokens = n_tokens;
    cache->tokens.resize(n_tokens);
    cache->code_points_data.reserve(static_cast<size_t>(n_tokens) * 6);
    std::fill_n(cache->root_ascii_child, 128, UINT32_MAX);

    std::vector<llama_token> valid_ids;
    valid_ids.reserve(n_tokens);

    for (uint32_t id = 0; id < n_tokens; ++id) {
        const llama_token tok = static_cast<llama_token>(id);
        auto & entry = cache->tokens[id];

        if (vocab.is_eog(tok)) {
            entry.flags = llama_grammar_vocab_cache::FLAG_EOG;
            continue;
        }

        const std::string & piece = vocab.token_to_piece(tok);
        if (piece.empty() || piece[0] == 0) {
            entry.flags = llama_grammar_vocab_cache::FLAG_EMPTY;
            continue;
        }

        auto decoded = llama_grammar_decode_utf8(piece, { 0, 0 });
        entry.cp_offset    = static_cast<uint32_t>(cache->code_points_data.size());
        entry.partial_utf8 = decoded.second;
        cache->code_points_data.insert(
            cache->code_points_data.end(),
            decoded.first.begin(),
            decoded.first.end());

        if (decoded.second.n_remain < 0) {
            entry.flags = llama_grammar_vocab_cache::FLAG_INVALID_UTF8;
            continue;
        }

        valid_ids.push_back(tok);
    }

    // Sort valid tokens lexicographically by their null-terminated decoded code points.
    // A lexicographically sorted sequence directly induces DFS preorder for the trie.
    const auto & tokens_ref = cache->tokens;
    const auto & cp_data    = cache->code_points_data;
    std::sort(valid_ids.begin(), valid_ids.end(), [&](llama_token a, llama_token b) {
        const uint32_t * pa = cp_data.data() + tokens_ref[a].cp_offset;
        const uint32_t * pb = cp_data.data() + tokens_ref[b].cp_offset;
        while (*pa == *pb && *pa != 0) {
            ++pa;
            ++pb;
        }
        if (*pa != *pb) {
            return *pa < *pb;
        }
        return a < b;
    });

    cache->nodes.reserve(valid_ids.size() * 2 + 1);
    cache->edges.reserve(valid_ids.size() * 2);
    cache->trie_tokens.reserve(valid_ids.size());

    cache->nodes.emplace_back(); // node 0 = root

    struct build_frame {
        uint32_t node_id;
        uint32_t depth;
        uint32_t lo;
        uint32_t hi;
        bool     close;
    };

    std::vector<build_frame> stack;
    stack.reserve(256);
    stack.push_back({ 0, 0, 0, static_cast<uint32_t>(valid_ids.size()), false });

    std::vector<build_frame> children_tmp;
    children_tmp.reserve(64);

    while (!stack.empty()) {
        const build_frame f = stack.back();
        stack.pop_back();

        if (f.close) {
            cache->nodes[f.node_id].sub_end = static_cast<uint32_t>(cache->trie_tokens.size());
            continue;
        }

        const uint32_t complete_begin = static_cast<uint32_t>(cache->trie_tokens.size());
        const uint32_t partial_begin  = static_cast<uint32_t>(cache->partial_tokens.size());

        // Tokens whose code_points end at f.depth come first because 0 < any non-zero code point.
        uint32_t pos = f.lo;
        while (pos < f.hi) {
            const llama_token id = valid_ids[pos];
            const uint32_t cp = cp_data[tokens_ref[id].cp_offset + f.depth];
            if (cp != 0) {
                break;
            }
            if (tokens_ref[id].partial_utf8.n_remain == 0) {
                cache->trie_tokens.push_back(id);
            } else {
                cache->partial_tokens.push_back({ id, tokens_ref[id].partial_utf8 });
            }
            ++pos;
        }

        const uint32_t complete_end = static_cast<uint32_t>(cache->trie_tokens.size());
        const uint32_t partial_end  = static_cast<uint32_t>(cache->partial_tokens.size());

        const uint32_t edge_begin = static_cast<uint32_t>(cache->edges.size());
        children_tmp.clear();

        while (pos < f.hi) {
            const uint32_t chr = cp_data[tokens_ref[valid_ids[pos]].cp_offset + f.depth];
            const uint32_t group_lo = pos;
            ++pos;
            while (pos < f.hi && cp_data[tokens_ref[valid_ids[pos]].cp_offset + f.depth] == chr) {
                ++pos;
            }
            const uint32_t child_id = static_cast<uint32_t>(cache->nodes.size());
            cache->nodes.emplace_back();
            cache->edges.push_back({ chr, child_id });
            if (f.node_id == 0 && chr < 128) {
                cache->root_ascii_child[chr] = child_id;
            }
            children_tmp.push_back({ child_id, f.depth + 1, group_lo, pos, false });
        }

        const uint32_t edge_end = static_cast<uint32_t>(cache->edges.size());

        auto & nd = cache->nodes[f.node_id];
        nd.edge_begin     = edge_begin;
        nd.edge_end       = edge_end;
        nd.complete_begin = complete_begin;
        nd.complete_end   = complete_end;
        nd.sub_end        = complete_end;
        nd.partial_begin  = partial_begin;
        nd.partial_end    = partial_end;

        if (!children_tmp.empty()) {
            stack.push_back({ f.node_id, f.depth, 0, 0, true });
            for (size_t ci = children_tmp.size(); ci-- > 0; ) {
                stack.push_back(children_tmp[ci]);
            }
        }
    }

    // Bottom-up propagation of subtree character summaries.
    // Every child_id > parent_id by construction, so reverse index order is postorder.
    for (size_t u = cache->nodes.size(); u-- > 0; ) {
        auto & nd = cache->nodes[u];
        uint64_t alo = 0;
        uint64_t ahi = 0;
        uint8_t  sflags = (nd.partial_begin < nd.partial_end) ? llama_grammar_vocab_cache::SUB_HAS_PARTIAL : 0;

        for (uint32_t ei = nd.edge_begin; ei < nd.edge_end; ++ei) {
            const auto & e = cache->edges[ei];
            if (e.chr < 64) {
                alo |= (1ULL << e.chr);
            } else if (e.chr < 128) {
                ahi |= (1ULL << (e.chr - 64));
            } else {
                sflags |= llama_grammar_vocab_cache::SUB_HAS_NON_ASCII;
            }
            const auto & ch = cache->nodes[e.child];
            alo    |= ch.sub_ascii_lo;
            ahi    |= ch.sub_ascii_hi;
            sflags |= ch.sub_flags;
        }

        nd.sub_ascii_lo = alo;
        nd.sub_ascii_hi = ahi;
        nd.sub_flags    = sflags;
    }

    return cache;
}

void llama_grammar_vocab_cache_free(struct llama_grammar_vocab_cache * cache) {
    delete cache;
}

namespace {

struct char_matcher {
    uint64_t                      ascii_lo           = 0;
    uint64_t                      ascii_hi           = 0;
    const llama_grammar_element * pos                = nullptr;
    const llama_grammar_element * after              = nullptr;
    bool                          is_positive        = false;
    bool                          is_any             = false;
    bool                          has_non_ascii_spec = false;

    bool all_non_ascii_allowed() const {
        if (is_any) {
            return true;
        }
        return !is_positive && !has_non_ascii_spec;
    }

    inline bool match(uint32_t chr) const {
        if (chr < 64) {
            return ((ascii_lo >> chr) & 1ULL) != 0;
        }
        if (chr < 128) {
            return ((ascii_hi >> (chr - 64)) & 1ULL) != 0;
        }
        if (is_any) {
            return true;
        }
        if (!has_non_ascii_spec) {
            return !is_positive;
        }
        return llama_grammar_match_char(pos, chr).first;
    }
};

static char_matcher compile_char_matcher(const llama_grammar_element * pos) {
    char_matcher m;
    m.pos         = pos;
    m.is_any      = (pos->type == LLAMA_GRETYPE_CHAR_ANY);
    m.is_positive = (pos->type == LLAMA_GRETYPE_CHAR || m.is_any);
    GGML_ASSERT(m.is_positive || pos->type == LLAMA_GRETYPE_CHAR_NOT);

    if (m.is_any) {
        m.ascii_lo = ~0ULL;
        m.ascii_hi = ~0ULL;
        m.after    = llama_grammar_match_char(pos, 0).second;
        return m;
    }

    uint64_t lo = 0;
    uint64_t hi = 0;
    const llama_grammar_element * p = pos;
    do {
        uint32_t a = p->value;
        uint32_t b = a;
        if (p[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            b = p[1].value;
            p += 2;
        } else {
            p += 1;
        }
        if (a <= b) {
            if (b >= 128) {
                m.has_non_ascii_spec = true;
            }
            if (a < 128) {
                const uint32_t hi_cap = std::min<uint32_t>(b, 127);
                for (uint32_t c = a; c <= hi_cap; ++c) {
                    if (c < 64) {
                        lo |= (1ULL << c);
                    } else {
                        hi |= (1ULL << (c - 64));
                    }
                }
            }
        }
    } while (p->type == LLAMA_GRETYPE_CHAR_ALT);

    m.after    = p;
    m.ascii_lo = m.is_positive ? lo : ~lo;
    m.ascii_hi = m.is_positive ? hi : ~hi;
    return m;
}

struct grammar_stack_hash {
    size_t operator()(const llama_grammar_stack & s) const {
        size_t h = 14695981039346656037ULL;
        for (const auto * p : s) {
            h ^= std::hash<const void *>{}(p);
            h *= 1099511628211ULL;
        }
        return h;
    }
};

struct trie_eval_scratch {
    uint32_t                                   gen = 0;
    std::vector<uint32_t>                      accepted_gen;
    std::vector<uint32_t>                      full_node_gen;
    std::vector<uint32_t>                      vis_node_gen;
    std::vector<uint64_t>                      vis_state_mask;
    std::vector<std::pair<uint32_t, uint32_t>> work;

    void prepare(uint32_t n_tokens, uint32_t n_nodes) {
        if (accepted_gen.size() < n_tokens) {
            accepted_gen.assign(n_tokens, 0);
        }
        if (full_node_gen.size() < n_nodes) {
            full_node_gen.assign(n_nodes, 0);
            vis_node_gen.assign(n_nodes, 0);
            vis_state_mask.assign(n_nodes, 0);
        }
        ++gen;
        if (gen == 0) {
            std::fill(accepted_gen.begin(), accepted_gen.end(), 0);
            std::fill(full_node_gen.begin(), full_node_gen.end(), 0);
            std::fill(vis_node_gen.begin(), vis_node_gen.end(), 0);
            gen = 1;
        }
        work.clear();
    }
};

} // namespace

static void llama_grammar_apply_trie(
        const llama_grammar             & grammar,
        const llama_grammar_vocab_cache & cache,
              bool                        allow_eog,
              llama_token_data_array    * cur_p) {
    GGML_ASSERT(!grammar.stacks.empty());

    const auto & rules = *grammar.rules;

    thread_local trie_eval_scratch scratch;
    scratch.prepare(cache.n_tokens, static_cast<uint32_t>(cache.nodes.size()));
    const uint32_t gen = scratch.gen;

    struct state_info {
        llama_grammar_stack   stack;
        bool                  is_accept_only = false;
        bool                  is_self_loop   = false;
        bool                  next_computed  = false;
        char_matcher          matcher;
        std::vector<uint32_t> next_state_ids;
    };

    std::vector<state_info> states;
    states.reserve(32);
    std::unordered_map<llama_grammar_stack, uint32_t, grammar_stack_hash> state_map;
    state_map.reserve(64);

    auto get_or_add_state = [&](const llama_grammar_stack & s) -> uint32_t {
        auto it = state_map.find(s);
        if (it != state_map.end()) {
            return it->second;
        }
        const uint32_t sid = static_cast<uint32_t>(states.size());
        state_map.emplace(s, sid);

        state_info info;
        info.stack = s;
        if (s.empty()) {
            info.is_accept_only = true;
        } else {
            const auto t = s.back()->type;
            if (t == LLAMA_GRETYPE_TOKEN || t == LLAMA_GRETYPE_TOKEN_NOT) {
                info.is_accept_only = true;
            } else {
                info.matcher = compile_char_matcher(s.back());
            }
        }
        states.push_back(std::move(info));
        return sid;
    };

    auto ensure_next = [&](uint32_t sid) {
        if (states[sid].next_computed) {
            return;
        }
        const auto & s = states[sid].stack;
        const auto * stack_pos_after = states[sid].matcher.after;

        llama_grammar_stack stack_after(s.begin(), s.end() - 1);
        if (!llama_grammar_is_end_of_sequence(stack_pos_after)) {
            stack_after.push_back(stack_pos_after);
        }

        llama_grammar_stacks next_stacks;
        llama_grammar_advance_stack(rules, stack_after, next_stacks);

        std::vector<uint32_t> next_ids;
        next_ids.reserve(next_stacks.size());
        bool self_loop = false;
        for (const auto & ns : next_stacks) {
            const uint32_t nsid = get_or_add_state(ns);
            if (nsid == sid) {
                self_loop = true;
            }
            next_ids.push_back(nsid);
        }

        states[sid].next_state_ids = std::move(next_ids);
        states[sid].is_self_loop   = self_loop;
        states[sid].next_computed  = true;
    };

    std::vector<const llama_grammar_element *> root_token_rules;

    // Seed root (node 0) with initial grammar stacks.
    if (allow_eog) {
        const auto & root_nd = cache.nodes[0];
        for (uint32_t ti = root_nd.complete_begin; ti < root_nd.complete_end; ++ti) {
            scratch.accepted_gen[cache.trie_tokens[ti]] = gen;
        }
    }

    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            continue;
        }
        const auto t = stack.back()->type;
        if (t == LLAMA_GRETYPE_TOKEN || t == LLAMA_GRETYPE_TOKEN_NOT) {
            root_token_rules.push_back(stack.back());
        } else {
            const uint32_t sid = get_or_add_state(stack);
            scratch.work.emplace_back(0u, sid);
        }
    }

    std::unordered_set<uint64_t> vis_overflow;

    auto push_work = [&](uint32_t node_id, uint32_t sid) {
        if (scratch.full_node_gen[node_id] == gen) {
            return;
        }
        if (sid < 64) {
            if (scratch.vis_node_gen[node_id] == gen) {
                const uint64_t bit = 1ULL << sid;
                if ((scratch.vis_state_mask[node_id] & bit) != 0) {
                    return;
                }
                scratch.vis_state_mask[node_id] |= bit;
            } else {
                scratch.vis_node_gen[node_id]   = gen;
                scratch.vis_state_mask[node_id] = 1ULL << sid;
            }
        } else {
            const uint64_t key = (static_cast<uint64_t>(node_id) << 32) | sid;
            if (!vis_overflow.insert(key).second) {
                return;
            }
        }
        scratch.work.emplace_back(node_id, sid);
    };

    const auto * edges_data = cache.edges.data();
    const auto * toks_data  = cache.trie_tokens.data();
    const auto * pt_data    = cache.partial_tokens.data();
    auto       * acc_gen    = scratch.accepted_gen.data();

    while (!scratch.work.empty()) {
        const auto [node_id, sid] = scratch.work.back();
        scratch.work.pop_back();

        if (scratch.full_node_gen[node_id] == gen) {
            continue;
        }

        const auto & nd = cache.nodes[node_id];

        if (states[sid].is_accept_only) {
            for (uint32_t ti = nd.complete_begin; ti < nd.complete_end; ++ti) {
                acc_gen[toks_data[ti]] = gen;
            }
            continue;
        }

        // Compute transitions lazily before checking self-loop subtree acceptance.
        if (nd.edge_begin < nd.edge_end) {
            ensure_next(sid);
        }

        const auto & st = states[sid];
        const auto & m  = st.matcher;

        // fast subtree acceptance: a self-loop state whose subtree edges all match it accepts every token in the subtree
        if (st.is_self_loop &&
            (nd.sub_flags & llama_grammar_vocab_cache::SUB_HAS_PARTIAL) == 0 &&
            (nd.sub_ascii_lo & ~m.ascii_lo) == 0 &&
            (nd.sub_ascii_hi & ~m.ascii_hi) == 0 &&
            ((nd.sub_flags & llama_grammar_vocab_cache::SUB_HAS_NON_ASCII) == 0 || m.all_non_ascii_allowed())) {
            for (uint32_t ti = nd.complete_begin; ti < nd.sub_end; ++ti) {
                acc_gen[toks_data[ti]] = gen;
            }
            scratch.full_node_gen[node_id] = gen;
            continue;
        }

        // Complete tokens ending at this node are accepted by any char state.
        for (uint32_t ti = nd.complete_begin; ti < nd.complete_end; ++ti) {
            acc_gen[toks_data[ti]] = gen;
        }

        // Partial UTF-8 tokens ending at this node must satisfy partial char matching.
        for (uint32_t pi = nd.partial_begin; pi < nd.partial_end; ++pi) {
            const auto & pt = pt_data[pi];
            if (acc_gen[pt.id] != gen && llama_grammar_match_partial_char(m.pos, pt.partial_utf8)) {
                acc_gen[pt.id] = gen;
            }
        }

        if (nd.edge_begin == nd.edge_end) {
            continue;
        }

        const auto & next_ids = st.next_state_ids;
        const uint32_t n_edges = nd.edge_end - nd.edge_begin;

        // Direct lookup path for positive ASCII-only char sets (e.g. '{', '"', [0-9], ws).
        if (m.is_positive && !m.is_any && !m.has_non_ascii_spec) {
            if (node_id == 0) {
                uint64_t bits = m.ascii_lo;
                while (bits) {
                    const uint32_t c = ctz64(bits);
                    bits &= bits - 1;
                    const uint32_t child = cache.root_ascii_child[c];
                    if (child != UINT32_MAX) {
                        for (uint32_t nsid : next_ids) {
                            push_work(child, nsid);
                        }
                    }
                }
                bits = m.ascii_hi;
                while (bits) {
                    const uint32_t c = 64u + ctz64(bits);
                    bits &= bits - 1;
                    const uint32_t child = cache.root_ascii_child[c];
                    if (child != UINT32_MAX) {
                        for (uint32_t nsid : next_ids) {
                            push_work(child, nsid);
                        }
                    }
                }
                continue;
            }

            const uint32_t n_allowed = popcount64(m.ascii_lo) + popcount64(m.ascii_hi);
            if (n_edges > 16 && n_allowed * 4 < n_edges) {
                const auto * eb = edges_data + nd.edge_begin;
                const auto * ee = edges_data + nd.edge_end;
                auto probe_char = [&](uint32_t c) {
                    const auto * it = std::lower_bound(eb, ee, c,
                        [](const llama_grammar_vocab_cache::trie_edge & e, uint32_t val) {
                            return e.chr < val;
                        });
                    if (it != ee && it->chr == c) {
                        for (uint32_t nsid : next_ids) {
                            push_work(it->child, nsid);
                        }
                    }
                };
                uint64_t bits = m.ascii_lo;
                while (bits) {
                    const uint32_t c = ctz64(bits);
                    bits &= bits - 1;
                    probe_char(c);
                }
                bits = m.ascii_hi;
                while (bits) {
                    const uint32_t c = 64u + ctz64(bits);
                    bits &= bits - 1;
                    probe_char(c);
                }
                continue;
            }
        }

        // General scan over outgoing edges of node_id.
        for (uint32_t ei = nd.edge_begin; ei < nd.edge_end; ++ei) {
            const auto & e = edges_data[ei];
            if (m.match(e.chr)) {
                for (uint32_t nsid : next_ids) {
                    push_work(e.child, nsid);
                }
            }
        }
    }

    const bool has_opaque      = !grammar.opaque_tokens.empty();
    const bool has_token_rules = !root_token_rules.empty();
    const auto * tok_entries   = cache.tokens.data();

    for (size_t i = 0; i < cur_p->size; ++i) {
        const llama_token id = cur_p->data[i].id;
        const auto & entry = tok_entries[id];

        if (entry.flags & llama_grammar_vocab_cache::FLAG_EOG) {
            if (!allow_eog) {
                cur_p->data[i].logit = -INFINITY;
            }
            continue;
        }
        if (entry.flags & (llama_grammar_vocab_cache::FLAG_EMPTY | llama_grammar_vocab_cache::FLAG_INVALID_UTF8)) {
            cur_p->data[i].logit = -INFINITY;
            continue;
        }

        bool ok = false;
        if (!has_opaque || !llama_grammar_is_opaque(grammar, id)) {
            ok = (acc_gen[id] == gen);
        }
        if (!ok && has_token_rules) {
            for (const auto * pos : root_token_rules) {
                if (llama_grammar_match_token(pos, id).first) {
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) {
            cur_p->data[i].logit = -INFINITY;
        }
    }
}

void llama_grammar_apply_impl(const struct llama_grammar & grammar, llama_token_data_array * cur_p) {
    GGML_ASSERT(grammar.vocab != nullptr);

    if (grammar.awaiting_trigger) {
        return;
    }

    bool allow_eog = false;
    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            allow_eog = true;
            break;
        }
    }

    // Fast path when not mid-UTF-8 sequence: use the lazily cached decoded vocab and prefix trie.
    if (grammar.partial_utf8.n_remain == 0) {
        const auto & cache = grammar.vocab->grammar_cache();

        // For large candidate sets (e.g. full-vocab passes), traverse the codepoint prefix trie.
        if (cur_p->size >= 512) {
            llama_grammar_apply_trie(grammar, cache, allow_eog, cur_p);
            return;
        }

        // small candidate sets reuse the pre-decoded code points and skip the trie
        llama_grammar_candidates candidates_grammar;
        candidates_grammar.reserve(cur_p->size);

        const auto * tok_entries = cache.tokens.data();
        const auto * cp_data     = cache.code_points_data.data();

        for (size_t i = 0; i < cur_p->size; ++i) {
            const llama_token id = cur_p->data[i].id;
            const auto & entry   = tok_entries[id];

            if (entry.flags & llama_grammar_vocab_cache::FLAG_EOG) {
                if (!allow_eog) {
                    cur_p->data[i].logit = -INFINITY;
                }
            } else if (entry.flags & llama_grammar_vocab_cache::FLAG_EMPTY) {
                cur_p->data[i].logit = -INFINITY;
            } else {
                candidates_grammar.push_back({
                    i,
                    cp_data + entry.cp_offset,
                    entry.partial_utf8,
                    id,
                    llama_grammar_is_opaque(grammar, id),
                });
            }
        }

        const auto rejects = llama_grammar_reject_candidates(*grammar.rules, grammar.stacks, candidates_grammar);
        for (const auto & reject : rejects) {
            cur_p->data[reject.index].logit = -INFINITY;
        }
        return;
    }

    std::vector<std::pair<std::vector<uint32_t>, llama_partial_utf8>> candidates_decoded;
    candidates_decoded.reserve(cur_p->size);

    llama_grammar_candidates candidates_grammar;
    candidates_grammar.reserve(cur_p->size);

    for (size_t i = 0; i < cur_p->size; ++i) {
        const llama_token id      = cur_p->data[i].id;
        const std::string & piece = grammar.vocab->token_to_piece(id);

        if (grammar.vocab->is_eog(id)) {
            if (!allow_eog) {
                cur_p->data[i].logit = -INFINITY;
            }
        } else if (piece.empty() || piece[0] == 0) {
            cur_p->data[i].logit = -INFINITY;
        } else {
            candidates_decoded.push_back(llama_grammar_decode_utf8(piece, grammar.partial_utf8));
            candidates_grammar.push_back({ i, candidates_decoded.back().first.data(), candidates_decoded.back().second, id,
                                           llama_grammar_is_opaque(grammar, id) });
        }
    }

    const auto rejects = llama_grammar_reject_candidates(*grammar.rules, grammar.stacks, candidates_grammar);
    for (const auto & reject : rejects) {
        cur_p->data[reject.index].logit = -INFINITY;
    }
}

void llama_grammar_accept_impl(struct llama_grammar & grammar, llama_token token) {
    GGML_ASSERT(grammar.vocab != nullptr);

    const auto & piece = grammar.vocab->token_to_piece(token);

    if (grammar.awaiting_trigger) {
        if (std::find(grammar.trigger_tokens.begin(), grammar.trigger_tokens.end(), token) != grammar.trigger_tokens.end()) {
            grammar.awaiting_trigger = false;
            grammar.trigger_buffer.clear();
            llama_grammar_accept_token(grammar, token, piece);
            LLAMA_LOG_DEBUG("Grammar triggered on token %u (`%s`)", token, piece.c_str());
            return;
        } else {
            auto position = std::make_pair(grammar.trigger_buffer.size(), grammar.trigger_buffer.size() + piece.size());
            grammar.trigger_buffer_positions.push_back(std::make_pair(token, position));
            grammar.trigger_buffer += piece;

            for (const auto & trigger_pattern : grammar.trigger_patterns) {
                auto start = trigger_pattern.find(grammar.trigger_buffer);
                if (start != std::string::npos) {
                    grammar.awaiting_trigger = false;

                    // replay tokens that overlap with [start, end)
                    for (const auto & [tok, tok_pos] : grammar.trigger_buffer_positions) {
                        auto [tok_start, tok_end] = tok_pos;
                        if (tok_end <= start) {
                            continue;
                        }

                        size_t piece_start = (tok_start < start) ? start : tok_start; // allow for partial token pieces
                        size_t piece_len = tok_end - piece_start;
                        auto tok_piece = grammar.trigger_buffer.substr(piece_start, piece_len);
                        llama_grammar_accept_token(grammar, tok, tok_piece);
                    }

                    auto constrained_str = grammar.trigger_buffer.substr(start);
                    grammar.trigger_buffer.clear();
                    grammar.trigger_buffer_positions.clear();
                    LLAMA_LOG_DEBUG("Grammar triggered on regex: '%s'\n", constrained_str.c_str());
                    return;
                }
            }
            LLAMA_LOG_DEBUG("Grammar still awaiting trigger after token %d (`%s`)\n", token, piece.c_str());
            return;
        }
    }

    if (grammar.vocab->is_eog(token)) {
        for (const auto & stack : grammar.stacks) {
            if (stack.empty()) {
                return;
            }
        }
        GGML_ABORT("fatal error");
    }

    llama_grammar_accept_token(grammar, token, piece);
}

void llama_grammar_accept_str(struct llama_grammar & grammar, const std::string & piece) {
    // Note terminating 0 in decoded string
    const auto   decoded     = llama_grammar_decode_utf8(piece, grammar.partial_utf8);
    const auto & code_points = decoded.first;

    for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
        llama_grammar_accept(&grammar, *it);
    }

    grammar.partial_utf8 = decoded.second;
    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece);
    }
}

void llama_grammar_accept_token(struct llama_grammar & grammar, llama_token token, const std::string & piece) {
    // Note terminating 0 in decoded string
    const auto   decoded     = llama_grammar_decode_utf8(piece, grammar.partial_utf8);
    const auto & code_points = decoded.first;

    // the mask rejects a piece that does not continue a partial character, so accepting one has to fail too
    if (decoded.second.n_remain < 0) {
        throw std::runtime_error("Invalid UTF-8 continuation in piece: " + piece + " (" + std::to_string(token) + ")");
    }

    const bool opaque = llama_grammar_is_opaque(grammar, token);

    llama_grammar_stacks stacks_new;
    stacks_new.reserve(grammar.stacks.size());

    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            continue;
        }

        const llama_grammar_element * pos = stack.back();

        if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
            auto match = llama_grammar_match_token(pos, token);
            if (match.first) {
                llama_grammar_stack new_stack(stack.begin(), stack.end() - 1);
                if (!llama_grammar_is_end_of_sequence(match.second)) {
                    new_stack.push_back(match.second);
                }
                llama_grammar_advance_stack(*grammar.rules, new_stack, stacks_new);
            }
        } else if (!opaque) {
            llama_grammar_stacks current_stacks = {stack};

            for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
                llama_grammar_stacks next_stacks;

                for (const auto & cur_stack : current_stacks) {
                    llama_grammar_accept_chr(grammar, cur_stack, *it, next_stacks);
                }

                current_stacks = std::move(next_stacks);
                if (current_stacks.empty()) {
                    break;
                }
            }

            for (auto & surviving_stack : current_stacks) {
                if (std::find(stacks_new.begin(), stacks_new.end(), surviving_stack) == stacks_new.end()) {
                    stacks_new.emplace_back(surviving_stack);
                }
            }
        }
    }

    grammar.stacks = std::move(stacks_new);
    grammar.partial_utf8 = decoded.second;

    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece + " (" + std::to_string(token) + ")");
    }
}

