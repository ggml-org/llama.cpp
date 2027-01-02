#include "llama-grammar.h"

#include "llama-impl.h"
#include "llama-vocab.h"
#include "llama-sampler.h"

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <numeric>
#include <stdexcept>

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

static llama_partial_utf8 llama_grammar_decode_utf8_into(
        const std::string     & src,
        llama_partial_utf8      partial_start,
        std::vector<uint32_t> & code_points) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };
    const char * pos   = src.c_str();
    const size_t start = code_points.size();

    uint32_t value    = partial_start.value;
    int      n_remain = partial_start.n_remain;

    // continue previous decode, if applicable
    while (*pos != 0 && n_remain > 0) {
        uint8_t next_byte = static_cast<uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            // invalid sequence, abort
            code_points.push_back(0);
            return llama_partial_utf8{ 0, -1 };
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
            code_points.resize(start);
            code_points.push_back(0);
            return llama_partial_utf8{ 0, n_remain };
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

    return llama_partial_utf8{ value, n_remain };
}

std::pair<std::vector<uint32_t>, llama_partial_utf8> llama_grammar_decode_utf8(
        const std::string  & src,
        llama_partial_utf8   partial_start) {
    std::vector<uint32_t> code_points;
    // common english strings have the same number of codepoints and bytes. `+ 1` for the terminating 0.
    code_points.reserve(src.size() + 1);
    const auto partial = llama_grammar_decode_utf8_into(src, partial_start, code_points);
    return std::make_pair(std::move(code_points), partial);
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

enum llama_grammar_token_flags : uint8_t {
    LLAMA_GRAMMAR_TOKEN_EOG           = 1 << 0,
    LLAMA_GRAMMAR_TOKEN_EMPTY         = 1 << 1,
    LLAMA_GRAMMAR_TOKEN_OPAQUE        = 1 << 2,
    LLAMA_GRAMMAR_TOKEN_HAS_NON_ASCII = 1 << 3,
};

enum llama_grammar_non_ascii_mode : uint8_t {
    LLAMA_GRAMMAR_NON_ASCII_NONE  = 0,
    LLAMA_GRAMMAR_NON_ASCII_ALL   = 1,
    LLAMA_GRAMMAR_NON_ASCII_CHECK = 2,
};

struct llama_grammar_char_mask {
    uint64_t                      lo        = 0; // code points 0..63
    uint64_t                      hi        = 0; // code points 64..127
    llama_grammar_non_ascii_mode  non_ascii = LLAMA_GRAMMAR_NON_ASCII_NONE;
    const llama_grammar_element * next_pos  = nullptr;

    bool test_ascii(uint32_t cp) const {
        return cp < 64 ? ((lo >> cp) & 1ULL) != 0 : ((hi >> (cp - 64)) & 1ULL) != 0;
    }
};

static inline uint64_t llama_grammar_bit_range_mask(uint32_t a, uint32_t b) {
    const uint32_t count = b - a + 1;
    const uint64_t bits  = (count == 64) ? ~uint64_t(0) : ((uint64_t(1) << count) - 1);
    return bits << a;
}

static llama_grammar_char_mask llama_grammar_build_char_mask(const llama_grammar_element * pos) {
    const bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;
    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT); // NOLINT

    uint64_t found_lo             = 0;
    uint64_t found_hi             = 0;
    bool     found_all_non_ascii  = false;
    bool     has_non_ascii_clause = false;

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            const uint32_t a = pos->value;
            const uint32_t b = pos[1].value;
            if (a <= b) {
                if (b >= 128) {
                    has_non_ascii_clause = true;
                }
                if (a < 128) {
                    const uint32_t hi_c = b < 127 ? b : 127;
                    if (a < 64) {
                        found_lo |= llama_grammar_bit_range_mask(a, hi_c < 63 ? hi_c : 63);
                    }
                    if (hi_c >= 64) {
                        found_hi |= llama_grammar_bit_range_mask(a > 64 ? a - 64 : 0, hi_c - 64);
                    }
                }
            }
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            found_lo            = ~uint64_t(0);
            found_hi            = ~uint64_t(0);
            found_all_non_ascii = true;
            pos += 1;
        } else {
            const uint32_t c = pos->value;
            if (c < 64) {
                found_lo |= uint64_t(1) << c;
            } else if (c < 128) {
                found_hi |= uint64_t(1) << (c - 64);
            } else {
                has_non_ascii_clause = true;
            }
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    llama_grammar_char_mask mask;
    mask.next_pos = pos;
    if (is_positive_char) {
        mask.lo = found_lo;
        mask.hi = found_hi;
        if (found_all_non_ascii) {
            mask.non_ascii = LLAMA_GRAMMAR_NON_ASCII_ALL;
        } else if (has_non_ascii_clause) {
            mask.non_ascii = LLAMA_GRAMMAR_NON_ASCII_CHECK;
        } else {
            mask.non_ascii = LLAMA_GRAMMAR_NON_ASCII_NONE;
        }
    } else {
        mask.lo = ~found_lo;
        mask.hi = ~found_hi;
        if (found_all_non_ascii) {
            mask.non_ascii = LLAMA_GRAMMAR_NON_ASCII_NONE;
        } else if (has_non_ascii_clause) {
            mask.non_ascii = LLAMA_GRAMMAR_NON_ASCII_CHECK;
        } else {
            mask.non_ascii = LLAMA_GRAMMAR_NON_ASCII_ALL;
        }
    }

    return mask;
}

static inline bool llama_grammar_match_char_fast(
        const llama_grammar_element   * stack_pos,
        const llama_grammar_char_mask & mask,
        uint32_t                        cp) {
    if (cp < 128) {
        return mask.test_ascii(cp);
    }
    if (mask.non_ascii == LLAMA_GRAMMAR_NON_ASCII_NONE) {
        return false;
    }
    if (mask.non_ascii == LLAMA_GRAMMAR_NON_ASCII_ALL) {
        return true;
    }
    return llama_grammar_match_char(stack_pos, cp).first;
}

static std::shared_ptr<const llama_grammar_token_cache> llama_grammar_build_token_cache(
        const llama_grammar & grammar) {
    const llama_vocab & vocab    = *grammar.vocab;
    const uint32_t      n_tokens = vocab.n_tokens();

    auto cache = std::make_shared<llama_grammar_token_cache>();
    cache->entries.resize(n_tokens);
    cache->code_points.reserve(static_cast<size_t>(n_tokens) * 7);

    for (uint32_t id = 0; id < n_tokens; ++id) {
        const llama_token tok_id = static_cast<llama_token>(id);
        auto & entry = cache->entries[id];

        if (vocab.is_eog(tok_id)) {
            entry = { 0, 0, 0, 0, 0, 0, LLAMA_GRAMMAR_TOKEN_EOG };
            continue;
        }

        const std::string & piece = vocab.token_to_piece(tok_id);
        if (piece.empty() || piece[0] == 0) {
            entry = { 0, 0, 0, 0, 0, 0, LLAMA_GRAMMAR_TOKEN_EMPTY };
            continue;
        }

        uint8_t flags = 0;
        if (llama_grammar_is_opaque(grammar, tok_id)) {
            flags |= LLAMA_GRAMMAR_TOKEN_OPAQUE;
        }

        const size_t cp_offset = cache->code_points.size();
        if (cp_offset > std::numeric_limits<uint32_t>::max()) {
            return nullptr;
        }

        const auto partial = llama_grammar_decode_utf8_into(piece, {}, cache->code_points);

        uint64_t ascii_lo = 0;
        uint64_t ascii_hi = 0;
        for (size_t j = cp_offset; cache->code_points[j] != 0; ++j) {
            const uint32_t cp = cache->code_points[j];
            if (cp < 64) {
                ascii_lo |= uint64_t(1) << cp;
            } else if (cp < 128) {
                ascii_hi |= uint64_t(1) << (cp - 64);
            } else {
                flags |= LLAMA_GRAMMAR_TOKEN_HAS_NON_ASCII;
            }
        }

        entry = {
            ascii_lo,
            ascii_hi,
            static_cast<uint32_t>(cp_offset),
            cache->code_points[cp_offset],
            partial.value,
            static_cast<int8_t>(partial.n_remain),
            flags,
        };
    }

    return cache;
}

static inline int llama_grammar_stack_priority(const llama_grammar_stack & stack) {
    if (stack.empty()) {
        return 3;
    }
    const llama_grammar_element * pos = stack.back();
    switch (pos->type) {
        case LLAMA_GRETYPE_CHAR_ANY:
        case LLAMA_GRETYPE_CHAR_NOT:
            return 0;
        case LLAMA_GRETYPE_CHAR:
            return pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER ? 1 : 2;
        default:
            return 3;
    }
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

    const llama_grammar_char_mask mask = llama_grammar_build_char_mask(stack_pos);

    bool has_next_stacks = false;
    bool is_self_loop    = false;
    if (cur.size() >= 64) {
        llama_grammar_stack stack_after(stack.begin(), stack.end() - 1);
        if (!llama_grammar_is_end_of_sequence(mask.next_pos)) {
            stack_after.push_back(mask.next_pos);
        }
        llama_grammar_advance_stack(rules, stack_after, next_stacks);
        has_next_stacks = true;
        is_self_loop    = std::find(next_stacks.begin(), next_stacks.end(), stack) != next_stacks.end();
    }

    next.reserve(cur.size());

    if (is_self_loop) {
        // bound lookahead at depth > 0 to avoid quadratic scans on long tokens ending in a mismatch
        const size_t d_limit = depth == 0 ? std::numeric_limits<size_t>::max() : depth + 33;
        for (const uint32_t i : cur) {
            const auto & tok = candidates[i];
            if (tok.opaque) {
                rejects.push_back(i);
            } else {
                const uint32_t cp = tok.code_points[depth];
                if (cp == 0) {
                    if (tok.partial_utf8.n_remain != 0 &&
                            !llama_grammar_match_partial_char(stack_pos, tok.partial_utf8)) {
                        rejects.push_back(i);
                    }
                } else if (llama_grammar_match_char_fast(stack_pos, mask, cp)) {
                    size_t d         = depth + 1;
                    bool   all_match = true;
                    while (const uint32_t cp_next = tok.code_points[d]) {
                        if (d >= d_limit || !llama_grammar_match_char_fast(stack_pos, mask, cp_next)) {
                            all_match = false;
                            break;
                        }
                        ++d;
                    }
                    if (!all_match || (tok.partial_utf8.n_remain != 0 &&
                            !llama_grammar_match_partial_char(stack_pos, tok.partial_utf8))) {
                        next.push_back(i);
                    }
                } else {
                    rejects.push_back(i);
                }
            }
        }
    } else {
        for (const uint32_t i : cur) {
            const auto & tok = candidates[i];
            if (tok.opaque) {
                // a token named by a token rule only matches token rules
                rejects.push_back(i);
            } else {
                const uint32_t cp = tok.code_points[depth];
                if (cp == 0) {
                    // reached end of full codepoints in token, reject iff it ended in a partial sequence
                    // that cannot satisfy this position in grammar
                    if (tok.partial_utf8.n_remain != 0 &&
                            !llama_grammar_match_partial_char(stack_pos, tok.partial_utf8)) {
                        rejects.push_back(i);
                    }
                } else if (llama_grammar_match_char_fast(stack_pos, mask, cp)) {
                    if (tok.code_points[depth + 1] != 0 || tok.partial_utf8.n_remain != 0) {
                        next.push_back(i);
                    }
                } else {
                    rejects.push_back(i);
                }
            }
        }
    }

    if (next.empty()) {
        return false;
    }

    if (!has_next_stacks) {
        const auto * stack_pos_after = mask.next_pos;

        // update top of stack to next element, if any
        llama_grammar_stack stack_after(stack.begin(), stack.end() - 1);
        if (!llama_grammar_is_end_of_sequence(stack_pos_after)) {
            stack_after.push_back(stack_pos_after);
        }
        llama_grammar_advance_stack(rules, stack_after, next_stacks);
    }

    return true;
}

static void llama_grammar_sort_level_stacks(llama_grammar_stacks & stacks) {
    // evaluate broader char classes (e.g. [^...], .) first so they shrink cur early
    for (size_t i = 1; i < stacks.size(); ++i) {
        const int prio = llama_grammar_stack_priority(stacks[i]);
        size_t j = i;
        while (j > 0 && llama_grammar_stack_priority(stacks[j - 1]) > prio) {
            std::swap(stacks[j], stacks[j - 1]);
            --j;
        }
    }
}

// populates levels[0].cur with the indices into candidates that no stack accepts
// no recursion: a level per code point, a token from the GGUF can be long
static void llama_grammar_reject_candidates_into(
        const llama_grammar_rules               & rules,
        const llama_grammar_stacks              & stacks,
        const llama_grammar_candidates          & candidates,
        std::vector<llama_grammar_reject_level> & levels) {
    GGML_ASSERT(!stacks.empty()); // REVIEW

    if (levels.empty()) {
        levels.resize(1);
    }

    auto & root = levels[0];
    root.stacks = stacks;
    if (root.stacks.size() > 1 && candidates.size() >= 64) {
        llama_grammar_sort_level_stacks(root.stacks);
    }
    root.i      = 0;
    root.cur.resize(candidates.size());
    std::iota(root.cur.begin(), root.cur.end(), 0u);
    root.rejects.clear();

    size_t depth = 0;

    while (true) {
        auto & lv = levels[depth];

        if (lv.i == lv.stacks.size() || lv.cur.empty()) {
            if (depth == 0) {
                break;
            }
            // the rejects at the next code point belong to stacks[i] of the parent level
            auto & parent = levels[depth - 1];
            parent.rejects.insert(parent.rejects.end(), lv.cur.begin(), lv.cur.end());
            std::swap(parent.cur, parent.rejects);
            parent.rejects.clear();
            parent.i++;
            depth--;
            continue;
        }

        if (levels.size() <= depth + 1) {
            levels.resize(depth + 2);
        }

        // re-fetch references after potential levels reallocation
        auto & cur_lv  = levels[depth];
        auto & next_lv = levels[depth + 1];
        cur_lv.rejects.clear();
        next_lv.cur.clear();
        next_lv.stacks.clear();

        if (!llama_grammar_reject_step(rules, cur_lv.stacks[cur_lv.i], candidates, depth, cur_lv.cur, cur_lv.rejects, next_lv.cur, next_lv.stacks)) {
            std::swap(cur_lv.cur, cur_lv.rejects);
            cur_lv.i++;
            continue;
        }

        GGML_ASSERT(!next_lv.stacks.empty());
        if (next_lv.stacks.size() > 1 && next_lv.cur.size() >= 64) {
            // at depth > 0, empty and token stacks only accept when code_points[depth + 1] == 0,
            // so any non-zero code point failing all char stacks is guaranteed rejected
            uint64_t u_lo            = 0;
            uint64_t u_hi            = 0;
            bool     u_non_ascii     = false;
            for (const auto & st : next_lv.stacks) {
                if (st.empty()) {
                    continue;
                }
                const llama_grammar_element * pos = st.back();
                if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
                    continue;
                }
                const auto m = llama_grammar_build_char_mask(pos);
                u_lo |= m.lo;
                u_hi |= m.hi;
                if (m.non_ascii != LLAMA_GRAMMAR_NON_ASCII_NONE) {
                    u_non_ascii = true;
                }
            }
            if (!(u_lo == ~uint64_t(0) && u_hi == ~uint64_t(0) && u_non_ascii)) {
                const size_t next_depth = depth + 1;
                size_t write_idx = 0;
                for (size_t k = 0; k < next_lv.cur.size(); ++k) {
                    const uint32_t idx = next_lv.cur[k];
                    const uint32_t cp  = candidates[idx].code_points[next_depth];
                    if (cp != 0) {
                        const bool ok = cp < 128
                            ? (cp < 64 ? ((u_lo >> cp) & 1ULL) != 0 : ((u_hi >> (cp - 64)) & 1ULL) != 0)
                            : u_non_ascii;
                        if (!ok) {
                            cur_lv.rejects.push_back(idx);
                            continue;
                        }
                    }
                    next_lv.cur[write_idx++] = idx;
                }
                next_lv.cur.resize(write_idx);
            }
            if (next_lv.cur.size() >= 64) {
                llama_grammar_sort_level_stacks(next_lv.stacks);
            }
        }
        next_lv.i = 0;
        depth++;
    }
}

static llama_grammar_candidates llama_grammar_reject_candidates(
        const llama_grammar_rules      & rules,
        const llama_grammar_stacks     & stacks,
        const llama_grammar_candidates & candidates) {
    std::vector<llama_grammar_reject_level> levels;
    llama_grammar_reject_candidates_into(rules, stacks, candidates, levels);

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
        /* .token_cache = */              {},
        /* .scratch = */                  {},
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
        /* .token_cache = */              {},
        /* .scratch = */                  {},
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

static inline uint32_t llama_grammar_popcount64(uint64_t x) {
    uint32_t n = 0;
    while (x != 0) {
        x &= x - 1;
        ++n;
    }
    return n;
}

void llama_grammar_apply_impl(struct llama_grammar & grammar, llama_token_data_array * cur_p) {
    GGML_ASSERT(grammar.vocab != nullptr);

    if (grammar.awaiting_trigger) {
        return;
    }

    bool     allow_eog               = false;
    bool     has_token_rule          = false;
    uint64_t union_lo                = 0;
    uint64_t union_hi                = 0;
    bool     union_accepts_non_ascii = false;

    bool     has_self_loop        = false;
    uint64_t self_reject_lo       = ~uint64_t(0);
    uint64_t self_reject_hi       = ~uint64_t(0);
    bool     self_allow_non_ascii = false;
    uint32_t self_best_score      = 0;

    const bool check_self_loops = grammar.partial_utf8.n_remain == 0 && cur_p->size >= 256;
    llama_grammar_stacks tmp_next_stacks;

    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            allow_eog = true;
            continue;
        }
        const llama_grammar_element * pos = stack.back();
        if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
            has_token_rule = true;
        } else {
            const auto mask = llama_grammar_build_char_mask(pos);
            union_lo |= mask.lo;
            union_hi |= mask.hi;
            if (mask.non_ascii != LLAMA_GRAMMAR_NON_ASCII_NONE) {
                union_accepts_non_ascii = true;
            }

            if (check_self_loops) {
                const uint32_t score = llama_grammar_popcount64(mask.lo) + llama_grammar_popcount64(mask.hi) +
                    (mask.non_ascii == LLAMA_GRAMMAR_NON_ASCII_ALL ? 128u : 0u);
                if (score > self_best_score) {
                    tmp_next_stacks.clear();
                    llama_grammar_stack stack_after(stack.begin(), stack.end() - 1);
                    if (!llama_grammar_is_end_of_sequence(mask.next_pos)) {
                        stack_after.push_back(mask.next_pos);
                    }
                    llama_grammar_advance_stack(*grammar.rules, stack_after, tmp_next_stacks);
                    if (std::find(tmp_next_stacks.begin(), tmp_next_stacks.end(), stack) != tmp_next_stacks.end()) {
                        has_self_loop        = true;
                        self_reject_lo       = ~mask.lo;
                        self_reject_hi       = ~mask.hi;
                        self_allow_non_ascii = mask.non_ascii == LLAMA_GRAMMAR_NON_ASCII_ALL;
                        self_best_score      = score;
                    }
                }
            }
        }
    }

    auto & scratch            = grammar.scratch;
    auto & candidates_grammar = scratch.candidates;
    candidates_grammar.clear();

    if (grammar.partial_utf8.n_remain == 0) {
        if (!grammar.token_cache) {
            grammar.token_cache = llama_grammar_build_token_cache(grammar);
        }
    }

    if (grammar.partial_utf8.n_remain == 0 && grammar.token_cache != nullptr) {
        const auto &     entries   = grammar.token_cache->entries;
        const uint32_t * cps_data  = grammar.token_cache->code_points.data();
        const size_t     n_entries = entries.size();

        for (size_t i = 0; i < cur_p->size; ++i) {
            const llama_token id = cur_p->data[i].id;
            if (id < 0 || static_cast<size_t>(id) >= n_entries) {
                throw std::out_of_range("token id out of vocab range");
            }

            const auto & entry = entries[static_cast<size_t>(id)];
            if (entry.flags & LLAMA_GRAMMAR_TOKEN_EOG) {
                if (!allow_eog) {
                    cur_p->data[i].logit = -INFINITY;
                }
                continue;
            }
            if (entry.flags & LLAMA_GRAMMAR_TOKEN_EMPTY) {
                cur_p->data[i].logit = -INFINITY;
                continue;
            }

            const bool     opaque = (entry.flags & LLAMA_GRAMMAR_TOKEN_OPAQUE) != 0;
            const uint32_t cp     = entry.first_cp;

            if (has_self_loop && !opaque && entry.partial_remain == 0 && cp != 0 &&
                    (entry.ascii_lo & self_reject_lo) == 0 &&
                    (entry.ascii_hi & self_reject_hi) == 0 &&
                    (self_allow_non_ascii || (entry.flags & LLAMA_GRAMMAR_TOKEN_HAS_NON_ASCII) == 0)) {
                continue;
            }

            if (!has_token_rule) {
                if (cp != 0) {
                    if (opaque) {
                        cur_p->data[i].logit = -INFINITY;
                        continue;
                    }
                    if (cp < 128) {
                        const bool ok = cp < 64 ? ((union_lo >> cp) & 1ULL) != 0 : ((union_hi >> (cp - 64)) & 1ULL) != 0;
                        if (!ok) {
                            cur_p->data[i].logit = -INFINITY;
                            continue;
                        }
                    } else if (!union_accepts_non_ascii) {
                        cur_p->data[i].logit = -INFINITY;
                        continue;
                    }
                }
            }

            candidates_grammar.push_back({
                i,
                cps_data + entry.cp_offset,
                { entry.partial_value, entry.partial_remain },
                id,
                opaque,
            });
        }
    } else {
        auto & dynamic_cps     = scratch.dynamic_cps;
        auto & dynamic_offsets = scratch.dynamic_offsets;
        dynamic_cps.clear();
        dynamic_offsets.clear();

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
                const size_t offset = dynamic_cps.size();
                const auto partial  = llama_grammar_decode_utf8_into(piece, grammar.partial_utf8, dynamic_cps);
                dynamic_offsets.push_back(offset);
                candidates_grammar.push_back({ i, nullptr, partial, id, llama_grammar_is_opaque(grammar, id) });
            }
        }

        const uint32_t * dyn_data = dynamic_cps.data();
        for (size_t k = 0; k < candidates_grammar.size(); ++k) {
            candidates_grammar[k].code_points = dyn_data + dynamic_offsets[k];
        }
    }

    if (candidates_grammar.empty()) {
        GGML_ASSERT(!grammar.stacks.empty());
        return;
    }

    llama_grammar_reject_candidates_into(*grammar.rules, grammar.stacks, candidates_grammar, scratch.levels);
    for (const uint32_t i : scratch.levels[0].cur) {
        cur_p->data[candidates_grammar[i].index].logit = -INFINITY;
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

