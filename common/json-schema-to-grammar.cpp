#include "json-schema-to-grammar.h"
#include "common.h"
#include "trie.h"
#include "unicode.h"

#include <algorithm>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using json = common_json;

static std::string build_repetition(const std::string & item_rule, int min_items, int max_items, const std::string & separator_rule = "") {
    if (min_items > max_items) {
        max_items = min_items;
    }
    auto has_max = max_items != std::numeric_limits<int>::max();

    if (max_items == 0) {
        return "";
    }
    if (min_items == 0 && max_items == 1) {
        return item_rule + "?";
    }

    if (separator_rule.empty()) {
        if (min_items == 1 && !has_max) {
            return item_rule + "+";
        }
        if (min_items == 0 && !has_max) {
            return item_rule + "*";
        }
        return item_rule + "{" + std::to_string(min_items) + "," + (has_max ? std::to_string(max_items) : "") + "}";
    }

    auto result = item_rule + " " + build_repetition("(" + separator_rule + " " + item_rule + ")", min_items == 0 ? 0 : min_items - 1, has_max ? max_items - 1 : max_items);
    if (min_items == 0) {
        result = "(" + result + ")?";
    }
    return result;
}

static void build_min_max_int(int64_t min_value, int64_t max_value, std::stringstream & out, int decimals_left = 16, bool top_level = true) {
    auto has_min = min_value != std::numeric_limits<int64_t>::min();
    auto has_max = max_value != std::numeric_limits<int64_t>::max();

    auto digit_range = [&](char from, char to) {
        out << "[";
        if (from == to) {
            out << from;
        } else {
            out << from << "-" << to;
        }
        out << "]";
    };
    auto more_digits = [&](int min_digits, int max_digits) {
        out << "[0-9]";
        if (min_digits == max_digits && min_digits == 1) {
            return;
        }
        out << "{";
        out << min_digits;
        if (max_digits != min_digits) {
            out << ",";
            if (max_digits != std::numeric_limits<int>::max()) {
                out << max_digits;
            }
        }
        out << "}";
    };
    std::function<void(const std::string_view &, const std::string_view &)> uniform_range =
        [&](const std::string_view & from, const std::string_view & to) {
            size_t i = 0;
            while (i < from.length() && i < to.length() && from[i] == to[i]) {
                i++;
            }
            if (i > 0) {
                out << "\"" << from.substr(0, i) << "\"";
            }
            if (i < from.length() && i < to.length()) {
                if (i > 0) {
                    out << " ";
                }
                auto sub_len = from.length() - i - 1;
                if (sub_len > 0) {
                    auto from_sub = from.substr(i + 1);
                    auto to_sub = to.substr(i + 1);
                    auto sub_zeros = string_repeat("0", sub_len);
                    auto sub_nines = string_repeat("9", sub_len);

                    auto to_reached = false;
                    out << "(";
                    if (from_sub == sub_zeros) {
                        digit_range(from[i], to[i] - 1);
                        out << " ";
                        more_digits(sub_len, sub_len);
                    } else {
                        out << "[" << from[i] << "] ";
                        out << "(";
                        uniform_range(from_sub, sub_nines);
                        out << ")";
                        if (from[i] < to[i] - 1) {
                            out << " | ";
                            if (to_sub == sub_nines) {
                                digit_range(from[i] + 1, to[i]);
                                to_reached = true;
                            } else {
                                digit_range(from[i] + 1, to[i] - 1);
                            }
                            out << " ";
                            more_digits(sub_len, sub_len);
                        }
                    }
                    if (!to_reached) {
                        out << " | ";
                        digit_range(to[i], to[i]);
                        out << " ";
                        uniform_range(sub_zeros, to_sub);
                    }
                    out << ")";
                } else {
                    out << "[" << from[i] << "-" << to[i] << "]";
                }
            }
        };

    if (has_min && has_max) {
        if (min_value < 0 && max_value < 0) {
            out << "\"-\" (";
            build_min_max_int(-max_value, -min_value, out, decimals_left, /* top_level= */ true);
            out << ")";
            return;
        }

        if (min_value < 0) {
            out << "\"-\" (";
            build_min_max_int(0, -min_value, out, decimals_left, /* top_level= */ true);
            out << ") | ";
            min_value = 0;
        }

        auto min_s = std::to_string(min_value);
        auto max_s = std::to_string(max_value);
        auto min_digits = min_s.length();
        auto max_digits = max_s.length();

        for (auto digits = min_digits; digits < max_digits; digits++) {
            uniform_range(min_s, string_repeat("9", digits));
            min_s = "1" + string_repeat("0", digits);
            out << " | ";
        }
        uniform_range(min_s, max_s);
        return;
    }

    auto less_decimals = std::max(decimals_left - 1, 1);

    if (has_min) {
        if (min_value < 0) {
            out << "\"-\" (";
            build_min_max_int(std::numeric_limits<int64_t>::min(), -min_value, out, decimals_left, /* top_level= */ false);
            out << ") | [0] | [1-9] ";
            more_digits(0, decimals_left - 1);
        } else if (min_value == 0) {
            if (top_level) {
                out << "[0] | [1-9] ";
                more_digits(0, less_decimals);
            } else {
                more_digits(1, decimals_left);
            }
        } else if (min_value <= 9) {
            char c = '0' + min_value;
            auto range_start = top_level ? '1' : '0';
            if (c > range_start) {
                digit_range(range_start, c - 1);
                out << " ";
                more_digits(1, less_decimals);
                out << " | ";
            }
            digit_range(c, '9');
            out << " ";
            more_digits(0, less_decimals);
        } else {
            auto min_s = std::to_string(min_value);
            auto len = min_s.length();
            auto c = min_s[0];

            if (c > '1') {
                digit_range(top_level ? '1' : '0', c - 1);
                out << " ";
                more_digits(len, less_decimals);
                out << " | ";
            }
            digit_range(c, c);
            out << " (";
            build_min_max_int(std::stoll(min_s.substr(1)), std::numeric_limits<int64_t>::max(), out, less_decimals, /* top_level= */ false);
            out << ")";
            if (c < '9') {
                out << " | ";
                digit_range(c + 1, '9');
                out << " ";
                more_digits(len - 1, less_decimals);
            }
        }
        return;
    }

    if (has_max) {
        if (max_value >= 0) {
            if (top_level) {
                out << "\"-\" [1-9] ";
                more_digits(0, less_decimals);
                out << " | ";
            }
            build_min_max_int(0, max_value, out, decimals_left, /* top_level= */ true);
        } else {
            out << "\"-\" (";
            build_min_max_int(-max_value, std::numeric_limits<int64_t>::max(), out, decimals_left, /* top_level= */ false);
            out << ")";
        }
        return;
    }

    throw std::runtime_error("At least one of min_value or max_value must be set");
}

const std::string SPACE_RULE = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

struct BuiltinRule {
    std::string content;
    std::vector<std::string> deps;
};

static std::unordered_map<std::string, BuiltinRule> PRIMITIVE_RULES = {
    {"boolean", {"(\"true\" | \"false\")", {}}},
    {"decimal-part", {"[0-9]{1,16}", {}}},
    {"integral-part", {"[0] | [1-9] [0-9]{0,15}", {}}},
    {"number", {"(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?", {"integral-part", "decimal-part"}}},
    {"integer", {"(\"-\"? integral-part)", {"integral-part"}}},
    {"value", {"object | array | string | number | boolean | null", {"object", "array", "string", "number", "boolean", "null"}}},
    {"object", {"\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"", {"string", "value"}}},
    {"array", {"\"[\" space ( value (\",\" space value)* )? space \"]\"", {"value"}}},
    {"uuid", {"\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", {}}},
    {"char",   {"[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {}}},
    {"string", {"\"\\\"\" char* \"\\\"\"", {"char"}}},
    {"null", {"\"null\"", {}}},
};

static std::unordered_map<std::string, BuiltinRule> STRING_FORMAT_RULES = {
    {"date", {"[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {}}},
    {"time", {"([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {}}},
    {"date-time", {"date \"T\" time", {"date", "time"}}},
    {"date-string", {"\"\\\"\" date \"\\\"\"", {"date"}}},
    {"time-string", {"\"\\\"\" time \"\\\"\"", {"time"}}},
    {"date-time-string", {"\"\\\"\" date-time \"\\\"\"", {"date-time"}}}
};

static bool is_reserved_name(const std::string & name) {
    static const std::unordered_set<std::string> RESERVED_NAMES = [] {
        std::unordered_set<std::string> s;
        s.insert("root");
        for (const auto & p : PRIMITIVE_RULES) {
            s.insert(p.first);
        }
        for (const auto & p : STRING_FORMAT_RULES) {
            s.insert(p.first);
        }
        return s;
    }();
    return RESERVED_NAMES.find(name) != RESERVED_NAMES.end();
}

static std::regex GRAMMAR_LITERAL_ESCAPE_RE("[\r\n\"\\\\]");
static std::regex GRAMMAR_RANGE_LITERAL_ESCAPE_RE("[\r\n\"\\]\\-\\\\]");
static std::unordered_map<char, std::string> GRAMMAR_LITERAL_ESCAPES = {
    {'\r', "\\r"}, {'\n', "\\n"}, {'"', "\\\""}, {'-', "\\-"}, {']', "\\]"}, {'\\', "\\\\"}
};

static std::string replacePattern(const std::string & input, const std::regex & regex, const std::function<std::string(const std::smatch  &)> & replacement) {
    std::smatch match;
    std::string result;

    std::string::const_iterator searchStart(input.cbegin());
    std::string::const_iterator searchEnd(input.cend());

    while (std::regex_search(searchStart, searchEnd, match, regex)) {
        result.append(searchStart, searchStart + match.position());
        result.append(replacement(match));
        searchStart = match.suffix().first;
    }

    result.append(searchStart, searchEnd);

    return result;
}

static std::string format_literal(const std::string & literal) {
    std::string escaped = replacePattern(literal, GRAMMAR_LITERAL_ESCAPE_RE, [&](const std::smatch & match) {
        char c = match.str()[0];
        return GRAMMAR_LITERAL_ESCAPES.at(c);
    });
    return "\"" + escaped + "\"";
}

std::string gbnf_format_literal(const std::string & literal) { return format_literal(literal); }

// same as std::regex_replace with [^a-zA-Z0-9-]+ -> "-", no std::regex: libstdc++ recurses per char
std::string gbnf_format_rule_name(const std::string & name) {
    std::string out;
    bool in_invalid = false;
    for (char c : name) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-') {
            out += c;
            in_invalid = false;
        } else if (!in_invalid) {
            out += '-';
            in_invalid = true;
        }
    }
    return out;
}

struct codepoint_set {
    static constexpr uint32_t MAX_CODEPOINT = 0x10FFFF;

    std::vector<std::pair<uint32_t, uint32_t>> ranges;

    bool empty() const { return ranges.empty(); }

    void add(uint32_t cp) { add(cp, cp); }

    void add(const codepoint_set & other) {
        ranges.insert(ranges.end(), other.ranges.begin(), other.ranges.end());
    }

    void add(uint32_t lo, uint32_t hi) {
        if (lo > hi || lo > MAX_CODEPOINT) {
            return;
        }
        ranges.emplace_back(lo, std::min(hi, MAX_CODEPOINT));
    }

    // Must be called after building the set to sort and merge intervals.
    void normalize() {
        if (ranges.size() <= 1) {
            return;
        }
        std::sort(ranges.begin(), ranges.end());
        size_t w = 0;
        for (size_t i = 1; i < ranges.size(); i++) {
            if (ranges[i].first <= ranges[w].second + 1) {
                ranges[w].second = std::max(ranges[w].second, ranges[i].second);
            } else {
                ranges[++w] = ranges[i];
            }
        }
        ranges.resize(w + 1);
    }

    void remove(uint32_t lo, uint32_t hi) {
        if (lo > hi || ranges.empty()) {
            return;
        }
        std::vector<std::pair<uint32_t, uint32_t>> next;
        next.reserve(ranges.size() + 1);
        for (const auto & r : ranges) {
            if (r.second < lo || r.first > hi) {
                next.push_back(r);
            } else {
                if (r.first < lo) {
                    next.emplace_back(r.first, lo - 1);
                }
                if (hi < r.second) {
                    next.emplace_back(hi + 1, r.second);
                }
            }
        }
        ranges = std::move(next);
    }

    bool contains(uint32_t cp) const {
        auto it = std::upper_bound(
            ranges.begin(), ranges.end(), cp,
            [](uint32_t v, const std::pair<uint32_t, uint32_t> & r) { return v < r.first; });
        if (it == ranges.begin()) {
            return false;
        }
        --it;
        return cp <= it->second;
    }

    codepoint_set complement() const {
        codepoint_set res;
        uint32_t cur = 0;
        for (const auto & r : ranges) {
            if (cur < r.first) {
                res.ranges.emplace_back(cur, r.first - 1);
            }
            if (r.second == MAX_CODEPOINT) {
                return res;
            }
            cur = r.second + 1;
        }
        if (cur <= MAX_CODEPOINT) {
            res.ranges.emplace_back(cur, MAX_CODEPOINT);
        }
        return res;
    }
};

static bool parse_shorthand_char_set(char esc, codepoint_set & out) {
    codepoint_set base;
    switch (esc) {
        case 'd':
        case 'D':
            base.add('0', '9');
            break;
        case 'w':
        case 'W':
            base.add('0', '9');
            base.add('A', 'Z');
            base.add('_');
            base.add('a', 'z');
            break;
        case 's':
        case 'S':
            base.add(0x09, 0x0D); // \t, \n, \v, \f, \r
            base.add(' ');
            break;
        default:
            return false;
    }
    base.normalize();
    out = (esc == 'D' || esc == 'W' || esc == 'S') ? base.complement() : std::move(base);
    return true;
}

// Format a single code point inside a GBNF [...] / [^...] character class.
static std::string format_gbnf_class_char(uint32_t cp, bool escape_caret) {
    if (cp == '\\') { return "\\\\"; }
    if (cp == ']')  { return "\\]"; }
    if (cp == '-')  { return "\\-"; }
    if (cp == '^' && escape_caret) { return "\\x5E"; }
    if (cp >= 0x20 && cp <= 0x7E) {
        return std::string(1, static_cast<char>(cp));
    }
    char buf[16];
    if (cp <= 0xFF) {
        snprintf(buf, sizeof(buf), "\\x%02X", cp);
    } else if (cp <= 0xFFFF) {
        snprintf(buf, sizeof(buf), "\\u%04X", cp);
    } else {
        snprintf(buf, sizeof(buf), "\\U%08X", cp);
    }
    return buf;
}

static std::string format_gbnf_class(const codepoint_set & s, bool negated) {
    std::string out = negated ? "[^" : "[";
    bool first = true;
    for (const auto & r : s.ranges) {
        out += format_gbnf_class_char(r.first, !negated && first);
        first = false;
        if (r.first < r.second) {
            out += '-';
            out += format_gbnf_class_char(r.second, false);
        }
    }
    out += ']';
    return out;
}

// Convert decoded Unicode code points to JSON-string GBNF:
//   - U+0020..U+10FFFF excluding '"' and '\' -> raw code point
//   - '"', '\', '\b', '\f', '\n', '\r', '\t' -> 2-char JSON escape
//   - other U+0000..U+001F                   -> \u00XX (case-insensitive hex)
static std::string json_char_set_to_gbnf(const codepoint_set & decoded, bool wrap) {
    codepoint_set raw = decoded;
    raw.remove(0x00, 0x1F);
    raw.remove('"', '"');
    raw.remove('\\', '\\');

    struct gbnf_alt {
        std::string expr;
        bool is_single_atom;
    };
    std::vector<gbnf_alt> alts;

    if (!raw.empty()) {
        if (raw.ranges.back().second == codepoint_set::MAX_CODEPOINT) {
            // Emit a negated class [^...] when the set reaches MAX_CODEPOINT (e.g. '.' or negated classes)
            codepoint_set neg = raw.complement();
            alts.push_back({format_gbnf_class(neg, /* negated = */ true), true});
        } else {
            alts.push_back({format_gbnf_class(raw, /* negated = */ false), true});
        }
    }

    static constexpr std::pair<uint32_t, char> SHORT_ESCAPES[] = {
        { '"',  '"'  },
        { '\\', '\\' },
        { 0x08, 'b'  },
        { 0x0C, 'f'  },
        { 0x0A, 'n'  },
        { 0x0D, 'r'  },
        { 0x09, 't'  },
    };
    codepoint_set short_esc_chars;
    char single_short_esc = 0;
    size_t short_esc_count = 0;
    for (const auto & kv : SHORT_ESCAPES) {
        if (decoded.contains(kv.first)) {
            short_esc_chars.add(static_cast<uint32_t>(static_cast<unsigned char>(kv.second)));
            single_short_esc = kv.second;
            short_esc_count++;
        }
    }
    short_esc_chars.normalize();

    // Convert remaining control characters (U+0000..U+001F) to \u00XX
    struct ctrl_escape_group {
        char hi_char;
        codepoint_set lo_hex_chars;
        char single_digit; // non-zero iff exactly one decimal digit (0-9)
    };
    std::vector<ctrl_escape_group> ctrl_escape_groups;
    for (uint32_t hi = 0; hi <= 1; hi++) {
        codepoint_set lo_hex;
        size_t n_matched = 0;
        uint32_t last_lo = 0;
        for (uint32_t lo = 0; lo < 16; lo++) {
            uint32_t cp = (hi << 4) | lo;
            if (cp == 0x08 || cp == 0x09 || cp == 0x0A || cp == 0x0C || cp == 0x0D) {
                continue;
            }
            if (decoded.contains(cp)) {
                n_matched++;
                last_lo = lo;
                if (lo < 10) {
                    lo_hex.add('0' + lo);
                } else {
                    lo_hex.add('A' + (lo - 10));
                    lo_hex.add('a' + (lo - 10));
                }
            }
        }
        if (n_matched > 0) {
            lo_hex.normalize();
            char single_digit = (n_matched == 1 && last_lo < 10) ? static_cast<char>('0' + last_lo) : 0;
            ctrl_escape_groups.push_back({static_cast<char>('0' + hi), std::move(lo_hex), single_digit});
        }
    }

    if (short_esc_count == 1 && ctrl_escape_groups.empty()) {
        alts.push_back({format_literal(std::string("\\") + single_short_esc), true});
    } else if (short_esc_count == 0 && ctrl_escape_groups.size() == 1 && ctrl_escape_groups[0].single_digit != 0) {
        alts.push_back({format_literal(std::string("\\u00") + ctrl_escape_groups[0].hi_char + ctrl_escape_groups[0].single_digit), true});
    } else if (short_esc_count == 0 && ctrl_escape_groups.size() == 1) {
        alts.push_back({format_literal(std::string("\\u00") + ctrl_escape_groups[0].hi_char) + " " + format_gbnf_class(ctrl_escape_groups[0].lo_hex_chars, false), false});
    } else if (short_esc_count > 0 || !ctrl_escape_groups.empty()) {
        std::vector<std::string> esc_parts;
        if (short_esc_count == 1) {
            esc_parts.push_back(format_literal(std::string(1, single_short_esc)));
        } else if (short_esc_count > 1) {
            esc_parts.push_back(format_gbnf_class(short_esc_chars, false));
        }
        for (const auto & g : ctrl_escape_groups) {
            if (g.single_digit != 0) {
                esc_parts.push_back(format_literal(std::string("u00") + g.hi_char + g.single_digit));
            } else {
                esc_parts.push_back(format_literal(std::string("u00") + g.hi_char) + " " + format_gbnf_class(g.lo_hex_chars, false));
            }
        }
        if (esc_parts.size() == 1) {
            alts.push_back({format_literal("\\") + " " + esc_parts[0], false});
        } else {
            alts.push_back({format_literal("\\") + " (" + string_join(esc_parts, " | ") + ")", false});
        }
    }

    if (alts.size() == 1) {
        if (wrap && !alts[0].is_single_atom) {
            return "(" + alts[0].expr + ")";
        }
        return alts[0].expr;
    }

    std::string joined = alts[0].expr + " | " + alts[1].expr;
    return wrap ? "(" + joined + ")" : joined;
}

class common_chat_schema_converter {
private:
    friend std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options);
    bool _dotall;
    std::map<std::string, std::string> _rules;
    std::unordered_set<std::string> _refs_being_resolved;
    std::vector<std::string> _errors;
    std::vector<std::string> _warnings;
    int _depth = 0;

    struct depth_guard {
        int & depth;
        depth_guard(int & depth) : depth(depth) {
            if (++depth > COMMON_RECURSIVE_LIMIT) {
                throw std::invalid_argument("JSON schema is nested more than " + std::to_string(COMMON_RECURSIVE_LIMIT) + " levels deep");
            }
        }
        ~depth_guard() { depth--; }
    };

    template <typename T>
    static const T & as(const common_chat_schema & node) {
        return static_cast<const T &>(node);
    }

    std::string _add_rule(const std::string & name, const std::string & rule) {
        std::string esc_name = gbnf_format_rule_name(name);
        if (_rules.find(esc_name) == _rules.end() || _rules[esc_name] == rule) {
            _rules[esc_name] = rule;
            return esc_name;
        }
        int i = 0;
        while (_rules.find(esc_name + std::to_string(i)) != _rules.end() && _rules[esc_name + std::to_string(i)] != rule) {
            i++;
        }
        std::string key = esc_name + std::to_string(i);
        _rules[key] = rule;
        return key;
    }

    std::string _generate_union_rule(const std::string & name, const std::vector<common_chat_schema_ptr> & alt_schemas) {
        std::vector<std::string> rules;
        rules.reserve(alt_schemas.size());
        for (size_t i = 0; i < alt_schemas.size(); i++) {
            rules.push_back(visit(*alt_schemas[i], name + (name.empty() ? "alternative-" : "-") + std::to_string(i)));
        }
        return string_join(rules, " | ");
    }

    // thrown when the pattern is a valid regex with no grammar equivalent
    struct unsupported_pattern : public std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    // thrown when the pattern is not a valid regex
    struct invalid_pattern : public std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    std::string _visit_pattern(const std::string & pattern, const std::string & name) {
        auto rules_snapshot = _rules;
        try {
            return _pattern_to_rule(pattern, name);
        } catch (const unsupported_pattern & err) {
            // revert rules
            _rules = std::move(rules_snapshot);
            _warnings.push_back("pattern " + pattern + " is not supported (" + err.what() + "), accepting any string");
            return _add_rule(name, _add_primitive("string", PRIMITIVE_RULES.at("string")));
        } catch (const invalid_pattern & err) {
            _rules = std::move(rules_snapshot);
            _errors.push_back("Invalid pattern " + pattern + ": " + err.what());
            return "";
        }
    }

    std::string _pattern_to_rule(const std::string & pattern, const std::string & name) {
        if (pattern.length() < 2 || pattern.front() != '^' || pattern.back() != '$') {
            throw unsupported_pattern("not anchored with '^' and '$'");
        }
        std::string sub_pattern = pattern.substr(1, pattern.length() - 2);
        std::unordered_map<std::string, std::string> sub_rule_ids;

        size_t i = 0;
        size_t length = sub_pattern.length();
        int paren_depth = 0;

        using literal_or_rule = std::pair<std::string, bool>;
        auto to_rule = [&](const literal_or_rule & ls) {
            auto is_literal = ls.second;
            auto s = ls.first;
            return is_literal ? format_literal(s) : s;
        };

        static const std::unordered_set<char> LITERAL_ESCAPES = {
            '\\', '"', '/', '-', '[', ']', '^',
        };
        static const std::unordered_set<char> OUTSIDE_CLASS_ESCAPES = {
            '$', '.', '(', ')', '|', '{', '}', '*', '+', '?',
        };

        auto decode_regex_escape = [&](size_t & pos, bool in_char_class) -> uint32_t {
            if (pos + 1 >= length) {
                throw invalid_pattern("trailing backslash");
            }
            const char * unsupported_prefix = in_char_class ? "unsupported escape in character class: " : "unsupported escape: ";
            char esc = sub_pattern[pos + 1];
            size_t n_hex = 0;

            switch (esc) {
                case 'x': n_hex = 2; break;
                case 'u': n_hex = 4; break;
                case 'U': n_hex = 8; break;
                case 't': pos += 2; return 0x09;
                case 'r': pos += 2; return 0x0D;
                case 'n': pos += 2; return 0x0A;
                case 'v': pos += 2; return 0x0B;
                case 'f': pos += 2; return 0x0C;
                case 'b':
                    if (in_char_class) {
                        pos += 2;
                        return 0x08;
                    }
                    throw unsupported_pattern("unsupported escape: \\b");
                default:
                    if (LITERAL_ESCAPES.count(esc) || (!in_char_class && OUTSIDE_CLASS_ESCAPES.count(esc))) {
                        pos += 2;
                        return static_cast<uint32_t>(static_cast<unsigned char>(esc));
                    }
                    throw unsupported_pattern(std::string(unsupported_prefix) + sub_pattern.substr(pos, 2));
            }

            if (pos + 2 + n_hex > length) {
                throw unsupported_pattern(std::string(unsupported_prefix) + sub_pattern.substr(pos, 2));
            }

            uint32_t val = 0;
            for (size_t k = pos + 2; k < pos + 2 + n_hex; k++) {
                char h = sub_pattern[k];
                uint32_t digit = 0;
                if (h >= '0' && h <= '9') {
                    digit = h - '0';
                } else if (h >= 'a' && h <= 'f') {
                    digit = 10 + (h - 'a');
                } else if (h >= 'A' && h <= 'F') {
                    digit = 10 + (h - 'A');
                } else {
                    throw unsupported_pattern(std::string(unsupported_prefix) + sub_pattern.substr(pos, 2));
                }
                val = (val << 4) | digit;
            }

            if (val > codepoint_set::MAX_CODEPOINT) {
                throw invalid_pattern("code point out of Unicode range");
            }

            pos += 2 + n_hex;
            return val;
        };

        auto decode_regex_atom = [&](size_t & pos, bool in_char_class) -> uint32_t {
            uint32_t cp = 0;
            if (sub_pattern[pos] == '\\') {
                cp = decode_regex_escape(pos, in_char_class);
            } else {
                auto res = common_parse_utf8_codepoint(sub_pattern, pos);
                if (res.status != utf8_parse_result::SUCCESS || res.codepoint > codepoint_set::MAX_CODEPOINT) {
                    throw invalid_pattern("invalid UTF-8 in pattern");
                }
                pos += res.bytes_consumed;
                cp = res.codepoint;
            }
            if (cp >= 0xD800 && cp <= 0xDFFF) {
                throw unsupported_pattern("surrogate code point in pattern");
            }
            return cp;
        };

        auto encode_json_literal_cp = [&](uint32_t cp) -> literal_or_rule {
            switch (cp) {
                case '"':  return { "\\\"", true };
                case '\\': return { "\\\\", true };
                case 0x08: return { "\\b",  true };
                case 0x0C: return { "\\f",  true };
                case 0x0A: return { "\\n",  true };
                case 0x0D: return { "\\r",  true };
                case 0x09: return { "\\t",  true };
                default: break;
            }

            if (cp < 0x20) {
                char hi_c = static_cast<char>('0' + (cp >> 4));
                uint32_t lo = cp & 0xF;
                if (lo < 10) {
                    return { std::string("\\u00") + hi_c + static_cast<char>('0' + lo), true };
                }
                char up = static_cast<char>('A' + (lo - 10));
                char dn = static_cast<char>('a' + (lo - 10));
                return { "(" + format_literal(std::string("\\u00") + hi_c) + " [" + up + dn + "])", false };
            }
            if (cp == 0x7F) {
                return { "\"\\x7F\"", false };
            }

            return { common_unicode_cpt_to_utf8(cp), true };
        };

        std::function<literal_or_rule()> transform = [&]() -> literal_or_rule {
            std::vector<literal_or_rule> seq;

            auto get_dot = [&]() {
                codepoint_set s;
                if (_dotall) {
                    s.add(0, codepoint_set::MAX_CODEPOINT);
                } else {
                    s.add(0, 0x09);
                    s.add(0x0B, 0x0C);
                    s.add(0x0E, codepoint_set::MAX_CODEPOINT);
                }
                s.normalize();
                return _add_rule("dot", json_char_set_to_gbnf(s, /* wrap = */ false));
            };

            // Joins the sequence, merging consecutive literals together.
            auto join_seq = [&]() {
                std::vector<literal_or_rule> ret;

                std::string literal;
                auto flush_literal = [&]() {
                    if (literal.empty()) {
                        return false;
                    }
                    ret.emplace_back(literal, true);
                    literal.clear();
                    return true;
                };

                for (const auto & item : seq) {
                    auto is_literal = item.second;
                    if (is_literal) {
                        literal += item.first;
                    } else {
                        flush_literal();
                        ret.push_back(item);
                    }
                }
                flush_literal();

                std::vector<std::string> results;
                results.reserve(ret.size());
                for (const auto & item : ret) {
                    results.push_back(to_rule(item));
                }
                return std::make_pair(string_join(results, " "), false);
            };

            while (i < length) {
                char c = sub_pattern[i];
                if (c == '.') {
                    seq.emplace_back(get_dot(), false);
                    i++;
                } else if (c == '(') {
                    i++;
                    if (i < length && sub_pattern[i] == '?') {
                        if (i + 1 < length && sub_pattern[i + 1] == ':') {
                            i += 2; // skip "?:" for non-capturing group, treat as regular group
                        } else {
                            // lookaround, named group, inline flags, ...
                            throw unsupported_pattern("unsupported group syntax");
                        }
                    }
                    paren_depth++;
                    if (paren_depth > COMMON_RECURSIVE_LIMIT) {
                        throw unsupported_pattern("pattern nesting too deep");
                    }
                    seq.emplace_back("(" + to_rule(transform()) + ")", false);
                } else if (c == ')') {
                    i++;
                    if (paren_depth == 0) {
                        throw invalid_pattern("unbalanced parentheses");
                    }
                    paren_depth--;
                    return join_seq();
                } else if (c == '^' || c == '$') {
                    throw unsupported_pattern("anchor inside the pattern");
                } else if (c == '[') {
                    i++;
                    bool is_negated = false;
                    if (i < length && sub_pattern[i] == '^') {
                        is_negated = true;
                        i++;
                    }
                    codepoint_set cls;
                    while (i < length && sub_pattern[i] != ']') {
                        codepoint_set sh;
                        if (sub_pattern[i] == '\\' && i + 1 < length && parse_shorthand_char_set(sub_pattern[i + 1], sh)) {
                            i += 2;
                            cls.add(sh);
                            // Reject ranges with shorthands
                            if (i < length && sub_pattern[i] == '-' && i + 1 < length && sub_pattern[i + 1] != ']') {
                                throw invalid_pattern("invalid character range");
                            }
                            continue;
                        }
                        uint32_t lo = decode_regex_atom(i, /* in_char_class = */ true);
                        if (i < length && sub_pattern[i] == '-' && i + 1 < length && sub_pattern[i + 1] != ']') {
                            i++; // consume range '-'
                            if (sub_pattern[i] == '\\' && i + 1 < length && parse_shorthand_char_set(sub_pattern[i + 1], sh)) {
                                throw invalid_pattern("invalid character range");
                            }
                            uint32_t hi = decode_regex_atom(i, /* in_char_class = */ true);
                            if (lo > hi) {
                                throw invalid_pattern("invalid character range");
                            }
                            cls.add(lo, hi);
                        } else {
                            cls.add(lo);
                        }
                    }
                    if (i >= length) {
                        throw invalid_pattern("unterminated character class");
                    }
                    i++;
                    if (cls.empty()) {
                        throw invalid_pattern("empty character class");
                    }
                    cls.normalize();
                    if (is_negated) {
                        cls = cls.complement();
                        if (cls.empty()) {
                            throw unsupported_pattern("empty negated character class");
                        }
                    }
                    if (cls.ranges.front().first >= 0xD800 && cls.ranges.back().second <= 0xDFFF) {
                        throw unsupported_pattern("surrogate code point in pattern");
                    }
                    seq.emplace_back(json_char_set_to_gbnf(cls, /* wrap = */ true), false);
                } else if (c == '|') {
                    seq.emplace_back("|", false);
                    i++;
                } else if (c == '*' || c == '+' || c == '?') {
                    if (seq.empty()) {
                        throw invalid_pattern("nothing to repeat");
                    }
                    seq.back() = std::make_pair(to_rule(seq.back()) + c, false);
                    i++;
                } else if (c == '{') {
                    std::string curly_brackets = std::string(1, c);
                    i++;
                    while (i < length && sub_pattern[i] != '}') {
                        curly_brackets += sub_pattern[i];
                        i++;
                    }
                    if (i >= length) {
                        throw unsupported_pattern("unterminated curly brackets");
                    }
                    curly_brackets += '}';
                    i++;
                    auto nums = string_split(curly_brackets.substr(1, curly_brackets.length() - 2), ",");
                    int min_times = 0;
                    int max_times = std::numeric_limits<int>::max();
                    if (nums.size() != 1 && nums.size() != 2) {
                        throw unsupported_pattern("wrong number of values in curly brackets");
                    }
                    try {
                        if (nums.size() == 1) {
                            min_times = max_times = std::stoi(nums[0]);
                        } else {
                            if (!nums[0].empty()) {
                                min_times = std::stoi(nums[0]);
                            }
                            if (!nums[1].empty()) {
                                max_times = std::stoi(nums[1]);
                            }
                        }
                    } catch (const std::logic_error &) {
                        throw unsupported_pattern("invalid number in curly brackets");
                    }
                    if (seq.empty()) {
                        throw invalid_pattern("nothing to repeat");
                    }
                    auto &last = seq.back();
                    auto &sub = last.first;
                    auto sub_is_literal = last.second;

                    if (!sub_is_literal) {
                        std::string & sub_id = sub_rule_ids[sub];
                        if (sub_id.empty()) {
                            sub_id = _add_rule(name + "-" + std::to_string(sub_rule_ids.size()), sub);
                        }
                        sub = sub_id;
                    }
                    seq.back().first = build_repetition(
                        sub_is_literal ? format_literal(sub) : sub,
                        min_times,
                        max_times,
                        ""
                    );
                    seq.back().second = false;
                } else {
                    if (c == ']' || c == '}') {
                        throw unsupported_pattern(std::string("unsupported character: ") + c);
                    }
                    codepoint_set shorthand;
                    if (c == '\\' && i + 1 < length && parse_shorthand_char_set(sub_pattern[i + 1], shorthand)) {
                        i += 2;
                        seq.emplace_back(json_char_set_to_gbnf(shorthand, /* wrap = */ true), false);
                    } else {
                        seq.push_back(encode_json_literal_cp(decode_regex_atom(i, /* in_char_class = */ false)));
                    }
                }
            }
            return join_seq();
        };

        auto rule = to_rule(transform());
        if (paren_depth != 0) {
            throw invalid_pattern("unbalanced parentheses");
        }

        return _add_rule(name, "\"\\\"\" (" + rule + ") \"\\\"\"");
    }

    /*
        Returns a rule that matches a JSON string that is none of the provided strings

        not_strings({"a"})
            -> ["] ( [a] char+ | [^"a] char* )? ["]
        not_strings({"and", "also"})
            -> ["] ( [a] ([l] ([s] ([o] char+ | [^"o] char*) | [^"s] char*) | [n] ([d] char+ | [^"d] char*) | [^"ln] char*) | [^"a] char* )? ["]
    */
    std::string _not_strings(const std::vector<std::string> & strings) {
        common_trie trie(strings);

        std::string char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
        std::ostringstream out;
        out << "[\"] ( ";
        // one level per char of the longest name
        std::function<void(size_t, int)> visit = [&](size_t idx, int depth) {
            if (depth >= COMMON_RECURSIVE_LIMIT) {
                throw std::invalid_argument("JSON schema property name is longer than " + std::to_string(COMMON_RECURSIVE_LIMIT) + " chars");
            }
            const auto & node = trie.nodes[idx];
            std::string rejects;
            auto first = true;
            for (const auto & [sym, child] : node.children) {
                std::string c = common_unicode_cpt_to_utf8(sym.value);
                rejects += c;
                if (first) {
                    first = false;
                } else {
                    out << " | ";
                }
                out << "[" << c << "]";
                if (!trie.nodes[child].children.empty()) {
                    out << " (";
                    visit(child, depth + 1);
                    out << ")";
                } else {
                    out << " " << char_rule << "+";
                }
            }
            if (!node.children.empty()) {
                out << " | [^\"" << rejects << "] " << char_rule << "*";
            }
        };
        visit(0, 0);

        out << " )";
        if (trie.nodes[0].pattern < 0) {
            out << "?";
        }
        out << " [\"]";
        return out.str();
    }

    std::string _resolve_ref(const common_chat_schema_ref & schema) {
        auto it = schema.ref.find('#');
        std::string ref_fragment = it != std::string::npos ? schema.ref.substr(it + 1) : schema.ref;
        std::string ref_name = "ref" + gbnf_format_rule_name(ref_fragment);
        if (_rules.find(ref_name) == _rules.end() && _refs_being_resolved.find(schema.ref) == _refs_being_resolved.end()) {
            if (!schema.target) {
                _errors.push_back("Unresolved $ref " + schema.ref);
                return "";
            }
            _refs_being_resolved.insert(schema.ref);
            ref_name = visit(*schema.target, ref_name);
            _refs_being_resolved.erase(schema.ref);
        }
        return ref_name;
    }

    std::string _build_object_rule(
        const std::vector<std::pair<std::string, const common_chat_schema *>> & properties,
        const std::unordered_set<std::string> & required,
        const std::string & name,
        const common_chat_schema * additional_properties)
    {
        std::vector<std::string> required_props;
        std::vector<std::string> optional_props;
        std::unordered_map<std::string, std::string> prop_kv_rule_names;
        std::vector<std::string> prop_names;
        for (const auto & kv : properties) {
            const auto &prop_name = kv.first;
            const auto &prop_schema = kv.second;

            std::string prop_rule_name = visit(*prop_schema, name + (name.empty() ? "" : "-") + prop_name);
            prop_kv_rule_names[prop_name] = _add_rule(
                name + (name.empty() ? "" : "-") + prop_name + "-kv",
                format_literal(json(prop_name).dump()) + " space \":\" space " + prop_rule_name
            );
            if (required.find(prop_name) != required.end()) {
                required_props.push_back(prop_name);
            } else {
                optional_props.push_back(prop_name);
            }
            prop_names.push_back(prop_name);
        }
        if (additional_properties) {
            std::string sub_name = name + (name.empty() ? "" : "-") + "additional";
            std::string value_rule =
                additional_properties->kind() != common_chat_schema::KIND_ANY ? visit(*additional_properties, sub_name + "-value")
                : _add_primitive("value", PRIMITIVE_RULES.at("value"));

            auto key_rule =
                prop_names.empty() ? _add_primitive("string", PRIMITIVE_RULES.at("string"))
                : _add_rule(sub_name + "-k", _not_strings(prop_names));
            std::string kv_rule = _add_rule(sub_name + "-kv", key_rule + " \":\" space " + value_rule);
            prop_kv_rule_names["*"] = kv_rule;
            optional_props.push_back("*");
        }

        if (required_props.empty() && optional_props.empty()) {
            return "\"{\" space \"}\"";
        }

        std::string rule = "\"{\" space ";
        for (size_t i = 0; i < required_props.size(); i++) {
            if (i > 0) {
                rule += " \",\" space ";
            }
            rule += prop_kv_rule_names[required_props[i]];
        }

        if (!optional_props.empty()) {
            rule += " (";
            if (!required_props.empty()) {
                rule += " \",\" space ( ";
            }

            std::function<std::string(const std::vector<std::string> &, bool)> get_recursive_refs = [&](const std::vector<std::string> & ks, bool first_is_optional) {
                std::string res;
                if (ks.empty()) {
                    return res;
                }
                const std::string& k = ks[0];
                std::string kv_rule_name = prop_kv_rule_names[k];
                std::string comma_ref = "( \",\" space " + kv_rule_name + " )";
                if (first_is_optional) {
                    res = comma_ref + (k == "*" ? "*" : "?");
                } else {
                    res = kv_rule_name + (k == "*" ? " " + comma_ref + "*" : "");
                }
                if (ks.size() > 1) {
                    res += " " + _add_rule(
                        name + (name.empty() ? "" : "-") + k + "-rest",
                        get_recursive_refs(std::vector<std::string>(ks.begin() + 1, ks.end()), true)
                    );
                }
                return res;
            };

            for (size_t i = 0; i < optional_props.size(); i++) {
                if (i > 0) {
                    rule += " | ";
                }
                rule += get_recursive_refs(std::vector<std::string>(optional_props.begin() + i, optional_props.end()), false);
            }
            if (!required_props.empty()) {
                rule += " )";
            }
            rule += " )?";
        }

        rule += " space \"}\"";

        return rule;
    }

    std::string _add_primitive(const std::string & name, const BuiltinRule & rule) {
        auto n = _add_rule(name, rule.content);
        for (const auto & dep : rule.deps) {
            BuiltinRule dep_rule;
            auto it = PRIMITIVE_RULES.find(dep);
            if (it == PRIMITIVE_RULES.end()) {
                it = STRING_FORMAT_RULES.find(dep);
                if (it == STRING_FORMAT_RULES.end()) {
                    _errors.push_back("Rule " + dep + " not known");
                    continue;
                }
            }
            if (_rules.find(dep) == _rules.end()) {
                _add_primitive(dep, it->second);
            }
        }
        return n;
    }

public:
    explicit common_chat_schema_converter(bool dotall) : _dotall(dotall) {
        _rules["space"] = SPACE_RULE;
    }

    std::string add_schema(const std::string & name, const common_chat_schema & schema) {
        return visit(schema, name);
    }

    static std::string _generate_constant_rule(const json & value) {
        return format_literal(value.dump());
    }

    std::string _visit_primitive(const std::string & rule_name, const std::string & type) {
        return _add_primitive(rule_name == "root" ? "root" : type, PRIMITIVE_RULES.at(type));
    }

    std::string _visit_all_of(const common_chat_schema_all_of & schema, const std::string & name, const std::string & rule_name) {
        std::unordered_set<std::string> required;
        std::vector<std::pair<std::string, const common_chat_schema *>> properties;
        std::map<std::string, size_t> enum_values;
        std::vector<const common_chat_schema *> leaves;
        std::function<void(const common_chat_schema &, bool, int)> add_component = [&](const common_chat_schema & comp, bool is_required, int depth) {
            if (depth >= COMMON_RECURSIVE_LIMIT) {
                throw std::invalid_argument("JSON schema is nested more than " + std::to_string(COMMON_RECURSIVE_LIMIT) + " levels deep");
            }
            if (comp.kind() == common_chat_schema::KIND_REF) {
                if (const auto * target = as<common_chat_schema_ref>(comp).target) {
                    add_component(*target, is_required, depth + 1);
                }
            } else if (comp.kind() == common_chat_schema::KIND_OBJECT) {
                for (const auto & prop : as<common_chat_schema_object>(comp).properties) {
                    properties.emplace_back(prop.name, prop.schema.get());
                    if (is_required) {
                        required.insert(prop.name);
                    }
                }
            } else if (comp.kind() == common_chat_schema::KIND_ENUM) {
                for (const auto & v : as<common_chat_schema_enum>(comp).values) {
                    enum_values[_generate_constant_rule(v)] += 1;
                }
            } else if (is_required && comp.kind() != common_chat_schema::KIND_ANY) {
                // Direct non-structural children are used for merging. anyOf alternatives are not merged.
                // Empty schemas are skipped.
                leaves.push_back(&comp);
            }
        };
        for (const auto & child : schema.children) {
            if (child->kind() == common_chat_schema::KIND_ANY_OF) {
                for (const auto & alt : as<common_chat_schema_any_of>(*child).children) {
                    add_component(*alt, false, 0);
                }
            } else {
                add_component(*child, true, 0);
            }
        }
        if (!enum_values.empty()) {
            std::vector<std::string> enum_intersection;
            for (const auto & p : enum_values) {
                if (p.second == schema.children.size()) {
                    enum_intersection.push_back(p.first);
                }
            }
            if (!enum_intersection.empty()) {
                return _add_rule(rule_name, "(" + string_join(enum_intersection, " | ") + ")");
            }
        }

        if (properties.empty() && !leaves.empty()) {
            if (leaves.size() == 1) {
                return visit(*leaves[0], name);
            }
            bool all_numeric = true;
            bool any_integer = false;
            int64_t lo = std::numeric_limits<int64_t>::min();
            int64_t hi = std::numeric_limits<int64_t>::max();
            for (const auto * leaf : leaves) {
                if (leaf->kind() == common_chat_schema::KIND_INTEGER) {
                    const auto & i = as<common_chat_schema_integer>(*leaf);
                    any_integer = true;
                    lo = std::max(lo, i.minimum);
                    hi = std::min(hi, i.maximum);
                } else if (leaf->kind() != common_chat_schema::KIND_NUMBER) {
                    all_numeric = false;
                }
            }
            if (all_numeric) {
                if (lo > hi) {
                    throw std::invalid_argument("allOf has an empty numeric range");
                }
                if (any_integer) {
                    common_chat_schema_integer merged;
                    merged.minimum = lo;
                    merged.maximum = hi;
                    return visit(merged, name);
                }
                return visit(*leaves[0], name);
            }
        }
        return _add_rule(rule_name, _build_object_rule(properties, required, name, nullptr));
    }

    std::string visit(const common_chat_schema & schema, const std::string & name) {
        // the $ref targets are visited too, a $ref chain is not bounded by the builder
        depth_guard guard(_depth);
        std::string rule_name = is_reserved_name(name) ? name + "-" : name.empty() ? "root" : name;
        std::string sub_name  = name + (name.empty() ? "" : "-");

        switch (schema.kind()) {
            case common_chat_schema::KIND_REF:
                return _add_rule(rule_name, _resolve_ref(as<common_chat_schema_ref>(schema)));
            case common_chat_schema::KIND_ANY_OF:
                return _add_rule(rule_name, _generate_union_rule(name, as<common_chat_schema_any_of>(schema).children));
            case common_chat_schema::KIND_ALL_OF:
                return _visit_all_of(as<common_chat_schema_all_of>(schema), name, rule_name);
            case common_chat_schema::KIND_CONST:
                return _add_rule(rule_name, _generate_constant_rule(as<common_chat_schema_const>(schema).value));
            case common_chat_schema::KIND_ENUM: {
                std::vector<std::string> enum_values;
                for (const auto & v : as<common_chat_schema_enum>(schema).values) {
                    enum_values.push_back(_generate_constant_rule(v));
                }
                return _add_rule(rule_name, "(" + string_join(enum_values, " | ") + ")");
            }
            case common_chat_schema::KIND_OBJECT: {
                const auto & obj = as<common_chat_schema_object>(schema);
                if (obj.properties.empty() && obj.additional_properties && obj.additional_properties->kind() == common_chat_schema::KIND_ANY) {
                    return _add_rule(rule_name, _add_primitive("object", PRIMITIVE_RULES.at("object")));
                }
                std::vector<std::pair<std::string, const common_chat_schema *>> properties;
                std::unordered_set<std::string> required;
                for (const auto & prop : obj.properties) {
                    properties.emplace_back(prop.name, prop.schema.get());
                    if (prop.required) {
                        required.insert(prop.name);
                    }
                }
                return _add_rule(rule_name, _build_object_rule(properties, required, name, obj.additional_properties.get()));
            }
            case common_chat_schema::KIND_TUPLE: {
                const auto & items = as<common_chat_schema_tuple>(schema).items;
                std::string rule = "\"[\" space ";
                for (size_t i = 0; i < items.size(); i++) {
                    if (i > 0) {
                        rule += " \",\" space ";
                    }
                    rule += visit(*items[i], sub_name + "tuple-" + std::to_string(i));
                }
                rule += " space \"]\"";
                return _add_rule(rule_name, rule);
            }
            case common_chat_schema::KIND_ARRAY: {
                const auto & arr = as<common_chat_schema_array>(schema);
                if (arr.items->kind() == common_chat_schema::KIND_ANY && arr.min_items == 0 && arr.max_items < 0) {
                    return _visit_primitive(rule_name, "array");
                }
                std::string item_rule_name = visit(*arr.items, sub_name + "item");
                int max_items = arr.max_items < 0 ? std::numeric_limits<int>::max() : arr.max_items;
                return _add_rule(rule_name, "\"[\" space " + build_repetition(item_rule_name, arr.min_items, max_items, "\",\" space") + " space \"]\"");
            }
            case common_chat_schema::KIND_STRING: {
                const auto & str = as<common_chat_schema_string>(schema);
                if (!str.pattern.empty()) {
                    return _visit_pattern(str.pattern, rule_name);
                }
                if (str.format == common_chat_schema::FORMAT_UUID) {
                    return _visit_primitive(rule_name, "uuid");
                }
                if (str.format != common_chat_schema::FORMAT_NONE) {
                    std::string prim_name = std::string(str.format == common_chat_schema::FORMAT_DATE ? "date" : str.format == common_chat_schema::FORMAT_TIME ? "time" : "date-time") + "-string";
                    return _add_rule(rule_name, _add_primitive(prim_name, STRING_FORMAT_RULES.at(prim_name)));
                }
                if (str.min_length > 0 || str.max_length >= 0) {
                    std::string char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
                    int max_len = str.max_length < 0 ? std::numeric_limits<int>::max() : str.max_length;
                    return _add_rule(rule_name, "\"\\\"\" " + build_repetition(char_rule, str.min_length, max_len) + " \"\\\"\"");
                }
                return _visit_primitive(rule_name, "string");
            }
            case common_chat_schema::KIND_INTEGER: {
                const auto & i = as<common_chat_schema_integer>(schema);
                if (i.minimum == std::numeric_limits<int64_t>::min() && i.maximum == std::numeric_limits<int64_t>::max()) {
                    return _visit_primitive(rule_name, "integer");
                }
                std::stringstream out;
                out << "(";
                build_min_max_int(i.minimum, i.maximum, out);
                out << ")";
                return _add_rule(rule_name, out.str());
            }
            case common_chat_schema::KIND_NUMBER:
                return _visit_primitive(rule_name, "number");
            case common_chat_schema::KIND_BOOLEAN:
                return _visit_primitive(rule_name, "boolean");
            case common_chat_schema::KIND_NULL:
                return _visit_primitive(rule_name, "null");
            case common_chat_schema::KIND_ANY:
                return _add_rule(rule_name, _add_primitive("value", PRIMITIVE_RULES.at("value")));
        }
        return "";
    }

    void check_errors() {
        if (!_errors.empty()) {
            throw std::invalid_argument("JSON schema conversion failed:\n" + string_join(_errors, "\n"));
        }
        if (!_warnings.empty()) {
            fprintf(stderr, "WARNING: JSON schema conversion was incomplete: %s\n", string_join(_warnings, "; ").c_str());
        }
    }

    std::string format_grammar() {
        std::stringstream ss;
        for (const auto & kv : _rules) {
            ss << kv.first << " ::= " << kv.second << '\n';
        }
        return ss.str();
    }
};

std::string json_schema_to_grammar(const common_json & schema, bool force_gbnf) {
#ifdef LLAMA_USE_LLGUIDANCE
    if (!force_gbnf) {
        return "%llguidance {}\nstart: %json " + schema.dump();
    }
#else
    (void)force_gbnf;
#endif // LLAMA_USE_LLGUIDANCE
    try {
        return json_schema_to_grammar(common_chat_schema_from_json(schema));
    } catch (const std::runtime_error & e) {
        throw std::invalid_argument(std::string("JSON schema conversion failed:\n") + e.what());
    }
}

std::string json_schema_to_grammar(const common_chat_schema_document & schema) {
    common_chat_schema_converter converter(false);
    converter.visit(*schema.root, "");
    converter.check_errors();
    return converter.format_grammar();
}

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options) {
    common_chat_schema_converter converter(options.dotall);
    common_grammar_builder builder {
        /* .add_rule = */ [&](const std::string & name, const std::string & rule) {
            return converter._add_rule(name, rule);
        },
        /* .add_schema = */ [&](const std::string & name, const common_chat_schema & schema) {
            return converter.add_schema(name == "root" ? "" : name, schema);
        },
    };
    cb(builder);
    converter.check_errors();
    return converter.format_grammar();
}
