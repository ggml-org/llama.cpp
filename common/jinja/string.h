#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "unicode.h"
#include "utils.h"

namespace jinja {

// allow differentiate between user input strings and template strings
// mark is a bitfield, 0 means template string, non-zero means input
// bit 0 (MARK_INPUT) is set on all input, other bits are defined by downstream code
// transformations should handle the mark as follows:
// - one-to-one (e.g., uppercase, lowercase): preserve the mark
// - one-to-many (e.g., strip): all resulting parts keep the mark of the input string
// - many-to-one (e.g., concat): resulting part gets the bits common to ALL input parts
//   so it stays input only if ALL input parts are input
constexpr uint32_t MARK_INPUT = 1u;

// add MARK_INPUT to a non-zero mark
inline uint32_t mark_normalize(uint32_t mark) {
    return mark ? (mark | MARK_INPUT) : 0;
}

bool is_ascii(std::string_view s);

// size in bytes of the character at pos, pos must be less than s.size()
inline size_t utf8_char_size(std::string_view s, size_t pos) {
    if (!(s[pos] & 0x80)) {
        return 1;
    }
    const auto parsed = common_parse_utf8_codepoint(s, pos);
    return parsed.status == utf8_parse_result::SUCCESS ? parsed.bytes_consumed : 1;
}

// UTF-8 characters (codepoints) of a string, a byte that is not valid UTF-8 counts as one character
size_t utf8_length(std::string_view s);
// index must be less than utf8_length(s)
std::string_view utf8_char_at(std::string_view s, size_t index);
// the views point into s
std::vector<std::string_view> utf8_chars(std::string_view s);

struct string_part {
    uint32_t mark = 0;
    std::string val;

    bool is_input() const { return mark != 0; }
    bool is_uppercase() const;
    bool is_lowercase() const;
};

struct string {
    std::vector<string_part> parts;
    string() = default;
    string(const std::string & v, uint32_t mark = 0) {
        parts.push_back({mark_normalize(mark), v});
    }
    string(int v) {
        parts.push_back({0, std::to_string(v)});
    }
    string(double v) {
        parts.push_back({0, std::to_string(v)});
    }

    // set mark on all parts, overwrite the old mark, 0 means unmark
    void mark_input(uint32_t mark = MARK_INPUT);

    std::string str() const;
    size_t length() const; // in bytes
    bool empty() const;
    bool equals(const string & other) const;
    void hash_update(hasher & hash) const noexcept;
    // bits set in ALL parts, 0 if there is no part
    uint32_t common_mark() const;
    bool is_uppercase() const;
    bool is_lowercase() const;
    bool is_alphanumeric() const;

    // add the bits common to ALL parts of other
    void mark_input_based_on(const string & other);

    string & append(const string & other);

    // in-place transformations

    string uppercase();
    string lowercase();
    string capitalize();
    string title();        // Python str.title(), for the string.title() method
    string title_filter(); // Jinja2's title filter, a different function
    string strip(bool left, bool right, std::optional<const std::string_view> chars = std::nullopt);
};

} // namespace jinja
