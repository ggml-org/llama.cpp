#include "jinja/string.h"
#include "jinja/value.h"
#include "unicode.h"

#include <algorithm>
#include <cctype>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace jinja {

bool is_ascii(std::string_view s) {
    // no early exit, so that the compiler can vectorize the loop
    unsigned char bits = 0;
    for (const char c : s) {
        bits |= static_cast<unsigned char>(c);
    }
    return bits < 0x80;
}

size_t utf8_length(std::string_view s) {
    if (is_ascii(s)) {
        return s.size();
    }
    size_t len = 0;
    for (size_t pos = 0; pos < s.size(); pos += utf8_char_size(s, pos)) {
        ++len;
    }
    return len;
}

std::string_view utf8_char_at(std::string_view s, size_t index) {
    if (is_ascii(s)) {
        return s.substr(index, 1);
    }
    size_t pos = 0;
    while (index-- > 0) {
        pos += utf8_char_size(s, pos);
    }
    return s.substr(pos, utf8_char_size(s, pos));
}

std::vector<std::string_view> utf8_chars(std::string_view s) {
    std::vector<std::string_view> chars;
    chars.reserve(utf8_length(s));
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t size = utf8_char_size(s, pos);
        chars.push_back(s.substr(pos, size));
        pos += size;
    }
    return chars;
}

//
// string_part
//

bool string_part::is_uppercase() const {
    for (char c : val) {
        if (std::islower(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

bool string_part::is_lowercase() const {
    for (char c : val) {
        if (std::isupper(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

//
// string
//

void string::mark_input(uint32_t mark) {
    for (auto & part : parts) {
        part.mark = mark_normalize(mark);
    }
}

std::string string::str() const {
    std::string result;
    result.reserve(length());
    for (const auto & part : parts) {
        result += part.val;
    }
    return result;
}

bool string::empty() const {
    for (const auto & part : parts) {
        if (!part.val.empty()) {
            return false;
        }
    }
    return true;
}

bool string::equals(const string & other) const {
    size_t part = 0, offset = 0;
    for (const auto & left : parts) {
        std::string_view text(left.val);
        while (!text.empty()) {
            while (part < other.parts.size() && offset == other.parts[part].val.size()) {
                ++part;
                offset = 0;
            }
            if (part == other.parts.size()) {
                return false;
            }
            const auto & right = other.parts[part].val;
            const auto count = std::min(text.size(), right.size() - offset);
            if (text.substr(0, count) != std::string_view(right).substr(offset, count)) {
                return false;
            }
            text.remove_prefix(count);
            offset += count;
        }
    }
    while (part < other.parts.size() && offset == other.parts[part].val.size()) {
        ++part;
        offset = 0;
    }
    return part == other.parts.size();
}

size_t string::length() const {
    size_t len = 0;
    for (const auto & part : parts) {
        len += part.val.length();
    }
    return len;
}

void string::hash_update(hasher & hash) const noexcept {
    for (const auto & part : parts) {
        hash.update(part.val.data(), part.val.length());
    }
}

uint32_t string::common_mark() const {
    if (parts.empty()) {
        return 0;
    }
    uint32_t mark = UINT32_MAX;
    for (const auto & part : parts) {
        mark &= part.mark;
    }
    return mark;
}

bool string::is_uppercase() const {
    for (const auto & part : parts) {
        if (!part.is_uppercase()) {
            return false;
        }
    }
    return true;
}

bool string::is_lowercase() const {
    for (const auto & part : parts) {
        if (!part.is_lowercase()) {
            return false;
        }
    }
    return true;
}

bool string::is_alphanumeric() const {
    // FIXME: ASCII only, python also accepts unicode letters and digits
    if (empty()) {
        return false;
    }
    for (const auto & part : parts) {
        for (char c : part.val) {
            const auto uc = static_cast<unsigned char>(c);
            if (!std::isalpha(uc) && !std::isdigit(uc)) {
                return false;
            }
        }
    }
    return true;
}

void string::mark_input_based_on(const string & other) {
    const uint32_t mark = other.common_mark();
    for (auto & part : parts) {
        part.mark |= mark;
    }
}

string & string::append(const string & other) {
    for (const auto & part : other.parts) {
        parts.push_back(part);
    }
    return *this;
}

// in-place transformation

using transform_fn = std::function<std::string(const std::string&)>;
static string apply_transform(string & self, const transform_fn & fn) {
    for (auto & part : self.parts) {
        part.val = fn(part.val);
    }
    return self;
}

string string::uppercase() {
    return apply_transform(*this, [](const std::string & s) {
        std::string res = s;
        std::transform(res.begin(), res.end(), res.begin(), ::toupper);
        return res;
    });
}
string string::lowercase() {
    return apply_transform(*this, [](const std::string & s) {
        std::string res = s;
        std::transform(res.begin(), res.end(), res.begin(), ::tolower);
        return res;
    });
}
string string::capitalize() {
    bool is_first = true;
    for (auto & part : parts) {
        for (char & c : part.val) {
            const auto uc = static_cast<unsigned char>(c);
            c = static_cast<char>(is_first ? std::toupper(uc) : std::tolower(uc));
            is_first = false;
        }
    }
    return *this;
}
// mirrors Python str.title(): uppercase after an uncased char, lowercase after a cased one
static bool is_cased(unsigned char c) {
    // non-ASCII bytes count as cased, so UTF-8 text keeps its case
    return std::isupper(c) || std::islower(c) || c >= 0x80;
}

// used by the string.title() method
string string::title() {
    bool prev_is_cased = false;
    for (auto & part : parts) {
        for (char & c : part.val) {
            const auto uc = static_cast<unsigned char>(c);
            if (!is_cased(uc)) {
                prev_is_cased = false;
                continue;
            }
            c = static_cast<char>(prev_is_cased ? std::tolower(uc) : std::toupper(uc));
            prev_is_cased = true;
        }
    }
    return *this;
}

// mirrors Jinja2's title filter (do_title): words are split on runs of [- \s ( { [ < only,
// so an apostrophe or a digit does not start a new word: "they're 1st" -> "They're 1st"
string string::title_filter() {
    static const auto is_word_sep = [](unsigned char c) {
        return c == '-' || c == '(' || c == '{' || c == '[' || c == '<' || std::isspace(c);
    };
    bool capitalize_next = true;
    for (auto & part : parts) {
        for (char & c : part.val) {
            const auto uc = static_cast<unsigned char>(c);
            if (is_word_sep(uc)) {
                capitalize_next = true;
                continue;
            }
            c = static_cast<char>(capitalize_next ? std::toupper(uc) : std::tolower(uc));
            capitalize_next = false;
        }
    }
    return *this;
}
// mirrors Python str.isspace() (CPython Py_UNICODE_ISSPACE)
static bool is_unicode_whitespace(uint32_t cp) {
    return (cp >= 0x0009 && cp <= 0x000D) ||
           (cp >= 0x001C && cp <= 0x0020) ||
           cp == 0x0085 ||
           cp == 0x00A0 ||
           cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 ||
           cp == 0x2029 ||
           cp == 0x202F ||
           cp == 0x205F ||
           cp == 0x3000;
}

static std::vector<uint32_t> decode_utf8_cpts(std::string_view s) {
    std::vector<uint32_t> cpts;
    size_t pos = 0;
    while (pos < s.size()) {
        auto parsed = common_parse_utf8_codepoint(s, pos);
        if (parsed.status == utf8_parse_result::SUCCESS) {
            cpts.push_back(parsed.codepoint);
            pos += parsed.bytes_consumed;
        } else {
            // skip invalid UTF-8 bytes so they never match non-strippable raw bytes in the input
            pos += 1;
        }
    }
    return cpts;
}

string string::strip(bool left, bool right, std::optional<const std::string_view> chars) {
    if (parts.empty()) {
        return *this;
    }

    std::vector<uint32_t> char_cpts;
    if (chars) {
        char_cpts = decode_utf8_cpts(*chars);
    }

    auto match_cp = [&](uint32_t cp) -> bool {
        if (chars) {
            return std::find(char_cpts.begin(), char_cpts.end(), cp) != char_cpts.end();
        }
        return is_unicode_whitespace(cp);
    };

    const std::string full = str();
    size_t start = 0;
    size_t end = full.size();

    if (left) {
        while (start < end) {
            auto parsed = common_parse_utf8_codepoint(full, start);
            if (parsed.status != utf8_parse_result::SUCCESS || !match_cp(parsed.codepoint)) {
                break;
            }
            start += parsed.bytes_consumed;
        }
    }

    if (right) {
        size_t new_end = start;
        size_t pos = start;
        while (pos < end) {
            auto parsed = common_parse_utf8_codepoint(full, pos);
            if (parsed.status != utf8_parse_result::SUCCESS) {
                pos += 1;
                new_end = pos;
            } else {
                pos += parsed.bytes_consumed;
                if (!match_cp(parsed.codepoint)) {
                    new_end = pos;
                }
            }
        }
        end = new_end;
    }

    std::vector<string_part> new_parts;
    size_t offset = 0;
    for (const auto & part : parts) {
        const size_t part_start = offset;
        const size_t part_end = offset + part.val.size();
        offset = part_end;

        const size_t keep_start = std::max(part_start, start);
        const size_t keep_end = std::min(part_end, end);
        if (keep_start < keep_end) {
            new_parts.push_back({
                part.mark,
                part.val.substr(keep_start - part_start, keep_end - keep_start)
            });
        }
    }
    parts = std::move(new_parts);
    return *this;
}

} // namespace jinja
