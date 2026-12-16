#include "unicode.h"
#include "unicode-data.h"
#include "llama-vocab-regex.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

size_t unicode_len_utf8(char src) {
    const size_t lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    uint8_t highbits = static_cast<uint8_t>(src) >> 4;
    return lookup[highbits];
}

static std::string unicode_cpts_to_utf8(const std::vector<uint32_t> & cps) {
    std::string result;
    for (size_t i = 0; i < cps.size(); ++i) {
        result.append(unicode_cpt_to_utf8(cps[i]));
    }
    return result;
}

uint32_t unicode_cpt_from_utf8(const std::string & utf8, size_t & offset) {
    assert(offset < utf8.size());
    if (!(utf8[offset + 0] & 0x80)) {
        auto result = utf8[offset + 0];
        offset += 1;
        return result;
    }
    if (!(utf8[offset + 0] & 0x40)) {
        throw std::invalid_argument("invalid character");
    }

    auto is_not_cont = [&](size_t pos) {
        return (utf8[offset + pos] & 0xc0) != 0x80;
    };

    if (!(utf8[offset + 0] & 0x20)) {
        if (offset + 1 >= utf8.size() || is_not_cont(1)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x1f) << 6) | (utf8[offset + 1] & 0x3f);
        if (result < 0x80) {
            throw std::invalid_argument("invalid character");
        }
        offset += 2;
        return result;
    }
    if (!(utf8[offset + 0] & 0x10)) {
        if (offset + 2 >= utf8.size() || is_not_cont(1) || is_not_cont(2)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x0f) << 12) | ((utf8[offset + 1] & 0x3f) << 6) | (utf8[offset + 2] & 0x3f);
        if (result < 0x800) {
            throw std::invalid_argument("invalid character");
        }
        offset += 3;
        return result;
    }
    if (!(utf8[offset + 0] & 0x08)) {
        if (offset + 3 >= utf8.size() || is_not_cont(1) || is_not_cont(2) || is_not_cont(3)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x07) << 18) | ((utf8[offset + 1] & 0x3f) << 12) | ((utf8[offset + 2] & 0x3f) << 6) | (utf8[offset + 3] & 0x3f);
        if (result < 0x10000 || result > 0x10ffff) {
            throw std::invalid_argument("invalid character");
        }
        offset += 4;
        return result;
    }
    throw std::invalid_argument("failed to convert utf8 to codepoint");
}

//static std::vector<uint16_t> unicode_cpt_to_utf16(uint32_t cpt) {
//    std::vector<uint16_t> result;
//    if (/* 0x0000 <= cpt && */ cpt <= 0xffff) {
//        result.emplace_back(cpt);
//        return result;
//    }
//    if (0x10000 <= cpt && cpt <= 0x10ffff) {
//        result.emplace_back(0xd800 | ((cpt - 0x10000) >> 10));
//        result.emplace_back(0xdc00 | ((cpt - 0x10000) & 0x03ff));
//        return result;
//    }
//    throw std::invalid_argument("failed to convert codepoint to utf16");
//}

//static std::vector<uint16_t> unicode_cpts_to_utf16(const std::vector<uint32_t> & cps) {
//    std::vector<uint16_t> result;
//    for (size_t i = 0; i < cps.size(); ++i) {
//        auto temp = unicode_cpt_to_utf16(cps[i]);
//        result.insert(result.end(), temp.begin(), temp.end());
//    }
//    return result;
//}

//static uint32_t unicode_cpt_from_utf16(const std::vector<uint16_t> & utf16, size_t & offset) {
//    assert(offset < utf16.size());
//    if (((utf16[0] >> 10) << 10) != 0xd800) {
//        auto result = utf16[offset + 0];
//        offset += 1;
//        return result;
//    }
//
//    if (offset + 1 >= utf16.size() || !((utf16[1] & 0xdc00) == 0xdc00)) {
//        throw std::invalid_argument("invalid character");
//    }
//
//    auto result = 0x10000 + (((utf16[0] & 0x03ff) << 10) | (utf16[1] & 0x03ff));
//    offset += 2;
//    return result;
//}

//static std::vector<uint32_t> unicode_cpts_from_utf16(const std::vector<uint16_t> & utf16) {
//    std::vector<uint32_t> result;
//    size_t offset = 0;
//    while (offset < utf16.size()) {
//        result.push_back(unicode_cpt_from_utf16(utf16, offset));
//    }
//    return result;
//}

static std::vector<unicode_cpt_flags> unicode_cpt_flags_array() {
    std::vector<unicode_cpt_flags> cpt_flags(MAX_CODEPOINTS, unicode_cpt_flags::UNDEFINED);

    assert (unicode_ranges_flags.begin()[0].first == 0);
    assert (unicode_ranges_flags.begin()[unicode_ranges_flags.size()-1].first == MAX_CODEPOINTS);
    for (size_t i = 1; i < unicode_ranges_flags.size(); ++i) {
        const auto range_ini = unicode_ranges_flags.begin()[i-1];  // codepoint_ini, flags
        const auto range_end = unicode_ranges_flags.begin()[i];    // codepoint_end, flags
        for (uint32_t cpt = range_ini.first; cpt < range_end.first; ++cpt) {
            cpt_flags[cpt] = range_ini.second;
        }
    }

    for (auto cpt : unicode_set_whitespace) {
        cpt_flags[cpt].is_whitespace = true;
    }

    for (auto &range : unicode_ranges_nfd) {  // start, last, nfd
        cpt_flags[range.nfd].is_nfd = true;
    }

    return cpt_flags;
}

static std::array<std::string, 256> unicode_byte_to_utf8_map() {
    std::array<std::string, 256> map;
    for (int ch = 0x21; ch <= 0x7E; ++ch) {  // u'!' to u'~'
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    for (int ch = 0xA1; ch <= 0xAC; ++ch) {  // u'¡' to u'¬'
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    for (int ch = 0xAE; ch <= 0xFF; ++ch) {  // u'®' to u'ÿ'
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    auto n = 0;
    for (int ch = 0; ch < 256; ++ch) {
        if (map[ch].empty()) {
            map[ch] = unicode_cpt_to_utf8(256 + n);
            ++n;
        }
    }
    return map;
}

static std::unordered_map<std::string, uint8_t> unicode_utf8_to_byte_map() {
    std::unordered_map<std::string, uint8_t> map;
    for (int ch = 0x21; ch <= 0x7E; ++ch) {  // u'!' to u'~'
        map[unicode_cpt_to_utf8(ch)] = ch;
    }
    for (int ch = 0xA1; ch <= 0xAC; ++ch) {  // u'¡' to u'¬'
        map[unicode_cpt_to_utf8(ch)] = ch;
    }
    for (int ch = 0xAE; ch <= 0xFF; ++ch) {  // u'®' to u'ÿ'
        map[unicode_cpt_to_utf8(ch)] = ch;
    }
    auto n = 0;
    for (int ch = 0; ch < 256; ++ch) {
        if (map.find(unicode_cpt_to_utf8(ch)) == map.end()) {
            map[unicode_cpt_to_utf8(256 + n)] = ch;
            ++n;
        }
    }
    return map;
}

static std::vector<int> unicode_cpt_to_byte_map() {
    std::vector<int> map;
    for (int ch = 0; ch < 256; ++ch) {
        size_t offset = 0;
        const uint32_t cpt = unicode_cpt_from_utf8(unicode_byte_to_utf8(ch), offset);
        if (cpt >= map.size()) {
            map.resize(cpt + 1, -1);
        }
        map[cpt] = ch;
    }
    return map;
}

static std::vector<std::string> unicode_byte_encoding_process(const std::vector<std::string> & bpe_words) {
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

// case folding for the letters of (?i:'s|'t|'re|'ve|'m|'ll|'d), U+017F (long s) folds to s
static uint32_t unicode_fold_contraction(uint32_t cpt) {
    return cpt == 0x017F ? 's' : unicode_tolower(cpt);
}

// GPT2 system regex:  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<size_t> unicode_split_gpt2(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size


    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            //if (len > 0) {
            //    std::string s = "";
            //    for(size_t p = end-len; p < end; p++)
            //        s += unicode_cpt_to_utf8(cpts[p]);
            //    printf(">>> '%s'\n", s.c_str());
            //}
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: 's|'t|'re|'ve|'m|'ll|'d
            if (cpt == '\'' && pos+1 < offset_end) {
                uint32_t cpt_next = _get_cpt(pos+1);
                if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                    pos += _add_token(pos+2);
                    continue;
                }
                if (pos+2 < offset_end) {
                    uint32_t cpt_next_next = _get_cpt(pos+2);
                    if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                        (cpt_next == 'v' && cpt_next_next == 'e') ||
                        (cpt_next == 'l' && cpt_next_next == 'l')) {
                        pos += _add_token(pos+3);
                        continue;
                    }
                }
            }

            auto flags2 = (cpt == ' ' ? _get_flags(pos+1) : flags);
            // regex: <space>?\p{L}+
            if (flags2.is_letter) {
                pos += (cpt == ' ');
                while (flags2.is_letter) {
                    flags2 = _get_flags(++pos);
                }
                _add_token(pos);
                continue;
            }
            // regex: <space>?\p{N}+
            if (flags2.is_number) {
                pos += (cpt == ' ');
                while (flags2.is_number) {
                    flags2 = _get_flags(++pos);
                }
                _add_token(pos);
                continue;
            }
            // regex: <space>?[^\s\p{L}\p{N}]+
            if (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags2.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            while (_get_flags(pos+num_whitespaces).is_whitespace) {
                num_whitespaces++;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

// LLAMA3 system regex: "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
static std::vector<size_t> unicode_split_llama3_impl(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets, bool contractions) {
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size


    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            //if (len > 0) {
            //    std::string s = "";
            //    for(size_t p = end-len; p < end; p++)
            //        s += unicode_cpt_to_utf8(cpts[p]);
            //    printf(">>> '%s'\n", s.c_str());
            //}
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: (?i:'s|'t|'re|'ve|'m|'ll|'d) // case insensitive
            if (contractions && cpt == '\'' && pos+1 < offset_end) {
                uint32_t cpt_next = unicode_fold_contraction(_get_cpt(pos+1));
                if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                    pos += _add_token(pos+2);
                    continue;
                }
                if (pos+2 < offset_end) {
                    uint32_t cpt_next_next = unicode_fold_contraction(_get_cpt(pos+2));
                    if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                        (cpt_next == 'v' && cpt_next_next == 'e') ||
                        (cpt_next == 'l' && cpt_next_next == 'l')) {
                        pos += _add_token(pos+3);
                        continue;
                    }
                }
            }

            // regex: [^\r\n\p{L}\p{N}]?\p{L}+
            if (!(cpt == '\r' || cpt == '\n' || flags.is_number)) {
                if (flags.is_letter || _get_flags(pos+1).is_letter) {  // one or more letters
                    pos++;
                    while (_get_flags(pos).is_letter) {
                        pos++;
                    }
                    _add_token(pos);
                    continue;
                }
            }

            // regex: \p{N}{1,3}
            if (flags.is_number) {
                size_t ini = pos;
                while (_get_flags(pos).is_number) {
                    if (++pos - ini >= 3 ) {
                        _add_token(pos);
                        ini = pos;
                    }
                }
                _add_token(pos);
                continue;
            }

            // regex: <space>?[^\s\p{L}\p{N}]+[\r\n]*
            auto flags2 = (cpt == ' ' ? _get_flags(pos+1) : flags);
            if (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                uint32_t cpt2 = _get_cpt(pos);
                while (cpt2 == '\r' || cpt2 == '\n') {
                    cpt2 = _get_cpt(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos+num_whitespaces).is_whitespace) {
                uint32_t cpt2 = _get_cpt(pos+num_whitespaces);
                if (cpt2 == '\r' || cpt2 == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }

            // regex: \s*[\r\n]+
            if (last_end_r_or_n > 0) {
                pos = last_end_r_or_n;
                _add_token(pos);
                continue;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

std::vector<size_t> unicode_split_llama3(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    return unicode_split_llama3_impl(cpts, offsets, true);
}

// llama3 without the English contractions
std::vector<size_t> unicode_split_llama3_nc(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    return unicode_split_llama3_impl(cpts, offsets, false);
}

std::vector<size_t> unicode_split_k2_horizon(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size


    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        // K2-Horizon: letter runs are (?:\p{L}|\p{M}|\u200C|\u200D)+
        auto _is_k2_letter = [&] (const size_t pos) -> bool {
            const uint32_t c = _get_cpt(pos);
            if (c == 0x200C || c == 0x200D) {
                return true;
            }
            const auto f = _get_flags(pos);
            return f.is_letter || f.is_accent_mark;
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: (?i:'s|'t|'re|'ve|'m|'ll|'d) // case insensitive
            if (cpt == '\'' && pos+1 < offset_end) {
                uint32_t cpt_next = unicode_fold_contraction(_get_cpt(pos+1));
                if (cpt_next == 0x017F) {
                    cpt_next = 's'; // Unicode case-folding of long s
                }
                if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                    pos += _add_token(pos+2);
                    continue;
                }
                if (pos+2 < offset_end) {
                    uint32_t cpt_next_next = unicode_fold_contraction(_get_cpt(pos+2));
                    if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                        (cpt_next == 'v' && cpt_next_next == 'e') ||
                        (cpt_next == 'l' && cpt_next_next == 'l')) {
                        pos += _add_token(pos+3);
                        continue;
                    }
                }
            }

            // regex: [^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+
            if (!(cpt == '\r' || cpt == '\n' || flags.is_number)) {
                if (_is_k2_letter(pos) || _is_k2_letter(pos+1)) {  // one or more letters/marks/ZWNJ/ZWJ
                    pos++;
                    while (_is_k2_letter(pos)) {
                        pos++;
                    }
                    _add_token(pos);
                    continue;
                }
            }

            // regex: \p{N}{1,3}
            if (flags.is_number) {
                size_t ini = pos;
                while (_get_flags(pos).is_number) {
                    if (++pos - ini >= 3 ) {
                        _add_token(pos);
                        ini = pos;
                    }
                }
                _add_token(pos);
                continue;
            }

            // regex: <space>?[^\s\p{L}\p{N}]+[\r\n]*
            auto flags2 = (cpt == ' ' ? _get_flags(pos+1) : flags);
            if (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                uint32_t cpt2 = _get_cpt(pos);
                while (cpt2 == '\r' || cpt2 == '\n') {
                    cpt2 = _get_cpt(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos+num_whitespaces).is_whitespace) {
                uint32_t cpt2 = _get_cpt(pos+num_whitespaces);
                if (cpt2 == '\r' || cpt2 == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }

            // regex: \s*[\r\n]+
            if (last_end_r_or_n > 0) {
                pos = last_end_r_or_n;
                _add_token(pos);
                continue;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

// Qwen2 system regex: "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
std::vector<size_t> unicode_split_qwen2(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size


    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            //if (len > 0) {
            //    std::string s = "";
            //    for(size_t p = end-len; p < end; p++)
            //        s += unicode_cpt_to_utf8(cpts[p]);
            //    printf(">>> '%s'\n", s.c_str());
            //}
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: (?i:'s|'t|'re|'ve|'m|'ll|'d) // case insensitive
            if (cpt == '\'' && pos+1 < offset_end) {
                uint32_t cpt_next = unicode_fold_contraction(_get_cpt(pos+1));
                if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                    pos += _add_token(pos+2);
                    continue;
                }
                if (pos+2 < offset_end) {
                    uint32_t cpt_next_next = unicode_fold_contraction(_get_cpt(pos+2));
                    if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                        (cpt_next == 'v' && cpt_next_next == 'e') ||
                        (cpt_next == 'l' && cpt_next_next == 'l')) {
                        pos += _add_token(pos+3);
                        continue;
                    }
                }
            }

            // regex: [^\r\n\p{L}\p{N}]?\p{L}+
            if (!(cpt == '\r' || cpt == '\n' || flags.is_number)) {
                if (flags.is_letter || _get_flags(pos+1).is_letter) {  // one or more letters
                    pos++;
                    while (_get_flags(pos).is_letter) {
                        pos++;
                    }
                    _add_token(pos);
                    continue;
                }
            }

            // regex: \p{N}
            if (flags.is_number) {
                pos++;
                _add_token(pos);
                continue;
            }

            // regex: <space>?[^\s\p{L}\p{N}]+[\r\n]*
            auto flags2 = (cpt == ' ' ? _get_flags(pos+1) : flags);
            if (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace | flags2.is_letter | flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                uint32_t cpt2 = _get_cpt(pos);
                while (cpt2 == '\r' || cpt2 == '\n') {
                    cpt2 = _get_cpt(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos+num_whitespaces).is_whitespace) {
                uint32_t cpt2 = _get_cpt(pos+num_whitespaces);
                if (cpt2 == '\r' || cpt2 == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }

            // regex: \s*[\r\n]+
            if (last_end_r_or_n > 0) {
                pos = last_end_r_or_n;
                _add_token(pos);
                continue;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

// Qwen3.5 system regex: "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
// Compared to Qwen2, letter-runs also consume Unicode combining marks (\p{M}): [\p{L}\p{M}]+ instead of \p{L}+
std::vector<size_t> unicode_split_qwen35(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets; // store the offset of each word
    bpe_offsets.reserve(offsets.size()); // Reserve memory for the approximate size


    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: (?i:'s|'t|'re|'ve|'m|'ll|'d) // case insensitive
            if (cpt == '\'' && pos+1 < offset_end) {
                uint32_t cpt_next = unicode_fold_contraction(_get_cpt(pos+1));
                if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                    pos += _add_token(pos+2);
                    continue;
                }
                if (pos+2 < offset_end) {
                    uint32_t cpt_next_next = unicode_fold_contraction(_get_cpt(pos+2));
                    if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                        (cpt_next == 'v' && cpt_next_next == 'e') ||
                        (cpt_next == 'l' && cpt_next_next == 'l')) {
                        pos += _add_token(pos+3);
                        continue;
                    }
                }
            }

            // regex: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (!(cpt == '\r' || cpt == '\n' || flags.is_number)) {
                if (flags.is_letter || flags.is_accent_mark || _get_flags(pos + 1).is_accent_mark || _get_flags(pos+1).is_letter) {
                    pos++;
                    while (_get_flags(pos).is_letter || _get_flags(pos).is_accent_mark) {
                        pos++;
                    }
                    _add_token(pos);
                    continue;
                }
            }

            // regex: \p{N}
            if (flags.is_number) {
                pos++;
                _add_token(pos);
                continue;
            }

            // regex: <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            auto flags2 = (cpt == ' ' ? _get_flags(pos+1) : flags);
            if (!(flags2.is_whitespace | flags2.is_letter | flags2.is_accent_mark | flags2.is_number) && flags.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace | flags2.is_letter | flags2.is_accent_mark | flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                uint32_t cpt2 = _get_cpt(pos);
                while (cpt2 == '\r' || cpt2 == '\n') {
                    cpt2 = _get_cpt(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos+num_whitespaces).is_whitespace) {
                uint32_t cpt2 = _get_cpt(pos+num_whitespaces);
                if (cpt2 == '\r' || cpt2 == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }

            // regex: \s*[\r\n]+
            if (last_end_r_or_n > 0) {
                pos = last_end_r_or_n;
                _add_token(pos);
                continue;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

// K2 regex (from tokenization_kimi.py):
// [\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<size_t> unicode_split_kimi_k2(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());

    static const size_t NO_MATCH = SIZE_MAX;

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        auto _is_han = [&] (const size_t pos) -> bool {
            return (offset_ini <= pos && pos < offset_end) && unicode_cpt_is_han(cpts[pos]);
        };

        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]], Lt is not told apart from Lm and Lo
        auto _is_upper = [&] (const size_t pos) -> bool {
            const auto flags = _get_flags(pos);
            return ((flags.is_letter && !flags.is_lowercase) || flags.is_accent_mark) && !_is_han(pos);
        };

        // [\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]
        auto _is_lower = [&] (const size_t pos) -> bool {
            const auto flags = _get_flags(pos);
            return ((flags.is_letter && !flags.is_uppercase) || flags.is_accent_mark) && !_is_han(pos);
        };

        // [^\r\n\p{L}\p{N}]
        auto _is_prefix = [&] (const size_t pos) -> bool {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);
            return cpt != OUT_OF_RANGE && cpt != '\r' && cpt != '\n' && !flags.is_letter && !flags.is_number;
        };

        // upper*lower+ from ini; the upper run gives back chars until a lower char can follow
        auto _match_upper_lower = [&] (const size_t ini) -> size_t {
            size_t end = ini;
            while (_is_upper(end)) {
                end++;
            }
            for (size_t k = end + 1; k-- > ini; ) {
                if (_is_lower(k)) {
                    end = k;
                    while (_is_lower(end)) {
                        end++;
                    }
                    return end;
                }
            }
            return NO_MATCH;
        };

        // upper+lower* from ini
        auto _match_upper_plus = [&] (const size_t ini) -> size_t {
            size_t end = ini;
            while (_is_upper(end)) {
                end++;
            }
            if (end == ini) {
                return NO_MATCH;
            }
            while (_is_lower(end)) {
                end++;
            }
            return end;
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; /*pos++*/ ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // regex: [\p{Han}]+
            if (_is_han(pos)) {
                while (_is_han(pos)) {
                    pos++;
                }
                _add_token(pos);
                continue;
            }

            // regex: [^\r\n\p{L}\p{N}]?<upper>*<lower>+(?i:'s|...)?|[^\r\n\p{L}\p{N}]?<upper>+<lower>*(?i:'s|...)?
            // same order of tries as the regex: the optional prefix is tried with and without inside each alternative
            {
                const bool prefix = _is_prefix(pos);
                size_t end = NO_MATCH;
                if (prefix) {
                    end = _match_upper_lower(pos + 1);
                }
                if (end == NO_MATCH) {
                    end = _match_upper_lower(pos);
                }
                if (end == NO_MATCH && prefix) {
                    end = _match_upper_plus(pos + 1);
                }
                if (end == NO_MATCH) {
                    end = _match_upper_plus(pos);
                }
                if (end != NO_MATCH) {
                    pos = end;
                    // regex: (?i:'s|'t|'re|'ve|'m|'ll|'d)?
                    if (_get_cpt(pos) == '\'' && pos + 1 < offset_end) {
                        uint32_t cpt_next = unicode_fold_contraction(_get_cpt(pos + 1));
                        if (cpt_next == 's' || cpt_next == 't' || cpt_next == 'm' || cpt_next == 'd') {
                            pos += 2;
                        } else if (pos + 2 < offset_end) {
                            uint32_t cpt_next_next = unicode_fold_contraction(_get_cpt(pos + 2));
                            if ((cpt_next == 'r' && cpt_next_next == 'e') ||
                                (cpt_next == 'v' && cpt_next_next == 'e') ||
                                (cpt_next == 'l' && cpt_next_next == 'l')) {
                                pos += 3;
                            }
                        }
                    }
                    _add_token(pos);
                    continue;
                }
            }

            // regex: \p{N}{1,3}
            if (flags.is_number) {
                size_t ini = pos;
                while (_get_flags(pos).is_number) {
                    if (++pos - ini >= 3) {
                        _add_token(pos);
                        ini = pos;
                    }
                }
                _add_token(pos);
                continue;
            }

            // regex: <space>?[^\s\p{L}\p{N}]+[\r\n]*
            auto flags2 = (cpt == ' ' ? _get_flags(pos + 1) : flags);
            if (!(flags2.is_whitespace || flags2.is_letter || flags2.is_number) && flags2.as_uint()) {
                pos += (cpt == ' ');
                while (!(flags2.is_whitespace || flags2.is_letter || flags2.is_number) && flags2.as_uint()) {
                    flags2 = _get_flags(++pos);
                }
                uint32_t cpt2 = _get_cpt(pos);
                while (cpt2 == '\r' || cpt2 == '\n') {
                    cpt2 = _get_cpt(++pos);
                }
                _add_token(pos);
                continue;
            }

            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos + num_whitespaces).is_whitespace) {
                uint32_t cpt2 = _get_cpt(pos + num_whitespaces);
                if (cpt2 == '\r' || cpt2 == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }

            // regex: \s*[\r\n]+
            if (last_end_r_or_n > 0) {
                pos = last_end_r_or_n;
                _add_token(pos);
                continue;
            }

            // regex: \s+(?!\S)
            if (num_whitespaces > 1 && _get_cpt(pos + num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: \s+
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

// AFMOE digit handling: splits digits with leading 1-2 based on total length modulo 3
std::vector<size_t> unicode_split_afmoe(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());


    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; ) {
            const auto flags = _get_flags(pos);

            // Handle digit sequences with special splitting logic
            if (flags.is_number) {
                size_t digit_start = pos;
                size_t digit_count = 0;

                // Count consecutive digits
                while (_get_flags(pos).is_number && pos < offset_end) {
                    digit_count++;
                    pos++;
                }

                // Split based on total length modulo 3
                size_t remainder = digit_count % 3;
                size_t current = digit_start;

                // Emit leading 1-2 digits if needed
                if (remainder > 0) {
                    _add_token(current + remainder);
                    current += remainder;
                }

                // Emit groups of 3
                while (current < digit_start + digit_count) {
                    _add_token(current + 3);
                    current += 3;
                }
                continue;
            }

            // For non-digits, just move forward
            pos++;
        }

        // Add any remaining content
        if (_prev_end < offset_end) {
            _add_token(offset_end);
        }
    }

    return bpe_offsets;
}

// \p{N}{1,3}: digit runs in groups of 3 from the left, other text stays one chunk
// shared by the flint, jais2, deepseek3, hunyuan-dense, joyai, hy-v4, spark2_5, gpt4o, minimax_m2, granite_emb_multi, tiny_aya, minicpm5 and zonos3 pre-tokenizers
std::vector<size_t> unicode_split_digits(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        size_t prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) {
            assert(prev_end <= end && end <= offset_end);
            if (end > prev_end) {
                bpe_offsets.push_back(end - prev_end);
            }
            prev_end = end;
        };

        size_t pos = offset_ini;
        while (pos < offset_end) {
            if (!unicode_cpt_flags_from_cpt(cpts[pos]).is_number) {
                pos++;
                continue;
            }
            _add_token(pos);
            size_t end = pos;
            while (end < offset_end && unicode_cpt_flags_from_cpt(cpts[end]).is_number) {
                end++;
            }
            while (pos < end) {
                pos = std::min(pos + 3, end);
                _add_token(pos);
            }
        }
        _add_token(offset_end);
    }

    return bpe_offsets;
}

// \p{N}: each digit is its own chunk
// shared by spark2_5, deepseek-coder, mellum2, viking, chameleon, soprano, youtu, tekken, bailingmoe, ufakzeka, exaone-moe
std::vector<size_t> unicode_split_digit(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        size_t prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) {
            assert(prev_end <= end && end <= offset_end);
            if (end > prev_end) {
                bpe_offsets.push_back(end - prev_end);
            }
            prev_end = end;
        };

        size_t pos = offset_ini;
        while (pos < offset_end) {
            if (unicode_cpt_flags_from_cpt(cpts[pos]).is_number) {
                _add_token(pos);
                _add_token(pos + 1);
            }
            pos++;
        }
        _add_token(offset_end);
    }

    return bpe_offsets;
}

// \p{N}+: whole digit runs
// shared by deepseek-llm, superbpe, minicpm5 and the default BPE pre-tokenizer
std::vector<size_t> unicode_split_digit_run(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        size_t prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) {
            assert(prev_end <= end && end <= offset_end);
            if (end > prev_end) {
                bpe_offsets.push_back(end - prev_end);
            }
            prev_end = end;
        };

        size_t pos = offset_ini;
        while (pos < offset_end) {
            if (!unicode_cpt_flags_from_cpt(cpts[pos]).is_number) {
                pos++;
                continue;
            }
            _add_token(pos);
            while (pos < offset_end && unicode_cpt_flags_from_cpt(cpts[pos]).is_number) {
                pos++;
            }
            _add_token(pos);
        }
        _add_token(offset_end);
    }

    return bpe_offsets;
}

// CJK runs: Hiragana, Katakana and CJK unified ideographs ranges
// shared by the flint, deepseek3, hunyuan-dense, joyai, hy-v4 and spark2_5 pre-tokenizers
std::vector<size_t> unicode_split_cjk(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());

    const auto is_cjk = [] (uint32_t cpt) {
        return (cpt >= 0x4E00 && cpt <= 0x9FA5) ||
               (cpt >= 0x3040 && cpt <= 0x309F) ||
               (cpt >= 0x30A0 && cpt <= 0x30FF);
    };

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        size_t prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) {
            assert(prev_end <= end && end <= offset_end);
            if (end > prev_end) {
                bpe_offsets.push_back(end - prev_end);
            }
            prev_end = end;
        };

        size_t pos = offset_ini;
        while (pos < offset_end) {
            if (!is_cjk(cpts[pos])) {
                pos++;
                continue;
            }
            _add_token(pos);
            while (pos < offset_end && is_cjk(cpts[pos])) {
                pos++;
            }
            _add_token(pos);
        }
        _add_token(offset_end);
    }

    return bpe_offsets;
}

// youtu first pattern: runs of Hangul, fullwidth punctuation, Bopomofo or CJK, one alternative per run
std::vector<size_t> unicode_split_youtu(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());

    const auto class_of = [] (uint32_t cpt) -> int {
        // the fallback remaps non-ASCII whitespace before matching, so it never hits these classes
        if (unicode_cpt_flags_from_cpt(cpt).is_whitespace) {
            return 0;
        }
        if ((cpt >= 0xAC00 && cpt <= 0xD7A3) || (cpt >= 0x3131 && cpt <= 0x318E)) {
            return 1;
        }
        if (cpt == 0xFF01 || cpt == 0x2026 || cpt == 0x201C || cpt == 0x201D ||
            cpt == 0x2018 || cpt == 0x2019 || cpt == 0x2014 || cpt == 0xFF1A ||
            cpt == 0xFF1B || cpt == 0xFF0C ||
            (cpt >= 0x3001 && cpt <= 0x303F) || (cpt >= 0xFE30 && cpt <= 0xFE4F)) {
            return 2;
        }
        if (cpt >= 0x3105 && cpt <= 0x312F) {
            return 3;
        }
        if ((cpt >= 0x4E00 && cpt <= 0x9FA5) || (cpt >= 0x3040 && cpt <= 0x309F) ||
            (cpt >= 0x30A0 && cpt <= 0x30FF)) {
            return 4;
        }
        return 0;
    };

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        size_t prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) {
            assert(prev_end <= end && end <= offset_end);
            if (end > prev_end) {
                bpe_offsets.push_back(end - prev_end);
            }
            prev_end = end;
        };

        size_t pos = offset_ini;
        while (pos < offset_end) {
            const int cls = class_of(cpts[pos]);
            if (cls == 0) {
                pos++;
                continue;
            }
            _add_token(pos);
            while (pos < offset_end && class_of(cpts[pos]) == cls) {
                pos++;
            }
            _add_token(pos);
        }
        _add_token(offset_end);
    }

    return bpe_offsets;
}

// flint pre-tokenizer, part 3: case-split words, punctuation runs, whitespace runs
std::vector<size_t> unicode_split_flint_words(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());

    static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;

    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };
        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };
        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]: letters except lowercase, plus marks
        auto _is_upper_class = [&] (const size_t pos) {
            const auto f = _get_flags(pos);
            return f.is_accent_mark || (f.is_letter && !f.is_lowercase);
        };
        // [\p{Ll}\p{Lm}\p{Lo}\p{M}]: letters except uppercase, plus marks (Lt shares the Lm/Lo byte)
        auto _is_lower_class = [&] (const size_t pos) {
            const auto f = _get_flags(pos);
            return f.is_accent_mark || (f.is_letter && !f.is_uppercase);
        };
        auto _is_ps = [&] (const size_t pos) {
            const auto f = _get_flags(pos);
            return f.is_punctuation || f.is_symbol;
        };

        size_t prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) {
            assert(prev_end <= end && end <= offset_end);
            if (end > prev_end) {
                bpe_offsets.push_back(end - prev_end);
            }
            prev_end = end;
        };

        // optional contraction suffix (?i:'s|'t|'re|'ve|'m|'ll|'d)
        auto _contraction = [&] (size_t end) -> size_t {
            if (_get_cpt(end) == '\'' && end + 1 < offset_end) {
                const uint32_t c1 = unicode_fold_contraction(_get_cpt(end + 1));
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    end += 2;
                } else if (end + 2 < offset_end) {
                    const uint32_t c2 = unicode_fold_contraction(_get_cpt(end + 2));
                    const bool re = c1 == 'r' && c2 == 'e';
                    const bool ve = c1 == 'v' && c2 == 'e';
                    const bool ll = c1 == 'l' && c2 == 'l';
                    if (re || ve || ll) {
                        end += 3;
                    }
                }
            }
            return end;
        };

        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        auto _word_alt1 = [&] (const size_t pos) -> size_t {
            size_t upper_end = pos;
            while (_is_upper_class(upper_end)) {
                upper_end++;
            }
            size_t end = pos;
            if (_is_lower_class(upper_end)) {
                end = upper_end;
                while (_is_lower_class(end)) {
                    end++;
                }
            } else {
                // gives back chars until [lower]+ can match, i.e. down to the last lower-class char
                for (size_t i = upper_end; i > pos; i--) {
                    if (_is_lower_class(i - 1)) {
                        end = i;
                        break;
                    }
                }
            }
            return end == pos ? pos : _contraction(end);
        };

        // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        auto _word_alt2 = [&] (const size_t pos) -> size_t {
            size_t end = pos;
            while (_is_upper_class(end)) {
                end++;
            }
            if (end == pos) {
                return pos;
            }
            while (_is_lower_class(end)) {
                end++;
            }
            return _contraction(end);
        };

        // [^\r\n\p{L}\p{N}]
        auto _lead = [&] (const size_t pos) -> bool {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);
            return !(cpt == '\r' || cpt == '\n' || flags.is_letter || flags.is_number);
        };

        for (size_t pos = offset_ini; pos < offset_end; /* pos++ */) {
            const uint32_t cpt = _get_cpt(pos);

            // words: the optional leading [^\r\n\p{L}\p{N}] is tried first within each alternative
            size_t word_end = pos;
            if (_lead(pos)) {
                const size_t e = _word_alt1(pos + 1);
                if (e > pos + 1) {
                    word_end = e;
                }
            }
            if (word_end == pos) {
                word_end = _word_alt1(pos);
            }
            if (word_end == pos && _lead(pos)) {
                const size_t e = _word_alt2(pos + 1);
                if (e > pos + 1) {
                    word_end = e;
                }
            }
            if (word_end == pos) {
                word_end = _word_alt2(pos);
            }
            if (word_end > pos) {
                _add_token(pos);
                _add_token(word_end);
                pos = word_end;
                continue;
            }

            //  ?[\p{P}\p{S}]+[\r\n]*
            size_t ps_ini = pos;
            if (cpt == ' ' && _is_ps(pos + 1)) {
                ps_ini = pos + 1;
            } else if (!_is_ps(pos)) {
                ps_ini = offset_end;
            }
            if (ps_ini < offset_end) {
                size_t end = ps_ini;
                while (_is_ps(end)) {
                    end++;
                }
                while (_get_cpt(end) == '\r' || _get_cpt(end) == '\n') {
                    end++;
                }
                _add_token(pos);
                _add_token(end);
                pos = end;
                continue;
            }

            // whitespace runs: \s*[\r\n]+ then \s+(?!\S) then \s+
            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos + num_whitespaces).is_whitespace) {
                const uint32_t c = _get_cpt(pos + num_whitespaces);
                if (c == '\r' || c == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }
            if (last_end_r_or_n > 0) {
                _add_token(pos);
                _add_token(last_end_r_or_n);
                pos = last_end_r_or_n;
                continue;
            }
            if (num_whitespaces > 1 && _get_cpt(pos + num_whitespaces) != OUT_OF_RANGE) {
                _add_token(pos);
                _add_token(pos + num_whitespaces - 1);
                pos += num_whitespaces - 1;
                continue;
            }
            if (num_whitespaces > 0) {
                _add_token(pos);
                _add_token(pos + num_whitespaces);
                pos += num_whitespaces;
                continue;
            }

            // no alternative matches: leave the char as a gap chunk
            pos++;
        }
        _add_token(offset_end);
    }

    return bpe_offsets;
}

// regex: [^\n]+|[\n]+
// splits text into runs of non-newline characters and runs of newline characters
std::vector<size_t> unicode_split_newlines(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());


    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        size_t pos = offset_ini;
        while (pos < offset_end) {
            const bool is_newline = (cpts[pos] == '\n');
            const size_t run_start = pos;
            while (pos < offset_end && (cpts[pos] == '\n') == is_newline) {
                pos++;
            }
            bpe_offsets.push_back(pos - run_start);
        }
    }

    return bpe_offsets;
}

// regex:  ?[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+| ?(?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\p{L})\p{M}*)+(?: (?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\p{L})\p{M}*)+)*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Raon-1 mini: CJK runs are split from other letters, letter runs keep marks and can span one space, digits are grouped by 3 from the right
std::vector<size_t> unicode_split_raon(const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> bpe_offsets;
    bpe_offsets.reserve(offsets.size());


    size_t start = 0;
    for (auto offset : offsets) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        assert(offset_end <= cpts.size());
        start = offset_end;

        static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
        auto _get_cpt = [&] (const size_t pos) -> uint32_t {
            return (offset_ini <= pos && pos < offset_end) ? cpts[pos] : OUT_OF_RANGE;
        };

        auto _get_flags = [&] (const size_t pos) -> unicode_cpt_flags {
            return (offset_ini <= pos && pos < offset_end) ? unicode_cpt_flags_from_cpt(cpts[pos]) : unicode_cpt_flags{};
        };

        // [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]
        auto _is_cjk = [&] (const size_t pos) -> bool {
            const uint32_t cpt = _get_cpt(pos);
            return (0x4e00 <= cpt && cpt <= 0x9fa5) || (0x3040 <= cpt && cpt <= 0x30ff);
        };

        // (?![CJK])\p{L}
        auto _is_letter = [&] (const size_t pos) -> bool {
            return _get_flags(pos).is_letter && !_is_cjk(pos);
        };

        // [^\s\p{L}\p{N}]
        auto _is_punct = [&] (const size_t pos) -> bool {
            if (pos < offset_ini || offset_end <= pos) {
                return false;
            }
            const auto flags = _get_flags(pos);
            return !flags.is_whitespace && !flags.is_letter && !flags.is_number;
        };

        size_t _prev_end = offset_ini;
        auto _add_token = [&] (const size_t end) -> size_t {
            assert(_prev_end <= end && end <= offset_end);
            size_t len = end - _prev_end;
            if (len > 0) {
                bpe_offsets.push_back(len);
            }
            _prev_end = end;
            return len;
        };

        for (size_t pos = offset_ini; pos < offset_end; ) {
            const uint32_t cpt = _get_cpt(pos);
            const auto flags = _get_flags(pos);

            // the CJK, letter and punctuation alternatives accept one optional leading space
            size_t pos2 = pos + (cpt == ' ');

            // regex: ' ?[CJK]+'
            if (_is_cjk(pos2)) {
                do {
                    pos2++;
                } while (_is_cjk(pos2));
                pos += _add_token(pos2);
                continue;
            }

            // regex: ' ?(?:(?:(?![CJK])\p{L})\p{M}*)+(?: (?:(?:(?![CJK])\p{L})\p{M}*)+)*'
            if (_is_letter(pos2)) {
                while (true) {
                    pos2++;
                    while (_get_flags(pos2).is_accent_mark) {
                        pos2++;
                    }
                    if (_is_letter(pos2)) {
                        continue;
                    }
                    // a single space joins two letter runs
                    if (_get_cpt(pos2) == ' ' && _is_letter(pos2 + 1)) {
                        pos2++;
                        continue;
                    }
                    break;
                }
                pos += _add_token(pos2);
                continue;
            }

            // regex: '\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))' - groups of three from the right
            if (flags.is_number) {
                size_t digit_start = pos;
                size_t digit_count = 0;

                // Count consecutive digits
                while (_get_flags(pos).is_number && pos < offset_end) {
                    digit_count++;
                    pos++;
                }

                // Split based on total length modulo 3
                size_t remainder = digit_count % 3;
                size_t current = digit_start;

                // Emit leading 1-2 digits if needed
                if (remainder > 0) {
                    _add_token(current + remainder);
                    current += remainder;
                }

                // Emit groups of 3
                while (current < digit_start + digit_count) {
                    _add_token(current + 3);
                    current += 3;
                }
                continue;
            }

            // regex: ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
            if (_is_punct(pos2)) {
                do {
                    pos2++;
                } while (_is_punct(pos2));
                uint32_t cpt2 = _get_cpt(pos2);
                while (cpt2 == '\r' || cpt2 == '\n' || cpt2 == '/') {
                    cpt2 = _get_cpt(++pos2);
                }
                pos += _add_token(pos2);
                continue;
            }

            // regex: '\s*[\r\n]+'
            size_t num_whitespaces = 0;
            size_t last_end_r_or_n = 0;
            while (_get_flags(pos + num_whitespaces).is_whitespace) {
                const uint32_t cpt2 = _get_cpt(pos + num_whitespaces);
                if (cpt2 == '\r' || cpt2 == '\n') {
                    last_end_r_or_n = pos + num_whitespaces + 1;
                }
                num_whitespaces++;
            }
            if (last_end_r_or_n > 0) {
                pos = last_end_r_or_n;
                _add_token(pos);
                continue;
            }

            // regex: '\s+(?!\S)'
            if (num_whitespaces > 1 && _get_cpt(pos + num_whitespaces) != OUT_OF_RANGE) {
                pos += num_whitespaces - 1;
                _add_token(pos);
                continue;
            }

            // regex: '\s+'
            if (num_whitespaces > 0) {
                pos += num_whitespaces;
                _add_token(pos);
                continue;
            }

            // no matches
            _add_token(++pos);
        }
    }

    return bpe_offsets;
}

//
// interface
//

static void unicode_cpt_to_utf8(uint32_t cpt, std::string & out) {
    if (/* 0x00 <= cpt && */ cpt <= 0x7f) {
        out.push_back(cpt);
    } else if (cpt <= 0x7ff) {
        out.push_back(0xc0 | ((cpt >> 6) & 0x1f));
        out.push_back(0x80 | (cpt & 0x3f));
    } else if (cpt <= 0xffff) {
        out.push_back(0xe0 | ((cpt >> 12) & 0x0f));
        out.push_back(0x80 | ((cpt >> 6) & 0x3f));
        out.push_back(0x80 | (cpt & 0x3f));
    } else if (cpt <= 0x10ffff) {
        out.push_back(0xf0 | ((cpt >> 18) & 0x07));
        out.push_back(0x80 | ((cpt >> 12) & 0x3f));
        out.push_back(0x80 | ((cpt >> 6) & 0x3f));
        out.push_back(0x80 | (cpt & 0x3f));
    } else {
        throw std::invalid_argument("invalid codepoint");
    }
}

std::string unicode_cpt_to_utf8(uint32_t cpt) {
    std::string result;
    unicode_cpt_to_utf8(cpt, result);
    return result;
}

std::vector<uint32_t> unicode_cpts_normalize_nfd(const std::vector<uint32_t> & cpts) {
    auto comp = [] (const uint32_t cpt, const range_nfd & range) {
        return cpt < range.first;
    };
    std::vector<uint32_t> result(cpts.size());
    for (size_t i = 0; i < cpts.size(); ++i) {
        const uint32_t cpt = cpts[i];
        auto it = std::upper_bound(unicode_ranges_nfd.begin(), unicode_ranges_nfd.end(), cpt, comp) - 1;
        result[i] = (it->first <= cpt && cpt <= it->last) ? it->nfd : cpt;
    }
    return result;
}

static uint8_t unicode_canonical_class(uint32_t cpt) {
    const auto it = unicode_combining_class.find(cpt);
    return it == unicode_combining_class.end() ? 0 : it->second;
}

static void unicode_canonical_decompose(uint32_t cpt, std::vector<uint32_t> & result, std::vector<uint32_t> & pending) {
    pending.push_back(cpt);
    while (!pending.empty()) {
        cpt = pending.back();
        pending.pop_back();
        // Hangul syllables use algorithmic decomposition (UAX #15).
        if (cpt >= 0xAC00 && cpt < 0xAC00 + 11172) {
            const uint32_t index = cpt - 0xAC00;
            result.push_back(0x1100 + index / 588);
            result.push_back(0x1161 + (index % 588) / 28);
            if (index % 28) {
                result.push_back(0x11A7 + index % 28);
            }
            continue;
        }
        const auto it = unicode_decomposition.find(cpt);
        if (it == unicode_decomposition.end()) {
            result.push_back(cpt);
            continue;
        }
        if (it->second.second) {
            pending.push_back(it->second.second);
        }
        pending.push_back(it->second.first);
    }
}

static uint32_t unicode_canonical_compose(uint32_t first, uint32_t second) {
    if (first >= 0x1100 && first < 0x1100 + 19 && second >= 0x1161 && second < 0x1161 + 21) {
        return 0xAC00 + ((first - 0x1100) * 21 + second - 0x1161) * 28;
    }
    if (first >= 0xAC00 && first < 0xAC00 + 11172 && (first - 0xAC00) % 28 == 0 && second > 0x11A7 && second < 0x11A7 + 28) {
        return first + second - 0x11A7;
    }
    const auto it = unicode_composition.find((uint64_t(first) << 32) | second);
    return it == unicode_composition.end() ? 0 : it->second;
}

std::vector<uint32_t> unicode_cpts_normalize_nfc(const std::vector<uint32_t> & cpts) {
    std::vector<uint32_t> decomposed;
    decomposed.reserve(cpts.size());
    std::vector<uint32_t> pending;
    for (const uint32_t cpt : cpts) {
        unicode_canonical_decompose(cpt, decomposed, pending);
    }

    // Sort each run of combining marks; equal classes retain their order.
    for (size_t i = 0; i < decomposed.size();) {
        if (unicode_canonical_class(decomposed[i]) == 0) {
            ++i;
        }
        const size_t begin = i;
        while (i < decomposed.size() && unicode_canonical_class(decomposed[i]) != 0) {
            ++i;
        }
        std::stable_sort(decomposed.begin() + begin, decomposed.begin() + i, [](uint32_t a, uint32_t b) {
            return unicode_canonical_class(a) < unicode_canonical_class(b);
        });
    }

    std::vector<uint32_t> result;
    result.reserve(decomposed.size());
    size_t starter = 0;
    uint8_t previous_class = 0;
    for (const uint32_t cpt : decomposed) {
        const uint8_t current_class = unicode_canonical_class(cpt);
        const uint32_t composite = !result.empty() && (previous_class == 0 || previous_class < current_class)
            ? unicode_canonical_compose(result[starter], cpt) : 0;
        if (composite) {
            result[starter] = composite;
        } else {
            if (current_class == 0) {
                starter = result.size();
            }
            result.push_back(cpt);
            previous_class = current_class;
        }
    }
    return result;
}

std::vector<uint32_t> unicode_cpts_from_utf8(const std::string & utf8) {
    std::vector<uint32_t> result;
    result.reserve(utf8.size());
    size_t offset = 0;
    while (offset < utf8.size()) {
        try {
            result.push_back(unicode_cpt_from_utf8(utf8, offset));
        }
        catch (const std::invalid_argument & /*ex*/) {
            // Silently ignore invalid UTF-8 input to avoid leaking the exception beyond llama_tokenize
            ++offset;
            result.emplace_back(0xFFFD); // replacement character
        }
    }
    return result;
}

unicode_cpt_flags unicode_cpt_flags_from_cpt(const uint32_t cpt) {
    static const unicode_cpt_flags undef(unicode_cpt_flags::UNDEFINED);
    static const auto cpt_flags = unicode_cpt_flags_array();
    return cpt < cpt_flags.size() ? cpt_flags[cpt] : undef;
}

unicode_cpt_flags unicode_cpt_flags_from_utf8(const std::string & utf8) {
    static const unicode_cpt_flags undef(unicode_cpt_flags::UNDEFINED);
    if (utf8.empty()) {
        return undef;  // undefined
    }
    size_t offset = 0;
    return unicode_cpt_flags_from_cpt(unicode_cpt_from_utf8(utf8, offset));
}

const std::string & unicode_byte_to_utf8(uint8_t byte) {
    static const std::array<std::string, 256> map = unicode_byte_to_utf8_map();
    return map[byte];
}

uint8_t unicode_utf8_to_byte(const std::string & utf8) {
    static std::unordered_map<std::string, uint8_t> map = unicode_utf8_to_byte_map();
    return map.at(utf8);
}

uint8_t unicode_cpt_to_byte(uint32_t cpt) {
    static const std::vector<int> map = unicode_cpt_to_byte_map();
    if (cpt >= map.size() || map[cpt] < 0) {
        throw std::out_of_range("unicode_cpt_to_byte: not a byte token code point");
    }
    return map[cpt];
}

uint32_t unicode_tolower(uint32_t cpt) {
    // binary search
    auto it = std::lower_bound(unicode_map_lowercase.begin(), unicode_map_lowercase.end(), cpt,
        [](const std::pair<uint32_t, uint32_t> & pair, uint32_t value) {
            return pair.first < value;
        });
    if (it != unicode_map_lowercase.end() && it->first == cpt) {
        return it->second;
    }
    return cpt;  // Return the original code point if no lowercase mapping is found
}

bool unicode_cpt_is_han(uint32_t cpt) {
    // Han character ranges (Chinese/CJK characters)
    // CJK Unified Ideographs (most common)
    if (cpt >= 0x4E00 && cpt <= 0x9FFF) return true;

    // CJK Extension A
    if (cpt >= 0x3400 && cpt <= 0x4DBF) return true;

    // CJK Extension B
    if (cpt >= 0x20000 && cpt <= 0x2A6DF) return true;

    // CJK Extension C
    if (cpt >= 0x2A700 && cpt <= 0x2B73F) return true;

    // CJK Extension D
    if (cpt >= 0x2B740 && cpt <= 0x2B81F) return true;

    // CJK Extension E
    if (cpt >= 0x2B820 && cpt <= 0x2CEAF) return true;

    // CJK Extension F
    if (cpt >= 0x2CEB0 && cpt <= 0x2EBEF) return true;

    // CJK Compatibility Ideographs
    if (cpt >= 0xF900 && cpt <= 0xFAFF) return true;

    // CJK Compatibility Ideographs Supplement
    if (cpt >= 0x2F800 && cpt <= 0x2FA1F) return true;

    return false;
}

std::vector<std::string> unicode_regex_split(const std::string & text, const std::vector<llama_vocab_regex> & regexes, bool byte_encode) {
    if (text.empty()) {
        return {};
    }

    const auto cpts = unicode_cpts_from_utf8(text);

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
        return unicode_byte_encoding_process(bpe_words);
    }

    return bpe_words;
}
