#include "mtmd-timestamps.h"

#include "llama.h"

#include <nlohmann/json.hpp>

#include "unicode/uchar.h"
#include "unicode/unorm2.h"
#include "unicode/ustring.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using json = nlohmann::json;

struct word {
    std::string text;
    std::vector<int32_t> labels;
};

struct bpe_tokenizer {
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, int32_t> ranks;
    int32_t unk_id = -1;
    int32_t blank_id = -1;

    explicit bpe_tokenizer(const std::string & json_text) : bpe_tokenizer(json::parse(json_text)) {}
    explicit bpe_tokenizer(const json & file) {
        for (const auto & item : file.at("model").at("vocab").items()) {
            vocab[item.key()] = item.value().get<int32_t>();
        }
        const auto & merges = file.at("model").at("merges");
        for (size_t i = 0; i < merges.size(); ++i) {
            const auto pair = merges.at(i).get<std::vector<std::string>>();
            if (pair.size() != 2) {
                throw std::runtime_error("invalid BPE merge entry");
            }
            ranks.emplace(pair.at(0) + pair.at(1), i);
        }
        unk_id = vocab.at("<unk>");
        blank_id = vocab.at("\xE2\x96\x81");
    }

    static std::vector<std::string> utf8_characters(const std::string & text) {
        std::vector<std::string> result;
        for (size_t offset = 0; offset < text.size();) {
            const unsigned char first = static_cast<unsigned char>(text[offset]);
            size_t size = 1;
            if ((first & 0xE0) == 0xC0) {
                size = 2;
            } else if ((first & 0xF0) == 0xE0) {
                size = 3;
            } else if ((first & 0xF8) == 0xF0) {
                size = 4;
            }
            if (size > text.size() - offset) {
                throw std::runtime_error("truncated UTF-8 input");
            }
            for (size_t i = 1; i < size; ++i) {
                if ((static_cast<unsigned char>(text[offset + i]) & 0xC0) != 0x80) {
                    throw std::runtime_error("invalid UTF-8 continuation");
                }
            }
            result.push_back(text.substr(offset, size));
            offset += size;
        }
        return result;
    }

    static std::string byte_token(unsigned char value) {
        static constexpr char digits[] = "0123456789ABCDEF";
        std::string result = "<0x00>";
        result[3] = digits[value >> 4];
        result[4] = digits[value & 0x0F];
        return result;
    }

    std::vector<int32_t> encode(const std::string & text) const {
        std::vector<std::string> symbols;
        for (const auto & character : utf8_characters(text)) {
            if (vocab.count(character)) {
                symbols.push_back(character);
            } else {
                for (const unsigned char byte : character) {
                    const std::string token = byte_token(byte);
                    if (!vocab.count(token)) {
                        throw std::runtime_error("byte-fallback token missing: " + token);
                    }
                    symbols.push_back(token);
                }
            }
        }
        while (symbols.size() > 1) {
            size_t best_index = symbols.size();
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto found = ranks.find(symbols[i] + symbols[i + 1]);
                if (found != ranks.end() && found->second < best_rank) {
                    best_rank = found->second;
                    best_index = i;
                }
            }
            if (best_index == symbols.size()) {
                break;
            }
            symbols[best_index] += symbols[best_index + 1];
            symbols.erase(symbols.begin() + best_index + 1);
        }
        std::vector<int32_t> result;
        for (const auto & symbol : symbols) {
            const auto found = vocab.find(symbol);
            result.push_back(found == vocab.end() ? unk_id : found->second);
        }
        return result;
    }
};

static std::u16string utf16_from_utf8(const std::string & text) {
    if (text.empty()) {
        return {};
    }
    int32_t size = 0;
    UErrorCode error = U_ZERO_ERROR;
    u_strFromUTF8(nullptr, 0, &size, text.data(), static_cast<int32_t>(text.size()), &error);
    if (error != U_BUFFER_OVERFLOW_ERROR) {
        throw std::runtime_error("invalid UTF-8 input");
    }
    std::u16string result(static_cast<size_t>(size), u'\0');
    error = U_ZERO_ERROR;
    u_strFromUTF8(result.data(), size, nullptr, text.data(), static_cast<int32_t>(text.size()), &error);
    if (U_FAILURE(error)) {
        throw std::runtime_error("failed to convert UTF-8 to UTF-16");
    }
    return result;
}

static std::string utf8_from_utf16(const std::u16string & text) {
    if (text.empty()) {
        return {};
    }
    int32_t size = 0;
    UErrorCode error = U_ZERO_ERROR;
    u_strToUTF8(nullptr, 0, &size, text.data(), static_cast<int32_t>(text.size()), &error);
    if (error != U_BUFFER_OVERFLOW_ERROR) {
        throw std::runtime_error("failed to size UTF-8 output");
    }
    std::string result(static_cast<size_t>(size), '\0');
    error = U_ZERO_ERROR;
    u_strToUTF8(result.data(), size, nullptr, text.data(), static_cast<int32_t>(text.size()), &error);
    if (U_FAILURE(error)) {
        throw std::runtime_error("failed to convert UTF-16 to UTF-8");
    }
    return result;
}

static std::vector<uint32_t> unicode_codepoints(const std::u16string & text) {
    std::vector<uint32_t> result;
    for (size_t i = 0; i < text.size(); ++i) {
        const UChar32 current = text[i];
        if (U16_IS_LEAD(current)) {
            if (i + 1 >= text.size() || !U16_IS_TRAIL(text[i + 1])) {
                throw std::runtime_error("unpaired UTF-16 leading surrogate");
            }
            result.push_back(U16_GET_SUPPLEMENTARY(current, text[++i]));
        } else if (U16_IS_TRAIL(current)) {
            throw std::runtime_error("unpaired UTF-16 trailing surrogate");
        } else {
            result.push_back(static_cast<uint32_t>(current));
        }
    }
    return result;
}

static void append_codepoint(std::u16string & text, uint32_t value) {
    if (value <= 0xFFFF) {
        text.push_back(static_cast<char16_t>(value));
    } else if (value <= 0x10FFFF) {
        const uint32_t adjusted = value - 0x10000;
        text.push_back(static_cast<char16_t>(U16_LEAD(adjusted)));
        text.push_back(static_cast<char16_t>(U16_TRAIL(adjusted)));
    } else {
        throw std::runtime_error("Unicode codepoint is out of range");
    }
}

static std::string utf8_from_codepoints(const std::vector<uint32_t> & values) {
    std::u16string converted;
    for (const uint32_t value : values) {
        append_codepoint(converted, value);
    }
    return utf8_from_utf16(converted);
}

static bool unicode_space(uint32_t value) {
    return u_isWhitespace(static_cast<UChar32>(value)) != 0;
}

static bool unicode_number(uint32_t value) {
    const int8_t category = u_charType(static_cast<UChar32>(value));
    return category == U_DECIMAL_DIGIT_NUMBER || category == U_OTHER_NUMBER;
}

static bool unicode_letter(uint32_t value) {
    switch (u_charType(static_cast<UChar32>(value))) {
        case U_UPPERCASE_LETTER:
        case U_LOWERCASE_LETTER:
        case U_TITLECASE_LETTER:
        case U_MODIFIER_LETTER:
        case U_OTHER_LETTER:
            return true;
        default:
            return false;
    }
}

static bool chinese_or_japanese_char(uint32_t value) {
    return (value >= 0x4E00 && value <= 0x9FFF) ||
            (value >= 0x3400 && value <= 0x4DBF) ||
            (value >= 0x20000 && value <= 0x2A6DF) ||
            (value >= 0x2A700 && value <= 0x2B73F) ||
            (value >= 0x2B740 && value <= 0x2B81F) ||
            (value >= 0x2B820 && value <= 0x2CEAF) ||
            (value >= 0xF900 && value <= 0xFAFF) ||
            (value >= 0x2F800 && value <= 0x2FA1F) ||
            (value >= 0x3040 && value <= 0x30FF) ||
            (value >= 0x31F0 && value <= 0x31FF) ||
            (value >= 0xFF66 && value <= 0xFF9F);
}

static bool chinese_or_japanese_script(const std::string & text) {
    size_t n_letter = 0;
    size_t n_cjk = 0;
    for (const uint32_t value : unicode_codepoints(utf16_from_utf8(text))) {
        if (unicode_letter(value)) {
            ++n_letter;
            n_cjk += chinese_or_japanese_char(value);
        }
    }
    return 2 * n_cjk > n_letter;
}

static bool unicode_discard(uint32_t value) {
    switch (u_charType(static_cast<UChar32>(value))) {
        case U_CONTROL_CHAR:
        case U_FORMAT_CHAR:
        case U_UNASSIGNED:
        case U_PRIVATE_USE_CHAR:
        case U_SURROGATE:
        case U_CONNECTOR_PUNCTUATION:
        case U_DASH_PUNCTUATION:
        case U_START_PUNCTUATION:
        case U_END_PUNCTUATION:
        case U_INITIAL_PUNCTUATION:
        case U_FINAL_PUNCTUATION:
        case U_OTHER_PUNCTUATION:
        case U_MATH_SYMBOL:
        case U_CURRENCY_SYMBOL:
        case U_MODIFIER_SYMBOL:
        case U_OTHER_SYMBOL:
            return true;
        default:
            return false;
    }
}

static std::string normalize_alignment(const std::string & text) {
    auto values = unicode_codepoints(utf16_from_utf8(text));

    std::vector<uint32_t> spaced;
    bool in_space = false;
    for (const uint32_t value : values) {
        const bool space = unicode_space(value) || (value >= 0x1C && value <= 0x1F);
        if (space && !in_space) {
            spaced.push_back(' ');
        } else if (!space) {
            spaced.push_back(value);
        }
        in_space = space;
    }

    for (size_t i = 0; i < spaced.size(); ++i) {
        if (spaced[i] == 0x066B && i > 0 && i + 1 < spaced.size() && unicode_number(spaced[i - 1]) && unicode_number(spaced[i + 1])) {
            spaced[i] = '.';
        }
    }

    std::vector<uint32_t> filtered;
    for (size_t i = 0; i < spaced.size(); ++i) {
        const uint32_t value = spaced[i];
        if (value == '.') {
            if (i > 0 && i + 1 < spaced.size() && unicode_number(spaced[i - 1]) && unicode_number(spaced[i + 1])) {
                filtered.push_back(value);
            }
        } else if (!unicode_discard(value)) {
            filtered.push_back(value);
        }
    }

    size_t first = 0;
    while (first < filtered.size() && unicode_space(filtered[first])) {
        ++first;
    }
    size_t last = filtered.size();
    while (last > first && unicode_space(filtered[last - 1])) {
        --last;
    }
    if (first == last) {
        return {};
    }
    std::u16string normalized(1, static_cast<char16_t>(0x2581));
    for (size_t i = first; i < last; ++i) {
        append_codepoint(normalized, unicode_space(filtered[i]) ? 0x2581 : filtered[i]);
    }
    return utf8_from_utf16(normalized);
}

static std::string nfkc_normalize(const std::string & text) {
    if (text.empty()) {
        return {};
    }
    const std::u16string input = utf16_from_utf8(text);
    UErrorCode error = U_ZERO_ERROR;
    const UNormalizer2 * normalizer = unorm2_getNFKCInstance(&error);
    if (U_FAILURE(error)) {
        throw std::runtime_error("failed to get the NFKC normalizer");
    }

    int32_t normalized_size = 0;
    error = U_ZERO_ERROR;
    normalized_size = unorm2_normalize(normalizer, input.data(), static_cast<int32_t>(input.size()), nullptr, 0, &error);
    if (error != U_BUFFER_OVERFLOW_ERROR) {
        throw std::runtime_error("failed to size NFKC output");
    }
    std::u16string normalized(static_cast<size_t>(normalized_size), u'\0');
    error = U_ZERO_ERROR;
    unorm2_normalize(normalizer, input.data(), static_cast<int32_t>(input.size()), normalized.data(), normalized_size, &error);
    if (U_FAILURE(error)) {
        throw std::runtime_error("failed to apply NFKC");
    }
    return utf8_from_utf16(normalized);
}

static std::string nfkc_casefold(const std::string & text) {
    if (text.empty()) {
        return {};
    }
    const std::u16string input = utf16_from_utf8(nfkc_normalize(text));
    UErrorCode error = U_ZERO_ERROR;
    int32_t folded_size = 0;
    folded_size = u_strFoldCase(nullptr, 0, input.data(), static_cast<int32_t>(input.size()), U_FOLD_CASE_DEFAULT, &error);
    if (error != U_BUFFER_OVERFLOW_ERROR) {
        throw std::runtime_error("failed to size case-fold output");
    }
    std::u16string folded(static_cast<size_t>(folded_size), u'\0');
    error = U_ZERO_ERROR;
    u_strFoldCase(folded.data(), folded_size, input.data(), static_cast<int32_t>(input.size()), U_FOLD_CASE_DEFAULT, &error);
    if (U_FAILURE(error)) {
        throw std::runtime_error("failed to apply case folding");
    }
    return utf8_from_utf16(folded);
}

static std::vector<llama_token> decoder_tokenize(const llama_vocab * vocab, const std::string & text) {
    if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("transcript is too long to tokenize");
    }
    int32_t required = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, false, false);
    if (required == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("decoder tokenization overflow");
    }
    if (required == 0) {
        return {};
    }
    if (required < 0) {
        required = -required;
    }
    std::vector<llama_token> result(static_cast<size_t>(required));
    const int32_t written = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), result.data(), required, false, false);
    if (written < 0 || written > required) {
        throw std::runtime_error("decoder tokenization failed");
    }
    result.resize(static_cast<size_t>(written));
    return result;
}

static std::string decoder_detokenize(const llama_vocab * vocab, const std::vector<llama_token> & tokens) {
    if (tokens.empty()) {
        return {};
    }
    int32_t required = llama_detokenize(vocab, tokens.data(), static_cast<int32_t>(tokens.size()), nullptr, 0, false, false);
    if (required == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("decoder detokenization overflow");
    }
    if (required == 0) {
        return {};
    }
    if (required < 0) {
        required = -required;
    }
    std::string result(static_cast<size_t>(required), '\0');
    const int32_t written = llama_detokenize(vocab, tokens.data(), static_cast<int32_t>(tokens.size()), result.data(), required, false, false);
    if (written < 0 || written > required) {
        throw std::runtime_error("decoder detokenization failed");
    }
    result.resize(static_cast<size_t>(written));
    return result;
}

static void append_byte_pieces(const llama_vocab * vocab, std::vector<llama_token> & tokens, std::vector<std::string> & words) {
    for (auto & character : bpe_tokenizer::utf8_characters(decoder_detokenize(vocab, tokens))) {
        words.push_back(std::move(character));
    }
    tokens.clear();
}

static std::vector<std::string> split_no_space_words(const llama_vocab * vocab, const std::string & text) {
    if (vocab == nullptr) {
        throw std::invalid_argument("Chinese and Japanese timestamps need the decoder vocabulary");
    }
    std::vector<std::string> result;
    std::vector<llama_token> byte_pieces;
    for (const llama_token token : decoder_tokenize(vocab, nfkc_normalize(text))) {
        if ((llama_vocab_get_attr(vocab, token) & LLAMA_TOKEN_ATTR_BYTE) != 0) {
            byte_pieces.push_back(token);
            continue;
        }
        if (!byte_pieces.empty()) {
            append_byte_pieces(vocab, byte_pieces, result);
        }
        result.push_back(decoder_detokenize(vocab, {token}));
    }
    if (!byte_pieces.empty()) {
        append_byte_pieces(vocab, byte_pieces, result);
    }
    return result;
}

static std::vector<std::string> split_words(const std::string & text) {
    const auto values = unicode_codepoints(utf16_from_utf8(nfkc_normalize(text)));
    std::vector<std::string> result;
    size_t start = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        if (unicode_space(values[i])) {
            result.push_back(utf8_from_codepoints(std::vector<uint32_t>(values.begin() + start, values.begin() + i)));
            start = i + 1;
        }
    }
    if (start < values.size()) {
        result.push_back(utf8_from_codepoints(std::vector<uint32_t>(values.begin() + start, values.end())));
    }
    return result;
}

static std::string normalize_word(const std::string & text) {
    return normalize_alignment(nfkc_casefold(text));
}

struct label_span {
    int64_t start;
    int64_t end;
};

static std::vector<float> log_softmax(const float * logits, int64_t frames, int64_t classes) {
    std::vector<float> result(static_cast<size_t>(frames * classes));
    for (int64_t t = 0; t < frames; ++t) {
        const float * row = logits + t * classes;
        const float maximum = *std::max_element(row, row + classes);
        if (!std::isfinite(maximum)) {
            throw std::invalid_argument("non-finite CTC logit maximum");
        }
        double sum = 0.0;
        for (int64_t c = 0; c < classes; ++c) {
            sum += std::exp(static_cast<double>(row[c] - maximum));
        }
        if (!std::isfinite(sum) || sum <= 0.0) {
            throw std::invalid_argument("invalid CTC logit normalization");
        }
        const float normalizer = static_cast<float>(std::log(sum));
        for (int64_t c = 0; c < classes; ++c) {
            result[static_cast<size_t>(t * classes + c)] = row[c] - maximum - normalizer;
        }
    }
    return result;
}

static std::vector<int32_t> forced_align(
        const std::vector<float> & log_probs,
        int64_t classes,
        int64_t frames,
        const std::vector<int32_t> & labels,
        int32_t blank) {
    const int64_t n_label = static_cast<int64_t>(labels.size());
    const int64_t n_state = 2 * n_label + 1;
    int64_t repeats = 0;
    for (int64_t i = 1; i < n_label; ++i) {
        repeats += labels[static_cast<size_t>(i)] == labels[static_cast<size_t>(i - 1)];
    }
    const auto label_at = [&](int64_t state) {
        return state % 2 == 0 ? blank : labels[static_cast<size_t>(state / 2)];
    };
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> alpha(static_cast<size_t>(2 * n_state), neg_inf);
    std::vector<int8_t> back(static_cast<size_t>(frames * n_state), -1);
    int64_t start = frames - (n_label + repeats) > 0 ? 0 : 1;
    int64_t end = n_state == 1 ? 1 : 2;
    for (int64_t state = start; state < end; ++state) {
        alpha[static_cast<size_t>(state)] = log_probs[static_cast<size_t>(label_at(state))];
    }
    for (int64_t t = 1; t < frames; ++t) {
        if (frames - t <= n_label + repeats) {
            if (start % 2 == 1 && start / 2 + 1 < n_label && labels[static_cast<size_t>(start / 2)] != labels[static_cast<size_t>(start / 2 + 1)]) {
                ++start;
            }
            ++start;
        }
        if (t <= n_label + repeats) {
            if (end % 2 == 0 && end < 2 * n_label && labels[static_cast<size_t>(end / 2 - 1)] != labels[static_cast<size_t>(end / 2)]) {
                ++end;
            }
            ++end;
        }
        float * current = alpha.data() + (t % 2) * n_state;
        const float * previous = alpha.data() + ((t - 1) % 2) * n_state;
        std::fill(current, current + n_state, neg_inf);
        int64_t first = start;
        if (start == 0) {
            current[0] = previous[0] + log_probs[static_cast<size_t>(t * classes + blank)];
            back[static_cast<size_t>(t * n_state)] = 0;
            ++first;
        }
        for (int64_t state = first; state < end; ++state) {
            const float stay = previous[state];
            const float advance = previous[state - 1];
            float skip = neg_inf;
            if (state % 2 != 0 && state != 1 && labels[static_cast<size_t>(state / 2)] != labels[static_cast<size_t>(state / 2 - 1)]) {
                skip = previous[state - 2];
            }
            float best = stay;
            int8_t movement = 0;
            if (advance > stay && advance > skip) {
                best = advance;
                movement = 1;
            } else if (skip > stay && skip > advance) {
                best = skip;
                movement = 2;
            }
            current[state] = best + log_probs[static_cast<size_t>(t * classes + label_at(state))];
            back[static_cast<size_t>(t * n_state + state)] = movement;
        }
    }
    const float * last = alpha.data() + ((frames - 1) % 2) * n_state;
    int64_t state = last[n_state - 1] > last[n_state - 2] ? n_state - 1 : n_state - 2;
    std::vector<int32_t> path(static_cast<size_t>(frames));
    for (int64_t t = frames - 1; t >= 0; --t) {
        path[static_cast<size_t>(t)] = label_at(state);
        const int8_t movement = back[static_cast<size_t>(t * n_state + state)];
        if (t > 0 && movement < 0) {
            throw std::runtime_error("alignment backtrace failed");
        }
        state -= movement;
    }
    return path;
}

static std::vector<label_span> merge_spans(const std::vector<int32_t> & path, int32_t blank) {
    std::vector<label_span> result;
    for (size_t start = 0; start < path.size();) {
        size_t end = start + 1;
        while (end < path.size() && path[end] == path[start]) {
            ++end;
        }
        if (path[start] != blank) {
            result.push_back({static_cast<int64_t>(start), static_cast<int64_t>(end)});
        }
        start = end;
    }
    return result;
}

std::vector<mtmd_timed_word> mtmd_align_word_timestamps(
        const std::string & transcript,
        const std::string & language,
        const llama_vocab * decoder_vocab,
        const std::string & alignment_tokenizer_json,
        const float * ctc_logits,
        int32_t n_frames_ctc,
        int32_t n_classes_ctc,
        int32_t n_frames_audio) {
    if (ctc_logits == nullptr || n_frames_ctc <= 0 || n_classes_ctc <= 1 || n_frames_audio <= 0) {
        throw std::invalid_argument("invalid CTC alignment inputs");
    }
    const bpe_tokenizer tokenizer(alignment_tokenizer_json);
    if (tokenizer.blank_id != n_classes_ctc - 1) {
        throw std::invalid_argument("CTC blank ID does not match the class count");
    }
    std::vector<word> words;
    std::vector<int32_t> labels;
    const bool no_space = language == "ja" || language == "zh" || (language.empty() && chinese_or_japanese_script(transcript));
    const std::vector<std::string> pieces = no_space ? split_no_space_words(decoder_vocab, transcript) : split_words(transcript);
    for (const auto & piece : pieces) {
        word current;
        current.text = piece;
        const std::string normalized = normalize_word(piece);
        if (!normalized.empty()) {
            current.labels = tokenizer.encode(normalized);
            current.labels.erase(std::remove(current.labels.begin(), current.labels.end(), tokenizer.blank_id), current.labels.end());
            for (const int32_t label : current.labels) {
                if (label < 0 || label >= n_classes_ctc) {
                    throw std::invalid_argument("CTC label ID is outside the class range");
                }
            }
        }
        labels.insert(labels.end(), current.labels.begin(), current.labels.end());
        words.push_back(std::move(current));
    }
    if (labels.empty()) {
        return {};
    }

    int64_t repeats = 0;
    for (size_t i = 1; i < labels.size(); ++i) {
        repeats += labels[i] == labels[i - 1];
    }
    const int64_t subsampling = 8;
    const int64_t frames = (n_frames_audio + subsampling - 1) / subsampling;
    const int64_t classes = n_classes_ctc;
    if (frames > n_frames_ctc) {
        throw std::invalid_argument("CTC output has fewer frames than expected");
    }
    int split = 0;
    if (frames >= static_cast<int64_t>(labels.size()) + repeats) {
        split = 1;
    } else if (2 * frames >= static_cast<int64_t>(labels.size()) + repeats) {
        split = 2;
    } else {
        throw std::runtime_error("not enough CTC frames for the labels");
    }

    std::vector<float> probabilities = log_softmax(ctc_logits, frames, classes);
    if (split == 2) {
        std::vector<float> doubled;
        doubled.reserve(probabilities.size() * 2);
        for (int64_t t = 0; t < frames; ++t) {
            const auto first = probabilities.begin() + t * classes;
            doubled.insert(doubled.end(), first, first + classes);
            doubled.insert(doubled.end(), first, first + classes);
        }
        probabilities = std::move(doubled);
    }
    const auto path = forced_align(probabilities, classes, frames * split, labels, tokenizer.blank_id);
    const auto spans = merge_spans(path, tokenizer.blank_id);
    if (spans.size() != labels.size()) {
        throw std::runtime_error("alignment produced the wrong number of label spans");
    }

    std::vector<mtmd_timed_word> result;
    size_t label = 0;
    const int64_t step = subsampling / split;
    for (const auto & item : words) {
        if (item.labels.empty()) {
            continue;
        }
        const int64_t start = spans[label].start * step;
        const int64_t end = spans[label + item.labels.size() - 1].end * step;
        label += item.labels.size();
        const double start_s = std::round(std::min(start, static_cast<int64_t>(n_frames_audio)) * 0.01 * 100.0) / 100.0;
        const double end_s = std::round(std::min(end, static_cast<int64_t>(n_frames_audio)) * 0.01 * 100.0) / 100.0;
        result.push_back({item.text, start_s, end_s});
    }
    return result;
}
