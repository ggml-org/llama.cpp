#include "../src/unicode.h"
#include "../src/llama-vocab-regex.h"
#include "../src/llama-vocab.h"

#include <cstdio>
#include <exception>
#include <string>
#include <thread>
#include <utility>
#include <vector>

int main() {
    bool success = true;
    const std::vector<std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> normalization = {
        {{}, {}},
        {{0x65, 0x301}, {0xE9}},
        {{0xE9}, {0xE9}},
        {{0x212B}, {0xC5}},
        {{0x61, 0x315, 0x300}, {0xE0, 0x315}},
        {{0x61, 0x305, 0x301}, {0x61, 0x305, 0x301}},
        {{0x301, 0x327}, {0x327, 0x301}},
        {{0x1100, 0x1161, 0x11A8}, {0xAC01}},
        {{0xAC01}, {0xAC01}},
        {{0xFB01, 0xFF21}, {0xFB01, 0xFF21}},
        {{0x958}, {0x915, 0x93C}},
        {{0x1D15E}, {0x1D157, 0x1D165}},
    };
    for (const auto & test : normalization) {
        if (unicode_cpts_normalize_nfc(test.first) != test.second || unicode_cpts_normalize_nfc(test.second) != test.second) {
            fprintf(stderr, "unexpected NFC normalization\n");
            success = false;
            break;
        }
    }

    const struct {
        std::string text;
        std::vector<uint32_t> expected;
    } utf8_tests[] = {
        { "\x7f",                 { 0x7f } },
        { "\xc2\x80",             { 0x80 } },
        { "\xdf\xbf",             { 0x7ff } },
        { "\xe0\xa0\x80",         { 0x800 } },
        { "\xef\xbf\xbf",         { 0xffff } },
        { "\xf0\x90\x80\x80",     { 0x10000 } },
        { "\xf4\x8f\xbf\xbf",     { 0x10ffff } },
        // Invalid-input cases preserve the existing recovery behavior: one U+FFFD per byte.
        { "\xc0\xa0",             { 0xfffd, 0xfffd } },
        { "\xc1\xbf",             { 0xfffd, 0xfffd } },
        { "\xe0\x80\xa0",         { 0xfffd, 0xfffd, 0xfffd } },
        { "\xe0\x9f\xbf",         { 0xfffd, 0xfffd, 0xfffd } },
        { "\xf0\x80\x80\xa0",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xf0\x8f\xbf\xbf",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xf4\x90\x80\x80",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xf5\x80\x80\x80",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xf7\xbf\xbf\xbf",     { 0xfffd, 0xfffd, 0xfffd, 0xfffd } },
        { "\xe2\x80",             { 0xfffd, 0xfffd } },
    };

    for (const auto & test : utf8_tests) {
        auto expected = test.expected;
        expected.insert(expected.begin(), 'a');
        expected.push_back('b');
        if (unicode_cpts_from_utf8("a" + test.text + "b") != expected) {
            fprintf(stderr, "unexpected UTF-8 decoding for bytes:");
            for (const unsigned char byte : test.text) {
                fprintf(stderr, " %02x", byte);
            }
            fprintf(stderr, "\n");
            success = false;
        }
    }

    using namespace llama_vocab_regex_dsl;

    auto check = [&](const char * name, const std::string & text, const std::vector<llama_vocab_regex> & regexes, bool byte_encode, const std::vector<std::string> & expected) {
        const auto actual = unicode_regex_split(text, regexes, byte_encode);
        if (actual != expected) {
            fprintf(stderr, "%s: unexpected split:", name);
            for (const auto & piece : actual) {
                fprintf(stderr, " [");
                for (const unsigned char byte : piece) {
                    fprintf(stderr, "%02x", byte);
                }
                fprintf(stderr, "]");
            }
            fprintf(stderr, "\n");
            success = false;
        }
    };

    // [~][A-Za-z]+| ?[\p{S}]+|\s+
    check("symbols", " ~foo", { ('~' + plus(range("A", "Z") | range("a", "z"))) | (opt(' ') + plus(S)) | plus(space) }, false, { " ~", "foo" });

    // \p{Lu} and \p{Ll} must split on case, expected output from HF tokenizers
    {
        const cset upper = any_of({Lu, Lt, Lm, Lo, M});
        const cset lower = any_of({Ll, Lm, Lo, M});
        const expr prefix = opt(none_of({'\r', '\n', L, N}));
        check("case", "getUserByID HTTPServer \xc3\x80" "bcD\xc3\x89" "f stra\xc3\x9f" "e\xc3\x96" "l",
            { (prefix + star(upper) + plus(lower)) | (prefix + plus(upper) + star(lower)) | plus(space) }, false,
            { "get", "User", "By", "ID", " HTTPServer", " \xc3\x80" "bc", "D\xc3\x89" "f", " stra\xc3\x9f" "e", "\xc3\x96" "l" });
    }

    // GPT-2 byte-level encoding of byte_encode_text, independent of unicode_byte_to_utf8()
    check("byte encode", "\xc4\x80\xc4\xb1\xe0\xa4\x95\xf0\x9f\x98\x80", { plus(L), plus(N), plus(space) }, true, {
        "\xc3\x84\xc4\xa2\xc3\x84\xc2\xb1\xc3\xa0\xc2\xa4\xc4\xb7",
        "\xc3\xb0\xc5\x81\xc4\xba\xc4\xa2",
    });

    // (?i:...) uses Unicode simple case folding: long s (U+017F) matches s, Kelvin sign (U+212A) matches k, not the Turkic i (U+0130, U+0131); expected output from HF tokenizers
    check("icase", "it'S it'\xc5\xbf kK\xe2\x84\xaa i\xc4\xb0\xc4\xb1", { icase(lit("'s")) | icase(plus('k')) | icase(plus('i')) | plus(L) | plus(space) }, false,
        { "i", "t", "'S", " ", "i", "t", "'\xc5\xbf", " ", "kK\xe2\x84\xaa", " ", "i", "\xc4\xb0\xc4\xb1" });

    // lookahead and empty matches: digits grouped by 3 from the right
    check("lookahead", "1234567 12", { ahead(plus(rep(digit, 3, 3)) + not_ahead(digit)) }, false, { "1", "234", "567 12" });

    // text made of many scripts, to compare the hand-written splitters with the regex engine
    std::vector<std::vector<uint32_t>> texts;
    {
        const std::vector<std::string> pool = {
            "a", "b", "z", "A", "B", "Z", "0", "1", "9", " ", " ", " ", "\t", "\n", "\r\n", "\n\n", "  ", ".", ",", "!", "?", "'", "\"", "-", "_", "/", "(", ")", "$", "+", "<", "|", "~",
            "'s", "'T", "'re", "'LL", "'ve", "'D", "'m", "\xc3\x80", "\xc3\xa9", "\xc3\x9f", "\xc5\xbf", "\xe2\x84\xaa", "'\xc5\xbf", "\xc4\xb1", "\xca\xb0", "\xf0\x9d\x90\x80",
            "\xce\x91", "\xce\xb1", "\xd0\x96", "\xd0\xb6", "\xe4\xb8\xad", "\xe6\x96\x87", "\xe3\x81\xb2", "\xe3\x82\xab", "\xed\x95\x9c", "\xe3\x84\xb1",
            "\xef\xbc\x81", "\xe3\x80\x82", "\xe2\x80\xa6", "\xd8\xb9", "\xe0\xa4\xb9", "\xe0\xa4\xbf", "\xe0\xb8\x97", "\xe0\xb8\xb1", "\xcc\x81",
            "\xe2\x80\x8c", "\xe2\x80\x8d", "\xc2\xa0", "\xe3\x80\x80", "\xc2\x85", "\xf0\x9f\x98\x80", "\xef\xbc\x91", "\xd9\xa3", "\xc2\xb2",
        };
        uint32_t seed = 42;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (int i = 0; i < 300; ++i) {
            std::string t;
            const uint32_t len = 1 + rnd() % 60;
            for (uint32_t j = 0; j < len; ++j) {
                t += pool[rnd() % pool.size()];
            }
            texts.push_back(unicode_cpts_from_utf8(t));
        }
    }

    for (int type = 0; type <= LLAMA_VOCAB_PRE_TYPE_BILGE; ++type) {
        llama_vocab_bpe_pre pre;
        try {
            pre = llama_vocab_get_bpe_pre((llama_vocab_pre_type) type);
        } catch (const std::exception & e) {
            fprintf(stderr, "pre-tokenizer type %d: %s\n", type, e.what());
            success = false;
            continue;
        }
        // the afmoe splitter keeps the text before the digits in the same piece, it is not the same as its regex
        if (type == LLAMA_VOCAB_PRE_TYPE_AFMOE || type == LLAMA_VOCAB_PRE_TYPE_TINY_AYA) {
            continue;
        }
        for (size_t r = 0; r < pre.regexes.size(); ++r) {
            if (!pre.regexes[r].has_fast()) {
                continue;
            }
            for (const auto & cpts : texts) {
                const std::vector<size_t> offsets = { cpts.size() };
                if (pre.regexes[r].split(cpts, offsets) != pre.regexes[r].split_slow(cpts, offsets)) {
                    fprintf(stderr, "pre-tokenizer type %d, regex %zu: fast path is not the same as the regex\n", type, r);
                    success = false;
                    break;
                }
            }
        }
    }

    // long runs must not overflow the stack
    {
        const auto pre = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_GPT4O);
        const std::string long_run(200000, 'x');
        check("long run", long_run, pre.regexes, false, { long_run });
    }

    // flint pre-tokenizer, long runs must not overflow a small thread stack
    const auto flint_regexes = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_FLINT).regexes;
    const struct {
        std::string text;
        std::vector<std::string> expected;
    } flint_tests[] = {
        { "abc" + std::string(1000000, '\n') + "def", { "abc", std::string(1000000, '\n'), "def" } },
        { "a  b",              { "a", " ", " b" } },
        { "ABCdef's tail",     { "ABCdef's", " tail" } },
        { "1234567",           { "123", "456", "7" } },
        { "你好world",          { "你好", "world" } },
        { "it'ſ",              { "it'ſ" } },
        { "123don't",          { "123", "don't" } },
        { "123don'",           { "123", "don", "'" } },
        { "hi .\n",            { "hi", " .\n" } },
        { "a\x01 b",           { "a", "\x01", " b" } },
        { "a  ",               { "a", "  " } },
        { "a1b22c333",         { "a", "1", "b", "22", "c", "333" } },
        { "getUserByID",       { "get", "User", "By", "ID" } },
        { "AbC",               { "Ab", "C" } },
        { "aBc",               { "a", "Bc" } },
        { "ABC",               { "ABC" } },
        { "\u0301" "B",        { "\u0301", "B" } },
        { "getUserByID HTTPServer ÀbcDÉf", { "get", "User", "By", "ID", " HTTPServer", " Àbc", "DÉf" } },
    };
    // run on a worker thread: musl gives pthreads a small stack
    bool flint_success = true;
    std::thread flint_thread([&] {
        for (const auto & test : flint_tests) {
            const auto actual = unicode_regex_split(test.text, flint_regexes, false);
            if (actual != test.expected) {
                fprintf(stderr, "unexpected flint split:");
                for (const auto & piece : actual) {
                    fprintf(stderr, " [%s]", piece.c_str());
                }
                fprintf(stderr, "\n");
                flint_success = false;
            }
        }
    });
    flint_thread.join();
    success &= flint_success;

    const auto check_splits = [&success] (
            const char * name,
            const std::vector<llama_vocab_regex> & regexes,
            const std::vector<std::pair<std::string, std::vector<std::string>>> & tests) {
        for (const auto & test : tests) {
            const auto actual = unicode_regex_split(test.first, regexes, false);
            if (actual != test.second) {
                fprintf(stderr, "unexpected %s split:", name);
                for (const auto & piece : actual) {
                    fprintf(stderr, " [%s]", piece.c_str());
                }
                fprintf(stderr, "\n");
                success = false;
            }
        }
    };

    // \p{N}: each digit is its own chunk
    const std::vector<llama_vocab_regex> digit_exprs = { llama_vocab_regex(N, unicode_split_digit) };
    check_splits("digit", digit_exprs, {
        { "a1b22",   { "a", "1", "b", "2", "2" } },
        { "a١٢٣b",   { "a", "١", "٢", "٣", "b" } },
    });

    // \p{N}+: whole digit runs
    const std::vector<llama_vocab_regex> digit_run_exprs = { llama_vocab_regex(plus(N), unicode_split_digit_run) };
    check_splits("digit_run", digit_run_exprs, {
        { "a1b22",   { "a", "1", "b", "22" } },
        { "a١٢٣b",   { "a", "١٢٣", "b" } },
    });

    // youtu first pattern: one run per character class
    const auto youtu_exprs = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_YOUTU).regexes;
    check_splits("youtu", youtu_exprs, {
        { "가나！",   { "가나", "！" } },    // adjacent runs of two classes
        { "a가나",    { "a", "가나" } },     // gap before a run
        { "가！나",   { "가", "！", "나" } },  // Hangul next to fullwidth punctuation
        { "、　、",   { "、", "　", "、" } },  // U+3000 is whitespace, not punctuation
    });

    // minicpm5 end to end
    const auto minicpm5_exprs = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_MINICPM5).regexes;
    check_splits("minicpm5", minicpm5_exprs, {
        { "1234567",  { "123", "456", "7" } },
        { "a1b22",    { "a", "1", "b", "22" } },
        { "don't123", { "don", "'t", "123" } },
    });

    return success ? 0 : 1;
}
