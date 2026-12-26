#include "../src/unicode.h"
#include "../src/llama-vocab-regex.h"
#include "../src/llama-vocab.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// "\\", "\uXXXX" and "\UXXXXXXXX" escapes, as written by scripts/gen-pre-tokenizer-tests.py
static std::string unescape(const std::string & s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[i + 1];
            if (c == '\\') {
                out += '\\';
                i += 1;
                continue;
            }
            const size_t n = c == 'u' ? 4 : c == 'U' ? 8 : 0;
            if (n > 0 && i + 1 + n < s.size()) {
                out += unicode_cpt_to_utf8((uint32_t) std::stoul(s.substr(i + 2, n), nullptr, 16));
                i += 1 + n;
                continue;
            }
        }
        out += s[i];
    }
    return out;
}

static std::vector<std::string> read_lines(const std::filesystem::path & path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<std::string> lines;
    for (std::string line; std::getline(f, line); ) {
        lines.push_back(line);
    }
    return lines;
}

// "0 2-5 9" -> {0, 2, 3, 4, 5, 9}
static std::vector<size_t> parse_ranges(const std::string & s) {
    std::vector<size_t> out;
    std::istringstream iss(s);
    for (std::string tok; iss >> tok; ) {
        const size_t dash = tok.find('-');
        const size_t lo = std::stoul(tok.substr(0, dash));
        const size_t hi = dash == std::string::npos ? lo : std::stoul(tok.substr(dash + 1));
        for (size_t i = lo; i <= hi; ++i) {
            out.push_back(i);
        }
    }
    return out;
}

// compare the pre-tokenizer splits with the HF reference in tests/pre-tokenizer
// the texts listed in known-mismatches.txt are not checked
// with list_only, print "<pre-type>:<text index>" for each mismatch and do not fail
static bool test_pre_tokenizers(const std::filesystem::path & dir, bool list_only) {
    std::vector<std::string> texts;
    for (const auto & line : read_lines(dir / "texts.txt")) {
        texts.push_back(unescape(line));
    }

    std::map<int, std::set<size_t>> known;
    if (!list_only) {
        for (const auto & line : read_lines(dir / "known-mismatches.txt")) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            const auto ids = parse_ranges(line.substr(line.find(':') + 1));
            known[std::stoi(line)].insert(ids.begin(), ids.end());
        }
    }

    std::vector<std::filesystem::path> files;
    for (const auto & entry : std::filesystem::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (name != "texts.txt" && name != "known-mismatches.txt" && entry.path().extension() == ".txt") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    bool ok = true;
    for (const auto & path : files) {
        const auto lines = read_lines(path);
        // line 0: "# <repo>", line 1: "# pre-types: <ids>", then one line per text
        std::istringstream ids(lines.at(1).substr(lines.at(1).find(':') + 1));
        for (int pre_id; ids >> pre_id; ) {
            const auto pre = llama_vocab_get_bpe_pre((llama_vocab_pre_type) pre_id);
            const auto & skip = known[pre_id];

            size_t n_failed = 0;
            for (size_t i = 0; i < texts.size() && i + 2 < lines.size(); ++i) {
                if (skip.count(i)) {
                    continue;
                }
                std::string actual;
                try {
                    for (const auto & piece : llama_vocab_regex_split(texts[i], pre.regexes, false)) {
                        actual += (actual.empty() ? "" : " ") + std::to_string(unicode_cpts_from_utf8(piece).size());
                    }
                } catch (const std::exception & e) {
                    actual = std::string("exception: ") + e.what();
                }
                if (actual == lines[i + 2]) {
                    continue;
                }
                n_failed++;
                if (list_only) {
                    printf("%d:%zu\n", pre_id, i);
                } else if (n_failed <= 5) {
                    fprintf(stderr, "pre-type %d, text %zu '%s': expected [%s], got [%s]\n", pre_id, i, texts[i].c_str(), lines[i + 2].c_str(), actual.c_str());
                }
            }
            if (!list_only && n_failed > 0) {
                fprintf(stderr, "pre-type %d (%s): %zu texts do not match the reference\n", pre_id, path.filename().string().c_str(), n_failed);
                ok = false;
            }
        }
    }
    return ok;
}

int main(int argc, char ** argv) {
    if (argc > 2 && strcmp(argv[2], "--list-mismatches") == 0) {
        test_pre_tokenizers(argv[1], true);
        return 0;
    }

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
        const std::string text = "a" + test.text + "b";
        if (unicode_cpts_from_utf8(text) != expected ||
            unicode_cpts_from_utf8(text.data() + 1, test.text.size()) != test.expected) {
            fprintf(stderr, "unexpected UTF-8 decoding for bytes:");
            for (const unsigned char byte : test.text) {
                fprintf(stderr, " %02x", byte);
            }
            fprintf(stderr, "\n");
            success = false;
        }
    }

    if (unicode_cpts_from_utf8("\xC3\xA9", 1) != std::vector<uint32_t>{0xfffd}) {
        fprintf(stderr, "UTF-8 decoding crossed the fragment boundary\n");
        success = false;
    }

    using namespace llama_vocab_regex_dsl;

    auto check = [&](const char * name, const std::string & text, const std::vector<llama_vocab_regex> & regexes, bool byte_encode, const std::vector<std::string> & expected) {
        const auto actual = llama_vocab_regex_split(text, regexes, byte_encode);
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

    {
        const auto pre = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_AFMOE);
        check("afmoe scripts", "x\uD55C\u4E2D\u0E01\u0E31", pre.regexes, false, { "x", "\uD55C", "\u4E2D", "\u0E01\u0E31" });
        check("afmoe cjk", "a\uE000b\uF900c", pre.regexes, false, { "a", "\uE000b", "\uF900", "c" });
        check("afmoe digits", "12\u00B234567", pre.regexes, false, { "12", "\u00B2", "34", "567" });
    }

    {
        const auto pre = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_YOUTU);
        const std::string jamo = "\uA960\uA97C\uD7B0\uD7C6\uD7CB\uD7FB";
        check("youtu extended jamo", "a" + jamo + "b", pre.regexes, false, { "a", jamo, "b" });
        check("youtu hangul tone marks", "\u1100\u302E\u3001\u302F\u1100", { pre.regexes[0] }, false,
            { "\u1100\u302E", "\u3001\u302F", "\u1100" });
    }

    // text made of many scripts, to compare the hand-written splitters with the regex engine
    std::vector<std::vector<uint32_t>> texts = {
        unicode_cpts_from_utf8("a\u1100\u1161\u11A8b"),
        unicode_cpts_from_utf8("a\uA960\uD7B0\uD7CB\u302E\u3001\u302F\u3200\u3260\uFFA1b"),
    };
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

    // the engine skips the part of the run that it already scanned for a newline
    {
        const auto pre = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_JAIS2);
        auto spaces = [](size_t n) { return std::string(n, ' '); };
        check("jais2 spaces", spaces(2000), pre.regexes, false, { spaces(512), spaces(512), spaces(512), spaces(256), spaces(128), spaces(64), spaces(16) });
        check("jais2 spaces and newline", spaces(2000) + "\n" + spaces(600), pre.regexes, false, { spaces(2000) + "\n", spaces(512), spaces(64), spaces(16), spaces(8) });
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
            const auto actual = llama_vocab_regex_split(test.text, flint_regexes, false);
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
            const auto actual = llama_vocab_regex_split(test.first, regexes, false);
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

    if (argc > 1) {
        success &= test_pre_tokenizers(argv[1], false);
    }

    return success ? 0 : 1;
}
