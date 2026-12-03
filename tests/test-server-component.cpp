#include "testing.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"
#include "../src/llama-tape-follow-gate.h"
#include "../src/llama-kpool-sel.h"
#include "../src/llama-tape-rebuild.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_prefix_hashes(testing & t) {
    const size_t n_blk = server_tokens::hash_block_size;

    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(3 * n_blk + 10), false);
        t.assert_equal("full blocks only", (size_t) 3, a.get_prefix_hashes().size());
        t.assert_equal("same tokens", 3 * n_blk, a.get_common_prefix_lower(a.clone().get_prefix_hashes()));
        t.assert_equal("no hashes",   (size_t) 0, a.get_common_prefix_lower({}));

        // the exact value is 2 * n_blk + 5
        llama_tokens toks = make_tokens(3 * n_blk + 10);
        toks[2 * n_blk + 5] = 7;
        server_tokens b(toks, false);
        t.assert_equal("diverge in block 2", 2 * n_blk, a.get_common_prefix_lower(b.get_prefix_hashes()));
        t.assert_equal("exact, diverge in block 2", 2 * n_blk + 5, a.get_common_prefix(b));
        t.assert_equal("exact, same tokens",        3 * n_blk + 10, a.get_common_prefix(a.clone()));
        t.assert_equal("b is shorter",       1 * n_blk, a.get_common_prefix_lower(server_tokens(make_tokens(n_blk + 3), false).get_prefix_hashes()));

        toks[0] = 7;
        t.assert_equal("diverge in block 0", (size_t) 0, a.get_common_prefix_lower(server_tokens(toks, false).get_prefix_hashes()));
    }

    {
        server_tokens a(make_tokens(3 * n_blk), false);
        const auto hashes = a.get_prefix_hashes();

        server_tokens b = a.clone();
        b.set_token(n_blk + 1, 7);
        t.assert_equal("set_token", n_blk, b.get_common_prefix_lower(hashes));

        b = a.clone();
        b.keep_first(n_blk + 1);
        for (size_t i = n_blk + 1; i < 3 * n_blk; i++) {
            b.push_back(7);
        }
        t.assert_equal("keep_first + push_back", n_blk, b.get_common_prefix_lower(hashes));

        b.clear();
        t.assert_equal("clear", (size_t) 0, b.get_prefix_hashes().size());
    }

    {
        // the image chunk starts in block 0 and ends in a later block
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        const size_t i_image = n_blk - 4;

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image is longer than a block", n_image > n_blk);
        t.assert_equal("exact value", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("block ends inside the image", i_image, a.get_common_prefix_lower(make_mtmd(true, 2).get_prefix_hashes()));
        t.assert_equal("text in place of the image",  (size_t) 0, a.get_common_prefix_lower(make_mtmd(false, 1).get_prefix_hashes()));
    }
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
    t.test("prefix_hashes", test_server_tokens_prefix_hashes);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int x = i;
                p.write(std::move(x));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_response
//

static void test_server_response_terminate(testing & t) {
    auto is_unavailable = [](const server_task_result_ptr & res) {
        const auto * err = dynamic_cast<const server_task_result_error *>(res.get());
        return err != nullptr && err->err_type == ERROR_TYPE_UNAVAILABLE;
    };
    auto post_completion = [](server_response_reader & rd) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    };
    auto stop_now = []() { return true; };

    server_queue    queue_tasks;
    server_response queue_results;

    // task loop is not running, so no result will ever be sent
    server_response_reader rd(queue_tasks, queue_results, 1);
    post_completion(rd);
    queue_results.terminate();
    t.assert_true("waiting reader gets an error", is_unavailable(rd.next(stop_now)));

    server_response_reader rd_late(queue_tasks, queue_results, 1);
    post_completion(rd_late);
    t.assert_true("reader added later gets an error", is_unavailable(rd_late.next(stop_now)));
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context::parse_state: "images" and "audio" are aliases of "files"
//

static void test_decision_media_fields(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_CLEF_OMNI;

    // only base64-decoded, the media itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";
    const std::string audio = "data:audio/wav;base64,AQID";

    std::vector<raw_buffer> files;
    ctx.parse_state({{"state", "x"}, {"audio", json::array({audio})}}, files);
    t.assert_equal("audio is read", (size_t) 1, files.size());
    t.assert_true("audio content", files[0] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"files", json::array({image})}, {"images", json::array({image})}, {"audio", json::array({audio})}}, files);
    t.assert_equal("all fields are read", (size_t) 3, files.size());
    t.assert_true("audio after files and images", files[2] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"audio", nullptr}}, files);
    t.assert_true("null audio", files.empty());

    std::string error;
    try {
        ctx.parse_state({{"state", "x"}, {"audio", audio}}, files);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("audio must be an array: " + error, error.find("\"audio\" must be an array") != std::string::npos);
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

//
// server_decision_context: the joint head reads media grouped by kind (images, then audio, then video)
//

static std::vector<uint8_t> make_wav_16khz(size_t n_samples) {
    std::vector<uint8_t> b(44 + 2 * n_samples, 0);
    const auto put32 = [&](size_t o, uint32_t v) { b[o] = v; b[o + 1] = v >> 8; b[o + 2] = v >> 16; b[o + 3] = v >> 24; };
    const auto put16 = [&](size_t o, uint16_t v) { b[o] = v; b[o + 1] = v >> 8; };
    memcpy(b.data(),      "RIFF", 4);
    put32(4,  36 + (uint32_t) (2 * n_samples));
    memcpy(b.data() +  8, "WAVEfmt ", 8);
    put32(16, 16);             // fmt chunk size
    put16(20, 1);              // PCM
    put16(22, 1);              // channels
    put32(24, 16000);          // sample rate
    put32(28, 16000 * 2);      // byte rate
    put16(32, 2);              // block align
    put16(34, 16);             // bits per sample
    memcpy(b.data() + 36, "data", 4);
    put32(40, (uint32_t) (2 * n_samples));
    return b;
}

static void test_decision_media_order(testing & t) {
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();

    const std::vector<uint8_t> png = { // a 1x1 grayscale PNG
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x7e, 0x9b,
        0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
        0x42, 0x60, 0x82,
    };
    const raw_buffer image   = png;
    const raw_buffer audio_a = make_wav_16khz(16);
    const raw_buffer audio_b = make_wav_16khz(32);

    // the detector recognizes the buffers, so the test exercises the real grouping
    mtmd_helper_media_meta meta;
    t.assert_true("image detected", mtmd_helper_get_media_meta(image.data(),   image.size(),   opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE);
    t.assert_true("audio detected", mtmd_helper_get_media_meta(audio_a.data(), audio_a.size(), opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO);

    // images come first even when the request lists audio first
    const std::vector<raw_buffer> grouped = decision_order_media({audio_a, image}, opt);
    t.assert_equal("count", (size_t) 2, grouped.size());
    t.assert_true("image first", grouped[0] == image);
    t.assert_true("audio last",  grouped[1] == audio_a);

    // the order within a kind is kept
    const std::vector<raw_buffer> stable = decision_order_media({audio_b, image, audio_a}, opt);
    t.assert_equal("stable count", (size_t) 3, stable.size());
    t.assert_true("stable image first", stable[0] == image);
    t.assert_true("stable audio order", stable[1] == audio_b && stable[2] == audio_a);

    // a decoder that reads any buffer as a video, the built-in one needs ffmpeg
    static int decoder_state = 0;
    mtmd_helper_video_decoder decoder = {};
    decoder.open = [](void *, const char *, const unsigned char *, size_t, mtmd_helper_video_stream_info * info) -> void * {
        *info = {16, 16, 2.0f, 4, 2.0f};
        return &decoder_state;
    };
    decoder.read_frame = [](void *, unsigned char *, uint32_t, uint32_t) { return false; };
    decoder.close      = [](void *) {};

    mtmd_helper_init_opt opt_video = opt;
    opt_video.video_params.decoder = &decoder;

    const raw_buffer video = {'v', 'i', 'd', 'e', 'o'};
    t.assert_true("video detected", mtmd_helper_get_media_meta(video.data(), video.size(), opt_video, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO);

    const std::vector<raw_buffer> with_video = decision_order_media({video, audio_a, image}, opt_video);
    t.assert_true("video last", with_video.size() == 3 && with_video[0] == image && with_video[1] == audio_a && with_video[2] == video);

    // cloudflare-clef-omni
    std::string error;
    try {
        decision_order_media({image, video}, opt_video, false);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("video rejected: " + error, error.find("video input is not supported") != std::string::npos);
    t.assert_equal("no video, nothing rejected", (size_t) 2, decision_order_media({audio_a, image}, opt_video, false).size());
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

// B70-C30 / C33: may a device checkpoint follow its sequence to the tail cell another ubatch's cell re-order moved it
// to? The follow case is the state the box logged before the abort with LLAMA_SPEC_TAPE_FOLLOW_CELL=0 (B70-R42:
// "seq 1: device checkpoint taken from cell 1, the sequence's tail is now cell 0 (... tail cell: 1 seq id(s), src 0,
// pos 234, rs_idx 0 ...)"), three recurrent cells
static void test_tape_follow_gate(testing & t) {
    llama_tape_follow_gate_in box;
    box.follow       = true;
    box.tail         = 0;
    box.size         = 3;
    box.tail_n_seq   = 1;
    box.tail_has_seq = true;
    box.tail_src     = 0;
    box.rs_idx       = 0;
    t.assert_true("R42 state: the move is followed", llama_tape_follow_ok(box));

    llama_tape_follow_gate_in g = box;
    g.tail_src = -1;
    t.assert_true("no src set: followed", llama_tape_follow_ok(g));

    g = box; g.follow = false;
    t.assert_true("LLAMA_SPEC_TAPE_FOLLOW_CELL=0: refused (old behaviour)", !llama_tape_follow_ok(g));
    g = box; g.tail_src = 2;
    t.assert_true("pending copy from another cell: refused", !llama_tape_follow_ok(g));
    g = box; g.tail_n_seq = 2;
    t.assert_true("tail cell shared: refused", !llama_tape_follow_ok(g));
    g = box; g.tail_has_seq = false;
    t.assert_true("tail cell without the sequence: refused", !llama_tape_follow_ok(g));
    g = box; g.rs_idx = 2;
    t.assert_true("rollback plane selected: refused", !llama_tape_follow_ok(g));
    g = box; g.tail = -1;
    t.assert_true("no tail: refused", !llama_tape_follow_ok(g));
    g = box; g.tail = 3;
    t.assert_true("tail out of range: refused", !llama_tape_follow_ok(g));
}

//
// k-pool scorer restricted to the ubatch's own sequences (LLAMA_KPOOL_OWN_SEQ, B70-C36)
//

// sizes: the restricted list is never larger than the full one, holds every own pool plus the unused last slot,
// and selects as many pools per token as the full list
static void test_kpool_own_seq_plan(testing & t) {
    const uint32_t caps[] = { 0, 1, 8, 512 };
    uint32_t mism   = 0;
    uint32_t n_case = 0;
    uint32_t rng    = 12345;
    auto rnd = [&](uint32_t m) { rng = rng*1664525u + 1013904223u; return (rng >> 8) % m; };

    for (int it = 0; it < 4000; ++it) {
        uint32_t n_pools[4];
        uint8_t  in_sel[4];
        const uint32_t scale = it % 3 == 0 ? 40 : (it % 3 == 1 ? 700 : 40000);
        bool any = false;
        for (int s = 0; s < 4; ++s) {
            n_pools[s] = rnd(scale);
            in_sel[s]  = rnd(3) == 0;
            any = any || in_sel[s];
        }
        if (!any) {
            in_sel[rnd(4)] = 1;
        }
        for (uint32_t cap : caps) {
            const auto off = llama_kpool_sel_make(n_pools, in_sel, 4, false, cap);
            const auto on  = llama_kpool_sel_make(n_pools, in_sel, 4, true,  cap);
            uint32_t n_all = 0;
            uint32_t n_own = 0;
            for (int s = 0; s < 4; ++s) {
                n_all += n_pools[s];
                n_own += in_sel[s] ? n_pools[s] : 0;
            }
            ++n_case;
            bool ok = off.n_real == n_all && off.n_pool == llama_kpool_pad(n_all);
            ok = ok && on.n_pool <= off.n_pool && on.n_pool >= on.n_real + 1 && on.n_pool % 64 == 0;
            ok = ok && (cap == 0 ? on.n_real == n_all : on.n_real == n_own);
            ok = ok && std::min(on.n_pool, cap) == std::min(off.n_pool, cap);
            mism += ok ? 0 : 1;
        }
    }
    t.assert_equal("plan properties hold in every case", 0u, mism);
    t.assert_equal("cases run", 16000u, n_case);

    // the box case of B70-R46: one 28K prompt (7,000 pools) next to two slots of ~140K (35,000 pools each), top_k 2048 / kpool 4
    const uint32_t box_pools[3] = { 35000, 7000, 35000 };
    const uint8_t  box_in[3]    = { 0, 1, 0 };
    t.assert_equal("box: full list", 77056u, llama_kpool_sel_make(box_pools, box_in, 3, false, 512).n_pool);
    t.assert_equal("box: own list",   7040u, llama_kpool_sel_make(box_pools, box_in, 3, true,  512).n_pool);

    // a short own sequence keeps the top_k cap's padded size, so the graph still selects 512 pools
    const uint32_t short_pools[2] = { 30, 35000 };
    const uint8_t  short_in[2]    = { 1, 0 };
    t.assert_equal("short own sequence: padded to the cap", 576u,
            llama_kpool_sel_make(short_pools, short_in, 2, true, 512).n_pool);
    // a short cache: the full list is below the cap's size, the restricted one is the same
    const uint32_t tiny_pools[2] = { 30, 100 };
    t.assert_equal("short cache: same as the full list", llama_kpool_pad(130),
            llama_kpool_sel_make(tiny_pools, short_in, 2, true, 512).n_pool);
}

// the scorer and the selection on the CPU backend, same ubatch, with and without the other sequences' pools in the list:
// the own pools' scores are bit-identical, the live picked pools are the same set, the score rows span only the own list
static void test_kpool_own_seq_scores(testing & t) {
    constexpr int64_t idx_dim = 128;
    constexpr int64_t n_head  = 4;
    constexpr uint32_t cap    = 8; // top_k 32 / kpool 4
    constexpr int64_t n_tok   = 6;

    // three sequences, the ubatch is sequence 1's
    const uint32_t n_pools[3] = { 300, 40, 200 };
    const uint8_t  in_sel[3]  = { 0, 1, 0 };
    const auto full = llama_kpool_sel_make(n_pools, in_sel, 3, false, cap);
    const auto own  = llama_kpool_sel_make(n_pools, in_sel, 3, true,  cap);
    const uint32_t p0 = n_pools[0]; // sequence 1's first pool in the full list

    uint32_t rng = 777;
    auto rndf = [&]() { rng = rng*1664525u + 1013904223u; return (float) ((rng >> 8) & 0xffff) / 65536.0f; };

    // positive keys and queries, so no rectified score is an exact 0 (ties at the top-k boundary)
    std::vector<float> keys_full((size_t) full.n_pool*idx_dim);
    for (auto & v : keys_full) { v = rndf(); }
    std::vector<float> q((size_t) n_tok*n_head*idx_dim);
    for (auto & v : q) { v = rndf(); }

    // visible own pools per token: a prefix that grows with the token's position, more than the cap
    uint32_t nv[n_tok];
    for (int64_t i = 0; i < n_tok; ++i) {
        nv[i] = 30 + (uint32_t) i*2;
    }

    struct run_out {
        std::vector<float>   score;
        std::vector<int32_t> top; // sequence 1's pool index of each pick, -1 for a dead pick
        int64_t n_pool = 0;
        int64_t n_top  = 0;
    };

    auto run = [&](bool restricted) {
        const uint32_t n_pool = restricted ? own.n_pool : full.n_pool;
        const uint32_t base   = restricted ? 0 : p0; // where sequence 1's pools sit in the list

        ggml_init_params ip = { 64u*1024*1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, n_head, n_tok);
        ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, 1, n_pool);
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_tok);
        ggml_tensor * tm = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_pool, n_tok);

        memcpy(tq->data, q.data(), ggml_nbytes(tq));
        float * kd = (float *) tk->data;
        for (uint32_t j = 0; j < n_pool; ++j) {
            // restricted: own pool j is full-list pool p0 + j; padding rows read some finite key
            const uint32_t src = restricted && j < n_pools[1] ? p0 + j : j;
            memcpy(kd + (size_t) j*idx_dim, keys_full.data() + (size_t) src*idx_dim, idx_dim*sizeof(float));
        }
        float * wd = (float *) tw->data;
        for (int64_t i = 0; i < n_head*n_tok; ++i) {
            wd[i] = 1.0f/sqrtf((float) idx_dim);
        }
        // as set_input_kpool's fill_mask: a token sees the pools of its own sequence that end at or before it
        ggml_fp16_t * md = (ggml_fp16_t *) tm->data;
        for (int64_t i = 0; i < n_tok; ++i) {
            for (uint32_t j = 0; j < n_pool; ++j) {
                md[(size_t) i*n_pool + j] = ggml_fp32_to_fp16(j >= base && j < base + nv[i] ? 0.0f : -INFINITY);
            }
        }

        ggml_tensor * score = ggml_lightning_indexer(ctx, tq, tk, tw, tm);
        const int64_t n_top = std::min<int64_t>(n_pool, cap);
        ggml_tensor * top   = ggml_top_k(ctx, score, (int) n_top);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, top);
        ggml_graph_compute_with_ctx(ctx, gf, 2);

        run_out r;
        r.n_pool = score->ne[0];
        r.n_top  = n_top;
        r.score.assign((float *) score->data, (float *) score->data + ggml_nelements(score));
        r.top.assign((int32_t *) top->data, (int32_t *) top->data + ggml_nelements(top));
        for (int64_t i = 0; i < n_tok; ++i) {
            for (int64_t k = 0; k < n_top; ++k) {
                int32_t & v = r.top[(size_t) (i*n_top + k)];
                const float sc = r.score[(size_t) (i*n_pool + v)];
                v = std::isfinite(sc) ? v - (int32_t) base : -1;
            }
        }
        ggml_free(ctx);
        return r;
    };

    const run_out rf = run(false);
    const run_out ro = run(true);

    t.assert_equal("full list spans every sequence's pools", (int64_t) full.n_pool, rf.n_pool);
    t.assert_equal("restricted scores span the own list only", (int64_t) own.n_pool, ro.n_pool);
    t.assert_true("restricted list is smaller", ro.n_pool < rf.n_pool);
    t.assert_equal("same number of picks", rf.n_top, ro.n_top);

    uint32_t bad_score = 0;
    uint32_t bad_mask  = 0;
    uint32_t bad_pick  = 0;
    for (int64_t i = 0; i < n_tok; ++i) {
        for (uint32_t j = 0; j < n_pools[1]; ++j) {
            const float a = rf.score[(size_t) (i*rf.n_pool + p0 + j)];
            const float b = ro.score[(size_t) (i*ro.n_pool + j)];
            bad_score += memcmp(&a, &b, sizeof(float)) != 0;
        }
        for (int64_t j = 0; j < rf.n_pool; ++j) {
            const bool own_vis = j >= p0 && j < p0 + nv[i];
            bad_mask += own_vis != (bool) std::isfinite(rf.score[(size_t) (i*rf.n_pool + j)]);
        }
        std::vector<int32_t> a(rf.top.begin() + i*rf.n_top, rf.top.begin() + (i + 1)*rf.n_top);
        std::vector<int32_t> b(ro.top.begin() + i*ro.n_top, ro.top.begin() + (i + 1)*ro.n_top);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        bad_pick += a != b;
        bad_pick += std::count(a.begin(), a.end(), -1) != 0; // nv > cap: every pick is live
    }
    t.assert_equal("own pool scores bit-identical", 0u, bad_score);
    t.assert_equal("only the token's visible own pools are finite", 0u, bad_mask);
    t.assert_equal("same live picks per token", 0u, bad_pick);
}

//
// per-sequence segments for a ubatch of several sequences (LLAMA_KPOOL_OWN_SEQ=2, B70-C38)
//

// sizes: segments only for a segmentable ubatch, each segment holds its sequence's pools plus the unused last slot,
// the number of pools selected per token is the one list's, never more scorer work than the one list
static void test_kpool_seg_plan(testing & t) {
    const uint32_t caps[] = { 0, 1, 8, 512 };
    uint32_t bad    = 0;
    uint32_t n_case = 0;
    uint32_t n_segd = 0;
    uint32_t rng    = 4242;
    auto rnd = [&](uint32_t m) { rng = rng*1664525u + 1013904223u; return (rng >> 8) % m; };

    for (int it = 0; it < 4000; ++it) {
        uint32_t n_pools[4];
        uint8_t  in_sel[4];
        const uint32_t scale = it % 3 == 0 ? 40 : (it % 3 == 1 ? 700 : 40000);
        uint32_t n_in = 0;
        for (int s = 0; s < 4; ++s) {
            n_pools[s] = rnd(scale);
            in_sel[s]  = rnd(2) == 0;
            n_in += in_sel[s];
        }
        if (n_in == 0) {
            in_sel[0] = 1;
            n_in = 1;
        }
        const uint32_t n_tps    = 1 + rnd(64);
        const uint32_t n_tokens = n_tps*n_in;
        const bool     segable  = rnd(4) != 0;
        for (uint32_t cap : caps) {
            const auto sp   = llama_kpool_seg_make(n_pools, in_sel, 4, cap, segable ? n_in : 0, n_tokens);
            const auto flat = llama_kpool_sel_make(n_pools, in_sel, 4, true, cap);
            uint32_t n_all = 0;
            for (int s = 0; s < 4; ++s) {
                n_all += n_pools[s];
            }
            ++n_case;
            bool ok = sp.n_pool == sp.n_seg*sp.n_row;
            if (sp.n_seg == 1) {
                ok = ok && sp.n_pool == flat.n_pool;
            } else {
                ++n_segd;
                ok = ok && segable && cap != 0 && n_in >= 2 && sp.n_seg == n_in && sp.n_row % 64 == 0;
                ok = ok && std::min(sp.n_row, cap) == std::min(llama_kpool_pad(n_all), cap);
                ok = ok && sp.n_row <= llama_kpool_pad(n_all);
                for (int s = 0; s < 4; ++s) {
                    ok = ok && (!in_sel[s] || sp.n_row >= n_pools[s] + 1);
                }
                ok = ok && (uint64_t) n_tokens*sp.n_row <= (uint64_t) n_tokens*flat.n_pool;
            }
            bad += ok ? 0 : 1;
        }
    }
    t.assert_equal("plan properties hold in every case", 0u, bad);
    t.assert_equal("cases run", 16000u, n_case);
    t.assert_true("some cases segmented", n_segd > 1000);

    // the box case: three conversations at ~140K (35,000 pools each) verifying 8 rows each in one ubatch
    const uint32_t box_pools[3] = { 35000, 35000, 35000 };
    const uint8_t  box_in[3]    = { 1, 1, 1 };
    const auto box = llama_kpool_seg_make(box_pools, box_in, 3, 512, 3, 24);
    t.assert_equal("box: three segments", 3u, box.n_seg);
    t.assert_equal("box: segment size", 35008u, box.n_row);
    t.assert_equal("box: one list (mode 1)", 105024u, llama_kpool_sel_make(box_pools, box_in, 3, true, 512).n_pool);
    t.assert_equal("box, not segmentable: one list", 105024u, llama_kpool_seg_make(box_pools, box_in, 3, 512, 0, 24).n_pool);

    // one deep and one short sequence with a token each: the padded short segment costs more gather than it saves
    const uint32_t lop_pools[2] = { 35000, 10 };
    const uint8_t  lop_in[2]    = { 1, 1 };
    const auto lop = llama_kpool_seg_make(lop_pools, lop_in, 2, 512, 2, 2);
    t.assert_true("deep + short, 1 token each: one list by cost", lop.n_seg == 1 && lop.by_cost);
}

// scorer + selection on the CPU backend for one ubatch of several sequences, one list (mode 1) vs segments (mode 2),
// built with the same helpers as the qwen4exp graph: each token's own pools' scores bit-identical, the same live
// picks, the same member cells (unfused selection) and the same fused selection mask
static void test_kpool_seg_scores_case(testing & t, const std::vector<uint32_t> & n_pools, int64_t n_tok_s, uint32_t cap,
                                       const char * name) {
    constexpr int64_t idx_dim = 128;
    constexpr int64_t n_head  = 4;
    constexpr int64_t kpool   = 4;

    const int     n_s      = (int) n_pools.size();
    const int64_t n_tokens = n_tok_s*n_s;
    std::vector<uint8_t> in_sel(n_s, 1);

    const auto flat = llama_kpool_sel_make(n_pools.data(), in_sel.data(), n_s, true, cap);
    const auto seg  = llama_kpool_seg_make(n_pools.data(), in_sel.data(), n_s, cap, (uint32_t) n_s, (uint32_t) n_tokens);

    const std::string pre = std::string(name) + ": ";
    t.assert_true(pre + "segmented", seg.n_seg == (uint32_t) n_s);
    if (seg.n_seg != (uint32_t) n_s) {
        return;
    }

    uint32_t n_max = 0;
    std::vector<uint32_t> start(n_s, 0); // sequence g's first slot in the one list
    for (int g = 0; g < n_s; ++g) {
        start[g] = g == 0 ? 0 : start[g - 1] + n_pools[g - 1];
        n_max = std::max(n_max, n_pools[g]);
    }
    const int64_t n_kv = kpool*n_max + 16;

    uint32_t rng = 991;
    auto rndf = [&]() { rng = rng*1664525u + 1013904223u; return (float) ((rng >> 8) & 0xffff) / 65536.0f; };

    // per sequence: positive pooled keys (no rectified exact zeros, so no ties at the top-k boundary)
    std::vector<std::vector<float>> keys(n_s);
    for (int g = 0; g < n_s; ++g) {
        keys[g].resize((size_t) n_pools[g]*idx_dim);
        for (auto & v : keys[g]) { v = rndf(); }
    }
    std::vector<float> q((size_t) n_tokens*n_head*idx_dim);
    for (auto & v : q) { v = rndf(); }

    // visible own pools: a prefix growing with the token; some tokens see fewer than the cap (dead picks)
    std::vector<uint32_t> nv(n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        const int g = (int) (i / n_tok_s);
        nv[i] = std::min<uint32_t>(n_pools[g], (uint32_t) (n_pools[g]/2 + (i % n_tok_s)*3 + (g == 1 ? 0 : 1)));
        if (g == 1) {
            nv[i] = std::min<uint32_t>(nv[i], cap > 2 ? cap - 2 : 1); // fewer visible than picked
        }
    }
    // tails: a token's last incomplete cells, stream-local, sentinel n_kv for missing ones
    std::vector<int32_t> tail((size_t) n_tokens*(kpool - 1));
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t k = 0; k < kpool - 1; ++k) {
            tail[(size_t) i*(kpool - 1) + k] = k <= (i % 3) ? (int32_t) (kpool*nv[i] + k) : (int32_t) n_kv;
        }
    }

    struct run_out {
        std::vector<float>       score;
        std::vector<int32_t>     top;
        std::vector<int32_t>     cells; // per token: sorted member cells of the live picks (unfused selection)
        std::vector<ggml_fp16_t> fmask; // the fused selection mask [n_kv, n_tokens]
        int64_t n_row = 0;
        int64_t n_top = 0;
    };

    auto run = [&](bool segmented) {
        const int64_t n_seg  = segmented ? n_s : 1;
        const int64_t n_pool = segmented ? seg.n_pool : flat.n_pool;
        const int64_t n_row  = n_pool / n_seg;
        auto slot = [&](int g, uint32_t j) { return segmented ? (int64_t) g*n_row + j : (int64_t) start[g] + j; };

        ggml_init_params ip = { 256u*1024*1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, n_head, n_tokens);
        ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, idx_dim, 1, n_pool);
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_tokens);
        ggml_tensor * tm = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_row, n_tokens);
        ggml_tensor * tp = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * tt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool - 1, n_tokens);
        ggml_tensor * tz = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_kv);

        memcpy(tq->data, q.data(), ggml_nbytes(tq));
        memcpy(tt->data, tail.data(), ggml_nbytes(tt));
        for (int64_t c = 0; c < n_kv; ++c) {
            ((ggml_fp16_t *) tz->data)[c] = ggml_fp32_to_fp16(0.0f);
        }
        float   * kd = (float *)   tk->data;
        int32_t * pd = (int32_t *) tp->data;
        // padding: some finite key (as dummy_cell), sentinel members
        for (int64_t j = 0; j < n_pool; ++j) {
            memcpy(kd + (size_t) j*idx_dim, keys[0].data(), idx_dim*sizeof(float));
            for (int64_t k = 0; k < kpool; ++k) {
                pd[(size_t) j*kpool + k] = (int32_t) n_kv;
            }
        }
        for (int g = 0; g < n_s; ++g) {
            for (uint32_t j = 0; j < n_pools[g]; ++j) {
                const int64_t ip_ = slot(g, j);
                memcpy(kd + (size_t) ip_*idx_dim, keys[g].data() + (size_t) j*idx_dim, idx_dim*sizeof(float));
                for (int64_t k = 0; k < kpool; ++k) {
                    pd[(size_t) ip_*kpool + k] = (int32_t) (kpool*j + k); // stream-local member cells
                }
            }
        }
        float * wd = (float *) tw->data;
        for (int64_t i = 0; i < n_head*n_tokens; ++i) {
            wd[i] = 1.0f/sqrtf((float) idx_dim);
        }
        // as set_input_kpool's fill_mask: the token's row (its segment, or the whole list) keeps its visible own pools
        ggml_fp16_t * md = (ggml_fp16_t *) tm->data;
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int     g    = (int) (i / n_tok_s);
            const int64_t base = segmented ? (int64_t) g*n_row : 0;
            for (int64_t j = 0; j < n_row; ++j) {
                const int64_t jl = base + j - slot(g, 0);
                md[(size_t) i*n_row + j] = ggml_fp32_to_fp16(jl >= 0 && jl < (int64_t) nv[i] ? 0.0f : -INFINITY);
            }
        }

        ggml_tensor * tw_f  = ggml_scale(ctx, tw, 1.0f); // a computed tensor, as the graph's ggml_fill
        ggml_tensor * score = llama_kpool_build_score(ctx, tq, tk, tw_f, tm, n_seg);
        const int64_t n_top = std::min<int64_t>(n_row, cap);
        ggml_tensor * top   = ggml_top_k(ctx, score, (int) n_top);
        ggml_tensor * sidx  = llama_kpool_build_sel_idx(ctx, tp, top, n_seg);
        ggml_tensor * fmask = llama_kpool_build_top_k_mask(ctx, tz, top, score, tp, tt, n_seg);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, sidx);
        ggml_build_forward_expand(gf, fmask);
        ggml_graph_compute_with_ctx(ctx, gf, 2);

        run_out r;
        r.n_row = score->ne[0];
        r.n_top = n_top;
        r.score.assign((float *) score->data, (float *) score->data + ggml_nelements(score));
        r.fmask.assign((ggml_fp16_t *) fmask->data, (ggml_fp16_t *) fmask->data + ggml_nelements(fmask));
        const int32_t * td = (const int32_t *) top->data;
        const int32_t * sd = (const int32_t *) sidx->data;
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int g = (int) (i / n_tok_s);
            std::vector<int32_t> picks;
            std::vector<int32_t> cells;
            for (int64_t k = 0; k < n_top; ++k) {
                const int32_t v  = td[i*n_top + k];
                const float   sc = r.score[(size_t) (i*r.n_row + v)];
                if (!std::isfinite(sc)) {
                    continue;
                }
                // the pick as the sequence's own pool index
                picks.push_back((int32_t) ((segmented ? (int64_t) g*n_row + v : v) - slot(g, 0)));
                for (int64_t m = 0; m < kpool; ++m) {
                    cells.push_back(sd[(size_t) i*kpool*n_top + k*kpool + m]);
                }
            }
            std::sort(picks.begin(), picks.end());
            std::sort(cells.begin(), cells.end());
            r.top.push_back((int32_t) picks.size());
            r.top.insert(r.top.end(), picks.begin(), picks.end());
            r.cells.push_back((int32_t) cells.size());
            r.cells.insert(r.cells.end(), cells.begin(), cells.end());
        }
        ggml_free(ctx);
        return r;
    };

    const run_out rf = run(false);
    const run_out rs = run(true);

    t.assert_equal(pre + "one list row", (int64_t) flat.n_pool, rf.n_row);
    t.assert_equal(pre + "segment row",  (int64_t) seg.n_row,   rs.n_row);
    t.assert_true (pre + "segment row is shorter", rs.n_row < rf.n_row);
    t.assert_equal(pre + "same number of picks", rf.n_top, rs.n_top);

    uint32_t bad_score = 0;
    uint32_t bad_vis   = 0;
    for (int64_t i = 0; i < n_tokens; ++i) {
        const int g = (int) (i / n_tok_s);
        for (uint32_t j = 0; j < n_pools[g]; ++j) {
            const float a = rf.score[(size_t) (i*rf.n_row + start[g] + j)];
            const float b = rs.score[(size_t) (i*rs.n_row + j)];
            bad_score += memcmp(&a, &b, sizeof(float)) != 0;
        }
        for (int64_t j = 0; j < rs.n_row; ++j) {
            bad_vis += (j < (int64_t) nv[i]) != (bool) std::isfinite(rs.score[(size_t) (i*rs.n_row + j)]);
        }
    }
    t.assert_equal(pre + "own pool scores bit-identical", 0u, bad_score);
    t.assert_equal(pre + "segment: only the visible own pools are finite", 0u, bad_vis);
    t.assert_true (pre + "same live picks per token", rf.top == rs.top);
    t.assert_true (pre + "same member cells per token (unfused selection)", rf.cells == rs.cells);
    t.assert_true (pre + "fused selection masks identical",
            rf.fmask.size() == rs.fmask.size() &&
            memcmp(rf.fmask.data(), rs.fmask.data(), rf.fmask.size()*sizeof(ggml_fp16_t)) == 0);
}

static void test_kpool_seg_scores(testing & t) {
    // three conversations verifying 8 rows each in one ubatch
    test_kpool_seg_scores_case(t, { 300, 40, 200 }, 8, 8, "3 seqs x 8 rows");
    // two prompts' chunks in one ubatch, the cap larger than one sequence's list
    test_kpool_seg_scores_case(t, { 90, 700 }, 32, 128, "2 seqs x 32 rows");
}

// B70-C43: the tape rebuild in graph parts (llama-tape-rebuild.h). The soak abort (21 Nov, build-t3c) was
// GGML_ASSERT(cgraph->n_nodes < cgraph->size) in the rebuild graph: one 256-row n-gram verify handed out 4 rows per
// ubatch by split_equal (three sequences in the batch) = ~64 segments x 36 recurrent layers in a 16384-node graph.
// The test builds the rebuild's per-layer ops with the shared segment builder (llama_tape_rb_segment) on the CPU
// backend, with the qwen4exp shapes scaled down: (1) the node bounds hold, (2) the box case does not fit one graph but
// fits in the planned parts, (3) the rebuild in parts writes bitwise the state and conv history of the one-graph
// rebuild (the state passes between parts through the cell row, as llama_context::spec_tape_rebuild runs it).
struct tape_rb_layer {
    ggml_tensor * s_all; // [n_embd_s, n_cells]
    ggml_tensor * r_all; // [state_cols*C, n_cells]
    ggml_tensor * conv;  // [d_conv, C]
    ggml_tensor * x;     // [rows, C, n_seq]
    ggml_tensor * g;     // [H_v, rows, n_seq]
    ggml_tensor * b;     // [H_v, rows, n_seq]
};

// the per-layer part of llama_qwen4exp_tape_rebuild_graph (host checkpoint case, no PLE): segments [seg0, seg1)
static void tape_rb_build_layer(ggml_context * ctx0, ggml_cgraph * gf, const llama_tape_rb_dims & d, const tape_rb_layer & L,
                                const std::vector<llama_tape_rb_seg> & segs, uint32_t seq, uint32_t cell, uint32_t n_keep,
                                uint32_t seg0, uint32_t seg1) {
    const int64_t C          = L.x->ne[1];
    const int64_t state_cols = L.conv->ne[0] - 1;
    const uint32_t r_end     = segs.back().row0 + segs.back().n;

    ggml_tensor * r_row  = ggml_view_2d(ctx0, L.r_all, state_cols, C, ggml_row_size(L.r_all->type, state_cols), (size_t) cell*L.r_all->nb[1]);
    ggml_tensor * x_tape = ggml_view_2d(ctx0, L.x, r_end, C, L.x->nb[1], (size_t) seq*L.x->nb[2]);
    ggml_tensor * x_all  = ggml_concat(ctx0, r_row, x_tape, 0);
    ggml_tensor * state  = ggml_view_4d(ctx0, L.s_all, d.head_v_dim, d.head_v_dim, d.num_v_heads, 1,
            ggml_row_size(L.s_all->type, d.head_v_dim), ggml_row_size(L.s_all->type, d.head_v_dim*d.head_v_dim),
            ggml_row_size(L.s_all->type, d.head_v_dim*d.head_v_dim*d.num_v_heads), (size_t) cell*L.s_all->nb[1]);
    for (uint32_t i = seg0; i < seg1; ++i) {
        const int64_t m = std::min<int64_t>(segs[i].n, (int64_t) n_keep - segs[i].row0);
        state = llama_tape_rb_segment(ctx0, d, x_all, L.conv, L.g, L.b, seq, state, segs[i].row0, segs[i].n, m);
    }
    ggml_tensor * s_row = ggml_view_1d(ctx0, L.s_all, L.s_all->ne[0], (size_t) cell*L.s_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_1d(ctx0, ggml_cont(ctx0, state), L.s_all->ne[0]), s_row));
    if (seg1 == segs.size()) {
        ggml_tensor * r_new = ggml_view_2d(ctx0, x_all, state_cols, C, x_all->nb[1], (size_t) n_keep*ggml_element_size(x_all));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, r_new, r_row));
    }
}

static std::vector<llama_tape_rb_seg> tape_rb_segs(uint32_t n_rows, uint32_t rows_per_ubatch) {
    std::vector<llama_tape_rb_seg> segs;
    for (uint32_t r = 0; r < n_rows; r += rows_per_ubatch) {
        segs.push_back({ r, std::min(rows_per_ubatch, n_rows - r) });
    }
    return segs;
}

static void test_tape_rebuild_parts(testing & t) {
    llama_tape_rb_dims d;
    d.head_k_dim  = 4;
    d.num_k_heads = 2;
    d.head_v_dim  = 4;
    d.num_v_heads = 2;
    d.K           = 5; // n_rs_seq 4, as on the box
    d.eps_norm    = 1e-6f;
    const int64_t C       = d.head_k_dim*d.num_k_heads*2 + d.head_v_dim*d.num_v_heads;
    const int64_t d_conv  = 4;
    const int64_t n_emb_s = d.head_v_dim*d.head_v_dim*d.num_v_heads;
    const uint32_t rows   = 256, n_seq = 3, n_cells = 3, seq = 0, cell = 0;

    auto make_layer = [&](ggml_context * ctx) {
        tape_rb_layer L;
        L.s_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_emb_s, n_cells);
        L.r_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (d_conv - 1)*C, n_cells);
        L.conv  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, C);
        L.x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rows, C, n_seq);
        L.g     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d.num_v_heads, rows, n_seq);
        L.b     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d.num_v_heads, rows, n_seq);
        return L;
    };

    // (1) node bounds: nodes per segment and per layer of the real segment builder
    {
        ggml_init_params ip = { 64u*1024*1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const tape_rb_layer L = make_layer(ctx);
        const auto segs_all = tape_rb_segs(rows, 4);
        int n_prev = -1;
        int seg_max = 0;
        int layer_fixed = 0;
        for (uint32_t ns = 1; ns <= 8; ++ns) {
            // a last part over ns segments (with the conv history write)
            const std::vector<llama_tape_rb_seg> segs(segs_all.begin(), segs_all.begin() + ns);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
            tape_rb_build_layer(ctx, gf, d, L, segs, seq, cell, segs.back().row0 + segs.back().n, 0, ns);
            const int n = ggml_graph_n_nodes(gf);
            if (n_prev >= 0) {
                seg_max = std::max(seg_max, n - n_prev);
            } else {
                layer_fixed = n;
            }
            n_prev = n;
        }
        layer_fixed -= seg_max;
        t.log("nodes per segment " + std::to_string(seg_max) + ", per layer (fixed part, no PLE) " + std::to_string(layer_fixed));
        t.assert_true("nodes per segment <= LLAMA_TAPE_RB_NODES_SEG", seg_max > 0 && (uint32_t) seg_max <= LLAMA_TAPE_RB_NODES_SEG);
        // the PLE history adds 6 (p_row, p_old, p_tape, concat, p_new, cpy) and the device checkpoint 1
        t.assert_true("nodes per layer + PLE + device checkpoint <= LLAMA_TAPE_RB_NODES_LAYER",
                layer_fixed > 0 && (uint32_t) layer_fixed + 7 <= LLAMA_TAPE_RB_NODES_LAYER);
        ggml_free(ctx);
    }

    // (2) the box case: 36 recurrent layers, a 256-row draft in 4-row ubatches (64 segments)
    {
        const uint32_t n_layer = 36;
        const auto segs = tape_rb_segs(rows, 4);
        t.assert_equal("64 segments", (size_t) 64, segs.size());
        t.assert_true("the old single graph (16384 nodes) cannot hold it",
                llama_tape_rb_nodes(n_layer, (uint32_t) segs.size()) > LLAMA_TAPE_RB_GRAPH_NODES);

        const uint32_t per_part = llama_tape_rb_segs_per_part(n_layer, LLAMA_TAPE_RB_GRAPH_NODES);
        const auto parts = llama_tape_rb_parts((uint32_t) segs.size(), per_part);
        t.log("segments per part " + std::to_string(per_part) + ", parts " + std::to_string(parts.size()));
        t.assert_true("parts planned", per_part > 0 && parts.size() >= 2);

        // the real node count of one graph over all segments exceeds 16384 (count in a larger graph), each part's fits
        ggml_init_params ip = { 512u*1024*1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        std::vector<tape_rb_layer> layers;
        for (uint32_t il = 0; il < n_layer; ++il) {
            layers.push_back(make_layer(ctx));
        }
        ggml_cgraph * g_all = ggml_new_graph_custom(ctx, 1u << 17, false);
        for (const auto & L : layers) {
            tape_rb_build_layer(ctx, g_all, d, L, segs, seq, cell, rows, 0, (uint32_t) segs.size());
        }
        t.log("one graph over 64 segments x 36 layers: " + std::to_string(ggml_graph_n_nodes(g_all)) + " nodes");
        t.assert_true("one graph: more than 16384 nodes (the soak abort)", ggml_graph_n_nodes(g_all) > (int) LLAMA_TAPE_RB_GRAPH_NODES);

        bool parts_fit = true;
        uint32_t covered = 0;
        for (const auto & [s0, s1] : parts) {
            ggml_cgraph * gp = ggml_new_graph_custom(ctx, LLAMA_TAPE_RB_GRAPH_NODES, false);
            for (const auto & L : layers) {
                // the builder's per-layer room check, as in llama_qwen4exp_tape_rebuild_graph
                if ((uint64_t) ggml_graph_n_nodes(gp) + llama_tape_rb_nodes(1, s1 - s0) > (uint64_t) ggml_graph_size(gp)) {
                    parts_fit = false;
                    break;
                }
                tape_rb_build_layer(ctx, gp, d, L, segs, seq, cell, rows, s0, s1);
            }
            covered += s1 - s0;
        }
        t.assert_true("every part fits a 16384-node graph", parts_fit);
        t.assert_equal("the parts cover every segment", (uint32_t) segs.size(), covered);

        // plan edge cases
        t.assert_equal("no room: no parts", (size_t) 0, llama_tape_rb_parts(10, llama_tape_rb_segs_per_part(36, 36*40)).size());
        t.assert_equal("one segment, one part", (size_t) 1, llama_tape_rb_parts(1, per_part).size());
        t.assert_equal("21 + 1 segments: two parts", (size_t) 2, llama_tape_rb_parts(per_part + 1, per_part).size());
        ggml_free(ctx);
    }

    // segments that do not cover the rows from 0 without gaps are refused
    {
        std::vector<llama_tape_rb_seg> out;
        t.assert_true("cover: 3 x 4 rows, keep 9", llama_tape_rb_cover({ {0, 4}, {4, 4}, {8, 4} }, 9, out) && out.size() == 3);
        t.assert_true("cover: keep 4 -> one segment", llama_tape_rb_cover({ {0, 4}, {4, 4} }, 4, out) && out.size() == 1);
        t.assert_true("cover: gap refused", !llama_tape_rb_cover({ {0, 4}, {5, 4} }, 9, out));
        t.assert_true("cover: short refused", !llama_tape_rb_cover({ {0, 4} }, 5, out));
        t.assert_true("cover: not from row 0 refused", !llama_tape_rb_cover({ {1, 4} }, 3, out));
    }

    // (3) bitwise: the rebuild in parts = the rebuild in one graph (2 layers, 64 segments of 4 rows, keep 250)
    {
        const uint32_t n_layer = 2, n_keep = 250, per_part = 7;
        const auto segs_all = tape_rb_segs(rows, 4);
        std::vector<llama_tape_rb_seg> segs;
        t.assert_true("cover 250 rows", llama_tape_rb_cover(segs_all, n_keep, segs));
        const auto parts = llama_tape_rb_parts((uint32_t) segs.size(), per_part);

        std::vector<std::vector<float>> s_one, r_one, s_par, r_par;
        for (int run = 0; run < 2; ++run) {
            ggml_init_params ip = { 256u*1024*1024, nullptr, false };
            ggml_context * ctx = ggml_init(ip);
            std::vector<tape_rb_layer> layers;
            uint32_t seed = 12345;
            auto rnd = [&]() { seed = seed*1664525u + 1013904223u; return ((float) (seed >> 8) / 16777216.0f - 0.5f); };
            for (uint32_t il = 0; il < n_layer; ++il) {
                tape_rb_layer L = make_layer(ctx);
                for (ggml_tensor * x : { L.s_all, L.r_all, L.conv, L.x, L.b }) {
                    float * p = (float *) x->data;
                    for (int64_t i = 0; i < ggml_nelements(x); ++i) {
                        p[i] = 0.5f*rnd();
                    }
                }
                float * pg = (float *) L.g->data;
                for (int64_t i = 0; i < ggml_nelements(L.g); ++i) {
                    pg[i] = -0.1f + 0.05f*rnd(); // log gate < 0, as the model's
                }
                layers.push_back(L);
            }
            const std::vector<std::pair<uint32_t, uint32_t>> plan = run == 0
                ? std::vector<std::pair<uint32_t, uint32_t>>{ { 0u, (uint32_t) segs.size() } } : parts;
            for (const auto & [s0, s1] : plan) {
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1u << 14, false);
                for (const auto & L : layers) {
                    tape_rb_build_layer(ctx, gf, d, L, segs, seq, cell, n_keep, s0, s1);
                }
                ggml_graph_compute_with_ctx(ctx, gf, 2);
            }
            auto & so = run == 0 ? s_one : s_par;
            auto & ro = run == 0 ? r_one : r_par;
            for (const auto & L : layers) {
                const float * ps = (const float *) ((const char *) L.s_all->data + cell*L.s_all->nb[1]);
                const float * pr = (const float *) ((const char *) L.r_all->data + cell*L.r_all->nb[1]);
                so.emplace_back(ps, ps + L.s_all->ne[0]);
                ro.emplace_back(pr, pr + L.r_all->ne[0]);
            }
            ggml_free(ctx);
        }
        bool same   = true;
        bool finite = true;
        bool moved  = false;
        for (uint32_t il = 0; il < n_layer; ++il) {
            same = same && memcmp(s_one[il].data(), s_par[il].data(), s_one[il].size()*sizeof(float)) == 0;
            same = same && memcmp(r_one[il].data(), r_par[il].data(), r_one[il].size()*sizeof(float)) == 0;
            for (float v : s_one[il]) {
                finite = finite && std::isfinite(v);
                moved  = moved || v != 0.0f;
            }
        }
        t.log("parts " + std::to_string(parts.size()) + " of up to " + std::to_string(per_part) + " segments");
        t.assert_true("state finite and non-zero", finite && moved);
        t.assert_true("rebuild in parts == rebuild in one graph, bitwise", same);
    }
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("server_tokens", test_server_tokens);
    t.test("utf8",          test_utf8);
    t.test("sse",           test_sse);
    t.test("json_helpers",  test_json_helpers);
    t.test("lora_helpers",  test_lora_helpers);
    t.test("server_prompt_reuse", test_server_prompt_reuse);
    t.test("server_pipe",   test_server_pipe);
    t.test("server_response_terminate", test_server_response_terminate);
    t.test("decision_escape", test_decision_escape);
    t.test("rerank_template", test_rerank_template);
    t.test("decision_class_scores", test_decision_class_scores);
    t.test("decision_ocr_jev_validation", test_decision_ocr_jev_validation);
    t.test("decision_media_fields", test_decision_media_fields);
    t.test("decision_depth",  test_decision_depth);
    t.test("decision_media_order", test_decision_media_order);
    t.test("glob_match",      test_glob_match);
    t.test("dry_sequence_breakers", test_dry_sequence_breakers);
    t.test("stop_strings",    test_stop_strings);
    t.test("speech_convert",  test_speech_convert);
    t.test("pcm_f32_to_s16",  test_pcm_f32_to_s16);
    t.test("tape_follow_gate", test_tape_follow_gate);
    t.test("kpool_own_seq_plan",   test_kpool_own_seq_plan);
    t.test("kpool_own_seq_scores", test_kpool_own_seq_scores);
    t.test("kpool_seg_plan",       test_kpool_seg_plan);
    t.test("kpool_seg_scores",     test_kpool_seg_scores);
    t.test("tape_rebuild_parts", test_tape_rebuild_parts);

    return t.summary();
}
