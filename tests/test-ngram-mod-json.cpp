#include "common.h"
#include "llama-cpp.h"
#include "ngram-mod.h"
#include "speculative.h"

#include <cstdio>
#include <string>

static common_speculative_ptr make_spec(llama_context * ctx) {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
    params.draft.ctx_tgt = ctx;
    return common_speculative_ptr(common_speculative_init(params, 2));
}

static llama_tokens draft(common_speculative * spec, llama_seq_id seq, const llama_tokens & prompt, llama_token last) {
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec, seq);
    dp.drafting = true;
    dp.prompt = &prompt;
    dp.id_last = last;
    dp.result = &result;
    common_speculative_draft(spec);
    return result;
}

// Replay a fixed target stream. Only count matching draft tokens, skipping the target's own sample.
static size_t replay(llama_context * ctx, llama_tokens prompt, const llama_tokens & output, bool compare_plain) {
    auto spec = make_spec(ctx);
    common_speculative_begin(spec.get(), 0, prompt);
    common_speculative_ptr raw;
    if (compare_plain) {
        raw = make_spec(nullptr);
        common_speculative_begin(raw.get(), 0, prompt);
    }

    size_t matched = 0;
    for (size_t i = 0; i < output.size();) {
        const auto tokens = draft(spec.get(), 0, prompt, output[i]);
        if (raw) {
            GGML_ASSERT(tokens == draft(raw.get(), 0, prompt, output[i]));
        }
        prompt.push_back(output[i++]);
        size_t n = 0;
        while (n < tokens.size() && i < output.size() && tokens[n] == output[i]) {
            prompt.push_back(output[i++]);
            ++n;
        }
        if (!tokens.empty()) {
            common_speculative_accept(spec.get(), 0, n);
            if (raw) {
                common_speculative_accept(raw.get(), 0, n);
            }
        }
        matched += n;
    }
    return matched;
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    GGML_ASSERT(model);
    llama_context_ptr ctx(llama_init_from_model(model.get(), llama_context_default_params()));
    GGML_ASSERT(ctx);

    auto encode = [&](const std::string & s) { return common_tokenize(ctx.get(), s, false); };
    std::string source;
    std::string escaped;
    for (int i = 0; i < 48; ++i) {
        const std::string id = std::to_string(100 + i);
        source  += "def foo_" + id + "():\r\n\treturn \"bar_" + id + "\\n\"\n";
        escaped += "def foo_" + id + "():\\r\\n\\treturn \\\"bar_" + id + "\\\\n\\\"\\n";
    }
    const auto prompt = encode(source);
    const auto json = encode(R"({"path":"a.py","content":")" + escaped + "\"}");
    const size_t plain = replay(ctx.get(), prompt, prompt, true);
    const size_t base  = replay(nullptr, prompt, json, false);
    const size_t fixed = replay(ctx.get(), prompt, json, false);
    fprintf(stderr, "plain (identical drafts) %zu/%zu, JSON raw %zu/%zu, JSON with context %zu/%zu\n",
            plain, prompt.size(), base, json.size(), fixed, json.size());
    GGML_ASSERT(plain * 10 > prompt.size() * 7);
    GGML_ASSERT(base  * 10 < json.size());
    GGML_ASSERT(fixed * 10 > json.size() * 7);

    // A split escape must not close the string. An even number of backslashes must.
    common_ngram_mod_json state;
    state.feed(R"(C:\users\me\n {"empty":"","content": "abc\)");
    GGML_ASSERT(!state.active());
    state.feed("\"");
    GGML_ASSERT(state.active());
    state.feed(R"(x\\n\\")");
    GGML_ASSERT(!state.active());
    state.feed(R"(} "quoted\ntext")");
    GGML_ASSERT(!state.active());

    common_ngram_mod small(1, 8);
    const llama_token ids[] = { 1, 2, 3, 4 };
    small.add(ids);
    small.add(ids + 1);
    GGML_ASSERT(!small.reset_if_full() && small.get_used() == 2);
    small.add(ids + 2);
    GGML_ASSERT(small.reset_if_full() && small.get_used() == 0);
    GGML_ASSERT(small.get(ids) == common_ngram_mod::EMPTY);

    auto spec = make_spec(ctx.get());
    for (const auto & input : { llama_tokens{}, encode("short") }) {
        common_speculative_begin(spec.get(), 0, input);
        GGML_ASSERT(draft(spec.get(), 0, input, json.front()).empty());
    }

    // Use the same escaped suffix with different prompts and outside of JSON.
    const auto other = encode(std::string(500, 'x') + source.substr(source.size() / 2));
    common_speculative_begin(spec.get(), 0, prompt);
    common_speculative_begin(spec.get(), 1, other);
    auto probe = [&](llama_seq_id seq, llama_tokens input, const llama_tokens & prefix, size_t i) {
        input.insert(input.end(), prefix.begin(), prefix.begin() + i);
        return draft(spec.get(), seq, input, prefix[i]);
    };
    size_t pos = 32;
    while (pos < json.size() / 4 && probe(0, prompt, json, pos).empty()) {
        ++pos;
    }
    GGML_ASSERT(pos < json.size() / 4);
    GGML_ASSERT(probe(1, other, json, pos).empty());
    GGML_ASSERT(!probe(0, prompt, json, pos).empty());
    common_speculative_begin(spec.get(), 0, other);
    GGML_ASSERT(probe(0, other, json, pos).empty());

    const auto text = encode("Here is a path C:\\src\\file\n" + escaped);
    GGML_ASSERT(replay(ctx.get(), prompt, text, true) == 0);

    // The same key also occurs literally, with a different continuation.
    auto mixed = prompt;
    mixed.insert(mixed.end(), json.begin(), json.begin() + pos + 1);
    const auto literal = encode(" alternate continuation");
    GGML_ASSERT(literal.front() != json[pos + 1]);
    for (int i = 0; i < 64; ++i) {
        mixed.push_back(literal.front());
    }
    common_speculative_begin(spec.get(), 0, mixed);
    const auto preferred = probe(0, mixed, json, pos);
    auto raw = make_spec(nullptr);
    common_speculative_begin(raw.get(), 0, mixed);
    mixed.insert(mixed.end(), json.begin(), json.begin() + pos);
    const auto expected = draft(raw.get(), 0, mixed, json[pos]);
    GGML_ASSERT(!expected.empty() && expected.front() == literal.front());
    GGML_ASSERT(preferred == expected);

    raw.reset();
    spec.reset();

    ctx.reset();
    model.reset();
    llama_backend_free();
}
