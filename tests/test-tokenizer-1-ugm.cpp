#include "common.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "testing.h"

#include <iterator>

static llama_model_ptr make_model(bool add_prefix, bool remove_extra) {
    const char * tokens[] = { "<pad>", "</s>", "<unk>", "\xe2\x96\x81", "x" };
    const int32_t types[] = { LLAMA_TOKEN_TYPE_CONTROL, LLAMA_TOKEN_TYPE_CONTROL, LLAMA_TOKEN_TYPE_UNKNOWN,
                              LLAMA_TOKEN_TYPE_NORMAL,  LLAMA_TOKEN_TYPE_NORMAL };

    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str (meta.get(), "general.architecture",                     "t5");
    gguf_set_val_str (meta.get(), "tokenizer.ggml.model",                     "t5");
    gguf_set_arr_str (meta.get(), "tokenizer.ggml.tokens",                    tokens, std::size(tokens));
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type",                GGUF_TYPE_INT32, types, std::size(types));
    gguf_set_val_bool(meta.get(), "tokenizer.ggml.add_space_prefix",          add_prefix);
    gguf_set_val_bool(meta.get(), "tokenizer.ggml.remove_extra_whitespaces",  remove_extra);

    auto params = llama_model_default_params();
    params.vocab_only = true;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), nullptr, nullptr, params));
}

int main() {
    testing t;
    auto check = [&](bool add_prefix, bool remove_extra, const char * text, const llama_tokens & expected) {
        t.test(string_format("prefix=%d remove_extra=%d text='%s'", add_prefix, remove_extra, text), [&](testing & test) {
            const auto model = make_model(add_prefix, remove_extra);
            if (test.assert_true("load UGM vocabulary", model != nullptr)) {
                test.assert_true(common_tokenize(llama_model_get_vocab(model.get()), text, false, true) == expected);
            }
        });
    };

    check(true,  false, "",          {});
    check(true,  false, " ",         { 3, 3 });
    check(true,  false, "  ",        { 3, 3, 3 });
    check(true,  false, "</s> </s>", { 1, 3, 3, 1 });
    check(true,  false, " x",        { 3, 3, 4 });
    check(false, false, " ",         { 3 });
    check(true,  true,  " ",         {});
    check(false, true,  " ",         {});
    return t.summary();
}
