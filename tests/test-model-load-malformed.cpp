// malformed GGUF metadata must fail to load or load cleanly, never hang or crash

#include "testing.h"

#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <cstdint>
#include <cstdlib>
#include <string>

static void no_tensor_data(ggml_tensor *, void *) {}

static llama_model_ptr load_tiny_llama(uint32_t pooling_type) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                   "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size",                       16);
    gguf_set_val_u32(meta.get(), "llama.context_length",                   32);
    gguf_set_val_u32(meta.get(), "llama.embedding_length",                 16);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length",              32);
    gguf_set_val_u32(meta.get(), "llama.block_count",                      1);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count",             2);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv",          2);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "llama.pooling_type",                     pooling_type);
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                   "none");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mparams.devices = devs;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), no_tensor_data, nullptr, mparams));
}

static void test_pooling_type(testing & t) {
    t.assert_true("mean pooling loads", load_tiny_llama(LLAMA_POOLING_TYPE_MEAN) != nullptr);
    t.assert_true("unspecified pooling loads", load_tiny_llama((uint32_t) LLAMA_POOLING_TYPE_UNSPECIFIED) != nullptr);
    t.assert_true("out of range pooling is rejected", load_tiny_llama(7) == nullptr);
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (!t.verbose) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    llama_backend_init();

    t.test("pooling_type", test_pooling_type);

    llama_backend_free();

    return t.summary();
}
