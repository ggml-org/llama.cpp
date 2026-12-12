#include "gguf.h"
#include "llama.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

static std::string g_last_error;

static void log_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level == GGML_LOG_LEVEL_ERROR && text != nullptr) {
        g_last_error += text;
    }
}

static bool write_test_gguf(
        const char * path,
        bool negative_head_count,
        bool overflow_sign_widths) {
    gguf_context * ctx = gguf_init_empty();
    if (!ctx) {
        return false;
    }

    gguf_set_val_str(ctx, "general.architecture", "llama");
    gguf_set_val_u32(ctx, "llama.block_count", 1);
    gguf_set_val_u32(ctx, "llama.context_length", 8);
    gguf_set_val_u32(ctx, "llama.embedding_length", 4);
    gguf_set_val_u32(ctx, "llama.feed_forward_length", 8);
    gguf_set_val_f32(ctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    const int32_t head_count[1] = { negative_head_count ? -1 : 2 };
    gguf_set_arr_data(ctx, "llama.attention.head_count", GGUF_TYPE_INT32, head_count, 1);

    gguf_set_val_str(ctx, "tokenizer.ggml.model", "llama");
    const char * tokens[1] = { "a" };
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tokens, 1);
    const int32_t token_type[1] = { 1 };
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_type, 1);

    if (overflow_sign_widths) {
        gguf_set_val_u32(ctx, "prism.hadamard.version", 1);
        gguf_set_val_u32(ctx, "prism.hadamard.block_size", 4);
        gguf_set_val_str(ctx, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        gguf_set_val_str(ctx, "prism.hadamard.axis", "input-last-dimension");
        gguf_set_val_str(ctx, "prism.hadamard.sign_mode", "explicit");
        const char * weight_names[1] = { "blk.0.attn_q.weight" };
        gguf_set_arr_str(ctx, "prism.hadamard.weight_names", weight_names, 1);
        const uint32_t sign_widths[1] = { static_cast<uint32_t>(INT32_MAX) + 1U };
        gguf_set_arr_data(ctx, "prism.hadamard.sign_widths", GGUF_TYPE_UINT32, sign_widths, 1);
    }

    const bool ok = gguf_write_to_file(ctx, path, true);
    gguf_free(ctx);
    return ok;
}

int main() {
    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    const char * tmp_path = "test-model-loader-arr.gguf";

    // Case 1: negative INT32 value in uint32_t std::array hparam must be rejected
    if (!write_test_gguf(tmp_path, /*negative_head_count=*/true, /*overflow_sign_widths=*/false)) {
        fprintf(stderr, "FAIL: could not write test gguf (case 1)\n");
        return EXIT_FAILURE;
    }
    g_last_error.clear();
    auto params = llama_model_default_params();
    params.vocab_only = false;
    llama_model * m1 = llama_model_load_from_file(tmp_path, params);
    if (m1 != nullptr) {
        llama_model_free(m1);
        std::remove(tmp_path);
        fprintf(stderr, "FAIL: expected negative INT32 head_count to fail loading\n");
        return EXIT_FAILURE;
    }
    if (g_last_error.find("has negative INT32 value -1 for uint32_t array") == std::string::npos) {
        std::remove(tmp_path);
        fprintf(stderr, "FAIL: unexpected error for case 1: %s\n", g_last_error.c_str());
        return EXIT_FAILURE;
    }

    // Case 2: non-negative INT32 value in uint32_t std::array hparam passes hparam loading
    if (!write_test_gguf(tmp_path, /*negative_head_count=*/false, /*overflow_sign_widths=*/false)) {
        fprintf(stderr, "FAIL: could not write test gguf (case 2)\n");
        return EXIT_FAILURE;
    }
    g_last_error.clear();
    llama_model * m2 = llama_model_load_from_file(tmp_path, params);
    if (m2 != nullptr) {
        llama_model_free(m2);
    }
    if (g_last_error.find("has negative INT32 value") != std::string::npos) {
        std::remove(tmp_path);
        fprintf(stderr, "FAIL: valid non-negative INT32 head_count was rejected: %s\n", g_last_error.c_str());
        return EXIT_FAILURE;
    }

    // Case 3: out-of-range UINT32 value in int32_t std::vector metadata must be rejected
    if (!write_test_gguf(tmp_path, /*negative_head_count=*/false, /*overflow_sign_widths=*/true)) {
        fprintf(stderr, "FAIL: could not write test gguf (case 3)\n");
        return EXIT_FAILURE;
    }
    g_last_error.clear();
    llama_model * m3 = llama_model_load_from_file(tmp_path, params);
    if (m3 != nullptr) {
        llama_model_free(m3);
        std::remove(tmp_path);
        fprintf(stderr, "FAIL: expected out-of-range UINT32 sign_widths to fail loading\n");
        return EXIT_FAILURE;
    }
    if (g_last_error.find("has out-of-range UINT32 value") == std::string::npos) {
        std::remove(tmp_path);
        fprintf(stderr, "FAIL: unexpected error for case 3: %s\n", g_last_error.c_str());
        return EXIT_FAILURE;
    }

    std::remove(tmp_path);
    llama_backend_free();
    fprintf(stderr, "test-model-loader-arr: ALL PASSED\n");
    return EXIT_SUCCESS;
}
