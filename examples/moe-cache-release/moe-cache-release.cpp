// Demonstrates releasing the MoE expert cache at runtime and restoring it later, printing the throughput of each phase.

#include "llama.h"
#include "common.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const char * state_str(enum llama_moe_cache_state state) {
    switch (state) {
        case LLAMA_MOE_CACHE_STATE_DISABLED: return "disabled";
        case LLAMA_MOE_CACHE_STATE_ACTIVE:   return "active";
        case LLAMA_MOE_CACHE_STATE_RELEASED: return "released";
    }
    return "?";
}

// decodes n_tokens where the sequence left off, so the KV of the previous calls is reused
static double decode_tokens(llama_context * ctx, int32_t n_tokens, int32_t n_vocab, llama_token & next_token, llama_pos & pos) {
    common_batch batch(ctx);
    for (int32_t i = 0; i < n_tokens; i++) {
        batch.add(next_token, pos, 0, i == n_tokens - 1);
        next_token = (next_token*7 + 11) % n_vocab;
        pos++;
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        fprintf(stderr, "llama_process failed\n");
        return 0.0;
    }
    const auto t1 = std::chrono::steady_clock::now();

    return n_tokens / std::chrono::duration<double>(t1 - t0).count();
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [--moe-cache-mib N] [--n-gpu-layers N]\n", argv[0]);
        return 1;
    }

    const char * model_path = argv[1];
    int32_t cache_mib    = 2048;
    int32_t n_gpu_layers = -1;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--moe-cache-mib") == 0) {
            cache_mib = atoi(argv[i + 1]);
        } else if (strcmp(argv[i], "--n-gpu-layers") == 0) {
            n_gpu_layers = atoi(argv[i + 1]);
        }
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    // the cache holds host-resident experts on the device: without this override an all-GPU model has nothing to cache
    const llama_model_tensor_buft_override overrides[] = {
        llm_ffn_exps_cpu_override(),
        { nullptr, nullptr },
    };
    mparams.tensor_buft_overrides = overrides;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "failed to load the model\n");
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx            = 512;
    cparams.n_batch          = 64;
    cparams.n_ubatch         = 2;         // the cache is used for small ubatches
    cparams.n_threads        = 4;
    cparams.n_threads_batch  = 4;
    cparams.moe_cache_size   = (size_t) cache_mib * 1024 * 1024;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "failed to create the context\n");
        llama_model_free(model);
        return 1;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_token next_token = 100;
    llama_pos   pos        = 0;

    // warm up before measuring: fills the cache and compiles the backend pipelines (Vulkan compiles on first use)
    (void) decode_tokens(ctx, 8, n_vocab, next_token, pos);

    const double t_cached   = decode_tokens(ctx, 8, n_vocab, next_token, pos);
    const bool   released   = llama_moe_cache_release(ctx);
    const auto   state_released = llama_moe_cache_get_state(ctx);
    const size_t size_released  = llama_moe_cache_size(ctx);
    const double t_host     = decode_tokens(ctx, 8, n_vocab, next_token, pos);
    const bool   restored   = llama_moe_cache_restore(ctx);
    const auto   state_restored = llama_moe_cache_get_state(ctx);
    const size_t size_restored  = llama_moe_cache_size(ctx);
    const double t_restored = decode_tokens(ctx, 8, n_vocab, next_token, pos);

    printf("moe cache %d MiB\n", cache_mib);
    printf("  state after release : %s (%zu bytes held)\n", state_str(state_released), size_released);
    printf("  state after restore : %s (%zu bytes held)\n", state_str(state_restored), size_restored);
    printf("  decode with the cache      %6.2f t/s\n", t_cached);
    printf("  release reported           %s\n", released ? "true" : "false");
    printf("  decode on the host experts %6.2f t/s\n", t_host);
    printf("  restore reported           %s\n", restored ? "true" : "false");
    printf("  decode with the cache back %6.2f t/s\n", t_restored);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return released && restored ? 0 : 2;
}
