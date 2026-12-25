#pragma once

#include <cstdint>
#include "ggml.h"
#include "ggml-backend.h"
#include "../llama-hparams.h"
#include "../llama-model.h"
#include "lfm3-kkk-config.h"

namespace lfm3_kkk {

struct PreparedKkkStep {
    bool          enabled    = false;
    bool          has_bcn    = false;
    ggml_tensor * out_hb     = nullptr; // [D, H_q, T]
    ggml_tensor * out_oc     = nullptr; // [D, H_q, T]
    ggml_tensor * q_nope_raw = nullptr; // [D, H_q, T]
    ggml_tensor * k_nope_raw = nullptr; // [D, H_kv, T]
    ggml_tensor * rope_freqs = nullptr;
    int           n_rot      = 64;
    int           rope_type  = 2;
    int           n_ctx_orig = 262144;
    float         freq_base  = 1000000.0f;
    float         freq_scale = 1.0f;
};

void init_vocab_router(const llama_vocab * vocab);

void register_layer_weights(
        int           il,
        ggml_tensor * w_compress,
        ggml_tensor * w_ocean_gate,
        ggml_tensor * w_harbor_gate,
        int64_t       n_embd_head,
        int64_t       n_head_il,
        int64_t       n_head_kv);

void free_all_layers();

// 1. Update and read Harbor/Ocean + prepare static Beacon buffer
PreparedKkkStep prepare_kkk_memory(
        ggml_context *        ctx0,
        ggml_cgraph  *        gf,
        const llama_hparams & hparams,
        const llama_layer   & layer,
        ggml_tensor *         q_nope_raw,
        ggml_tensor *         k_nope_raw,
        ggml_tensor *         v_cur,
        int64_t               n_tokens,
        int                   il,
        const llama_token *   ubatch_token,
        int64_t               ubatch_n_tokens,
        const llama_pos *     ubatch_pos);

// 2. Merge [Fairway (native build_attn)] + [Beacons (FlashAttention over static buffer)] + [Harbor + Ocean]
ggml_tensor * fuse_kkk_streams(
        ggml_context *          ctx0,
        ggml_tensor *           attn_out_fw,
        ggml_tensor *           q_roped,
        const PreparedKkkStep & prep,
        int64_t                 n_tokens,
        int64_t                 n_embd_head,
        int64_t                 n_head_il,
        int                     il);

} // namespace lfm3_kkk
