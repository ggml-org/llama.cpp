#include "models.h"

void llama_model_aion::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);
    if (n_pattern != hparams.n_layer_all || hparams.n_swa == 0 || hparams.n_swa > INT32_MAX) {
        throw std::runtime_error("Aion requires a positive sliding window and one attention flag per layer");
    }
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
    hparams.swa_type = hparams.is_swa_any() ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE;

    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa);

    type = LLM_TYPE_UNKNOWN;
}

llama_rope_params llama_model_aion::get_rope_params(const llama_cparams & cparams, int il) const {
    auto res = llama_model::get_rope_params(cparams, il);

    if (hparams.is_swa(il)) {
        res.n_ctx_orig  = hparams.n_ctx_train;
        res.ext_factor  = 0.0f;
        res.attn_factor = 1.0f;
        res.beta_fast   = 0.0f;
        res.beta_slow   = 0.0f;
    }

    return res;
}
