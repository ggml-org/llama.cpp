#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

// DeepSeek-V4 DSpark backbone: stages are full DSV4 blocks, uniform sliding window (the draft KV ring)
// ernie_stage: ERNIE 5.5 stages score experts with sigmoid and normalize the probs themselves
void llama_model_dflash::load_hparams_dsv4(llama_model_loader & ml, bool ernie_stage) {
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,             hparams.n_swa);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                  hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,                 hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,                  hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                   hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,              hparams.swiglu_clamp_exp, hparams.n_layer_all);
    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,       hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
        hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
    }
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
    ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS,            hparams.dsv4_compress_ratios, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINGLE_PASS,         hparams.dsv4_hc_single_pass, false);

    GGML_ASSERT(hparams.dsv4_o_group_count > 0); // avoid div by zero

    if (!ernie_stage && hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        throw std::runtime_error("DSpark DSV4 draft expects sqrtsoftplus MoE scoring");
    }
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.dsv4_compress_ratios[il] != 0) {
            throw std::runtime_error("DSpark DSV4 draft expects uncompressed attention on all stages");
        }
    }

    GGML_ASSERT(hparams.n_swa > 0);
    if (hparams.dsv4_hc_single_pass) {
        // DeepSeek-V4.1 DSpark: block queries see the main-KV ring plus the block via the mask row of the
        // first query, so that row's SWA window must reach window_size positions before the anchor
        hparams.n_swa += 1;
    }
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        hparams.is_swa_impl[il] = true;
    }
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
}

// Mistral Large 4 DSpark: dense MLA stages, one sliding window, plain YaRN
void llama_model_dflash::load_hparams_mistral_large4(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,  hparams.rope_yarn_log_mul, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,   hparams.n_swa);

    if (hparams.n_swa == 0) {
        throw std::runtime_error("DSpark Mistral Large 4 draft expects a sliding window");
    }
    if (hparams.n_embd_head_k_full != hparams.n_lora_kv + hparams.n_rot()) {
        throw std::runtime_error("DSpark Mistral Large 4 draft expects key_length == kv_lora_rank + rope dim");
    }

    // same as DSV4.1 DSpark: block uses the window of the anchor
    hparams.n_swa += 1;
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        hparams.is_swa_impl[il] = true;
    }
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
}

// DSpark = DFlash + a semi-autoregressive Markov head and Confidence head
void llama_model_dflash::load_tensors_dspark(int64_t n_vocab_draft) {
    LLAMA_LOAD_LOCALS;

    const int64_t dspark_markov_rank = ml->get_tensor_meta("markov_w1.weight")->ne[0];

    dspark_markov_w1   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { dspark_markov_rank, n_vocab }, 0);
    dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_vocab_draft }, 0);
    dspark_markov_w2_b = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "bias"),   { n_vocab_draft }, TENSOR_NOT_REQUIRED);

    dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"), { n_embd + dspark_markov_rank, 1 }, TENSOR_NOT_REQUIRED);
    dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

    // f_rnn: the rnn head also reads a mix of the target features of the last committed token
    const int64_t n_joint = (hparams.dspark_f_rnn ? 2*n_embd : n_embd) + 2*dspark_markov_rank;

    dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), { n_joint, 3*dspark_markov_rank }, TENSOR_NOT_REQUIRED);
    dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   { 3*dspark_markov_rank }, dspark_joint_proj ? 0 : TENSOR_NOT_REQUIRED);

    if (hparams.dspark_f_rnn) {
        dspark_markov_ctx_mix  = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX,  "weight"), { (int64_t) target_layer_ids.size() }, 0);
        dspark_markov_ctx_norm = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight"), { n_embd }, 0);
    }

    // the ML4 backbone loads its own mask_embd
    if (backbone == BACKBONE_BASE) {
        dspark_mask_embd = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"), { n_embd, hparams.dflash_block_size - 1 }, TENSOR_NOT_REQUIRED);
    }

    LLAMA_LOG_INFO("%s: DFlash with DSpark markov head (rank = %lld)\n", __func__, (long long) dspark_markov_rank);
}

void llama_model_dflash::load_tensors_layers_dsv4() {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_embd_head     = hparams.n_embd_head_k();
    const int64_t o_groups        = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult         = hparams.dsv4_hc_mult;
    const int64_t hc_dim          = hc_mult * n_embd;
    const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;

    const bool      stage_ernie   = dflash_stage_variant == "ernie5_5";
    const int64_t   n_embd_lat    = hparams.n_expert_latent;

    // single-pass mHC: collapse with the last FFN pre-mix, no hc_head; ERNIE stages always collapse with hc_head
    if (!hparams.dsv4_hc_single_pass || stage_ernie) {
        hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc_dim, hc_mult}, 0);
        hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc_mult}, 0);
        hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

        if (stage_ernie) {
            layer.attn_vha  = create_tensor(tn(LLM_TENSOR_ATTN_VHA,      "weight", i), {n_head, n_head}, 0);
            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE,     "weight", i), {q_lora_rank, o_groups * o_lora_rank}, 0);
        }

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

        if (stage_ernie) {
            // two routers stacked into [n_embd, 2*n_expert], latent MoE through routed down/up
            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, 2 * n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            layer.ffn_exp_scale   = create_tensor(tn(LLM_TENSOR_FFN_EXP_SCALE,   "weight", i), {n_expert}, 0);

            layer.ffn_routed_down = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_DOWN, "weight", i), {n_embd,     n_embd_lat}, 0);
            layer.ffn_routed_up   = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_UP,   "weight", i), {n_embd_lat, n_embd     }, 0);
            layer.ffn_routed_norm = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM, "weight", i), {n_embd_lat}, 0);

            layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd_lat, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd_lat, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd_lat, n_ff_exp, n_expert}, 0);
        } else {
            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
        }

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
    }
}

void llama_model_dflash::load_tensors_layers_mistral_large4() {
    LLAMA_LOAD_LOCALS;

    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_nope  = n_embd_head_k_mla - n_rot;

    dspark_mask_embd = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"), { n_embd, hparams.dflash_block_size - 1 }, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, 0);
        layer.wq             = create_tensor(tn(LLM_TENSOR_ATTN_Q,         "weight", i), { n_embd, n_head * n_embd_head_k_mla }, 0);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), { n_embd, kv_lora_rank + n_rot }, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { kv_lora_rank }, 0);
        layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), { n_embd_head_nope, kv_lora_rank, n_head }, 0);
        layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), { kv_lora_rank, n_embd_head_v_mla, n_head }, 0);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), { n_head * n_embd_head_v_mla, n_embd }, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
    }
}

// DSpark block [anchor, mask_1, ..., mask_k] per sequence: slot k > 0 uses mask row k - 1, the anchor uses its (normed) token embedding
ggml_tensor * llama_model_dflash::build_dspark_inp_block(const llm_graph_context & g, const llama_model & model, ggml_tensor * inp_tokens) {
    ggml_context * ctx0 = g.ctx0;

    const int64_t n_embd   = g.n_embd;
    const int64_t n_tokens = g.n_tokens;

    ggml_tensor * tok_embd = get_tok_embd(g, model);

    const int64_t n_blocks     = g.ubatch.n_seqs_unq;
    const int64_t block_drafts = n_blocks > 0 ? n_tokens / n_blocks : 0;

    if (block_drafts == 0 || n_tokens % n_blocks != 0 || block_drafts > (int64_t) g.hparams.dflash_block_size) {
        // not a draft block (e.g. graph reserve)
        return ggml_get_rows(ctx0, tok_embd, inp_tokens);
    }

    // look up the whole block and view the anchor rows
    ggml_tensor * embd = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    ggml_tensor * cur  = ggml_view_3d(ctx0, embd, n_embd, 1, n_blocks, embd->nb[1], (size_t) block_drafts * embd->nb[1], 0);
    if (model.tok_norm) {
        cur = g.build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    if (block_drafts > 1) {
        ggml_tensor * masks = ggml_view_3d(ctx0, model.dspark_mask_embd, n_embd, block_drafts - 1, 1,
                model.dspark_mask_embd->nb[1], model.dspark_mask_embd->nb[2], 0);
        masks = ggml_repeat_4d(ctx0, ggml_cast(ctx0, masks, GGML_TYPE_F32), n_embd, block_drafts - 1, n_blocks, 1);
        cur = ggml_concat(ctx0, cur, masks, 1);
    }

    return ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
}

// ERNIE multimax calibration, shared by the graph tail and the in-chain argmax.
// l + t0*relu(r0 - l) + t1*relu(l - r1) + t2*relu(r2 - l)^2 + t3*relu(l - r3)^2
// input is clamped to keep the squared terms finite in f32, masked rows (-inf) are restored after
static ggml_tensor * dspark_multimax(ggml_context * ctx0, ggml_tensor * logits, const std::array<float, 8> & mm) {
    const float * r = mm.data();
    const float * t = mm.data() + 4;

    ggml_tensor * x      = ggml_clamp(ctx0, logits, -1e18f, 1e18f);
    ggml_tensor * below0 = ggml_relu(ctx0, ggml_scale_bias(ctx0, x, -1.0f,  r[0]));
    ggml_tensor * above1 = ggml_relu(ctx0, ggml_scale_bias(ctx0, x,  1.0f, -r[1]));
    ggml_tensor * below2 = ggml_relu(ctx0, ggml_scale_bias(ctx0, x, -1.0f,  r[2]));
    ggml_tensor * above3 = ggml_relu(ctx0, ggml_scale_bias(ctx0, x,  1.0f, -r[3]));

    ggml_tensor * out = x;
    out = ggml_add(ctx0, out, ggml_scale(ctx0, below0, t[0]));
    out = ggml_add(ctx0, out, ggml_scale(ctx0, above1, t[1]));
    out = ggml_add(ctx0, out, ggml_scale(ctx0, ggml_sqr(ctx0, below2), t[2]));
    out = ggml_add(ctx0, out, ggml_scale(ctx0, ggml_sqr(ctx0, above3), t[3]));

    // nonzero only where the input was clamped, i.e. masked rows: restores -inf/+inf
    ggml_tensor * mask = ggml_scale(ctx0, ggml_sub(ctx0, x, logits), -1.0f);
    return ggml_add(ctx0, out, mask);
}

// DSpark (DFlash + Markov & Confidence head): Markov bias on the draft logits, chained per block position
// rnn_state: [n_embd, n_tokens] per-token state of the Inkling2 rnn head (see llama_batch_ext_select_n_embd_state)
//   anchor row: f_rnn, an extra rnn input; draft row i: [uniform | 1/temp | 0...] of its draw
//   each step draws its token at 1/temp (0: argmax) and packs [token, k, ids, probs] into h_nextn
// softcap_after_bias: softcap(base + bias) instead of leaving the logits uncapped
// multimax: ERNIE calibration applied to the chain logits before each greedy argmax
static void build_dspark_markov_head(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden = nullptr,
        ggml_tensor * rnn_state = nullptr, bool softcap_after_bias = false, const std::array<float, 8> * multimax = nullptr) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && "DSpark markov weights not loaded");

    // confidence head is optional
    const bool has_conf = model.dspark_conf_proj != nullptr;

    // rnn head: gated state carried across block positions
    const bool is_rnn = model.dspark_joint_proj != nullptr;
    GGML_ASSERT(!is_rnn || hidden != nullptr);

    ggml_tensor * base = res->t_logits; // [n_vocab, n_tokens]
    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = base->ne[1];

    const int64_t block_size = g.hparams.dflash_block_size;
    GGML_ASSERT(block_size > 0);

    // bonus anchor (SpecForge exports): slot 0 is a bonus token, not a prediction slot
    const auto it_anchor          = model.gguf_kv.find("dflash.sample_from_anchor");
    const bool sample_from_anchor = it_anchor == model.gguf_kv.end() || it_anchor->second == "true";
    const int64_t i_draft_beg    = sample_from_anchor ? 0 : 1;

    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");
    // runtime tokens per block in this ubatch (anchor + drafted positions), bounded by training block_size
    const int64_t block_drafts = n_tok / n_blocks;
    if (block_drafts > block_size) {
        return;
    }

    // anchor (committed last) token of every block: token 0 of each block, i.e. a strided view
    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    const int64_t n_embd = g.hparams.n_embd;

    // n_rows values from offset off of the state at block position i, [n_rows, n_blocks]
    const auto state_rows = [&](int64_t n_rows, int64_t off, int64_t i) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, rnn_state, n_rows, n_blocks, (size_t) block_drafts * rnn_state->nb[1],
                i*rnn_state->nb[1] + off*ggml_element_size(rnn_state)));
    };

    ggml_tensor * f_rnn     = nullptr; // [n_embd, n_blocks]
    ggml_tensor * inv_temp  = nullptr; // [1, n_blocks]
    ggml_tensor * is_greedy = nullptr; // [1, n_blocks], 1 when inv_temp is 0
    if (rnn_state) {
        // the anchor row holds f_rnn, so it cannot be a draft row
        GGML_ASSERT(!has_conf && !sample_from_anchor && rnn_state->ne[0] == n_embd);
        f_rnn = state_rows(n_embd, 0, 0);
        if (block_drafts > i_draft_beg) {
            inv_temp  = state_rows(1, 1, i_draft_beg);
            is_greedy = ggml_scale_bias(ctx0, ggml_step(ctx0, inv_temp), -1.0f, 1.0f);
        }
    }

    // the draws keep the top n_cand candidates, q of the verifier is their distribution
    const int64_t n_cand = std::min<int64_t>(64, n_vocab);
    GGML_ASSERT(!rnn_state || 2 + 2*n_cand <= n_embd);

    // draw the token of block position i from softmax(top_k(col) * inv_temp), like the backend dist sampler
    // returns [n_embd, n_blocks] packed rows [token, n_cand, ids, probs] and sets the next prev
    const auto draw = [&](ggml_tensor * col, int64_t i, ggml_tensor *& next) {
        ggml_tensor * ids   = ggml_top_k(ctx0, col, n_cand); // [n_cand, n_blocks], unordered
        ggml_tensor * vals  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, col, 1, n_vocab, n_blocks), ids), n_cand, n_blocks);

        // the top-k order can change between runs, sort by logit so a seed draws the same tokens
        ggml_tensor * order = ggml_argsort(ctx0, vals, GGML_SORT_ORDER_DESC);
        ids  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids,  1, n_cand, n_blocks), order), n_cand, n_blocks);
        vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, vals, 1, n_cand, n_blocks), order), n_cand, n_blocks);

        ggml_tensor * probs = ggml_soft_max(ctx0, ggml_mul(ctx0, vals, inv_temp));

        // index of the first candidate whose cumulative probability passes the uniform
        ggml_tensor * n_over = ggml_sum_rows(ctx0, ggml_step(ctx0, ggml_sub(ctx0, ggml_cumsum(ctx0, probs), state_rows(1, 0, i))));
        ggml_tensor * idx    = ggml_cast(ctx0, ggml_scale_bias(ctx0, ggml_clamp(ctx0, n_over, 1.0f, (float) n_cand), -1.0f, (float) n_cand), GGML_TYPE_I32);

        ggml_tensor * ids_f  = ggml_cast(ctx0, ids, GGML_TYPE_F32);
        ggml_tensor * drawn  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids_f, 1, n_cand, n_blocks), idx), 1, n_blocks);
        ggml_tensor * argmax = ggml_reshape_2d(ctx0, ggml_cast(ctx0, ggml_argmax(ctx0, col), GGML_TYPE_F32), 1, n_blocks);

        // greedy keeps the exact argmax
        ggml_tensor * tok = ggml_add(ctx0, drawn, ggml_mul(ctx0, is_greedy, ggml_sub(ctx0, argmax, drawn)));
        next = ggml_cast(ctx0, ggml_reshape_1d(ctx0, tok, n_blocks), GGML_TYPE_I32);

        ggml_tensor * k_col = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_blocks), (float) n_cand);
        ggml_tensor * row   = ggml_concat(ctx0, ggml_concat(ctx0, ggml_concat(ctx0, tok, k_col, 0), ids_f, 0), probs, 0);
        return ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
    };

    const float softcap = softcap_after_bias ? g.hparams.f_final_logit_softcapping : 0.0f;

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_conf = nullptr;
    ggml_tensor * cat_draw = nullptr;

    if (!sample_from_anchor) {
        // bonus anchor slot: pass the logits through unbiased, pad the (unread) confidence column
        cat = ggml_cont(ctx0, ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, 0));
        if (has_conf) {
            cat_conf = ggml_sigmoid(ctx0, ggml_view_2d(ctx0, base, 1, n_blocks, base_stride, 0));
        }
        if (rnn_state) {
            cat_draw = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_blocks), 0.0f);
        }
    }

    ggml_tensor * state = nullptr; // [R, n_blocks]

    // TODO: without rnn_state the in-graph chain is greedy (argmax); sampling params affect only the final
    //       token pick, not the Markov conditioning path
    for (int64_t i = i_draft_beg; i < block_drafts; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev); // [R, n_blocks]
        ggml_tensor * markov  = w1_prev;

        if (is_rnn) {
            const int64_t rank = w1_prev->ne[0];
            if (state == nullptr) {
                state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, n_blocks), 0.0f);
            }

            ggml_tensor * hidden_i = ggml_view_2d(ctx0, hidden, hidden->ne[0], n_blocks,
                                                  (size_t) block_drafts * hidden->nb[1], i*hidden->nb[1]);
            ggml_tensor * joint = ggml_concat(ctx0, ggml_concat(ctx0, state, w1_prev, 0), ggml_cont(ctx0, hidden_i), 0);
            if (f_rnn) {
                joint = ggml_concat(ctx0, joint, f_rnn, 0);
            }
            joint = ggml_add(ctx0, g.build_lora_mm(model.dspark_joint_proj, joint), model.dspark_joint_proj_b); // [3R, n_blocks]

            const auto chunk = [&](int64_t k) {
                return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, n_blocks, joint->nb[1], k*rank*ggml_element_size(joint)));
            };
            ggml_tensor * gate = ggml_sigmoid(ctx0, chunk(0));
            ggml_tensor * cand = ggml_tanh(ctx0, chunk(1));

            // state = gate * state + (1 - gate) * cand
            state  = ggml_add(ctx0, cand, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, cand)));
            markov = ggml_tanh(ctx0, chunk(2));
        }

        ggml_tensor * bias = g.build_lora_mm(w2, markov); // [n_vocab_draft, n_blocks]
        if (model.dspark_markov_w2_b) {
            bias = ggml_add(ctx0, bias, model.dspark_markov_w2_b);
        }
        if (model.d2t) {
            // reduced draft vocab: scatter the bias to the target rows (base is -inf on the others)
            const int64_t n_draft_vocab = bias->ne[0];
            ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_blocks), 0.0f);
            bias = ggml_set_rows(ctx0, full,
                    ggml_reshape_3d(ctx0, bias,      1,             n_draft_vocab, n_blocks),
                    ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
            bias = ggml_reshape_2d(ctx0, bias, n_vocab, n_blocks);
        }

        // position i of every block: strided view [n_vocab, n_blocks]
        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);
        if (softcap > 0.0f) {
            col = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, col, 1.0f/softcap)), softcap);
        }

        cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

        if (has_conf) {
            // confidence head input: predicts per-position acceptance
            ggml_tensor * conf_inp   = res->t_embd; // [n_embd, n_tok]
            // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov_w1[prev(i)]] + b)  -- [1, n_blocks]
            ggml_tensor * conf_inp_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                                                    (size_t) block_drafts * conf_inp->nb[1], i*conf_inp->nb[1]);
            ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_inp_i), markov, 0);
            ggml_tensor * conf = g.build_lora_mm(model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) {
                conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
            }
            conf = ggml_sigmoid(ctx0, conf);

            cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf, 1) : conf;
        }

        if (rnn_state) {
            ggml_tensor * packed = draw(col, i, prev);
            cat_draw = cat_draw ? ggml_concat(ctx0, cat_draw, packed, 1) : packed;
        } else if (i + 1 < block_drafts) {
            // official chain samples post-multimax logits (vllm dspark speculator _sample_markov_chain
            // + ERNIE patch_dspark_sample_logits); multimax is not monotone over the full range
            prev = ggml_argmax(ctx0, multimax ? dspark_multimax(ctx0, col, *multimax) : col);
        }
    }

    if (cat_draw) {
        // position-major like cat; restore ubatch block-major order
        ggml_tensor * draws = ggml_reshape_3d(ctx0, cat_draw, n_embd, n_blocks, block_drafts);
        draws = ggml_cont(ctx0, ggml_permute(ctx0, draws, 0, 2, 1, 3));
        res->t_h_nextn = ggml_reshape_2d(ctx0, draws, n_embd, n_tok);
        ggml_build_forward_expand(g.gf, res->t_h_nextn);
    }

    // cat is position-major; restore ubatch block-major order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3)); // [n_vocab, block_drafts, n_blocks]
    out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);

    if (has_conf) {
        ggml_tensor * conf = ggml_reshape_3d(ctx0, cat_conf, 1, n_blocks, block_drafts);
        conf = ggml_cont(ctx0, ggml_permute(ctx0, conf, 0, 2, 1, 3));
        conf = ggml_reshape_2d(ctx0, conf, 1, n_tok);

        // note: broadcast the [1, n_tok] confidences to n_embd-wide rows to be able to reuse `llama_get_embeddings_nextn`
        conf = ggml_repeat(ctx0, conf, res->t_embd);
        res->t_h_nextn = conf;
        ggml_build_forward_expand(g.gf, conf);
    }

    res->t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

llama_model_dflash::graph_dspark::graph_dspark(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    // the Inkling2 rnn head state arrives as the state embedding of the block tokens
    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * rnn_state  = nullptr;
    if (hparams.dspark_f_rnn && ubatch.embd_state) {
        inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_tokens);
        res->t_inp_tokens = inp_tokens;

        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        inp->tokens = inp_tokens;
        inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->h);
        rnn_state = inp->h;
        res->add_input(std::move(inp));
    } else {
        inp_tokens = build_inp_tokens();
    }

    // the whole block shares the mask row of its first query (the anchor)
    if (model.dspark_mask_embd && use_iswa) {
        inp_attn_iswa->self_attn_mask_swa.block_uniform = true;
    }

    ggml_tensor * cur = build_layers(inp_tokens);

    build_logits(cur);

    // bias the draft logits with the Markov head
    if (!hparams.dspark_f_rnn) {
        build_dspark_markov_head(*this, model, inp_tokens);
    } else if (rnn_state) {
        build_dspark_markov_head(*this, model, inp_tokens, cur, rnn_state, true);
    }
}

// DSV4 DSpark decoder, dual-mode by batch type (see graph_base):
//   * embd batch  -> project main_x through each stage's wkv and inject K into the ring cache
//   * token batch -> noise block through 3 full DSV4 stages (hc + MLA + MoE), markov + confidence heads
llama_model_dflash::graph_dsv4::graph_dsv4(const llm_graph_params & params) :
    llama_model_deepseek4::graph(params, no_build{}) {
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // KV cache injection: fused target features from the encoder
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        ggml_tensor * inp_g = build_inject_inp(*this, model);
        cb(inp_g, "inp_g_embeddings", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            // main-track KV: kv_norm(wkv(main_x)) with rope on the trailing dims, same
            // rope parameters as the uncompressed layers in build_attention_impl
            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);

            // the draft has no kv_lora_rank, so get_rope_params yields n_offs 0 and the nope offset
            // stays explicit here
            kv = build_rope(kv, inp_pos, il);
            kv = ggml_rope_set_offset(kv, n_embd_head_nope);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    ggml_tensor * tok_embd = get_tok_embd(*this, model);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc = hparams.dsv4_hc_mult;
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        hc_pre attn_hc = build_hc_pre(inpL,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                il);
        ggml_tensor * cur = attn_hc.cur;
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(inp_attn, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, attn_hc.post, attn_hc.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        hc_pre ffn_hc = build_hc_pre(inpL,
                layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
                il);
        cur = ffn_hc.cur;
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, ffn_hc.comb, il);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    // confidence head input: the reference scores the pre-norm collapsed hidden state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    auto * output = get_lm_head(*this, model);
    cur = build_lora_mm(output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }
}

// DeepSeek-V4.1 DSpark decoder (mtp.0..2), dual-mode by batch type like graph_dsv4:
//   * embd batch  -> writes every stage's kv_norm(wkv(main_proj(target features))) into its window ring
//   * token batch -> [anchor, noise...] block through the stages, single-pass mHC, no per-head q norm
// window of a block = window of its first query, see n_swa

llama_model_dflash::graph_dsv41::graph_dsv41(const llm_graph_params & params) :
    llama_model_deepseek41::graph(params, no_build{}) {
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    GGML_ASSERT(hparams.dsv4_hc_single_pass);

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // the draft has no kv_lora_rank, so get_rope_params yields n_offs 0 and the nope offset
    // stays explicit here
    const auto rope = [&](ggml_tensor * t, int il) {
        t = build_rope(t, inp_pos, il);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    const auto derope = [&](ggml_tensor * t, int il) {
        const llama_rope_params rp = model.get_rope_params(cparams, il);
        t = ggml_rope_ext_back(ctx0, t, inp_pos, rp.factors, rp.n_rot, rp.type, rp.n_ctx_orig,
                rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        ggml_tensor * inp_g = build_inject_inp(*this, model);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv, il);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    ggml_tensor * tok_embd = get_tok_embd(*this, model);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc            = hparams.dsv4_hc_mult;
    const int64_t n_groups      = hparams.dsv4_o_group_count;
    const int64_t n_heads_group = n_head / n_groups;
    const int64_t o_lora_rank   = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim   = n_heads_group*n_embd_head;
    const float   kq_scale      = 1.0f/sqrtf(float(n_embd_head));

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % n_groups == 0);

    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // the whole block shares the mask row of its first query (the anchor)
    inp_attn->self_attn_mask_swa.block_uniform = true;

    ggml_tensor * pre_prev = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        const hc_mixes attn_mix = build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);

        ggml_tensor * cur;
        if (pre_prev == nullptr) {
            // identity pre-mix of the first stage: copy 0
            cur = ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_tokens, inpL->nb[2], 0));
        } else {
            cur = build_hc_pre(inpL, pre_prev, il);
        }
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // non-causal draft context: block queries see the main-KV ring plus every block key
        {
            ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
            qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(qr, "qr_norm", il);

            ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, n_tokens);
            q = rope(q, il);
            cb(q, "q", il);

            ggml_tensor * kv = build_lora_mm(layer.wkv, cur);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv, il);
            cb(kv, "kv", il);

            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr,
                    q, kv, kv,
                    nullptr, layer.attn_sinks, nullptr,
                    kq_scale, il);
            cb(out, "attn_raw", il);

            out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, n_tokens);
            out = derope(out, il);
            cb(out, "attn_derope", il);

            out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, n_tokens);
            out = ggml_permute(ctx0, out, 0, 2, 1, 3);
            ggml_tensor * oa = build_lora_mm(layer.wo_a, out);
            cb(oa, "attn_wo_a", il);
            oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
            oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, n_tokens);

            cur = build_lora_mm(layer.wo_b, oa);
            cb(cur, "attn_out", il);
        }

        inpL = build_hc_post(cur, residual, attn_mix.post, attn_mix.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const hc_mixes ffn_mix = build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        pre_prev = ffn_mix.pre;

        cur = build_hc_pre(inpL, attn_mix.pre, il);
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_mix.post, ffn_mix.comb, il);

        ggml_tensor * l_out = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        cb(l_out, "l_out", il);
        ggml_build_forward_expand(gf, l_out);
    }

    // no hc_head: collapse with the last FFN's pre-mix
    ggml_tensor * cur = build_hc_pre(inpL, pre_prev, -1);
    cb(cur, "hc_out", -1);

    // confidence head takes the un-normed collapsed state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    auto * output = get_lm_head(*this, model);
    cur = build_lora_mm(output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }
}

// copied from the ERNIE 5.5 trunk graph, see the note in models.h
llama_model_deepseek4::graph::hc_pre llama_model_dflash::graph_dspark_ernie::build_hc_pre_ernie(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    const int64_t hc_dim = hparams.dsv4_hc_mult*n_embd;
    const int64_t nt     = x->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc_dim, nt);

    // 1 / (sqrt(mean(x^2)) + eps), not rsqrt(mean(x^2) + eps)
    ggml_tensor * rms = ggml_sum_rows(ctx0, ggml_sqr(ctx0, flat));
    rms = ggml_sqrt(ctx0, ggml_scale(ctx0, rms, 1.0f/hc_dim));
    rms = ggml_scale_bias(ctx0, rms, 1.0f, norm_rms_eps);

    ggml_tensor * mixes = ggml_mul_mat(ctx0, hc_fn, flat);
    mixes = ggml_div(ctx0, mixes, rms);
    cb(mixes, "hc_mixes", il);

    const hc_mixes m = build_hc_split_mixes(mixes, hc_scale, hc_base, il);

    return { build_hc_pre(x, m.pre, il), m.post, m.comb };
}

ggml_tensor * llama_model_dflash::graph_dspark_ernie::build_latent_moe(ggml_tensor * cur, int il) const {
    const auto & layer = model.layers[il];

    const int64_t nt = cur->ne[1];

    // split-feature routing: sigmoid(router 0) + sigmoid(router 1)
    ggml_tensor * gate_inp = layer.ffn_gate_inp;
    ggml_tensor * router0 = ggml_view_2d(ctx0, gate_inp, n_embd, n_expert, gate_inp->nb[1], 0);
    ggml_tensor * router1 = ggml_view_2d(ctx0, gate_inp, n_embd, n_expert, gate_inp->nb[1], n_expert*gate_inp->nb[1]);

    ggml_tensor * probs = ggml_add(ctx0,
            ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, router0, cur)),
            ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, router1, cur)));
    cb(probs, "ffn_moe_probs_split", il);

    // the bias-corrected scores pick the experts, the plain scores weight them
    ggml_tensor * selected = ggml_argsort_top_k(ctx0, ggml_add(ctx0, probs, layer.ffn_exp_probs_b), n_expert_used);
    cb(selected, "ffn_moe_topk_ernie", il);

    // renormalize over the selection and apply the per-expert scale on the dense scores, so build_moe_ffn's
    // gather yields the final weights
    ggml_tensor * w_sel = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_expert, nt), selected);
    ggml_tensor * w_sum = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, w_sel, n_expert_used, nt));
    w_sum = ggml_clamp(ctx0, w_sum, 1e-20f, INFINITY);

    probs = ggml_div(ctx0, ggml_mul(ctx0, probs, layer.ffn_exp_scale), w_sum);
    cb(probs, "ffn_moe_probs_final", il);

    ggml_tensor * routed = build_lora_mm(layer.ffn_routed_down, cur);
    cb(routed, "ffn_routed_down", il);

    ggml_tensor * moe_out = build_moe_ffn(routed,
            nullptr,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SITU, false, 1.0f,
            LLAMA_EXPERT_GATING_FUNC_TYPE_NONE,
            il,
            probs,
            nullptr,
            selected);
    cb(moe_out, "ffn_moe_out", il);

    moe_out = build_norm(moe_out, layer.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    moe_out = build_lora_mm(layer.ffn_routed_up, moe_out);
    cb(moe_out, "ffn_routed_up", il);

    ggml_tensor * shexp = build_ffn(cur,
            layer.ffn_up_shexp,   nullptr,
            layer.ffn_gate_shexp, nullptr,
            layer.ffn_down_shexp, nullptr,
            nullptr, LLM_FFN_SITU, LLM_FFN_PAR, il);
    cb(shexp, "ffn_shexp", il);

    return ggml_add(ctx0, moe_out, shexp);
}

ggml_tensor * llama_model_dflash::graph_dspark_ernie::build_multimax(ggml_tensor * logits) const {
    return dspark_multimax(ctx0, logits, hparams.ernie_multimax);
}

// ERNIE 5.5 DSpark, dual-mode like graph_dsv41 but the stages are full ERNIE blocks:
// - embd batch: same target-feature injection into the sliding-window ring
// - token batch: VHA head mix, gated wo, latent MoE, hc_head collapse, MultiMax over the shared head
llama_model_dflash::graph_dspark_ernie::graph_dspark_ernie(const llm_graph_params & params) :
    llama_model_deepseek41::graph(params, no_build{}) {
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    GGML_ASSERT(hparams.dsv4_hc_single_pass);

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // the draft has no kv_lora_rank, so get_rope_params yields n_offs 0 and the nope offset
    // stays explicit here
    const auto rope = [&](ggml_tensor * t, int il) {
        t = build_rope(t, inp_pos, il);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    const auto derope = [&](ggml_tensor * t, int il) {
        const llama_rope_params rp = model.get_rope_params(cparams, il);
        t = ggml_rope_ext_back(ctx0, t, inp_pos, rp.factors, rp.n_rot, rp.type, rp.n_ctx_orig,
                rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        ggml_tensor * inp_g = build_inject_inp(*this, model);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv, il);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    ggml_tensor * tok_embd = get_tok_embd(*this, model);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc            = hparams.dsv4_hc_mult;
    const int64_t n_groups      = hparams.dsv4_o_group_count;
    const int64_t n_heads_group = n_head / n_groups;
    const int64_t o_lora_rank   = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim   = n_heads_group*n_embd_head;
    const float   kq_scale      = 1.0f/sqrtf(float(n_embd_head));

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % n_groups == 0);

    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // the whole block shares the mask row of its first query (the anchor)
    inp_attn->self_attn_mask_swa.block_uniform = true;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        const hc_pre attn_hc = build_hc_pre_ernie(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
        cb(attn_hc.cur, "hc_attn_pre", il);

        ggml_tensor * cur = build_norm(attn_hc.cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // non-causal draft context: block queries see the main-KV ring plus every block key
        {
            ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
            qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(qr, "qr_norm", il);

            ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, n_tokens);
            // official: weightless per-head RMSNorm before rope (vllm fused qnorm_rope kernel, mlx rms_norm(q, None))
            q = ggml_rms_norm(ctx0, q, hparams.f_norm_rms_eps);
            cb(q, "q_norm", il);
            q = rope(q, il);
            cb(q, "q", il);

            ggml_tensor * kv = build_lora_mm(layer.wkv, cur);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv, il);
            cb(kv, "kv", il);

            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr,
                    q, kv, kv,
                    nullptr, layer.attn_sinks, nullptr,
                    kq_scale, il);
            cb(out, "attn_raw", il);

            out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, n_tokens);
            out = derope(out, il);
            if (layer.attn_vha) {
                out = build_head_mix(out, layer.attn_vha, il);
            }
            cb(out, "attn_derope", il);

            out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, n_tokens);
            out = ggml_permute(ctx0, out, 0, 2, 1, 3);
            ggml_tensor * oa = build_lora_mm(layer.wo_a, out);
            cb(oa, "attn_wo_a", il);
            oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
            oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, n_tokens);
            if (layer.wqkv_gate) {
                oa = ggml_mul(ctx0, oa, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, qr)));
                cb(oa, "attn_gate", il);
            }

            cur = build_lora_mm(layer.wo_b, oa);
            cb(cur, "attn_out", il);
        }

        inpL = build_hc_post(cur, residual, attn_hc.post, attn_hc.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const hc_pre ffn_hc = build_hc_pre_ernie(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        cb(ffn_hc.cur, "hc_ffn_pre", il);

        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_latent_moe(cur, il);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, ffn_hc.comb, il);

        ggml_tensor * l_out = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        cb(l_out, "l_out", il);
        ggml_build_forward_expand(gf, l_out);
    }

    // collapse the streams with the head mix, then the shared head norm
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, hc, n_tokens);

    ggml_tensor * cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(get_lm_head(*this, model), cur);

    // official draft order: lm_head -> markov bias -> multimax (vllm_dspark.py:266-273).
    // the markov chain conditions on pre-multimax logits + markov bias, sampling sees post-multimax
    res->t_logits = cur;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens, nullptr, nullptr, false, &hparams.ernie_multimax);
    }

    // multimax last, with masked_fill_ semantics: -inf stays -inf (handled inside dspark_multimax)
    cur = build_multimax(res->t_logits);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// Mistral Large 4 DSpark, dual-mode like graph_dsv41:
// - embd batch: write latent K of target_norm(fc(features)) to the cache, no attn norm
// - token batch: decode [anchor, mask_1, ...] block, non-causal
llama_model_dflash::graph_mistral_large4::graph_mistral_large4(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_nope  = n_embd_head_k_mla - n_rot;

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head_k_mla));

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // no LeRoPE in the draft
    const auto rope = [&](ggml_tensor * t, int il) {
        return build_rope(t, inp_pos, il);
    };

    const auto build_kv = [&](ggml_tensor * x, int il) -> std::pair<ggml_tensor *, ggml_tensor *> {
        const auto & layer = model.layers[il];

        ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, x);
        cb(kv_cmpr_pe, "kv_cmpr_pe", il);

        ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot), 0);
        kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
        kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
        cb(kv_cmpr, "kv_cmpr", il);

        ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
        k_pe = rope(k_pe, il);
        cb(k_pe, "k_pe", il);

        return { ggml_concat(ctx0, kv_cmpr, k_pe, 0), kv_cmpr };
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        ggml_tensor * inp_g = build_inject_inp(*this, model);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            ggml_tensor * kv = build_kv(inp_g, il).first;
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    res->add_input(std::move(inp));

    ggml_tensor * inpL = build_dspark_inp_block(*this, model, inp_tokens);
    cb(inpL, "inp_noise_embd", -1);

    // the whole block shares the mask row of its first query (the anchor)
    inp_attn->self_attn_mask_swa.block_uniform = true;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            ggml_tensor * q = build_lora_mm(layer.wq, cur);
            cb(q, "q", il);

            // {n_embd_head_nope, n_tokens, n_head}
            ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_nope, n_head, n_tokens,
                    ggml_row_size(q->type, n_embd_head_k_mla),
                    ggml_row_size(q->type, n_embd_head_k_mla) * n_head, 0);
            q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);

            // {kv_lora_rank, n_head, n_tokens}
            ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
            q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
            cb(q_nope_absorbed, "q_nope_absorbed", il);

            ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot, n_head, n_tokens,
                    ggml_row_size(q->type, n_embd_head_k_mla),
                    ggml_row_size(q->type, n_embd_head_k_mla) * n_head,
                    ggml_row_size(q->type, n_embd_head_nope));
            q_pe = rope(q_pe, il);
            cb(q_pe, "q_pe", il);

            ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
            cb(Qcur, "Qcur", il);

            auto [Kcur, Vcur] = build_kv(cur, il);
            cb(Kcur, "Kcur", il);

            // apply wv_b after attn, so the K rotation is already undone
            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur,
                    nullptr, nullptr, nullptr,
                    kq_scale, il);
            cb(out, "attn_latent", il);

            // {kv_lora_rank, n_tokens, n_head} -> {n_embd_head_v_mla, n_tokens, n_head}
            out = ggml_reshape_3d(ctx0, out, kv_lora_rank, n_head, n_tokens);
            out = build_lora_mm(layer.wv_b, ggml_permute(ctx0, out, 0, 2, 1, 3));
            out = ggml_cont_2d(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3), n_embd_head_v_mla*n_head, n_tokens);

            cur = build_lora_mm(layer.wo, out);
            cb(cur, "attn_out", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        inpL = ggml_add(ctx0, cur, ffn_inp);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    auto * output = get_lm_head(*this, model);
    ggml_tensor * logits = build_lora_mm(output, cur);

    // softcap does not apply to the markov bias
    if (hparams.f_final_logit_softcapping) {
        logits = ggml_scale(ctx0, logits, 1.0f / hparams.f_final_logit_softcapping);
        logits = ggml_tanh(ctx0, logits);
        logits = ggml_scale(ctx0, logits, hparams.f_final_logit_softcapping);
    }
    cb(logits, "result_output", -1);
    res->t_logits = logits;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens, cur);
    }
}
