#pragma once

#include "llama.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-memory.h"
#include "llama-vocab.h"

#include "ggml-cpp.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_cparams;
struct llama_ubatch;
struct llama_model_loader;
struct llama_model;

// available models
enum llm_type {
    LLM_TYPE_UNKNOWN,
    LLM_TYPE_14M,
    LLM_TYPE_17M,
    LLM_TYPE_22M,
    LLM_TYPE_33M,
    LLM_TYPE_47M,
    LLM_TYPE_60M,
    LLM_TYPE_70M,
    LLM_TYPE_80M,
    LLM_TYPE_109M,
    LLM_TYPE_137M,
    LLM_TYPE_140M,
    LLM_TYPE_149M,
    LLM_TYPE_160M,
    LLM_TYPE_190M,
    LLM_TYPE_220M,
    LLM_TYPE_230M,
    LLM_TYPE_250M,
    LLM_TYPE_256M,
    LLM_TYPE_270M,
    LLM_TYPE_335M,
    LLM_TYPE_350M,
    LLM_TYPE_360M,
    LLM_TYPE_395M,
    LLM_TYPE_410M,
    LLM_TYPE_450M,
    LLM_TYPE_475M,
    LLM_TYPE_558M,
    LLM_TYPE_700M,
    LLM_TYPE_770M,
    LLM_TYPE_780M,
    LLM_TYPE_950M,
    LLM_TYPE_0_3B,
    LLM_TYPE_0_5B,
    LLM_TYPE_0_6B,
    LLM_TYPE_0_8B,
    LLM_TYPE_1B,
    LLM_TYPE_1_2B,
    LLM_TYPE_1_3B,
    LLM_TYPE_1_4B,
    LLM_TYPE_1_5B,
    LLM_TYPE_1_6B,
    LLM_TYPE_1_7B,
    LLM_TYPE_1_8B,
    LLM_TYPE_2B,
    LLM_TYPE_2_6B,
    LLM_TYPE_2_8B,
    LLM_TYPE_2_9B,
    LLM_TYPE_3B,
    LLM_TYPE_4B,
    LLM_TYPE_6B,
    LLM_TYPE_6_9B,
    LLM_TYPE_7B,
    LLM_TYPE_8B,
    LLM_TYPE_9B,
    LLM_TYPE_10B,
    LLM_TYPE_11B,
    LLM_TYPE_12B,
    LLM_TYPE_13B,
    LLM_TYPE_14B,
    LLM_TYPE_15B,
    LLM_TYPE_16B,
    LLM_TYPE_20B,
    LLM_TYPE_26B,
    LLM_TYPE_27B,
    LLM_TYPE_30B,
    LLM_TYPE_31B,
    LLM_TYPE_32B,
    LLM_TYPE_34B,
    LLM_TYPE_35B,
    LLM_TYPE_36B,
    LLM_TYPE_40B,
    LLM_TYPE_65B,
    LLM_TYPE_70B,
    LLM_TYPE_120B,
    LLM_TYPE_142B,
    LLM_TYPE_236B,
    LLM_TYPE_290B,
    LLM_TYPE_314B,
    LLM_TYPE_405B,
    LLM_TYPE_456B,
    LLM_TYPE_671B,
    LLM_TYPE_SMALL,
    LLM_TYPE_MEDIUM,
    LLM_TYPE_LARGE,
    LLM_TYPE_XL,
    LLM_TYPE_A1_7B,
    LLM_TYPE_A2_7B,
    LLM_TYPE_8x7B,
    LLM_TYPE_8x22B,
    LLM_TYPE_16x12B,
    LLM_TYPE_16x3_8B,
    LLM_TYPE_10B_128x3_66B,
    LLM_TYPE_57B_A14B,
    LLM_TYPE_816B_A42B,
    LLM_TYPE_78B_A3_5B,  // Kolibri1
    LLM_TYPE_17B_16E, // llama4 Scout
    LLM_TYPE_17B_128E, // llama4 Maverick
    LLM_TYPE_A13B,
    LLM_TYPE_1B_A400M, // Granite3 MoE
    LLM_TYPE_3B_A800M, // Granite3 MoE
    LLM_TYPE_7B_A1B,
    LLM_TYPE_8B_A1B, // lfm2moe
    LLM_TYPE_7_9B_A1_3B, // Ling-3.0-tiny
    LLM_TYPE_12B_A2_5B,
    LLM_TYPE_16B_A1B,
    LLM_TYPE_21B_A3B, // Ernie MoE small
    LLM_TYPE_24B_A2B, // lfm2moe
    LLM_TYPE_26B_A4B, // Gemma4
    LLM_TYPE_29B_A4B, // Raon-1 mini
    LLM_TYPE_30B_A3B,
    LLM_TYPE_31B_A3_5B,
    LLM_TYPE_32B_A9B, // Granite4 Hybrid
    LLM_TYPE_35B_A3B, // Qwen3.5
    LLM_TYPE_48B_A3B, // Kimi Linear
    LLM_TYPE_75B_A9B, // Nemotron 3 Puzzle
    LLM_TYPE_80B_A3B, // Qwen3 Next
    LLM_TYPE_A3B,     // Qwen3.8 Flash Next
    LLM_TYPE_100B_A6B,
    LLM_TYPE_102B_A12B, // Solar-Open
    LLM_TYPE_106B_A12B, // GLM-4.5-Air
    LLM_TYPE_118B_A8B,  // Laguna-S-2
    LLM_TYPE_120B_A12B, // Nemotron 3 Super
    LLM_TYPE_122B_A10B, // Qwen3.5
    LLM_TYPE_124B_A5_1B, // Ling-3.0-flash
    LLM_TYPE_196B_A11B, // Step3.5-Flash
    LLM_TYPE_230B_A10B, // Minimax M2
    LLM_TYPE_428B_A23B, // Minimax M3
    LLM_TYPE_235B_A22B,
    LLM_TYPE_288B_A19B, // dots3-note
    LLM_TYPE_300B_A47B, // Ernie MoE big
    LLM_TYPE_310B_A15B, // /MiMo-V2-Flash
    LLM_TYPE_355B_A32B, // GLM-4.5
    LLM_TYPE_397B_A17B, // Qwen3.5
    LLM_TYPE_685B_A37B, // DeepSeek V3.2
    LLM_TYPE_744B_A40B, // GLM-5
    LLM_TYPE_2_8T_A50B, // Kimi-K3
    LLM_TYPE_320B_A18B, // GLM-5.3-Flash
    LLM_TYPE_E2B,
    LLM_TYPE_E4B,
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type);
std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order);

// Map a GGUF activation-name string to llm_ffn_op_type. Returns `fallback` if
// the string is empty or not recognized.
llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback);

struct llama_layer_posnet {
    // resnet
    struct ggml_tensor * norm1   = nullptr;
    struct ggml_tensor * norm1_b = nullptr;

    struct ggml_tensor * conv1   = nullptr;
    struct ggml_tensor * conv1_b = nullptr;

    struct ggml_tensor * norm2   = nullptr;
    struct ggml_tensor * norm2_b = nullptr;

    struct ggml_tensor * conv2   = nullptr;
    struct ggml_tensor * conv2_b = nullptr;

    // attention
    struct ggml_tensor * attn_norm   = nullptr;
    struct ggml_tensor * attn_norm_b = nullptr;

    struct ggml_tensor * attn_q   = nullptr;
    struct ggml_tensor * attn_q_b = nullptr;

    struct ggml_tensor * attn_k   = nullptr;
    struct ggml_tensor * attn_k_b = nullptr;

    struct ggml_tensor * attn_v   = nullptr;
    struct ggml_tensor * attn_v_b = nullptr;

    struct ggml_tensor * attn_o   = nullptr;
    struct ggml_tensor * attn_o_b = nullptr;

    // normalize
    struct ggml_tensor * norm   = nullptr;
    struct ggml_tensor * norm_b = nullptr;
};

struct llama_layer_convnext {
    struct ggml_tensor * dw   = nullptr;
    struct ggml_tensor * dw_b = nullptr;

    struct ggml_tensor * norm   = nullptr;
    struct ggml_tensor * norm_b = nullptr;

    struct ggml_tensor * pw1   = nullptr;
    struct ggml_tensor * pw1_b = nullptr;

    struct ggml_tensor * pw2   = nullptr;
    struct ggml_tensor * pw2_b = nullptr;

    struct ggml_tensor * gamma = nullptr;
};

struct llama_layer_shortconv {
    struct ggml_tensor * in_proj  = nullptr;
    struct ggml_tensor * conv     = nullptr;
    struct ggml_tensor * out_proj = nullptr;
};

struct llama_layer_zaya1 {
    struct ggml_tensor * cca_conv_grp   = nullptr;
    struct ggml_tensor * cca_conv_grp_b = nullptr;
    struct ggml_tensor * cca_temp       = nullptr;

    struct ggml_tensor * attn_res_hs = nullptr;
    struct ggml_tensor * ffn_res_hs  = nullptr;

    struct ggml_tensor * router_eda     = nullptr;
    struct ggml_tensor * router_norm    = nullptr;
    struct ggml_tensor * router_fc1     = nullptr;
    struct ggml_tensor * router_fc1_b   = nullptr;
    struct ggml_tensor * router_fc2     = nullptr;
    struct ggml_tensor * router_fc2_b   = nullptr;
    struct ggml_tensor * router_out     = nullptr;
};

struct llama_layer_nextn {
    struct ggml_tensor * eh_proj               = nullptr;
    struct ggml_tensor * embed_tokens          = nullptr;
    struct ggml_tensor * enorm                 = nullptr;
    struct ggml_tensor * hnorm                 = nullptr;
    struct ggml_tensor * shared_head_head      = nullptr;
    struct ggml_tensor * shared_head_norm      = nullptr;

    // qwen4exp: the MTP block collapses its hyper-connection streams with its own mixer
    struct ggml_tensor * hc_head_norm          = nullptr;
    struct ggml_tensor * hc_head_down          = nullptr;
    struct ggml_tensor * hc_head_up            = nullptr;
};

struct llama_layer_switch_lora {
    struct ggml_tensor * a_q    = nullptr;
    struct ggml_tensor * b_q    = nullptr;
    struct ggml_tensor * a_k    = nullptr;
    struct ggml_tensor * b_k    = nullptr;
    struct ggml_tensor * a_v    = nullptr;
    struct ggml_tensor * b_v    = nullptr;
    struct ggml_tensor * a_o    = nullptr;
    struct ggml_tensor * b_o    = nullptr;

    struct ggml_tensor * a_gate = nullptr;
    struct ggml_tensor * b_gate = nullptr;
    struct ggml_tensor * a_up   = nullptr;
    struct ggml_tensor * b_up   = nullptr;
    struct ggml_tensor * a_down = nullptr;
    struct ggml_tensor * b_down = nullptr;
};

struct llama_layer {
    // normalization
    struct ggml_tensor * attn_norm       = nullptr;
    struct ggml_tensor * attn_norm_b     = nullptr;
    struct ggml_tensor * attn_norm_2     = nullptr;
    struct ggml_tensor * attn_norm_2_b   = nullptr;
    struct ggml_tensor * attn_q_norm     = nullptr;
    struct ggml_tensor * attn_q_norm_b   = nullptr;
    struct ggml_tensor * attn_k_norm     = nullptr;
    struct ggml_tensor * attn_k_norm_b   = nullptr;
    struct ggml_tensor * attn_out_norm   = nullptr;
    struct ggml_tensor * attn_out_norm_b = nullptr;
    struct ggml_tensor * attn_q_a_norm   = nullptr;
    struct ggml_tensor * attn_kv_a_norm  = nullptr;
    struct ggml_tensor * attn_sub_norm   = nullptr;
    struct ggml_tensor * attn_post_norm  = nullptr;
    struct ggml_tensor * ffn_sub_norm    = nullptr;
    struct ggml_tensor * attn_norm_cross = nullptr;
    struct ggml_tensor * attn_norm_enc   = nullptr;
    struct ggml_tensor * ssm_norm        = nullptr;
    struct ggml_tensor * ssm_dt_norm     = nullptr;
    struct ggml_tensor * ssm_b_norm      = nullptr;
    struct ggml_tensor * ssm_c_norm      = nullptr;

    // attention
    struct ggml_tensor * wq        = nullptr;
    struct ggml_tensor * wk        = nullptr;
    struct ggml_tensor * wv        = nullptr;
    struct ggml_tensor * k_cache_s = nullptr;
    struct ggml_tensor * v_cache_s = nullptr;
    struct ggml_tensor * wo        = nullptr;
    struct ggml_tensor * wqkv      = nullptr;
    struct ggml_tensor * wg        = nullptr;
    struct ggml_tensor * wq_a      = nullptr;
    struct ggml_tensor * wq_b      = nullptr;
    struct ggml_tensor * wkv_a_mqa = nullptr;
    struct ggml_tensor * wkv_b     = nullptr;
    struct ggml_tensor * wkv       = nullptr;
    struct ggml_tensor * wk_b      = nullptr;
    struct ggml_tensor * wv_b      = nullptr;
    struct ggml_tensor * wqkv_b    = nullptr;
    struct ggml_tensor * wo_a      = nullptr;
    struct ggml_tensor * wo_b      = nullptr;
    struct ggml_tensor * wq_cross  = nullptr;
    struct ggml_tensor * wk_cross  = nullptr;
    struct ggml_tensor * wv_cross  = nullptr;
    struct ggml_tensor * wo_cross  = nullptr;
    struct ggml_tensor * wq_enc    = nullptr;
    struct ggml_tensor * wk_enc    = nullptr;
    struct ggml_tensor * wv_enc    = nullptr;
    struct ggml_tensor * wo_enc    = nullptr;
    struct ggml_tensor * wqkv_gate = nullptr;
    struct ggml_tensor * wqkv_gate_b = nullptr;
    // K2 Horizon MoVA
    struct ggml_tensor * attn_v_gate   = nullptr;
    struct ggml_tensor * attn_v_gate_b = nullptr;
    struct ggml_tensor * attn_v_exps   = nullptr;

    // relative position bias
    struct ggml_tensor * attn_rel_b       = nullptr;
    struct ggml_tensor * attn_rel_b_enc   = nullptr;
    struct ggml_tensor * attn_rel_b_cross = nullptr;

    // normalization
    struct ggml_tensor * ffn_norm         = nullptr;
    struct ggml_tensor * ffn_norm_b       = nullptr;
    struct ggml_tensor * ffn_post_norm    = nullptr;
    struct ggml_tensor * ffn_post_norm_1  = nullptr; // gemma4
    struct ggml_tensor * ffn_post_norm_2  = nullptr; // gemma4
    struct ggml_tensor * ffn_pre_norm_2   = nullptr; // gemma4
    struct ggml_tensor * ffn_norm_ada_down = nullptr; // voxtral realtime
    struct ggml_tensor * ffn_norm_ada_up   = nullptr; // voxtral realtime
    struct ggml_tensor * layer_out_norm   = nullptr;
    struct ggml_tensor * layer_out_norm_b = nullptr;
    struct ggml_tensor * ffn_norm_exps    = nullptr;
    struct ggml_tensor * ffn_norm_enc     = nullptr;

    // ff
    struct ggml_tensor * ffn_gate     = nullptr; // w1
    struct ggml_tensor * ffn_down     = nullptr; // w2
    struct ggml_tensor * ffn_up       = nullptr; // w3
    struct ggml_tensor * ffn_gate_enc = nullptr;
    struct ggml_tensor * ffn_down_enc = nullptr;
    struct ggml_tensor * ffn_up_enc   = nullptr;

    // ff MoE
    struct ggml_tensor * ffn_gate_inp      = nullptr;
    struct ggml_tensor * ffn_gate_inp_s    = nullptr; // gemma4
    struct ggml_tensor * ffn_gate_exps     = nullptr;
    struct ggml_tensor * ffn_down_exps     = nullptr;
    struct ggml_tensor * ffn_up_exps       = nullptr;
    struct ggml_tensor * ffn_gate_up_exps  = nullptr;
    struct ggml_tensor * ffn_gate_inp_b    = nullptr;
    struct ggml_tensor * ffn_gate_exps_b   = nullptr;
    struct ggml_tensor * ffn_down_exps_b   = nullptr;
    struct ggml_tensor * ffn_up_exps_b     = nullptr;
    struct ggml_tensor * ffn_gate_up_exps_b = nullptr;

    // ff MoE latent proj
    struct ggml_tensor * ffn_latent_down = nullptr;
    struct ggml_tensor * ffn_latent_up   = nullptr;

    // ff MoE norms around the experts, in latent space
    struct ggml_tensor * ffn_pre_exp_norm  = nullptr;
    struct ggml_tensor * ffn_post_exp_norm = nullptr;

    // ff shared expert output norm
    struct ggml_tensor * ffn_post_shexp_norm = nullptr;

    // norm preserving residual coefficients
    struct ggml_tensor * attn_resid_alpha = nullptr;
    struct ggml_tensor * attn_resid_beta  = nullptr;
    struct ggml_tensor * ffn_resid_alpha  = nullptr;
    struct ggml_tensor * ffn_resid_beta   = nullptr;

    // value residual mix
    struct ggml_tensor * attn_vres_lambda = nullptr;

    // ff shared expert (shexp)
    struct ggml_tensor * ffn_gate_inp_shexp = nullptr;
    struct ggml_tensor * ffn_gate_shexp     = nullptr;
    struct ggml_tensor * ffn_down_shexp     = nullptr;
    struct ggml_tensor * ffn_up_shexp       = nullptr;

    // ff adjugate experts (chexps)
    struct ggml_tensor * ffn_gate_chexps     = nullptr;
    struct ggml_tensor * ffn_down_chexps     = nullptr;
    struct ggml_tensor * ffn_up_chexps       = nullptr;

    // ff bias
    struct ggml_tensor * ffn_gate_b = nullptr;
    struct ggml_tensor * ffn_down_b = nullptr; // b2
    struct ggml_tensor * ffn_up_b   = nullptr; // b3
    struct ggml_tensor * ffn_act    = nullptr;
    struct ggml_tensor * ffn_exp_probs_b = nullptr;
    struct ggml_tensor * ffn_exp_probs_b_vl = nullptr; // deepseek4 vision (bias for image tokens)
    struct ggml_tensor * ffn_gate_tid2eid = nullptr;

    struct ggml_tensor * dflash_attn_conv_base = nullptr;
    struct ggml_tensor * dflash_attn_conv_proj = nullptr;
    struct ggml_tensor * dflash_ffn_conv_base  = nullptr;
    struct ggml_tensor * dflash_ffn_conv_proj  = nullptr;

    // per-layer context K/V from mixed target features (Inkling2 DSpark)
    struct ggml_tensor * dflash_ctx_mix         = nullptr;
    struct ggml_tensor * dflash_ctx_norm        = nullptr;
    struct ggml_tensor * dflash_wk_ctx          = nullptr;
    struct ggml_tensor * dflash_wv_ctx          = nullptr;
    struct ggml_tensor * dflash_attn_k_ctx_norm = nullptr;

    struct ggml_tensor * lilicorr_attn_norm       = nullptr;
    struct ggml_tensor * lilicorr_mlp_norm        = nullptr;
    struct ggml_tensor * lilicorr_attn_in_proj    = nullptr;
    struct ggml_tensor * lilicorr_attn_in_proj_b  = nullptr;
    struct ggml_tensor * lilicorr_attn_out_proj   = nullptr;
    struct ggml_tensor * lilicorr_attn_out_proj_b = nullptr;
    struct ggml_tensor * lilicorr_mlp_0           = nullptr;
    struct ggml_tensor * lilicorr_mlp_0_b         = nullptr;
    struct ggml_tensor * lilicorr_mlp_2           = nullptr;
    struct ggml_tensor * lilicorr_mlp_2_b         = nullptr;

    // mamba proj
    struct ggml_tensor * ssm_in  = nullptr;
    struct ggml_tensor * ssm_x   = nullptr;
    struct ggml_tensor * ssm_dt  = nullptr;
    struct ggml_tensor * ssm_out = nullptr;

    // mamba
    struct ggml_tensor * ssm_conv1d = nullptr;
    struct ggml_tensor * ssm_a      = nullptr;
    struct ggml_tensor * ssm_d      = nullptr;

    // mamba bias
    struct ggml_tensor * ssm_conv1d_b = nullptr;
    struct ggml_tensor * ssm_dt_b     = nullptr;

    // qwen3next
    struct ggml_tensor * ssm_beta_alpha = nullptr;

    // qwen3.5
    struct ggml_tensor * ssm_alpha = nullptr;

    // rwkv
    struct ggml_tensor * time_mix_w1         = nullptr;
    struct ggml_tensor * time_mix_w2         = nullptr;
    struct ggml_tensor * time_mix_lerp_x     = nullptr;
    struct ggml_tensor * time_mix_lerp_w     = nullptr;
    struct ggml_tensor * time_mix_lerp_k     = nullptr;
    struct ggml_tensor * time_mix_lerp_v     = nullptr;
    struct ggml_tensor * time_mix_lerp_r     = nullptr;
    struct ggml_tensor * time_mix_lerp_g     = nullptr;
    struct ggml_tensor * time_mix_lerp_fused = nullptr;

    struct ggml_tensor * time_mix_first        = nullptr;
    struct ggml_tensor * time_mix_decay        = nullptr;
    struct ggml_tensor * time_mix_decay_w1     = nullptr;
    struct ggml_tensor * time_mix_decay_w2     = nullptr;
    struct ggml_tensor * time_mix_key          = nullptr;
    struct ggml_tensor * time_mix_key_b        = nullptr;
    struct ggml_tensor * time_mix_value        = nullptr;
    struct ggml_tensor * time_mix_value_b      = nullptr;
    struct ggml_tensor * time_mix_receptance   = nullptr;
    struct ggml_tensor * time_mix_receptance_b = nullptr;
    struct ggml_tensor * time_mix_gate         = nullptr;

    // rwkv7
    struct ggml_tensor * time_mix_w0         = nullptr;
    struct ggml_tensor * time_mix_a0         = nullptr;
    struct ggml_tensor * time_mix_a1         = nullptr;
    struct ggml_tensor * time_mix_a2         = nullptr;
    struct ggml_tensor * time_mix_v0         = nullptr;
    struct ggml_tensor * time_mix_v1         = nullptr;
    struct ggml_tensor * time_mix_v2         = nullptr;
    struct ggml_tensor * time_mix_g1         = nullptr;
    struct ggml_tensor * time_mix_g2         = nullptr;
    struct ggml_tensor * time_mix_k_k        = nullptr;
    struct ggml_tensor * time_mix_k_a        = nullptr;
    struct ggml_tensor * time_mix_r_k        = nullptr;

    struct ggml_tensor * time_mix_ln     = nullptr;
    struct ggml_tensor * time_mix_ln_b   = nullptr;
    struct ggml_tensor * time_mix_output = nullptr;

    struct ggml_tensor * channel_mix_lerp_k = nullptr;
    struct ggml_tensor * channel_mix_lerp_r = nullptr;

    struct ggml_tensor * channel_mix_key        = nullptr;
    struct ggml_tensor * channel_mix_receptance = nullptr;
    struct ggml_tensor * channel_mix_value      = nullptr;

    // long rope factors
    struct ggml_tensor * rope_long  = nullptr;
    struct ggml_tensor * rope_short = nullptr;
    struct ggml_tensor * rope_freqs = nullptr;

    // altup & laurel
    struct ggml_tensor * per_layer_inp_gate   = nullptr;
    struct ggml_tensor * per_layer_proj       = nullptr;
    struct ggml_tensor * per_layer_post_norm  = nullptr;
    struct ggml_tensor * altup_correct_coef   = nullptr;
    struct ggml_tensor * altup_correct_scale  = nullptr;
    struct ggml_tensor * altup_predict_coef   = nullptr;
    struct ggml_tensor * altup_router         = nullptr;
    struct ggml_tensor * altup_router_norm    = nullptr;
    struct ggml_tensor * laurel_l             = nullptr;
    struct ggml_tensor * laurel_r             = nullptr;
    struct ggml_tensor * laurel_post_norm     = nullptr;

    // openai-moe
    struct ggml_tensor * attn_sinks = nullptr;

    // DeepSeek-V4
    struct ggml_tensor * attn_kv_norm = nullptr;
    struct ggml_tensor * hc_attn_fn   = nullptr;
    struct ggml_tensor * hc_attn_base = nullptr;
    struct ggml_tensor * hc_attn_scale = nullptr;
    struct ggml_tensor * hc_ffn_fn    = nullptr;
    struct ggml_tensor * hc_ffn_base  = nullptr;
    struct ggml_tensor * hc_ffn_scale = nullptr;
    struct ggml_tensor * attn_comp_wkv   = nullptr;
    struct ggml_tensor * attn_comp_wgate = nullptr;
    struct ggml_tensor * attn_comp_ape   = nullptr;
    struct ggml_tensor * attn_comp_norm  = nullptr;
    struct ggml_tensor * indexer_comp_wkv   = nullptr;
    struct ggml_tensor * indexer_comp_wgate = nullptr;
    struct ggml_tensor * indexer_comp_ape   = nullptr;
    struct ggml_tensor * indexer_comp_norm  = nullptr;

    // cogvlm
    struct ggml_tensor * visexp_attn_wqkv = nullptr;
    struct ggml_tensor * visexp_attn_wo   = nullptr;
    struct ggml_tensor * visexp_ffn_gate  = nullptr;
    struct ggml_tensor * visexp_ffn_down  = nullptr;
    struct ggml_tensor * visexp_ffn_up    = nullptr;

    // xIELU activation parameters for Apertus
    struct ggml_tensor * ffn_act_alpha_n = nullptr;
    struct ggml_tensor * ffn_act_alpha_p = nullptr;
    struct ggml_tensor * ffn_act_beta    = nullptr;
    struct ggml_tensor * ffn_act_eps     = nullptr;

    // Kimi Linear KDA (using ssm_ prefix for consistency)
    // Note: ssm_dt_b already exists above (mamba bias), reused for Kimi dt_bias
    struct ggml_tensor * ssm_q_conv = nullptr;
    struct ggml_tensor * ssm_k_conv = nullptr;
    struct ggml_tensor * ssm_v_conv = nullptr;
    struct ggml_tensor * ssm_f_a    = nullptr;
    struct ggml_tensor * ssm_f_b    = nullptr;
    struct ggml_tensor * ssm_beta   = nullptr;
    struct ggml_tensor * ssm_rda    = nullptr;
    struct ggml_tensor * ssm_g_a    = nullptr;
    struct ggml_tensor * ssm_g_b    = nullptr;
    struct ggml_tensor * ssm_o_norm = nullptr;

    // kimi-k3
    struct ggml_tensor * ssm_g           = nullptr; // full-rank KDA gate (replaces ssm_g_a/ssm_g_b)
    struct ggml_tensor * attn_res_score  = nullptr; // fused res_norm*res_proj, pre-attention
    struct ggml_tensor * ffn_res_score   = nullptr; // fused res_norm*res_proj, pre-FFN
    struct ggml_tensor * ffn_routed_down = nullptr; // latent MoE: n_embd -> n_expert_latent
    struct ggml_tensor * ffn_routed_up   = nullptr; // latent MoE: n_expert_latent -> n_embd
    struct ggml_tensor * ffn_routed_norm = nullptr;

    // DSA (deepseek sparse attention)
    struct ggml_tensor * indexer_k_norm   = nullptr;
    struct ggml_tensor * indexer_k_norm_b = nullptr;
    struct ggml_tensor * indexer_proj     = nullptr;
    struct ggml_tensor * indexer_attn_k   = nullptr;
    struct ggml_tensor * indexer_attn_q_b = nullptr; // note: for lora a/b, not bias
    struct ggml_tensor * indexer_q_norm   = nullptr;
    struct ggml_tensor * indexer_q_norm_b = nullptr;

    // SSMax: per-head query scale s * log(pos + 1) + b
    struct ggml_tensor * attn_ssmax_s    = nullptr;
    struct ggml_tensor * attn_ssmax_b    = nullptr;
    struct ggml_tensor * indexer_ssmax_s = nullptr;
    struct ggml_tensor * indexer_ssmax_b = nullptr;

    // glm5-next k-pool indexer
    struct ggml_tensor * indexer_kpool_gate = nullptr;
    struct ggml_tensor * indexer_kpool_ape  = nullptr;
    // hy_v4_flash: what the k-pool pools
    struct ggml_tensor * indexer_kpool_value = nullptr;

    // deepseek41
    struct ggml_tensor * engram_kv   = nullptr;
    struct ggml_tensor * engram_gate = nullptr; // q_weight*k_weight folded
    // hy_v4_flash: engram_kv bias, per-head norm of the looked-up rows, scale and offset of the delta
    struct ggml_tensor * engram_kv_b        = nullptr;
    struct ggml_tensor * engram_lookup_norm = nullptr;
    struct ggml_tensor * engram_pre_gamma   = nullptr;
    struct ggml_tensor * engram_hc_scale    = nullptr;

    // MSA
    struct ggml_tensor * index_q_proj = nullptr;
    struct ggml_tensor * index_k_proj = nullptr;
    struct ggml_tensor * index_q_norm = nullptr;
    struct ggml_tensor * index_k_norm = nullptr;

    struct ggml_tensor * hc_attn_norm   = nullptr;
    struct ggml_tensor * hc_attn_down   = nullptr;
    struct ggml_tensor * hc_attn_up     = nullptr;
    struct ggml_tensor * hc_attn_inject = nullptr;
    struct ggml_tensor * hc_ffn_norm    = nullptr;
    struct ggml_tensor * hc_ffn_down    = nullptr;
    struct ggml_tensor * hc_ffn_up      = nullptr;
    struct ggml_tensor * hc_ffn_inject  = nullptr;
    struct ggml_tensor * hc_attn_down_inject = nullptr; // [hc_attn_down | hc_attn_inject] in one weight
    struct ggml_tensor * hc_ffn_down_inject  = nullptr; // [hc_ffn_down | hc_ffn_inject] in one weight
    struct ggml_tensor * wqkv_z              = nullptr; // [wqkv | wqkv_gate] in one weight
    struct ggml_tensor * ssm_beta_alpha_cat  = nullptr; // [ssm_beta | ssm_alpha] in one weight, unlike the grouped ssm_beta_alpha

    struct ggml_tensor * ple_key        = nullptr;
    struct ggml_tensor * ple_value      = nullptr;
    struct ggml_tensor * ple_norm_key   = nullptr;
    struct ggml_tensor * ple_norm_query = nullptr;
    struct ggml_tensor * ple_norm_conv  = nullptr;
    struct ggml_tensor * ple_conv1d     = nullptr;

    // gemma4 layer output scale, reused for talkie embedding skip scale
    struct ggml_tensor * out_scale = nullptr;

    // metis16 per-pass hyper-connection mixes, attention pass LoRA, expert route embeddings
    struct ggml_tensor * hc_attn_mix         = nullptr;
    struct ggml_tensor * hc_attn_read        = nullptr;
    struct ggml_tensor * hc_attn_write       = nullptr;
    struct ggml_tensor * hc_ffn_mix          = nullptr;
    struct ggml_tensor * hc_ffn_read         = nullptr;
    struct ggml_tensor * hc_ffn_write        = nullptr;
    struct ggml_tensor * attn_pass_lora_down = nullptr;
    struct ggml_tensor * attn_pass_lora_up   = nullptr;
    struct ggml_tensor * attn_pass_gate      = nullptr;
    struct ggml_tensor * ffn_exp_embd        = nullptr;

    // limite
    struct ggml_tensor * attn_ve_gate     = nullptr;
    struct ggml_tensor * attn_xsa_alpha   = nullptr;
    struct ggml_tensor * attn_resid_scale   = nullptr;
    struct ggml_tensor * attn_resid_scale_b = nullptr;
    struct ggml_tensor * ffn_resid_scale    = nullptr;
    struct ggml_tensor * ffn_resid_scale_b  = nullptr;
    struct ggml_tensor * mudd_down        = nullptr;
    struct ggml_tensor * mudd_up          = nullptr;
    struct ggml_tensor * mudd_up_b        = nullptr;

    // inkling2
    struct ggml_tensor * attn_rel         = nullptr;
    struct ggml_tensor * attn_rel_bias    = nullptr;
    struct ggml_tensor * attn_q_clip      = nullptr;
    struct ggml_tensor * attn_rel_clip    = nullptr;
    struct ggml_tensor * attn_sink_proj   = nullptr;
    struct ggml_tensor * attn_q_inp_norm  = nullptr;
    struct ggml_tensor * attn_k_inp_norm  = nullptr;
    struct ggml_tensor * attn_v_inp_norm  = nullptr;
    struct ggml_tensor * attn_k_conv      = nullptr;
    struct ggml_tensor * attn_v_conv      = nullptr;
    struct ggml_tensor * attn_k_conv_proj = nullptr;
    struct ggml_tensor * attn_v_conv_proj = nullptr;
    struct ggml_tensor * attn_post_conv   = nullptr;
    struct ggml_tensor * attn_res_query   = nullptr;
    struct ggml_tensor * ffn_post_conv    = nullptr;
    struct ggml_tensor * ffn_res_query    = nullptr;

    struct llama_layer_posnet posnet;

    struct llama_layer_convnext convnext;

    struct llama_layer_shortconv shortconv;

    struct llama_layer_zaya1 zaya1;

    struct llama_layer_nextn nextn;

    struct llama_layer_switch_lora switch_lora;
};

struct llama_device {
    bool is_meta;

    ggml_backend_dev_t dev;
};

struct llama_meta_device_get_split_state_userdata {
    size_t                     n_devices;
    const struct llama_model * model;
};

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata);

struct llama_prec_policy {
    // the key is the weight tensor `res->src[0]`, stores the recommended accumulation type of the op
    std::unordered_map<const ggml_tensor *, ggml_prec> prec_acc;

    // the key is the weight tensor `res->src[0]`, stores the recommended activation precision type
    std::unordered_map<const ggml_tensor *, ggml_prec> prec_src1;

    bool apply(ggml_tensor * res, const ggml_tensor * w = nullptr) const;

    void set_acc(const ggml_tensor * w, ggml_prec prec) {
        if (w) {
            prec_acc[w] = prec;
        }
    }

    void set_src1(const ggml_tensor * w, ggml_prec prec) {
        if (w) {
            prec_src1[w] = prec;
        }
    }

    ggml_prec get_src1(const ggml_tensor * w) const {
        const auto it = prec_src1.find(w);
        return it != prec_src1.end() ? it->second : GGML_PREC_UNDEFINED;
    }

    void load(llama_model_loader & ml, const llama_model & model);
};

// transform of a folded weight, applied to the matmul input: optional sign flip, then the normalized block Hadamard rotation
struct llama_hadamard_transform {
    ggml_tensor * rot;
    ggml_tensor * signs; // nullptr for identity sign mode

    // if perm_rep > 1, permute the input from tiled head order [hd, nk, rep] to grouped order [hd, rep, nk] before signs and rotation
    int64_t perm_hd  = 0;
    int64_t perm_nk  = 0;
    int64_t perm_rep = 0;

    // ssm_out of a gated delta net gets its value heads in tiled order, but the fold used grouped order
    // record the head geometry for that permutation, return false if it does not match the input width
    bool set_gdn_v_perm(int64_t n_in, int64_t n_v, int64_t n_k) {
        if (n_k <= 0 || n_v <= 0 || n_v % n_k != 0 || n_in % n_v != 0) {
            return false;
        }
        perm_hd  = n_in / n_v;
        perm_nk  = n_k;
        perm_rep = n_v / n_k;
        return true;
    }
};
using llama_hadamard_rotations = std::unordered_map<const ggml_tensor *, llama_hadamard_transform>;

// ".scale" / ".input_scale" tensors of the matmul weights, keyed by weight
struct llama_weight_scales {
    std::unordered_map<const ggml_tensor *, ggml_tensor *> scale;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> input_scale;

    ggml_tensor * get(const ggml_tensor * w) const {
        auto it = scale.find(w);
        if (it == scale.end() && w->view_src) {
            it = scale.find(w->view_src);
            // only per-tensor scales are supported for views of a weight
            GGML_ASSERT(it == scale.end() || ggml_nelements(it->second) == 1);
        }
        return it == scale.end() ? nullptr : it->second;
    }

    ggml_tensor * get_input(const ggml_tensor * w) const {
        auto it = input_scale.find(w);
        if (it == input_scale.end() && w->view_src) {
            it = input_scale.find(w->view_src);
            // only per-tensor scales are supported for views of a weight
            GGML_ASSERT(it == input_scale.end() || ggml_nelements(it->second) == 1);
        }
        return it == input_scale.end() ? nullptr : it->second;
    }
};

struct llama_hadamard {
    // names and sign data come from the GGUF metadata in load_hparams, the transforms are made in load_tensors
    std::unordered_map<std::string, uint32_t> weight_blocks;
    std::unordered_map<std::string, uint32_t> inverse_blocks;

    std::map<uint32_t, std::vector<int32_t>> sign_data;

    bool gdn_v_grouped = false;
    bool tied_output = false;

    llama_hadamard_rotations rot; // folded weight -> activation transform
    llama_hadamard_rotations inv; // latent lookup table -> inverse transform
};

struct llama_rope_params {
    int32_t n_rot      = 0; // 0 if the layer has no RoPE
    int32_t n_offs     = 0; // first rotated dim in a cached K head
    int32_t type       = LLAMA_ROPE_TYPE_NONE;
    int32_t n_ctx_orig = 0;

    float freq_base   = 0.0f;
    float freq_scale  = 0.0f;
    float ext_factor  = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast   = 0.0f;
    float beta_slow   = 0.0f;

    ggml_tensor * factors = nullptr;
    ggml_tensor * k_norm  = nullptr; // K norm weight applied after RoPE, a K-shift has to undo it
};

// MTP draft head (opt-in, see llama_model::mtp_draft_head_init): a derived copy of rows of the LM head that a draft
// context uses instead of the full head. Only the draft's proposals change (acceptance), never the emitted tokens.
//   LLAMA_MTP_HEAD_SHORTLIST=N | path | all : the rows (ids [0, N), the ids listed in a file, or every row);
//                                           control / user-defined tokens are always added
//   LLAMA_MTP_HEAD_TYPE=q8_0 | q4_0 | hq2    : storage type of the copy (default: the head's own type); hq2 = 2-bit
//                                           codes per 128-value group with fp16 (min, step), scanned by
//                                           GGML_OP_HEAD_SCAN2 (ggml_head_scan2), always rescored (K default 64)
//   LLAMA_MTP_HEAD_RESCORE=K                 : rescore the copy's top K rows per output from the original head (f32)
//   LLAMA_MTP_HEAD_CHECK=1                   : also run the full head and count outputs whose argmax differs, with
//                                           the rank of the full head's argmax in the copy's own ordering
//   LLAMA_MTP_HEAD_DEVICE=<dev, e.g. SYCL0>  : the copy, its re-score rows and the chain table on that device instead of
//                                           the LM head's (pair with -devd <dev> for the MTP block); alone it makes a
//                                           full copy of the head in its own type there. Unset = as before. The draft
//                                           graphs then read no tensor on the LM head's device (w_full below); a
//                                           switch that cannot be honoured fails the load.
//   LLAMA_MTP_HEAD_RESCORE_TYPE=same|q8_0|q4_0|f16 : type of the re-score copy with LLAMA_MTP_HEAD_DEVICE (default same)
struct llama_mtp_draft_head {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    ggml_tensor * w   = nullptr; // [n_embd, n_rows]
    ggml_tensor * ids = nullptr; // i32 [n_rows]: the vocabulary id of each row (ascending)
    // LLAMA_MTP_HEAD_DEVICE (head copies on another device than the LM head) with a re-score: every row of the head on
    // that device (LLAMA_MTP_HEAD_RESCORE_TYPE, default the head's own type), read by the re-score instead of the head
    ggml_tensor * w_rs = nullptr; // [n_embd, n_vocab_head] or nullptr
    // LLAMA_MTP_HEAD_DEVICE only: a full head on that device, read by every draft graph path that would otherwise read
    // the LM head (no backend sampler for an output, the reserve graphs, LLAMA_MTP_HEAD_CHECK): w_rs if there is one,
    // else w when it holds every row in a matmul type, else its own copy "mtp_head_full". nullptr when unset.
    ggml_tensor * w_full = nullptr;
    ggml_backend_dev_t dev      = nullptr; // LLAMA_MTP_HEAD_DEVICE: the device of the copies (nullptr = the LM head's)
    ggml_backend_dev_t dev_head = nullptr; // LLAMA_MTP_HEAD_DEVICE: the LM head's device (for the logs and the check)

    int64_t n_rows  = 0;
    int64_t n_embd  = 0;
    int32_t rescore = 0;     // K, 0 = off
    bool    check   = false;
    bool    hq2     = false; // w is GGML_TYPE_I8 in the ggml_head_scan2 layout

    std::vector<int32_t> ids_host;
    std::vector<uint8_t> in_list; // [n_vocab_head] 1 = row present

    // LLAMA_MTP_HEAD_CHECK counters (decode thread only)
    int64_t chk_rows         = 0;
    int64_t chk_diff         = 0; // argmax differs from the full head
    int64_t chk_diff_in_list = 0; // ... although the full head's argmax is in the list (copy or rescore not exact, or a tie)
    int64_t chk_next_log     = 1000;
    // rank of the full head's argmax among the copy's own scores: 1, 2-4, 5-16, 17-64, 65-256, > 256, not in the list
    int64_t chk_rank[7]      = {0, 0, 0, 0, 0, 0, 0};

    void log_check(const char * when) const;
    ~llama_mtp_draft_head();
};

// MTP draft chain (opt-in, LLAMA_MTP_CHAIN=1, see llama_set_mtp_chain): a copy of token-embedding rows on the device of
// the LM head, so that draft steps 2..L can embed the token the previous step chose without the host.
//   LLAMA_MTP_CHAIN_EMB=N | path | all : rows (ids [0, N), the ids of a file such as LLAMA_MTP_HEAD_STATS output, or
//                                       every row); default 65536. A token outside the table ends the chain there.
struct llama_mtp_chain_table {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    ggml_tensor * emb = nullptr; // [n_embd, n_rows], the token embedding's own type and bytes
    ggml_tensor * map = nullptr; // i32 [n_vocab]: row of each id in emb, 0 for an id without a row (see in_table)

    int64_t n_rows = 0;
    std::vector<uint8_t> in_table; // [n_vocab]
};

struct llama_model {
    llm_type type = LLM_TYPE_UNKNOWN;
    llm_arch arch = LLM_ARCH_UNKNOWN;

    std::string name = "n/a";

    llama_hparams hparams = {};
    llama_vocab   vocab;

    // per-tensor activation precision policy
    llama_prec_policy prec_policy;

    llama_hadamard hdmd;

    llama_weight_scales w_scales;

    // see llama_model_set_attn_rot
    bool attn_rot = true;

    // for classifier models
    std::vector<std::string> classifier_labels;
    std::vector<std::string> decision_labels;

    // deepseek41 Engram: token id -> id of its normalized form, hashed into the n-grams
    std::vector<int32_t> engram_token_map;
    // hy_v4_flash Engram: n_modules*ngram_size hash multipliers, more than hparams.ple_layer_multipliers holds
    std::vector<uint64_t> engram_multipliers;

    struct ggml_tensor * tok_embd   = nullptr;
    struct ggml_tensor * type_embd  = nullptr;
    struct ggml_tensor * pos_embd   = nullptr;
    struct ggml_tensor * tok_norm   = nullptr;
    struct ggml_tensor * tok_norm_b = nullptr;

    struct ggml_tensor * output_norm     = nullptr;
    struct ggml_tensor * output_res_score = nullptr; // kimi-k3: final cross-layer residual mix
    struct ggml_tensor * output_res_query = nullptr; // inkling2: query of the final attention-residual mix
    struct ggml_tensor * output_norm_b   = nullptr;
    struct ggml_tensor * output          = nullptr;
    struct ggml_tensor * output_b        = nullptr;
    struct ggml_tensor * output_norm_enc = nullptr;

    // (upstream: the LM head NVFP4 scales live in w_scales, the output_s / output_in_s members are gone)

    // opt-in derived draft head (MTP draft contexts only), built by mtp_draft_head_init()
    mutable std::unique_ptr<llama_mtp_draft_head> mtp_draft_head;
    // opt-in device copy of token-embedding rows for chained MTP drafts, built by mtp_chain_init()
    mutable std::unique_ptr<llama_mtp_chain_table> mtp_chain_table;

    // NextN/MTP model-level projections
    struct ggml_tensor * nextn_proj_pre  = nullptr;
    struct ggml_tensor * nextn_proj_post = nullptr;

    // hrm-text initial low-cycle state
    struct ggml_tensor * hrm_z_l_init = nullptr;

    // metis16 hyper-connection stream embeddings, depth memory and continuation head
    struct ggml_tensor * stream_embd             = nullptr;
    struct ggml_tensor * depth_mem_state_write   = nullptr;
    struct ggml_tensor * depth_mem_meta_write    = nullptr;
    struct ggml_tensor * depth_mem_entry_bias    = nullptr;
    struct ggml_tensor * depth_mem_query         = nullptr;
    struct ggml_tensor * depth_mem_query_b       = nullptr;
    struct ggml_tensor * depth_mem_key           = nullptr;
    struct ggml_tensor * depth_mem_key_b         = nullptr;
    struct ggml_tensor * depth_mem_value         = nullptr;
    struct ggml_tensor * depth_mem_value_b       = nullptr;
    struct ggml_tensor * depth_mem_out           = nullptr;
    struct ggml_tensor * depth_mem_out_b         = nullptr;
    struct ggml_tensor * depth_mem_route_state   = nullptr;
    struct ggml_tensor * depth_mem_route_retr    = nullptr;
    struct ggml_tensor * depth_mem_route_diff    = nullptr;
    struct ggml_tensor * depth_mem_route_hist    = nullptr;
    struct ggml_tensor * depth_mem_route_b       = nullptr;
    struct ggml_tensor * depth_mem_stream_gate   = nullptr;
    struct ggml_tensor * depth_mem_stream_gate_b = nullptr;
    struct ggml_tensor * cont_hidden_state       = nullptr;
    struct ggml_tensor * cont_hidden_retr        = nullptr;
    struct ggml_tensor * cont_hidden_diff        = nullptr;
    struct ggml_tensor * cont_hidden_route       = nullptr;
    struct ggml_tensor * cont_hidden_b           = nullptr;
    struct ggml_tensor * cont_output             = nullptr;
    struct ggml_tensor * cont_output_b           = nullptr;

    // DeepSeek-V4
    struct ggml_tensor * hc_head_fn    = nullptr;
    struct ggml_tensor * hc_head_base  = nullptr;
    struct ggml_tensor * hc_head_scale = nullptr;

    // classifier
    struct ggml_tensor * cls       = nullptr;
    struct ggml_tensor * cls_b     = nullptr;
    struct ggml_tensor * cls_out   = nullptr;
    struct ggml_tensor * cls_out_b = nullptr;
    struct ggml_tensor * cls_norm  = nullptr;
    struct ggml_tensor * cls_norm_b = nullptr;

    struct ggml_tensor * conv1d   = nullptr;
    struct ggml_tensor * conv1d_b = nullptr;

    // gemma3n altup
    struct ggml_tensor * altup_proj           = nullptr;
    struct ggml_tensor * altup_unembd_proj    = nullptr;
    struct ggml_tensor * per_layer_tok_embd   = nullptr;
    struct ggml_tensor * per_layer_tok_embd_s = nullptr; // optional scalar scale of an FP8 table
    float per_layer_tok_embd_scale            = 1.0f;    // value of per_layer_tok_embd_s, read after load

    // limite value embeddings
    struct ggml_tensor * value_embd = nullptr;

    struct ggml_tensor * hc_head_norm = nullptr;
    struct ggml_tensor * hc_head_down = nullptr;
    struct ggml_tensor * hc_head_up   = nullptr;
    struct ggml_tensor * per_layer_model_proj = nullptr;
    struct ggml_tensor * per_layer_proj_norm  = nullptr;

    // eagle3 / dflash feature fusion layer
    struct ggml_tensor * fc   = nullptr;
    struct ggml_tensor * d2t = nullptr;  // draft to target vocabulary mapping

    // dspark
    struct ggml_tensor * dspark_markov_w1   = nullptr;
    struct ggml_tensor * dspark_markov_w2   = nullptr;
    struct ggml_tensor * dspark_conf_proj   = nullptr;
    struct ggml_tensor * dspark_conf_proj_b = nullptr;
    struct ggml_tensor * dspark_joint_proj   = nullptr; // rnn markov head
    struct ggml_tensor * dspark_joint_proj_b = nullptr;
    struct ggml_tensor * dspark_mask_embd    = nullptr; // per-slot mask embeddings
    struct ggml_tensor * dspark_markov_w2_b      = nullptr;
    struct ggml_tensor * dspark_markov_ctx_mix   = nullptr; // rnn markov head: f_rnn from target features
    struct ggml_tensor * dspark_markov_ctx_norm  = nullptr;

    // zaya1
    struct ggml_tensor * res_scale_in   = nullptr;
    struct ggml_tensor * res_scale_in_b = nullptr;

    struct ggml_tensor * dflash_selector_prev   = nullptr;
    struct ggml_tensor * dflash_selector_next   = nullptr;
    struct ggml_tensor * dflash_selector_hidden = nullptr;

    struct ggml_tensor * lilicorr_token_proj          = nullptr;
    struct ggml_tensor * lilicorr_token_proj_b        = nullptr;
    struct ggml_tensor * lilicorr_pass_hidden_proj    = nullptr;
    struct ggml_tensor * lilicorr_pass_hidden_proj_b  = nullptr;
    struct ggml_tensor * lilicorr_feature_norm        = nullptr;
    struct ggml_tensor * lilicorr_feature_norm_b      = nullptr;
    struct ggml_tensor * lilicorr_feature_mlp_1       = nullptr;
    struct ggml_tensor * lilicorr_feature_mlp_1_b     = nullptr;
    struct ggml_tensor * lilicorr_feature_mlp_3       = nullptr;
    struct ggml_tensor * lilicorr_feature_mlp_3_b     = nullptr;
    struct ggml_tensor * lilicorr_slot_embedding      = nullptr;
    struct ggml_tensor * lilicorr_rank_embedding      = nullptr;
    struct ggml_tensor * lilicorr_attention_bias      = nullptr;
    struct ggml_tensor * lilicorr_context_proj        = nullptr;
    struct ggml_tensor * lilicorr_context_proj_b      = nullptr;
    struct ggml_tensor * lilicorr_output_norm         = nullptr;
    struct ggml_tensor * lilicorr_anchor_norm         = nullptr;
    struct ggml_tensor * lilicorr_factor_input_proj   = nullptr;
    struct ggml_tensor * lilicorr_factor_input_proj_b = nullptr;
    struct ggml_tensor * lilicorr_out_head            = nullptr;
    struct ggml_tensor * lilicorr_out_head_b          = nullptr;
    struct ggml_tensor * lilicorr_in_head             = nullptr;
    struct ggml_tensor * lilicorr_in_head_b           = nullptr;
    struct ggml_tensor * lilicorr_anchor_out_head     = nullptr;
    struct ggml_tensor * lilicorr_anchor_out_head_b   = nullptr;

    // unified vector to store target-model extracted layer ids in eagle3, dflash, etc.
    std::vector<int32_t> target_layer_ids;

    std::vector<llama_layer> layers;

    //Dense linear projections for SentenceTransformers models like embeddinggemma
    // For Sentence Transformers models structure see
    // https://sbert.net/docs/sentence_transformer/usage/custom_models.html#structure-of-sentence-transformer-models
    struct ggml_tensor * dense_2_out_layers   = nullptr;
    struct ggml_tensor * dense_2_out_layers_b = nullptr;
    struct ggml_tensor * dense_3_out_layers   = nullptr;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // the gguf metadata string arrays kept after load, see load_hparams()
    std::unordered_map<std::string, std::vector<std::string>> gguf_kv_arr;

    // list of devices used in this model
    std::vector<llama_device> devices;

    // for quantize-stats only
    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_by_name;

    // for keeping track of associated LoRA adapters
    std::unordered_set<llama_adapter_lora *> loras;

    // which tensors can be prefetched - driven by TENSOR_READ_LAZY
    std::unordered_set<const ggml_tensor *> can_prefetch;

    // statically allocated context for assigning
    struct llama_meta_device_get_split_state_userdata get_split_state_ud;

    int64_t t_load_us  = 0;
    int64_t t_start_us = 0;

    explicit llama_model(const llama_model_params & params);
    virtual ~llama_model();

    std::string arch_name() const;
    std::string type_name() const;

    std::string desc() const;

    llama_ftype ftype() const;

    size_t size() const; // file size
    size_t n_tensors() const;
    size_t n_devices() const;
    const float * tensor_split() const;

    uint32_t n_gpu_layers() const;
    llama_split_mode split_mode() const;
    bool no_alloc() const;

    // builds mtp_draft_head from the LLAMA_MTP_HEAD_* switches (no-op when none is set); backends: the context's
    // vocab_alt: the target model's vocabulary, used when this (draft) model carries none
    void mtp_draft_head_init(const std::vector<ggml_backend_ptr> & backends, const llama_vocab * vocab_alt) const;

    // builds mtp_chain_table when LLAMA_MTP_CHAIN=1 (no-op otherwise)
    void mtp_chain_init() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // total number of parameters in the model
    uint64_t n_elements() const;

    void print_info() const;

    ggml_backend_dev_t dev_layer(int il) const;
    ggml_backend_dev_t dev_output() const;

    ggml_backend_buffer_type_t select_buft(int il) const;

    bool has_tensor_overrides() const;

    const struct ggml_tensor * get_tensor(const char * name) const;

    // the RoPE of a layer, used by both the model graph and the K-shift
    virtual llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const;

    // same, for the keys of the lightning indexer
    virtual llama_rope_params get_rope_params_indexer(const llama_cparams & cparams, int il) const;

    // the YaRN attention factor before the ggml cancellation and rope_attn_factor multiplier
    // models override it to interpret legacy GGUF rope.scaling.* keys
    virtual float get_yarn_attn_factor(const llama_cparams & cparams) const;

    float get_rope_freq_base (const llama_cparams & cparams, int il) const;
    float get_rope_freq_scale(const llama_cparams & cparams, int il) const;

    ggml_tensor * get_rope_factors(const llama_cparams & cparams, int il) const;

    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const;

    // graph size budget: max graph nodes per model tensor
    virtual uint32_t graph_nodes_per_tensor() const { return 8; }

    // apply Hadamard transform to the lightning indexer keys
    virtual bool lid_k_hdmd() const { return false; }

    ggml_cgraph * build_graph(const llm_graph_params & params) const;

    virtual void load_stats  (llama_model_loader & ml) = 0;
    virtual void load_hparams(llama_model_loader & ml) = 0;
    virtual void load_vocab  (llama_model_loader & ml) = 0;
    virtual bool load_tensors(llama_model_loader & ml) = 0; // returns false if cancelled by progress_callback

    // model must define these
    virtual void load_arch_hparams(llama_model_loader & ml) = 0;
    virtual void load_arch_tensors(llama_model_loader & ml) = 0;
    virtual std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const = 0;

    // optional, runs after the scale pass
    virtual void post_arch_tensors(llama_model_loader &) {}

protected:
    llama_model_params params;

    struct impl;
    std::unique_ptr<impl> pimpl;
};

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params);
llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params);

// model must inherit from this
struct llama_model_base : public llama_model {
    friend struct llama_model;

    llama_model * model;
    llama_model_loader * ml = nullptr;
    const LLM_TN tn;

    // llama_model_loader is not yet defined at this point, so we will set it after construction
    const int TENSOR_DUPLICATED;
    const int TENSOR_NOT_REQUIRED;
    const int TENSOR_SKIP;
    const int TENSOR_SKIP_IF_VIRTUAL;
    const int TENSOR_ALLOW_RESHAPE;
    const int TENSOR_READ_LAZY;
    const int TENSOR_NO_SCALE;

    explicit llama_model_base(const llama_model_params & params);
    virtual ~llama_model_base() = default;

    ggml_tensor * create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // convenience overload of create_tensor that doesn't require llama_model_loader
    ggml_tensor * create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // helper: try merged gate_up_exps first, fall back to separate gate and up
    void create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_,
                int64_t n_ff_, int64_t n_expert_, int flags);

    // helper: try to load merged qkv first, fall back to separate q, k, v
    void create_tensor_qkv(llama_layer & layer, int bid,
                int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
                int flags);

    // helper: tensor flags for a file that holds the trunk, the NextN layers, or both
    struct nextn_flags_t {
        int trunk; // TENSOR_NOT_REQUIRED when the file holds only the NextN layers
        int mtp;   // TENSOR_NOT_REQUIRED when the file holds only the trunk, TENSOR_SKIP when MTP is not loaded
    };
    nextn_flags_t nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe = LLM_TENSOR_ATTN_NORM) const;

    // helper: read the prism.hadamard metadata and record which weights are folded
    void load_hparams_hadamard(llama_model_loader & ml);

    // helper: make the prism.hadamard rotation and sign tensors for the folded weights
    void load_tensors_hadamard();

    // helper: read the SWA pattern as one flag per layer, or as a period expanded by set_swa_pattern
    void load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first = false);

    void load_stats  (llama_model_loader & ml) override;
    void load_hparams(llama_model_loader & ml) override;
    void load_vocab  (llama_model_loader & ml) override;
    bool load_tensors(llama_model_loader & ml) override;
    void load_prec_policy(llama_model_loader & ml);

    // model must define these
    void load_arch_hparams(llama_model_loader & ml) override = 0;
    void load_arch_tensors(llama_model_loader & ml) override = 0;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override = 0;
};

const char * llm_type_name(llm_type type);

// convenience macro for loading local variables for load_tensors() in llama_model_base
// note: cast to int64_t since we will use these for the tensor dimensions
#define LLAMA_LOAD_LOCALS \
    const int     n_layer        = hparams.n_layer();        GGML_UNUSED(n_layer); \
    const int     n_layer_all    = hparams.n_layer_all;      GGML_UNUSED(n_layer_all); \
    const int     n_layer_nextn  = hparams.n_layer_nextn;    GGML_UNUSED(n_layer_nextn); \
    const int64_t n_head         = hparams.n_head();         GGML_UNUSED(n_head); \
    const int64_t n_head_kv      = hparams.n_head_kv();      GGML_UNUSED(n_head_kv); \
    const int64_t n_embd         = hparams.n_embd;           GGML_UNUSED(n_embd); \
    const int64_t n_embd_k_gqa   = hparams.n_embd_k_gqa();   GGML_UNUSED(n_embd_k_gqa); \
    const int64_t n_embd_v_gqa   = hparams.n_embd_v_gqa();   GGML_UNUSED(n_embd_v_gqa); \
    const int64_t n_embd_head_k  = hparams.n_embd_head_k();  GGML_UNUSED(n_embd_head_k); \
    const int64_t n_embd_head_v  = hparams.n_embd_head_v();  GGML_UNUSED(n_embd_head_v); \
    const int64_t n_ff           = hparams.n_ff();           GGML_UNUSED(n_ff); \
    const int64_t n_embd_gqa     = n_embd_v_gqa;             GGML_UNUSED(n_embd_gqa); \
    const int64_t n_vocab        = vocab.n_tokens();         GGML_UNUSED(n_vocab); \
    const int64_t n_token_types  = vocab.n_token_types();    GGML_UNUSED(n_token_types); \
    const int64_t n_rot          = hparams.n_rot();          GGML_UNUSED(n_rot); \
    const int64_t n_expert       = hparams.n_expert;         GGML_UNUSED(n_expert); \
    const int64_t n_expert_used  = hparams.n_expert_used();  GGML_UNUSED(n_expert_used); \
    const int64_t n_ctx_train    = hparams.n_ctx_train;      GGML_UNUSED(n_ctx_train);

// For internal test use
// TODO: remove
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);
