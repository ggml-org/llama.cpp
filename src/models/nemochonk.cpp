#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <cmath>

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }

    n_phys_trunk = hparams.n_layer();
    n_slot_trunk = n_phys_trunk;
    if (!ml.load_mtp && ml.get_key(LLM_KV_RECURRENT_LAYER_COUNT, n_recurrent, false) && n_recurrent > 0) {
        loop_enabled = true;
        ml.get_key(LLM_KV_INPUT_LAYER_COUNT,             n_input);
        ml.get_key(LLM_KV_OUTPUT_LAYER_COUNT,            n_output);
        ml.get_key(LLM_KV_NUM_LOOPS,                     n_loops);
        ml.get_key(LLM_KV_LOOP_CONDITIONING_HIDDEN_SIZE, n_cond);
        ml.get_key(LLM_KV_LOOP_CONDITIONING_MAX_LOOPS,   max_loops);
        ml.get_key(LLM_KV_LOOP_ADAPTER_RANK,             adapter_rank);
        ml.get_key(LLM_KV_LOOP_INPUT_MIXING,             input_mixing);
        std::string cache_mode = "per_loop";
        ml.get_key(LLM_KV_RECURRENT_KV_CACHE_MODE,       cache_mode, false);
        if (cache_mode != "per_loop" && cache_mode != "last_loop") {
            throw std::runtime_error("NemoChonk recurrent_kv_cache_mode must be per_loop or last_loop");
        }
        last_loop_kv = (cache_mode == "last_loop");

        if (!n_loops || !max_loops || !n_cond || (n_cond % 2) != 0 || adapter_rank > hparams.n_embd ||
                uint64_t(n_input) + n_recurrent + n_output != n_phys_trunk) {
            throw std::runtime_error("invalid NemoChonk Dory 2.0 recurrence metadata");
        }
        const uint64_t n_slot = uint64_t(n_phys_trunk) + uint64_t(n_loops - 1) * n_recurrent;
        if (n_slot + hparams.n_layer_nextn > LLAMA_MAX_LAYERS) {
            throw std::runtime_error("NemoChonk Dory 2.0 cache slots exceed LLAMA_MAX_LAYERS");
        }
        n_slot_trunk = (uint32_t) n_slot;

        const uint32_t mtp_p        = n_phys_trunk;
        const uint32_t mtp_head     = hparams.n_layer_nextn ? hparams.n_head_arr[mtp_p]        : 0;
        const uint32_t mtp_head_kv  = hparams.n_layer_nextn ? hparams.n_head_kv_arr[mtp_p]     : 0;
        const uint32_t mtp_ff       = hparams.n_layer_nextn ? hparams.n_ff_arr[mtp_p]          : 0;
        const uint32_t mtp_ff_exp   = hparams.n_layer_nextn ? hparams.n_ff_exp_arr[mtp_p]      : 0;
        const uint32_t mtp_exp_used = hparams.n_layer_nextn ? hparams.n_expert_used_arr[mtp_p] : 0;
        const uint32_t mtp_recr     = hparams.n_layer_nextn ? hparams.is_recr_impl[mtp_p]      : 0;

        hparams.n_layer_all = n_slot_trunk + hparams.n_layer_nextn;
        for (uint32_t il = n_phys_trunk; il < n_slot_trunk; ++il) {
            const int p = layer_phys((int) il);
            hparams.n_head_arr[il]        = hparams.n_head_arr[p];
            hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
            hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
            hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
            hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
            hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
            hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
        }
        if (hparams.n_layer_nextn) {
            hparams.n_head_arr[n_slot_trunk]        = mtp_head;
            hparams.n_head_kv_arr[n_slot_trunk]     = mtp_head_kv;
            hparams.n_ff_arr[n_slot_trunk]          = mtp_ff;
            hparams.n_ff_exp_arr[n_slot_trunk]      = mtp_ff_exp;
            hparams.n_expert_used_arr[n_slot_trunk] = mtp_exp_used;
            hparams.is_recr_impl[n_slot_trunk]      = mtp_recr;
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    auto load_linear = [&](linear & dl, llm_tensor role, int64_t in_d, int64_t out_d, int p = -1) {
        dl.weight = create_tensor(tn(role, "weight", p), {in_d, out_d}, 0);
        dl.bias   = create_tensor(tn(role, "bias",   p), {out_d}, 0);
    };

    if (loop_enabled && !nf.trunk) {
        load_linear(cond_up,     LLM_TENSOR_LOOP_COND_UP,     2*n_cond, n_cond);
        load_linear(cond_down,   LLM_TENSOR_LOOP_COND_DOWN,   n_cond,   n_cond);
        entry_norm  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM, "weight"), {n_embd}, 0);
        load_linear(entry_gamma, LLM_TENSOR_LOOP_ENTRY_GAMMA, n_cond,   n_embd);
        load_linear(entry_beta,  LLM_TENSOR_LOOP_ENTRY_BETA,  n_cond,   n_embd);
        load_linear(exit_gate,   LLM_TENSOR_LOOP_EXIT_GATE,   n_cond,   n_embd);
        if (input_mixing) {
            load_linear(input_mix, LLM_TENSOR_LOOP_INPUT_MIX, n_cond, n_embd);
        }
        load_linear(state_update, LLM_TENSOR_STATE_UPDATE, n_embd, n_embd);
        state_alpha = create_tensor(tn(LLM_TENSOR_STATE_ALPHA, "weight"), {n_embd}, 0);
        cond.resize(n_phys_trunk);
    }

    const int phys_end = (int) (n_phys_trunk + hparams.n_layer_nextn);
    for (int p = nf.trunk ? (int) n_phys_trunk : 0; p < phys_end; ++p) {
        const bool draft = p >= (int) n_phys_trunk;
        const int il     = draft ? (int) n_slot_trunk : p;
        auto & l         = layers[il];
        const int flags  = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", p), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", p), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", p), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", p), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", p), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", p), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", p), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", p), {n_stream, n_stream}, 0);
        }

        if (loop_enabled && !draft && p >= (int) n_input && p < (int) (n_input + n_recurrent)) {
            auto & c = cond[p];
            load_linear(c.gamma, LLM_TENSOR_LOOP_GAMMA, n_cond, n_embd, p);
            load_linear(c.beta,  LLM_TENSOR_LOOP_BETA,  n_cond, n_embd, p);
            load_linear(c.gate,  LLM_TENSOR_LOOP_GATE,  n_cond, n_embd, p);
            if (adapter_rank) {
                load_linear(c.adapter_gate, LLM_TENSOR_LOOP_ADAPTER_GATE, n_cond, adapter_rank, p);
                c.adapter_down = create_tensor(tn(LLM_TENSOR_LOOP_ADAPTER_DOWN, "weight", p), {n_embd, adapter_rank}, 0);
                c.adapter_up   = create_tensor(tn(LLM_TENSOR_LOOP_ADAPTER_UP,   "weight", p), {adapter_rank, n_embd}, 0);
            }
        }

        if (hparams.is_recr(il)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", p), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", p), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", p), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", p), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", p), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", p), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", p), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", p), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", p), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   p), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", p), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", p), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", p), {n_embd, hparams.n_embd_k_gqa(il)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", p), {n_embd, hparams.n_embd_v_gqa(il)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", p), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", p), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   p), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", p), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   p), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", p), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", p), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", p), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(il) && !hparams.n_ff_exp(il)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", p), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", p), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", p), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", p), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(il)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", p), {n_embd, hparams.n_ff(il)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", p), {hparams.n_ff(il), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(il);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", p), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", p), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", p), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   p), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", p), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", p), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", p), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", p), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", p), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", p), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", p), {f, n_embd}, flags);
        }
    }
}

void llama_model_nemochonk::post_arch_tensors(llama_model_loader &) {
    if (!loop_enabled) {
        return;
    }
    for (uint32_t il = n_phys_trunk; il < n_slot_trunk; ++il) {
        layers[il] = layers[layer_phys((int) il)];
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (loop_enabled && last_loop_kv) {
        res.attn = [this](uint32_t il) {
            return il < n_phys_trunk && !hparams.is_recr(il);
        };
    }

    if (hparams.indexer_head_size > 0) {
        const uint32_t kv_bound = (loop_enabled && last_loop_kv) ? n_phys_trunk : hparams.n_layer();
        res.idx = [this, kv_bound](uint32_t il) { return il < kv_bound && !hparams.is_recr(il); };
    }

    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    res.use_idx = true;
    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_nemochonk::graph::build_linear(const linear & l, ggml_tensor * cur) {
    return ggml_add(ctx0, build_lora_mm(l.weight, cur), l.bias);
}

ggml_tensor * llama_model_nemochonk::graph::build_condition(float progress, float budget) {
    const int half = nmodel.n_cond / 2;
    auto * freq = ggml_exp(ctx0, ggml_scale(ctx0, ggml_arange(ctx0, 0, half, 1), -logf(100.0f)/half));
    const auto embed = [&](float value) {
        auto * args = ggml_scale(ctx0, freq, 100.0f*value);
        return ggml_concat(ctx0, ggml_cos(ctx0, args), ggml_sin(ctx0, args), 0);
    };
    auto * cur = ggml_concat(ctx0, embed(progress), embed(budget), 0);
    cur = build_linear(nmodel.cond_up, cur);
    return build_linear(nmodel.cond_down, ggml_silu(ctx0, cur));
}

llama_model_nemochonk::graph::graph(const llama_model_nemochonk & nmodel, const llm_graph_params & params) :
    llm_build_delta_net_base(params), nmodel(nmodel) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    auto run_block = [&](int il, int p, ggml_tensor * condition) {
        const auto & l = model.layers[il];
        const int cache_il = (nmodel.loop_enabled && nmodel.last_loop_kv) ? p : il;
        const auto * c = (condition && nmodel.cond[p].gamma.weight) ? &nmodel.cond[p] : nullptr;

        ggml_tensor * scale = nullptr, * shift = nullptr, * gate = nullptr, * ad_gate = nullptr;
        if (c) {
            scale = ggml_scale_bias(ctx0, build_linear(c->gamma, condition), 1.0f, 1.0f);
            shift = build_linear(c->beta, condition);
            gate  = ggml_scale_bias(ctx0, build_linear(c->gate, condition), 1.0f, 1.0f);
            if (c->adapter_down) {
                ad_gate = build_linear(c->adapter_gate, condition);
            }
        }
        auto modulate = [&](ggml_tensor * v) {
            if (!c) return v;
            v = ggml_add(ctx0, ggml_mul(ctx0, v, scale), shift);
            if (c->adapter_down) {
                auto * ad = ggml_mul(ctx0, build_lora_mm(c->adapter_down, v), ad_gate);
                v = ggml_add(ctx0, v, build_lora_mm(c->adapter_up, ad));
            }
            return v;
        };

        auto * cur      = modulate(read(l.hc_attn_read, l.attn_norm, il));
        auto * shortcut = l.hc_moe_read ? modulate(read(l.hc_moe_read, l.ffn_pre_exp_norm, il)) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il, cache_il);
        }
        if (gate) {
            cur = ggml_mul(ctx0, cur, gate);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);

        if (l.ffn_norm) {
            cur = modulate(read(l.hc_ffn_read, l.ffn_norm, il));
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            if (gate) {
                cur = ggml_mul(ctx0, cur, gate);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    };

    if (!nmodel.loop_enabled) {
        for (int il = 0; il < n_layer; ++il) {
            run_block(il, il, nullptr);
        }
        return read(model.hc_head_read, model.output_norm, -1);
    }

    auto streams_to_3072 = [&](ggml_tensor * s) {
        auto * s3 = ggml_reshape_3d(ctx0, s, n_stream, n_embd, n_tokens);
        return ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, s3, 1, 0, 2, 3)), n_embd, n_stream * n_tokens);
    };
    auto streams_from_3072 = [&](ggml_tensor * f) {
        auto * f3 = ggml_reshape_3d(ctx0, f, n_embd, n_stream, n_tokens);
        return ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, f3, 1, 0, 2, 3)), n_stream, n_embd * n_tokens, 1, 1);
    };

    const float budget = float(std::min(nmodel.n_loops, nmodel.max_loops)) / nmodel.max_loops;
    std::vector<ggml_tensor *> conditions;
    for (uint32_t k = 0; k < nmodel.n_loops; ++k) {
        conditions.push_back(build_condition(float(k + 1) / nmodel.n_loops, budget));
    }
    auto * alpha = ggml_softplus(ctx0, nmodel.state_alpha);

    for (uint32_t p = 0; p < nmodel.n_input; ++p) {
        run_block((int) p, (int) p, nullptr);
    }

    auto * input_h = streams_to_3072(streams);
    auto * state   = input_h;

    for (uint32_t k = 0; k < nmodel.n_loops; ++k) {
        auto * c = conditions[k];
        auto * loop_input = ggml_add(ctx0, state, input_h);
        ggml_tensor * cur_s = state;
        if (k > 0) {
            auto * scale = ggml_scale_bias(ctx0, build_linear(nmodel.entry_gamma, c), 1.0f, 1.0f);
            cur_s = build_norm(loop_input, nmodel.entry_norm, nullptr, LLM_NORM_RMS, -1);
            cur_s = ggml_add(ctx0, ggml_mul(ctx0, cur_s, scale), build_linear(nmodel.entry_beta, c));
            if (nmodel.input_mixing) {
                cur_s = ggml_add(ctx0, cur_s, ggml_mul(ctx0, input_h, build_linear(nmodel.input_mix, c)));
            }
        }
        streams = streams_from_3072(cur_s);

        for (uint32_t i = 0; i < nmodel.n_recurrent; ++i) {
            const int p  = (int) (nmodel.n_input + i);
            const int il = (k == 0) ? p : (int) (nmodel.n_phys_trunk + (k - 1) * nmodel.n_recurrent + i);
            run_block(il, p, c);
        }

        cur_s = streams_to_3072(streams);
        auto * beta      = ggml_mul(ctx0, ggml_sigmoid(ctx0, build_linear(nmodel.state_update, loop_input)), alpha);
        auto * new_state = ggml_add(ctx0, state, ggml_mul(ctx0, beta, ggml_sub(ctx0, cur_s, state)));
        auto * gate      = ggml_scale_bias(ctx0, build_linear(nmodel.exit_gate, c), 1.0f, k == 0 ? 1.0f : 0.0f);
        state = ggml_add(ctx0, state, ggml_mul(ctx0, ggml_sub(ctx0, new_state, state), gate));
    }

    streams = streams_from_3072(state);
    for (uint32_t i = 0; i < nmodel.n_output; ++i) {
        const int p = (int) (nmodel.n_input + nmodel.n_recurrent + i);
        run_block(p, p, nullptr);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, int cache_il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * top_k = build_indexer_top_k(inp, x, il, cache_il);
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), cache_il, nullptr, top_k);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, int cache_il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), cache_il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, cache_il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return indices;
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
