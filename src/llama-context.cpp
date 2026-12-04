#include "llama-context.h"
#include <set>

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "models/models.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <optional>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <map>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};
// LLAMA_EXPERT_HIST=<file> (12 Nov 2026): count the routed experts picked per layer (diagnostic)
static bool llama_expert_hist_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    static const char * path = getenv("LLAMA_EXPERT_HIST");
    static std::vector<uint64_t> hist(64 * 1024, 0);
    static uint64_t n_reads = 0;
    if (strncmp(t->name, "ffn_moe_topk-", 13) != 0) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    const int il = atoi(t->name + 13);
    if (t->type != GGML_TYPE_I32 || il < 0 || il >= 64 || t->ne[0] > 64) {
        return true;
    }
    struct ggml_tensor * base = t->view_src ? t->view_src : t;
    const size_t off0 = t->view_src ? t->view_offs : 0;
    static FILE * trace = [] { const char * e = getenv("LLAMA_EXPERT_TRACE"); return e && *e ? fopen(e, "wb") : (FILE *) nullptr; }();
    if (trace != nullptr) {
        const int16_t hdr[3] = { (int16_t) il, (int16_t) t->ne[0], (int16_t) t->ne[1] };
        fwrite(hdr, sizeof(int16_t), 3, trace);
    }
    int32_t ids[64];
    for (int64_t c = 0; c < t->ne[1]; c++) {
        ggml_backend_tensor_get(base, ids, off0 + c * t->nb[1], t->ne[0] * sizeof(int32_t));
        for (int64_t i = 0; i < t->ne[0]; i++) {
            if (ids[i] >= 0 && ids[i] < 1024) {
                hist[il * 1024 + ids[i]]++;
            }
            if (trace != nullptr) {
                const int16_t id16 = (int16_t) ids[i];
                fwrite(&id16, sizeof(int16_t), 1, trace);
            }
        }
    }
    if (trace != nullptr && il >= 44) {
        fflush(trace);
    }
    if (++n_reads % 4600 == 0 && path != nullptr) {
        FILE * f = fopen(path, "w");
        if (f != nullptr) {
            for (int l = 0; l < 64; l++) {
                for (int e = 0; e < 1024; e++) {
                    if (hist[l * 1024 + e] > 0) {
                        fprintf(f, "%d %d %llu\n", l, e, (unsigned long long) hist[l * 1024 + e]);
                    }
                }
            }
            fclose(f);
        }
    }
    return true;
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    // MERGE (upstream 2026-12-03): upstream turns this on for every listed arch whenever n_rs_seq > 0. Our draft verify,
    // tape and hybrid-idx memory are built and measured on the n_rs_seq snapshots, so it is opt-in here:
    // LLAMA_RS_REPLAY=1 takes upstream's replay rollback (default 0: snapshots, as before the merge).
    static const bool rs_replay_env = [] { const char * e = getenv("LLAMA_RS_REPLAY"); return e != nullptr && atoi(e) != 0; }();
    cparams.rs_replay = rs_replay_env && cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    if (cparams.cb_eval == nullptr && getenv("LLAMA_EXPERT_HIST") != nullptr && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
        cparams.cb_eval = llama_expert_hist_cb;
    }

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // LLAMA_PIPELINE_PARALLEL=1: force pipeline parallelism for a layer split over several devices even when the
        // placement was made by --fit / tensor overrides (some tensors on the host), =0: never. The device checks
        // below still apply. (3 x Arc Pro B70 system, 16 Nov 2026: three cards, one working at a time without it.)
        {
            const char * e = getenv("LLAMA_PIPELINE_PARALLEL");
            if (e != nullptr) {
                const bool before = pipeline_parallel;
                pipeline_parallel = atoi(e) != 0 && model.n_devices() > 1 && model.split_mode() == LLAMA_SPLIT_MODE_LAYER;
                LLAMA_LOG_INFO("%s: LLAMA_PIPELINE_PARALLEL=%s: pipeline parallelism %s (default would be %s; n_devices %zu, n_gpu_layers %d, n_layer_all %d, overrides %d)\n",
                        __func__, e, pipeline_parallel ? "forced on" : "off", before ? "on" : "off", (size_t) model.n_devices(),
                        (int) model.n_gpu_layers(), (int) model.hparams.n_layer_all, (int) model.has_tensor_overrides());
            }
        }

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        // opt-in derived draft head (LLAMA_MTP_HEAD_*), before the reserve so that the graphs are sized with it
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            model.mtp_draft_head_init(backends, params.ctx_other ? &params.ctx_other->get_model().vocab : nullptr);
            model.mtp_chain_init();
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

// arc/graph-reuse: LLAMA_GRAPH_CACHE_STATS=1 prints the keyed-reuse counters every 1024 ubatches and at the end
static bool llama_gc_stats_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_GRAPH_CACHE_STATS"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    if (!gc_pool.empty() || gc_scratch.res) {
        if (llama_gc_stats_on()) {
            LLAMA_LOG_WARN("%s: LLAMA_GRAPH_CACHE (end): ubatches %llu, hit active %d, hit cache %d, use refused %d, built %d (unstored %d), entries %zu\n",
                    __func__, (unsigned long long) gc_tick, gc_n_hit_active, gc_n_hit_cache, gc_n_use_fail, gc_n_build, gc_n_nostore, gc_pool.size());
        }
        gc_clear();
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

// G8 lockstep: LLAMA_LOCKSTEP=<max tokens per ubatch> pairs two small ubatches of a decode (0 = off)
static int llama_lockstep_max() {
    static const int v = [] { const char * e = getenv("LLAMA_LOCKSTEP"); return e ? atoi(e) : 0; }();
    return v;
}

void llama_context::ls_swap() {
    // the second bundle's graph results are created on first use: sched_reserve() resets every entry of
    // gf_res_prev without a null check (upstream pre-allocates them in the constructor since #32089)
    for (auto & res : gf_res_prev_alt) {
        if (!res) {
            res = std::make_unique<llm_graph_result>(graph_max_nodes());
        }
    }
    std::swap(sched, sched_alt);
    std::swap(gf_res_prev, gf_res_prev_alt);
    std::swap(gf_res_prev_active, gf_res_prev_active_alt);
}

// opt-in host-side phase timing (LLAMA_HOST_TIMING=1, see llama_host_timing_get): unset, no clock is read
static bool llama_host_timing_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_HOST_TIMING"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

namespace {
struct llama_ht_scope {
    int64_t * acc;
    int64_t   t0;
    explicit llama_ht_scope(int64_t * a) : acc(a), t0(a ? ggml_time_us() : 0) {}
    ~llama_ht_scope() { if (acc) { *acc += ggml_time_us() - t0; } }
};
}

ggml_status llama_context::graph_compute_lockstep(bool batched) {
    llama_ht_scope ht_compute(llama_host_timing_on() ? &ht_us[LLAMA_HOST_TIMING_COMPUTE] : nullptr);

    // called with the bundles swapped: sched_alt = the first ubatch's scheduler, sched = the second's
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_lockstep(sched_alt.get(), sched.get());
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_lockstep failed with error %d\n", __func__, status);
    }
    return status;
}


void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;
    mtp_hdev_log_pending = true; // LLAMA_MTP_HEAD_DEVICE: graph_reserve logs where the first graph's weights are

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;
    gc_clear();

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // three-conv: LLAMA_QSA_QCHUNK chunks the QSA mask per KV stream, so the n_seqs-stream pp graph (n_tokens / n_seqs
    // rows per stream) needs a smaller mask than a ONE-slot prompt ubatch (chunk rows). Reserve the one-stream pp graph
    // as well; the buffers keep the larger size of the two (ggml-alloc only grows them)
    {
        static const int qchunk = [] { const char * e = getenv("LLAMA_QSA_QCHUNK"); return e ? atoi(e) : 0; }();
        if (qchunk > 0 && n_seqs > 1 && !cparams.training) {
            // no_alloc (the fit planner's measurement): the planner reads backend_buf_exp_size, so take the larger
            std::vector<size_t> sizes_1(backend_buf_exp_size.size(), 0);
            auto * gf = graph_reserve(n_tokens, 1, n_outputs_pp, mctx.get(),
                    model.no_alloc(), model.no_alloc() ? sizes_1.data() : nullptr);
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers (one-stream reserve, LLAMA_QSA_QCHUNK)");
            }
            if (model.no_alloc()) {
                for (size_t i = 0; i < sizes_1.size(); ++i) {
                    backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], sizes_1[i]);
                }
            }
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());

        // LLAMA_MTP_HEAD_DEVICE: the draft context's backends and splits (WARN: the server hides INFO lines). With the
        // draft model on the head device (-devd) the backends are that device + CPU, and 2 splits = no other device
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.mtp_draft_head && model.mtp_draft_head->dev != nullptr) {
            std::string names;
            for (ggml_backend_t b : backend_ptrs) {
                names += names.empty() ? "" : ", ";
                names += ggml_backend_name(b);
            }
            LLAMA_LOG_WARN("%s: LLAMA_MTP_HEAD_DEVICE: draft context backends %s, graph splits %s (%s)\n", __func__,
                    names.c_str(), val(n_splits_pp, n_splits_tg).c_str(),
                    sampling.samplers.empty() ? "before the backend samplers" : "with the backend samplers");
        }
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));

    // G8 lockstep: the same reserve for the partner scheduler
    if (llama_lockstep_max() > 0 && !cparams.pipeline_parallel && cparams.n_seq_max > 1 && !ls_in_alt_reserve) {
        ls_in_alt_reserve = true;
        ls_swap();
        sched_need_reserve = true;
        sched_reserve();
        ls_swap();
        ls_in_alt_reserve = false;
        LLAMA_LOG_INFO("%s: lockstep: second scheduler reserved (ubatches of up to %d tokens are paired)\n", __func__, llama_lockstep_max());
    }
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    // arc/boundary trace (GGML_TRACE): a = context id as in dec0 / dec1
    struct bt_sync_scope { int64_t c; ~bt_sync_scope() { ggml_trace("sy1", c, 0); } } bt_sync { (int64_t) (((uintptr_t) this >> 4) & 0xffff) };
    ggml_trace("sy0", bt_sync.c, 0);

    {
        // waits inside decode() are counted in the phase they happen in
        const bool ht_sync_on = llama_host_timing_on() && !ht_in_decode;
        llama_ht_scope ht_sync(ht_sync_on ? &ht_us[LLAMA_HOST_TIMING_SYNC] : nullptr);
        direct_scope dsc(this); // gen-overlap r2: no-op unless llama_set_backend_direct
        if (ht_sync_on && ev_ht_out_recorded) {
            // split the wait at the marker recorded before the last logits read-back: the part before it is device
            // work still in flight, the part after it is the read-back (and anything queued after it)
            const int64_t t0 = ggml_time_us();
            ggml_backend_event_synchronize(ev_ht_out.get());
            const int64_t t1 = ggml_time_us();
            ggml_backend_sched_synchronize(sched.get());
            const int64_t t2 = ggml_time_us();
            ht_us[LLAMA_HOST_TIMING_SYNC_COMPUTE] += t1 - t0;
            ht_us[LLAMA_HOST_TIMING_SYNC_COPY]    += t2 - t1;
        } else {
            ggml_backend_sched_synchronize(sched.get());
        }
        ev_ht_out_recorded = false;
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        gc_clear();
        for (auto & res : gf_res_prev_alt) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active_alt = nullptr;

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

// llama_set_logits_topk: candidates listed per card and row (more = fall back to reading the logits)
static constexpr int LLAMA_TOPK_CAP = 256;

float * llama_context::get_logits() {
    output_reorder();

    if (topk_live && !topk_full) {
        topk_fetch_full();
    }

    if (logits.data != nullptr && (ids_mode != 0 || llama_host_timing_on())) {
        for (int64_t j = 0; j < n_outputs; ++j) {
            ids_fetch_row(j);
        }
    }

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        if (ids_mode != 0 || llama_host_timing_on()) {
            ids_fetch_row(j);
        }
        if (topk_live && !topk_full) {
            topk_fetch_full();
        }
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

// the ggml_argmax_strict code of one row, computed on the host in ascending order (the reference for mode 2)
static int32_t llama_argmax_strict_host(const float * x, int64_t n) {
    float   best = -INFINITY;
    int32_t idx  = INT32_MAX;
    int32_t cnt  = 0;
    bool    nan  = false;
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        if (v != v) {
            nan = true;
        } else if (v > best) {
            best = v;
            idx  = (int32_t) i;
            cnt  = 1;
        } else if (v == best) {
            cnt = cnt < 2 ? cnt + 1 : 2;
            idx = idx < (int32_t) i ? idx : (int32_t) i;
        }
    }
    const bool ok = !nan && cnt == 1 && std::isfinite(best);
    return ok ? idx : -1 - idx;
}

bool llama_context::set_logits_topk(int32_t k) {
    synchronize();
    topk_k     = std::max<int32_t>(0, k);
    topk_live  = false;
    topk_full  = false;
    topk_built = false;
    return true;
}

void llama_context::topk_fetch_full() {
    synchronize();
    const int64_t n_vocab = model.vocab.n_tokens();
    std::vector<float> tmp((size_t) topk_nrows * n_vocab);
    const bool    ht = llama_host_timing_on();
    const int64_t t0 = ht ? ggml_time_us() : 0;
    ggml_backend_tensor_get(topk_t_logits, tmp.data(), 0, tmp.size()*sizeof(float));
    for (int64_t j = 0; j < topk_nrows && j < (int64_t) topk_src.size(); ++j) {
        memcpy(logits.data + j*n_vocab, tmp.data() + (size_t) topk_src[j]*n_vocab, n_vocab*sizeof(float));
    }
    topk_full = true;
    if (ht) {
        ht_us[LLAMA_HOST_TIMING_IDS_FETCH]    += ggml_time_us() - t0;
        ht_us[LLAMA_HOST_TIMING_N_IDS_FETCH]  += topk_nrows;
        ht_us[LLAMA_HOST_TIMING_LOGITS_BYTES] += (int64_t) (tmp.size()*sizeof(float));
    }
}

void llama_context::topk_build() {
    const size_t stride = 16 + 8*(size_t) LLAMA_TOPK_CAP;
    topk_off.assign(topk_nrows, -1);
    topk_cnt.assign(topk_nrows, 0);
    topk_bound.assign(topk_nrows, -INFINITY);
    topk_ids.clear();
    topk_vals.clear();
    for (int64_t r = 0; r < topk_nrows; ++r) {
        const size_t off   = topk_ids.size();
        bool         ok    = true;
        float        bound = -INFINITY;
        for (int p = 0; p < topk_nparts; ++p) {
            if (topk_parts[p] == nullptr) {
                continue;
            }
            const char * h = (const char *) topk_parts[p] + (size_t) r*stride;
            int32_t n;
            int32_t flags;
            float   thr;
            memcpy(&n,     h + 0, 4);
            memcpy(&flags, h + 4, 4);
            memcpy(&thr,   h + 8, 4);
            if (flags != 0 || n < 0 || n > LLAMA_TOPK_CAP || thr != thr) {
                ok = false;
                break;
            }
            bound = std::max(bound, thr);
            for (int32_t q = 0; q < n; ++q) {
                float   v;
                int32_t id;
                memcpy(&v,  h + 16 + (size_t) q*8,     4);
                memcpy(&id, h + 16 + (size_t) q*8 + 4, 4);
                topk_vals.push_back(v);
                topk_ids.push_back(id);
            }
        }
        if (!ok) {
            topk_ids.resize(off);
            topk_vals.resize(off);
            continue;
        }
        topk_off[r]   = (int32_t) off;
        topk_cnt[r]   = (int32_t) (topk_ids.size() - off);
        topk_bound[r] = bound;
    }
    topk_built = true;
}

bool llama_context::get_logits_topk_ith(int32_t i, int32_t * n, const int32_t ** ids, const float ** vals, float * bound) {
    output_reorder();
    if (!topk_live || topk_full) {
        return false; // after a full read the host logits are the source (the same values)
    }
    int64_t j = -1;
    try {
        j = output_resolve_row(i);
    } catch (const std::exception &) {
        return false;
    }
    if (j < 0 || (size_t) j >= topk_src.size()) {
        return false;
    }
    synchronize();
    if (!topk_built) {
        topk_build();
    }
    const int32_t r = topk_src[j];
    if (r < 0 || r >= (int32_t) topk_off.size() || topk_off[r] < 0) {
        return false;
    }
    *n     = topk_cnt[r];
    *ids   = topk_ids.data()  + topk_off[r];
    *vals  = topk_vals.data() + topk_off[r];
    *bound = topk_bound[r];
    return true;
}

void llama_context::ids_fetch_row(int64_t j) {
    if (j < 0 || j >= n_outputs) {
        return;
    }
    if (ids_check_pending) {
        ids_check();
    }

    const bool ht_on = llama_host_timing_on();

    if ((size_t) j < ids_used.size() && !ids_used[j]) {
        ids_used[j] = 1;
        if (ht_on) {
            ht_us[LLAMA_HOST_TIMING_N_ROWS_USED]++;
        }
    }

    if ((size_t) j >= ids_dev_row.size() || ids_dev_row[j] < 0) {
        return;
    }

    // the row is still on the device: copy it to its place in the host logits, after the decode has finished
    const int64_t t0 = ht_on ? ggml_time_us() : 0;
    synchronize();

    GGML_ASSERT(logits_dev != nullptr && logits.data != nullptr);
    const size_t row_bytes = logits_dev->nb[1];
    GGML_ASSERT(row_bytes == model.vocab.n_tokens()*sizeof(float));
    ggml_backend_tensor_get(logits_dev, logits.data + j*model.vocab.n_tokens(), (size_t) ids_dev_row[j]*row_bytes, row_bytes);
    ids_dev_row[j] = -1;

    if (ht_on) {
        ht_us[LLAMA_HOST_TIMING_IDS_FETCH]    += ggml_time_us() - t0;
        ht_us[LLAMA_HOST_TIMING_N_IDS_FETCH]  += 1;
        ht_us[LLAMA_HOST_TIMING_LOGITS_BYTES] += (int64_t) row_bytes;
    }
}

void llama_context::ids_check() {
    ids_check_pending = false;
    if (ids_mode != 2 || logits.data == nullptr) {
        return;
    }

    const int64_t n_vocab = model.vocab.n_tokens();
    const bool    ht_on   = llama_host_timing_on();
    for (int64_t j = 0; j < n_outputs && (size_t) j < ids_have.size(); ++j) {
        if (!ids_have[j]) {
            continue;
        }
        GGML_ASSERT(ids_dev_row[j] < 0); // mode 2 reads every row back
        const int32_t host = llama_argmax_strict_host(logits.data + j*n_vocab, n_vocab);
        if (ht_on) {
            ht_us[LLAMA_HOST_TIMING_N_IDS_CHECK]++;
        }
        if (host != ids_code[j]) {
            if (ht_on) {
                ht_us[LLAMA_HOST_TIMING_N_IDS_CHECK_BAD]++;
            }
            LLAMA_LOG_WARN("%s: output row %" PRId64 ": device argmax code %d, host %d (DIFFERENT)\n",
                    __func__, j, ids_code[j], host);
        }
    }
}

bool llama_context::set_ids_readback(int32_t mode, int32_t n_rows) {
    synchronize();

    if (mode == ids_mode && (mode == 0 || n_rows == ids_cap)) {
        return true;
    }
    if (!lanes.empty()) {
        // stagger-chain: the per-lane rows are made by llama_set_lanes from the mode set before it
        LLAMA_LOG_WARN("%s: not after llama_set_lanes\n", __func__);
        return false;
    }

    // the graph gains or loses the ids nodes
    sched_need_reserve = true;

    ids_mode = 0;
    ids_cap  = 0;
    logits_dev = nullptr;
    buf_logits_dev.reset();
    ctx_logits_dev.reset();
    ids_code.clear();
    ids_have.clear();
    ids_dev_row.clear();
    ids_check_pending = false;

    if (mode == 0) {
        return true;
    }

    if ((mode != 1 && mode != 2) || n_rows < 2) {
        LLAMA_LOG_WARN("%s: mode %d, %d rows: not supported\n", __func__, mode, n_rows);
        return false;
    }
    if (cparams.embeddings) {
        LLAMA_LOG_WARN("%s: not for an embeddings context\n", __func__);
        return false;
    }
    // 21 Nov 2026: refused under the tensor split (-sm tensor), as backend sampling is (set_sampler). The meta backend
    // splits output.weight on axis 1, so the logits are split along the vocab (axis 0) across the cards: the
    // set_rows into logits_dev (a mirrored tensor) fails split_states_equal in handle_set_rows
    // (ggml-backend-meta.cpp:873), and ggml_argmax_strict has no split rule at all (an argmax over a vocab-split row
    // needs a cross-card combine; the meta backend only has the sum all-reduce for PARTIAL tensors). The server then
    // reads the logits back as before (greedy fast path unchanged).
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        LLAMA_LOG_WARN("%s: mode %d: not supported with SPLIT_MODE_TENSOR (vocab-split logits); logits are read back as before\n",
                __func__, mode);
        return false;
    }

    ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr) {
        LLAMA_LOG_WARN("%s: no device for the model output\n", __func__);
        return false;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_logits_dev.reset(ggml_init(params));

    // one scratch row past the n_rows rows (see llm_graph_input_out_rows)
    logits_dev = ggml_new_tensor_2d(ctx_logits_dev.get(), GGML_TYPE_F32, model.vocab.n_tokens(), (int64_t) n_rows + 1);
    ggml_set_name(logits_dev, "logits_dev");

    buf_logits_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_logits_dev.get(), ggml_backend_dev_buffer_type(dev)));
    if (!buf_logits_dev) {
        LLAMA_LOG_WARN("%s: failed to allocate the logits device buffer (%d rows)\n", __func__, n_rows + 1);
        logits_dev = nullptr;
        ctx_logits_dev.reset();
        return false;
    }

    const size_t n = cparams.n_outputs_max;
    ids_code.assign(n, 0);
    ids_have.assign(n, 0);
    ids_dev_row.assign(n, -1);
    ids_used.assign(n, 0);

    ids_mode = mode;
    ids_cap  = n_rows;

    LLAMA_LOG_INFO("%s: mode %d (%s), %10s logits buffer size = %8.2f MiB (%d rows)\n", __func__, mode,
            mode == 1 ? "argmax codes read back, logits on demand" : "self-check: codes and logits read back",
            ggml_backend_buffer_name(buf_logits_dev.get()),
            ggml_backend_buffer_get_size(buf_logits_dev.get())/1024.0/1024.0, n_rows);

    return true;
}

llama_token llama_context::get_argmax_ith(int32_t i) {
    if (ids_mode == 0) {
        return LLAMA_TOKEN_NULL;
    }

    output_reorder();

    int64_t j = -1;
    try {
        j = output_resolve_row(i);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid id %d, reason: %s\n", __func__, i, err.what());
        return LLAMA_TOKEN_NULL;
    }

    if (ids_check_pending) {
        ids_check();
    }

    if ((size_t) j >= ids_have.size() || !ids_have[j] || ids_code[j] < 0) {
        return LLAMA_TOKEN_NULL;
    }

    return ids_code[j];
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    // gen-overlap r3: lanes > 0 hold only the rows of their largest batch (lane_rows) + the per-sequence rows
    const int64_t n_rows_batch = (lane_cur > 0 && lane_rows > 0) ? (int64_t) lane_rows : (int64_t) cparams.n_batch;
    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), n_rows_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    // gen-overlap r2: when the reader of these rows (the MTP draft context) runs direct, the copy runs direct too:
    // in order with the reader's work on the device queue, and no whole-queue wait behind other lanes' queued work
    std::optional<direct_scope> dsc;
    if (h_nextn_reader != nullptr && h_nextn_reader->backend_direct) {
        dsc.emplace(h_nextn_reader);
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    // gen-overlap r2 (B70-R17 bug: drafts accepted 2 % with the direct drafter): this host write of the pending row
    // went to card 3's worker queue as a job, the direct drafter's graph read the row before that job ran. When the
    // reader runs direct, write direct (synchronous, on the queue the reader uses)
    std::optional<direct_scope> dsc;
    if (h_nextn_reader != nullptr && h_nextn_reader->backend_direct) {
        dsc.emplace(h_nextn_reader);
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
        if (cparams.ctx_state_src != nullptr && cparams.ctx_state_src->h_nextn_reader == this) {
            cparams.ctx_state_src->h_nextn_reader = nullptr; // gen-overlap r2
        }
    }
    cparams.ctx_state_src = ctx_src;
    if (ctx_src != nullptr && backend_direct) {
        ctx_src->h_nextn_reader = this; // gen-overlap r2: see set_backend_direct
    }
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

bool llama_context::set_mtp_chain(int32_t n) {
    if (n <= 0) {
        cparams.mtp_chain = 0;
        return true;
    }
    // what graph_mtp's chain build needs (qwen4exp): the device embedding table, the windowed (iswa) draft memory,
    // flash attention (untransposed V), every step an output of one sequence
    const bool ok = model.mtp_chain_table != nullptr &&
        cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        model.arch == LLM_ARCH_QWEN4EXP &&
        model.hparams.swa_type != LLAMA_SWA_TYPE_NONE &&
        cparams.flash_attn &&
        n >= 2 && (uint32_t) n <= cparams.n_outputs_max_per_seq && (uint32_t) n <= cparams.n_ubatch;
    cparams.mtp_chain = ok ? (uint32_t) n : 0;
    mtp_chain_fed.clear();
    return ok;
}

int32_t llama_context::get_mtp_chain_fed(int32_t * ids, int32_t n) {
    synchronize();
    const auto * t = model.mtp_chain_table.get();
    const int32_t m = std::min<int32_t>(n, (int32_t) mtp_chain_fed.size());
    for (int32_t j = 0; j < m; ++j) {
        const int32_t id = mtp_chain_fed[j];
        const bool in = t != nullptr && id >= 0 && (size_t) id < t->in_table.size() && t->in_table[id];
        ids[j] = in ? id : -1;
    }
    return m;
}

// arc/draft-chain (llama_mtp_dchain_*): a chained draft of the qwen35 MTP head under the tensor split
bool llama_context::dchain_init() {
    if (dchain.state != 0) {
        return dchain.state > 0;
    }
    dchain.state = -1;
    const char * why = nullptr;
    const ggml_tensor * w = nullptr;
    const uint32_t il = model.hparams.n_layer(); // the MTP block follows the main layers (as graph_mtp of qwen35)
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        why = "not an MTP draft context";
    } else if (!sampling.samplers.empty()) {
        why = "backend samplers are attached";
    } else if (cparams.pipeline_parallel || sched_alt) {
        why = "pipeline parallelism or the lockstep scheduler is on";
    } else if (il >= model.layers.size()) {
        why = "the model has no MTP block";
    } else {
        w = model.layers[il].nextn.embed_tokens ? model.layers[il].nextn.embed_tokens : model.tok_embd;
        if (w == nullptr || w->data == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
            why = "the token embedding table is not in host memory";
        } else if (w->type != GGML_TYPE_Q8_0 || w->ne[0] % 32 != 0 || w->ne[1] != (int64_t) model.vocab.n_tokens()) {
            why = "the token embedding table is not Q8_0 [n_embd, n_vocab]";
        }
    }
    if (why == nullptr) {
        ggml_backend_meta_dchain_params p = {};
        p.table      = w->data;
        p.table_size = ggml_nbytes(w);
        p.n_vocab    = w->ne[1];
        p.n_embd     = w->ne[0];
        p.nrows_max  = (int) std::min<uint32_t>(std::max<uint32_t>(cparams.n_seq_max, 1), 64);
        p.passes_max = DCHAIN_PASSES_MAX;
        for (ggml_backend_t b : backend_ptrs) {
            if (ggml_backend_meta_dchain_init(b, &p)) {
                dchain.backend = b;
                break;
            }
        }
        if (dchain.backend == nullptr) {
            why = "no tensor-split backend took it (needs -sm tensor on SYCL cards in one shared context, and the pinned memory)";
        } else {
            dchain.table_w = w;
            dchain.state   = 1;
            LLAMA_LOG_WARN("%s: draft chain ready on %s: token_embd %s, %.1f MiB copied to pinned host memory; up to %d passes x %d rows\n",
                    __func__, ggml_backend_name(dchain.backend), ggml_type_name(w->type), ggml_nbytes(w) / 1048576.0, p.passes_max,
                    p.nrows_max);
        }
    }
    if (why != nullptr) {
        LLAMA_LOG_WARN("%s: draft chain not available: %s\n", __func__, why);
    }
    return dchain.state > 0;
}

bool llama_context::dchain_begin(int32_t n_passes) {
    if (dchain.state <= 0 || dchain.active || n_passes < 2 || n_passes > DCHAIN_PASSES_MAX) {
        return false;
    }
    dchain.active   = true;
    dchain.fail     = false;
    dchain.n_passes = n_passes;
    dchain.pass     = 0;
    dchain.seqs.clear();
    dchain.row_of_batch.assign(n_passes, {});
    return true;
}

bool llama_context::dchain_arm(llm_graph_result * res, const llama_ubatch & ubatch) {
    const char *  why      = nullptr;
    const int     pass     = dchain.pass;
    ggml_tensor * t_logits = res->get_logits();
    ggml_tensor * t_h      = res->get_h_nextn();
    ggml_tensor * emb_cpy  = nullptr;
    ggml_tensor * h_cpy    = nullptr;
    if (dchain.fail) {
        why = "an earlier pass of this chain failed";
    } else if (pass >= dchain.n_passes) {
        why = "more decodes than announced";
    } else if (ls_defer_compute) {
        why = "lockstep decode";
    } else if (ubatch.token == nullptr || ubatch.embd != nullptr || ubatch.embd_state == nullptr) {
        why = "not a token batch with hidden rows";
    } else if ((int64_t) ubatch.n_tokens != (int64_t) n_outputs || ubatch.n_tokens != balloc->get_n_tokens()) {
        why = "every token must be an output of the one ubatch";
    } else if (t_logits == nullptr || t_h == nullptr || res->t_dchain_emb == nullptr || res->t_dchain_h == nullptr ||
               res->t_dchain_emb_w != dchain.table_w || res->t_logits_ids != nullptr) {
        why = "the graph has no chain inputs (another head, a head shortlist, device state rows or a rotated embedding table)";
    } else if (ggml_backend_sched_get_n_splits(sched.get()) != 2) {
        why = "the draft graph does not have exactly a host split and a card split";
    } else if (ggml_backend_sched_get_tensor_backend(sched.get(), t_logits) != dchain.backend) {
        why = "the logits are not on the tensor-split backend";
    }
    if (why == nullptr) {
        std::vector<llama_seq_id> seqs(ubatch.n_tokens);
        for (uint32_t i = 0; i < ubatch.n_tokens && why == nullptr; ++i) {
            if (ubatch.n_seq_id[i] != 1) {
                why = "a token of several sequences";
            }
            seqs[i] = ubatch.seq_id[i][0];
        }
        if (why == nullptr) {
            if (pass == 0) {
                dchain.seqs = seqs;
            } else if (seqs != dchain.seqs) {
                why = "the rows changed their sequences between passes";
            }
        }
    }
    if (why == nullptr && pass > 0) {
        emb_cpy = ggml_backend_sched_get_tensor_copy(sched.get(), res->t_dchain_emb, dchain.backend);
        if (emb_cpy == nullptr) {
            why = "the token embedding rows are not computed on the host and copied to the cards";
        } else {
            // the hidden-state input is a graph input: the scheduler keeps it on the host backend ("1.inp") and copies it
            // into the card split; the chain fills that copy
            h_cpy = ggml_backend_sched_get_tensor_backend(sched.get(), res->t_dchain_h) == dchain.backend
                ? res->t_dchain_h
                : ggml_backend_sched_get_tensor_copy(sched.get(), res->t_dchain_h, dchain.backend);
            if (h_cpy == nullptr) {
                why = "the hidden-state input has no copy on the tensor-split backend";
            }
        }
    }
    if (why == nullptr) {
        why = ggml_backend_meta_dchain_arm(dchain.backend, pass, ubatch.n_tokens, t_logits, t_h, emb_cpy, h_cpy);
    }
    if (why != nullptr) {
        dchain.fail = true;
        if (dchain.n_warn++ < 8) {
            LLAMA_LOG_WARN("%s: draft chain: pass %d cannot be chained: %s\n", __func__, pass, why);
        }
        return false;
    }
    if (pass > 0) {
        // the uploads of this pass's inputs are queued behind the previous pass instead of waiting for it
        ggml_backend_sched_set_input_nosync(sched.get(), true);
    }
    return true;
}

int32_t llama_context::dchain_end() {
    if (!dchain.active) {
        return 0;
    }
    synchronize();
    dchain.active = false;
    ggml_backend_sched_set_input_nosync(sched.get(), false);
    ggml_backend_meta_dchain_disarm(dchain.backend);
    return dchain.pass;
}

bool llama_context::dchain_get(int32_t pass, int32_t i_batch, llama_mtp_dchain_tok * out, const float ** h_row) {
    if (dchain.state <= 0 || dchain.active || pass < 0 || pass >= dchain.pass || out == nullptr ||
            (size_t) pass >= dchain.row_of_batch.size()) {
        return false;
    }
    const auto & rows = dchain.row_of_batch[pass];
    if (i_batch < 0 || (size_t) i_batch >= rows.size() || rows[i_batch] < 0) {
        return false;
    }
    ggml_backend_meta_dchain_row r;
    if (!ggml_backend_meta_dchain_read(dchain.backend, pass, rows[i_batch], &r, h_row)) {
        return false;
    }
    out->id    = r.id;
    out->fed   = r.fed;
    out->p     = r.p;
    out->flags = r.flags;
    return true;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        sampling.sampler_sigs.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        // the graph's size depends on the chain's structure, not its parameters: a chain like the previous one for this
        // sequence (the server installs a new one per request) needs no new reserve; a bigger graph still reallocates
        std::string sig;
        for (int32_t i = 0; i < llama_sampler_chain_n(sampler); i++) {
            sig += llama_sampler_name(llama_sampler_chain_get(sampler, i));
            sig += ',';
        }
        const auto it = sampling.sampler_sigs.find(seq_id);
        if (it == sampling.sampler_sigs.end() || it->second != sig) {
            // G7 step 4: only a structure this sequence has not had before needs a reserve (buffers only grow)
            static const bool every_change = [] { const char * e = getenv("LLAMA_RESERVE_ON_EVERY_CHAIN_CHANGE"); return e && atoi(e) != 0; }();
            static thread_local std::map<std::pair<const void *, llama_seq_id>, std::set<std::string>> seen;
            auto & s_seen = seen[{ (const void *) this, seq_id }];
            if (every_change || s_seen.count(sig) == 0) {
                sched_need_reserve = true;
            }
            s_seen.insert(sig);
        }
        sampling.sampler_sigs[seq_id] = sig;

        sampling.samplers[seq_id] = sampler;
        // a reused graph would still hold the previous chain's tensors (and a new chain may sit at the old address)
        gf_res_prev_active = nullptr;
        gf_res_prev_active_alt = nullptr;
        gc_clear();

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);
        sampling.sampler_sigs.erase(seq_id);

        return false;
    }

    // removing a chain only shrinks the graph: the current reserve still fits, and the signature stays so that the next
    // request's chain of the same structure needs no reserve either
    sampling.samplers.erase(seq_id);
    gf_res_prev_active = nullptr;
    gf_res_prev_active_alt = nullptr;
    gc_clear();

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// arc/graph-reuse: the llama side of the scheduler graph cache (GGML_SCHED_GRAPH_CACHE=<N>, ggml-backend.h). Off (0)
// when the scheduler's cache is off, graph reuse is disabled, lanes (LLAMA_SRV_STAGGER) or lockstep (LLAMA_LOCKSTEP)
// are in use: those swap per-lane device buffers or the scheduler itself, and keep today's gf_res_prev path.
int llama_context::gc_size() {
    if (graph_reuse_disable || !sched) {
        return 0;
    }
    const int n = ggml_backend_sched_graph_cache_size(sched.get());
    if (n <= 0 || lanes.size() > 1 || llama_lockstep_max() > 0) {
        if (!gc_pool.empty()) {
            gc_clear();
        }
        return 0;
    }
    // at least 2: the result of the previous ubatch stays alive across one more build, as with the two arenas
    return std::max(n, 2);
}

void llama_context::gc_clear() {
    for (auto & e : gc_pool) {
        if (e.key != 0 && sched) {
            ggml_backend_sched_graph_cache_drop(sched.get(), e.key);
        }
        if (e.res.get() == gf_res_prev_active) {
            gf_res_prev_active = nullptr;
        }
    }
    gc_pool.clear();
    if (gc_scratch.res.get() == gf_res_prev_active && gf_res_prev_active != nullptr) {
        gf_res_prev_active = nullptr;
    }
    gc_scratch.res.reset();
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    ggml_trace("pa1", ubatch.n_tokens, ubatch.n_tokens > 0 && ubatch.pos != nullptr ? (int64_t) ubatch.pos[0] : -1);   // arc/boundary: memory applied

    const bool ht_on = llama_host_timing_on();
    if (ht_on) {
        ht_us[LLAMA_HOST_TIMING_N_UBATCH]++;
    }

    const int gc_n = gc_size();
    llm_graph_result * res = nullptr;

    if (gc_n > 0) {
        // keyed reuse: the entry whose graph fits these parameters (the one the scheduler holds first), else build into
        // a free or the least recently used entry and store it under a fresh key
        gc_tick++;
        const bool tape_now = spec_tape_mr != nullptr && spec_tape_mr->tape_plan_active(ubatch);
        // prompt chunks rarely repeat (n_kv grows) and would push the decode graphs out of the cache: ubatches with
        // more rows than LLAMA_GRAPH_CACHE_MAX_TOKENS (default 64, 0 = no limit) are built in a scratch entry, unstored
        static const int gc_max_tok = [] { const char * e = getenv("LLAMA_GRAPH_CACHE_MAX_TOKENS"); return e ? atoi(e) : 64; }();
        const bool no_store = tape_now || (gc_max_tok > 0 && (int) ubatch.n_tokens > gc_max_tok);

        gc_entry * hit = nullptr;
        if (!no_store) {
            for (int pass = 0; pass < 2 && hit == nullptr; ++pass) {
                for (auto & e : gc_pool) {
                    if (e.key == 0 || !e.res || ((e.res.get() == gf_res_prev_active) != (pass == 0))) {
                        continue;
                    }
                    if (e.res->can_reuse(graph_params(e.res.get(), ubatch, mctx, gtype))) {
                        hit = &e;
                        break;
                    }
                }
            }
        }

        if (hit != nullptr && hit->res.get() == gf_res_prev_active) {
            gc_n_hit_active++;
            n_reused++;
            res = hit->res.get();
        } else if (hit != nullptr && ggml_backend_sched_graph_cache_use(sched.get(), hit->res->get_gf(), hit->key)) {
            gc_n_hit_cache++;
            n_reused++;
            res = hit->res.get();
            gf_res_prev_active = res;
        } else {
            gc_entry * e = hit;
            if (e != nullptr) {
                gc_n_use_fail++;
            } else if (no_store) {
                e = &gc_scratch;
                if (!e->res) {
                    e->res = std::make_unique<llm_graph_result>(graph_max_nodes());
                }
                gc_n_nostore++;
            } else if ((int) gc_pool.size() < gc_n) {
                gc_pool.emplace_back();
                e = &gc_pool.back();
                e->res = std::make_unique<llm_graph_result>(graph_max_nodes());
            } else {
                for (auto & c : gc_pool) {
                    if (e == nullptr || c.last_use < e->last_use) {
                        e = &c;
                    }
                }
            }
            gc_n_build++;

            llama_ht_scope ht_build(ht_on ? &ht_us[LLAMA_HOST_TIMING_BUILD] : nullptr);
            if (ht_on) {
                ht_us[LLAMA_HOST_TIMING_N_BUILD]++;
            }

            // drop before the reset: the graph's memory is reused and its pointer can repeat
            if (e->key != 0) {
                ggml_backend_sched_graph_cache_drop(sched.get(), e->key);
                e->key = 0;
            }
            res = e->res.get();
            gf_res_prev_active = nullptr;
            res->reset();

            ggml_backend_sched_reset(sched.get());
            ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

            ggml_cgraph * gf = model.build_graph(graph_params(res, ubatch, mctx, gtype));
            if (!gf) {
                LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }

            if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }

            gf_res_prev_active = res;

            // a graph with tape copies is for its ubatch only: never stored, never reused (as spec_tape_res below);
            // nor is a large ubatch's (scratch entry, key stays 0)
            if (!no_store) {
                e->key = ++gc_next_key;
                ggml_backend_sched_graph_cache_store(sched.get(), gf, e->key);
            }
            if (spec_tape_mr != nullptr) {
                if (tape_now) {
                    spec_tape_res.insert(res);
                } else {
                    spec_tape_res.erase(res);
                }
            }
            hit = e;
        }
        hit->last_use = gc_tick;

        // as the reuse path below: a previous async compute may still read the inputs (the cache is off with pipeline
        // copies, so this is only a guard)
        if (res->get_gf() != nullptr && gf_res_prev_active == res && cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        if (llama_gc_stats_on() && gc_tick % 1024 == 0) {
            LLAMA_LOG_WARN("%s: LLAMA_GRAPH_CACHE: ubatches %llu, hit active %d, hit cache %d, use refused %d, built %d (unstored %d), entries %zu of %d\n",
                    __func__, (unsigned long long) gc_tick, gc_n_hit_active, gc_n_hit_cache, gc_n_use_fail, gc_n_build, gc_n_nostore, gc_pool.size(), gc_n);
        }
    } else {

    res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    // speculative tape (opt-in): a graph with tape copies is built for its ubatch only and never reused, and a ubatch
    // that writes the tape always gets its own graph (spec_tape_mr stays nullptr unless the tape was ever armed)
    bool spec_tape_now = false;
    bool spec_tape_block_reuse = false;
    if (spec_tape_mr != nullptr) {
        spec_tape_now         = spec_tape_mr->tape_plan_active(ubatch);
        spec_tape_block_reuse = spec_tape_now || spec_tape_res.count(res) > 0;
    }

    if (!graph_reuse_disable && !spec_tape_block_reuse && gf_res_prev_active == res && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        static const bool pp_reuse_nosync = [] { const char * e = getenv("LLAMA_PP_REUSE_NOSYNC"); return e && atoi(e) != 0; }();
        if (cparams.pipeline_parallel && !pp_reuse_nosync) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
        ggml_trace("pr1", 0, 0);   // arc/boundary: graph reused
    } else {
        llama_ht_scope ht_build(ht_on ? &ht_us[LLAMA_HOST_TIMING_BUILD] : nullptr);
        if (ht_on) {
            ht_us[LLAMA_HOST_TIMING_N_BUILD]++;
        }

        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_trace("sr1", 0, 0);   // arc/boundary: result and scheduler reset
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);
        ggml_trace("pb1", 0, 0);   // arc/boundary: graph built

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        ggml_trace("pl1", 0, 0);   // arc/boundary: scheduler allocation done
        gf_res_prev_active = res;

        if (spec_tape_mr != nullptr) {
            if (spec_tape_now) {
                spec_tape_res.insert(res);
            } else {
                spec_tape_res.erase(res);
            }
        }
    }

    } // gc_n == 0

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();
        llama_ht_scope ht_inputs(ht_on ? &ht_us[LLAMA_HOST_TIMING_INPUTS] : nullptr);

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);
        ggml_trace("pi1", 0, 0);   // arc/boundary: inputs set

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // arc/draft-chain: a pass of a chained draft: the cards record its results and, after pass 0, fill its inputs
    if (dchain.active && !dchain_arm(res, ubatch)) {
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    if (ls_defer_compute) {
        ret = GGML_STATUS_SUCCESS;
        return res;
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (dchain.active) {
        ggml_backend_sched_set_input_nosync(sched.get(), false);
        if (ggml_backend_meta_dchain_pending(dchain.backend)) {
            // the graph was not computed, or it never reached the armed backend
            ggml_backend_meta_dchain_disarm(dchain.backend);
            dchain.fail = true;
            if (status == GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: draft chain: the armed pass %d was not recorded\n", __func__, (int) dchain.pass);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// LLAMA_MTP_HEAD_CHECK=1: argmax of the derived draft head against the full head's, per output row (debug: synchronizes)
static void llama_mtp_head_check(ggml_backend_sched_t sched, const llm_graph_result * res, int32_t n_outputs, const llama_model & model) {
    llama_mtp_draft_head * dh = model.mtp_draft_head.get();
    const ggml_tensor * tl = res->t_logits;
    if (dh == nullptr || tl == nullptr || res->t_logits_ids == nullptr || n_outputs <= 0 || tl->ne[1] != n_outputs) {
        return;
    }
    ggml_backend_sched_synchronize(sched);

    const int64_t nr      = tl->ne[0];
    const bool    per_row = res->t_logits_ids != dh->ids; // rescore: one id map per output row

    std::vector<int32_t> full(n_outputs);
    std::vector<float>   lg((size_t) nr * n_outputs);
    std::vector<int32_t> rid;
    ggml_backend_tensor_get(res->t_head_chk_full, full.data(), 0, full.size()*sizeof(int32_t));
    ggml_backend_tensor_get(tl, lg.data(), 0, lg.size()*sizeof(float));
    if (per_row) {
        rid.resize((size_t) nr * n_outputs);
        ggml_backend_tensor_get(res->t_logits_ids, rid.data(), 0, rid.size()*sizeof(int32_t));
    }

    // the copy's own scores over all its rows (only with a rescore; else they are the logits above)
    const ggml_tensor * tc = res->t_head_chk_coarse != nullptr ? res->t_head_chk_coarse : tl;
    const int64_t       nc = tc->ne[0];
    std::vector<float> cs;
    if (tc != tl) {
        cs.resize((size_t) nc * n_outputs);
        ggml_backend_tensor_get(tc, cs.data(), 0, cs.size()*sizeof(float));
    }
    const float * cbase = tc != tl ? cs.data() : lg.data();

    for (int32_t j = 0; j < n_outputs; ++j) {
        // rank of the full head's argmax among the copy's rows (rows are in ascending id order)
        {
            const int32_t fid = full[j];
            const auto it = std::lower_bound(dh->ids_host.begin(), dh->ids_host.end(), fid);
            int bucket = 6;
            if (nc == dh->n_rows && it != dh->ids_host.end() && *it == fid) {
                const float * crow = cbase + (size_t) j*nc;
                const float   v    = crow[it - dh->ids_host.begin()];
                int64_t rank = 1;
                for (int64_t k = 0; k < nc; ++k) {
                    rank += crow[k] > v ? 1 : 0;
                }
                bucket = rank <= 1 ? 0 : rank <= 4 ? 1 : rank <= 16 ? 2 : rank <= 64 ? 3 : rank <= 256 ? 4 : 5;
            }
            dh->chk_rank[bucket]++;
        }

        const float * row = lg.data() + (size_t) j*nr;
        int64_t best = 0;
        for (int64_t k = 1; k < nr; ++k) {
            if (row[k] > row[best]) {
                best = k;
            }
        }
        const int32_t id = per_row ? rid[(size_t) j*nr + best] : dh->ids_host[best];
        const int32_t fid = full[j];
        dh->chk_rows++;
        if (id != fid) {
            dh->chk_diff++;
            if (fid >= 0 && (size_t) fid < dh->in_list.size() && dh->in_list[fid]) {
                dh->chk_diff_in_list++;
            }
        }
    }
    if (dh->chk_rows >= dh->chk_next_log) {
        dh->log_check("running");
        dh->chk_next_log = dh->chk_rows + 1000;
    }
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    struct trace_scope { int64_t n, c; ~trace_scope() { ggml_trace("dec1", n, c); } } trs { (int64_t) batch_inp.tokens.size(), (int64_t) (((uintptr_t) this >> 4) & 0xffff) };
    ggml_trace("dec0", trs.n, trs.c);
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    // LLAMA_HOST_TIMING=1: wall time of the whole call, and synchronize() calls inside it are not counted as SYNC
    const bool ht_on = llama_host_timing_on();
    struct ht_decode_guard {
        bool & flag;
        explicit ht_decode_guard(bool & fl, bool on) : flag(fl) { if (on) { flag = true; } }
        ~ht_decode_guard() { flag = false; }
    } ht_guard(ht_in_decode, ht_on);
    llama_ht_scope ht_decode(ht_on ? &ht_us[LLAMA_HOST_TIMING_DECODE] : nullptr);
    const int64_t ht_t_prep0 = ht_on ? ggml_time_us() : 0;
    if (ht_on) {
        ht_us[LLAMA_HOST_TIMING_N_DECODE]++;
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    // llama_set_logits_topk: the candidates of the previous decode are gone with its compute buffer
    topk_live  = false;
    topk_full  = false;
    topk_built = false;

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    if (ht_on) {
        ht_us[LLAMA_HOST_TIMING_PREP]      += ggml_time_us() - ht_t_prep0;
        ht_us[LLAMA_HOST_TIMING_N_TOKENS]  += n_tokens_all;
        ht_us[LLAMA_HOST_TIMING_N_OUTPUTS] += n_outputs_all;
    }

    ggml_trace("dh1", n_tokens_all, n_outputs_all);   // arc/boundary: batch split, memory prepared, output buffer reserved
    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    ggml_trace("dw1", state_src != nullptr ? 1 : 0, inject_src != nullptr ? 1 : 0);   // arc/boundary: waited for the source contexts
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && (int64_t) n_tokens_all > h_nextn_dev->ne[1] - (int64_t) cparams.n_seq_max) {
        // gen-overlap r3: a lane's h_nextn rows are sized by llama_set_lanes(n_rows)
        LLAMA_LOG_ERROR("%s: batch of %d tokens exceeds the h_nextn rows of lane %d (%lld)\n", __func__, (int) n_tokens_all, lane_cur,
                (long long) (h_nextn_dev->ne[1] - (int64_t) cparams.n_seq_max));
        return -1;
    }
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    // gen-overlap r2 (llama_set_backend_direct): from here to the end of the ubatch loop the device work of this
    // context runs on the calling thread (the waits on the source contexts above stay on the worker path)
    std::optional<direct_scope> dsc;
    if (backend_direct) {
        dsc.emplace(this);
    }

    // G8 lockstep: the loop body in three pieces (count the outputs, failure cleanup, output reads), so that two small
    // ubatches can be prepared one after the other, computed split by split, and read in order
    const auto ls_count = [&](const llama_ubatch & ubatch) {
        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;

            // llama_set_ids_readback: logits_dev rows of this ubatch (read by the graph input when it is set)
            ids_row0       = ids_rows_seen;
            ids_rows_seen += n_outputs_new;
        }
    };
    const auto ls_fail = [&](const llama_ubatch & ubatch, ggml_status status) -> int {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        return -3;
    };
    const auto ls_post = [&](const llm_graph_result * res, const llama_ubatch & ubatch) {
        llama_ht_scope ht_output(ht_on ? &ht_us[LLAMA_HOST_TIMING_OUTPUT] : nullptr);

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        // arc/draft-chain: the passes of a chained draft leave their logits and hidden rows on the cards
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers) && !dchain.active) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            // LLAMA_HOST_TIMING=1: a marker on the output device just before the read-back (see synchronize())
            if (ht_on) {
                ggml_backend_dev_t dev_res = ggml_backend_get_device(backend_res);
                if (dev_res != ev_ht_out_dev) {
                    ev_ht_out.reset(dev_res ? ggml_backend_event_new(dev_res) : nullptr);
                    ev_ht_out_dev = dev_res;
                }
                if (ev_ht_out) {
                    ggml_backend_event_record(ev_ht_out.get(), backend_res);
                    ev_ht_out_recorded = true;
                }
            }

            // llama_set_ids_readback: the graph wrote this ubatch's logits to logits_dev rows
            // n_outputs_prev .. n_outputs_prev + n_outputs - 1 and computed their argmax codes (build_ids_dev);
            // read back the codes, and in mode 1 leave the logits on the device until they are asked for
            ggml_tensor * t_ids = ids_mode != 0 ? res->t_ids : nullptr;
            const bool ids_fits = t_ids != nullptr && ggml_nelements(t_ids) == n_outputs &&
                                  n_outputs_prev + n_outputs <= ids_cap &&
                                  (size_t) (n_outputs_prev + n_outputs) <= ids_code.size();
            // llama_set_logits_host (the active lane): no rows stay on the card, the logits are read back with the decode
            // as for a ubatch that does not fit (queued under the lane tag; no later read-back of a row is needed)
            const bool ids_ub = ids_fits && !logits_host;
            if (ids_fits && logits_host && ids_mode == 1 && ht_on) {
                ht_us[LLAMA_HOST_TIMING_N_HOST_ROWS] += n_outputs;
            }
            if (ids_ub) {
                ggml_backend_t backend_ids = ggml_backend_sched_get_tensor_backend(sched.get(), t_ids);
                GGML_ASSERT(backend_ids != nullptr);
                ggml_backend_tensor_get_async(backend_ids, t_ids, ids_code.data() + n_outputs_prev, 0, n_outputs*sizeof(int32_t));
                for (int64_t i = 0; i < n_outputs; ++i) {
                    ids_have[n_outputs_prev + i]    = 1;
                    ids_dev_row[n_outputs_prev + i] = ids_mode == 1 ? (int32_t) (n_outputs_prev + i) : -1;
                }
                if (ids_mode == 1) {
                    if (ht_on) {
                        ht_us[LLAMA_HOST_TIMING_N_IDS_ROWS] += n_outputs;
                    }
                } else {
                    ids_check_pending = true;
                }
            }

            // llama_set_logits_topk (LLAMA_DEV_TOPK): a decode with all its outputs in this ubatch lists each card's
            // candidates instead of reading the logits back (they stay in the compute buffer until the next decode)
            bool topk_ub = false;
            if (topk_k > 0 && ids_mode == 0 && !ids_ub && n_outputs > 0 && n_outputs_prev == 0 && n_outputs == n_outputs_all &&
                    t_logits->ne[0] == n_vocab && t_logits->ne[1] == n_outputs) {
                const int np = ggml_backend_meta_rows_topk(backend_res, t_logits, n_outputs, topk_k, LLAMA_TOPK_CAP,
                                                           topk_parts, (int) (sizeof(topk_parts)/sizeof(topk_parts[0])));
                if (np > 0) {
                    topk_ub       = true;
                    topk_live     = true;
                    topk_full     = false;
                    topk_built    = false;
                    topk_nparts   = np;
                    topk_nrows    = n_outputs;
                    topk_t_logits = t_logits;
                    topk_backend  = backend_res;
                    topk_src.resize(n_outputs);
                    for (int64_t r = 0; r < n_outputs; ++r) {
                        topk_src[r] = (int32_t) r;
                    }
                    if (ht_on) {
                        ht_us[LLAMA_HOST_TIMING_LOGITS_BYTES] += (int64_t) np * n_outputs * (16 + 8*LLAMA_TOPK_CAP);
                    }
                }
            }

            if (n_outputs && (!ids_ub || ids_mode == 2) && !topk_ub) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                if (ht_on) {
                    ht_us[LLAMA_HOST_TIMING_LOGITS_BYTES] += n_outputs*n_vocab*(int64_t) sizeof(float);
                }
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn &&
                    !dchain.active) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        if (res->t_head_chk_full != nullptr && n_outputs > 0) {
            llama_mtp_head_check(sched.get(), res, n_outputs, model);
        }

        // llama_set_mtp_chain: the tokens the chained steps fed on (read by llama_get_mtp_chain_fed after a sync)
        if (res->t_chain_fed != nullptr) {
            mtp_chain_fed.resize(ggml_nelements(res->t_chain_fed));
            ggml_backend_t backend_fed = ggml_backend_sched_get_tensor_backend(sched.get(), res->t_chain_fed);
            GGML_ASSERT(backend_fed != nullptr);
            ggml_backend_tensor_get_async(backend_fed, res->t_chain_fed, mtp_chain_fed.data(), 0, mtp_chain_fed.size()*sizeof(int32_t));
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
        ggml_trace("po1", n_outputs, ubatch.n_tokens);   // arc/boundary: output reads queued
    };

    const int  ls_max = llama_lockstep_max();
    const bool ls_on  = ls_max > 0 && sched_alt && !cparams.pipeline_parallel;
    bool ls_more = true;
    while (ls_more) {
        const auto & ubatch = mctx->get_ubatch();
        ls_count(ubatch);

        ggml_status status;
        const bool ls_try = ls_on && (int) ubatch.n_tokens <= ls_max;

        ls_defer_compute = ls_try;
        auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        ls_defer_compute = false;
        if (!res) {
            return ls_fail(ubatch, status);
        }
        if (!ls_try) {
            ls_post(res, ubatch);
            ls_more = mctx->next();
            continue;
        }

        // the first ubatch is prepared (memory applied, graph built or reused, inputs set); look for a partner
        const int32_t n_outputs_a = n_outputs;
        ls_more = mctx->next();
        const llama_ubatch * ubatch_b = ls_more ? &mctx->get_ubatch() : nullptr;
        if (ubatch_b == nullptr || (int) ubatch_b->n_tokens > ls_max) {
            status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
            if (status != GGML_STATUS_SUCCESS) {
                return ls_fail(ubatch, status);
            }
            ls_post(res, ubatch);
            continue;
        }

        ls_swap();
        ls_count(*ubatch_b);
        const int32_t n_outputs_b = n_outputs;
        ls_defer_compute = true;
        auto * res_b = process_ubatch(*ubatch_b, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        ls_defer_compute = false;
        if (!res_b) {
            ls_swap();
            ls_fail(ubatch, status);
            return ls_fail(*ubatch_b, status);
        }
        status = graph_compute_lockstep(true);
        ls_swap();
        if (status != GGML_STATUS_SUCCESS) {
            ls_fail(ubatch, status);
            return ls_fail(*ubatch_b, status);
        }
        n_ls_pairs++;

        n_outputs = n_outputs_a;
        ls_post(res, ubatch);
        ls_swap();
        n_outputs = n_outputs_b;
        ls_post(res_b, *ubatch_b);
        ls_swap();

        ls_more = mctx->next();
    }

    // gen-overlap r2: the direct scope (if any) also covers the event records below: in direct mode they are barriers
    // on the queue (ggml_backend_sycl_event_record drops the worker position of the event)

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // arc/draft-chain: the output row of every batch index of this pass (before the reorder below)
    if (dchain.active && !dchain.fail && dchain.pass < (int32_t) dchain.row_of_batch.size()) {
        const auto & out_ids = balloc->get_out_ids();
        auto &       rows    = dchain.row_of_batch[dchain.pass];
        rows.assign(batch_inp.tokens.size(), -1);
        for (size_t i = 0; i < out_ids.size(); ++i) {
            if (out_ids[i] >= 0 && (size_t) out_ids[i] < rows.size()) {
                rows[out_ids[i]] = (int32_t) i;
            }
        }
        dchain.pass++;
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        llama_ht_scope ht_output(ht_on ? &ht_us[LLAMA_HOST_TIMING_OUTPUT] : nullptr);

        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    // llama_set_ids_readback / LLAMA_HOST_TIMING: per output row state of the new decode (host-only vectors;
    // ids_code, the read-back target, is sized once in set_ids_readback and not touched here)
    ids_rows_seen     = 0;
    ids_row0          = 0;
    ids_check_pending = false;
    if (ids_mode != 0 || llama_host_timing_on()) {
        const size_t n = cparams.n_outputs_max;
        if (ids_used.size() != n) {
            ids_used.assign(n, 0);
        } else {
            std::fill(ids_used.begin(), ids_used.end(), 0);
        }
        if (ids_mode != 0) {
            std::fill(ids_have.begin(),    ids_have.end(),    0);
            std::fill(ids_dev_row.begin(), ids_dev_row.end(), -1);
        }
    }

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }

        // llama_set_ids_readback: the row state moves with the row (a row still on the device keeps its logits_dev
        // row; the host data swapped above for it is not used)
        if (i0 < ids_used.size() && i1 < ids_used.size()) {
            std::swap(ids_used[i0], ids_used[i1]);
        }
        if (i0 < ids_have.size() && i1 < ids_have.size()) {
            std::swap(ids_code[i0],    ids_code[i1]);
            std::swap(ids_have[i0],    ids_have[i1]);
            std::swap(ids_dev_row[i0], ids_dev_row[i1]);
        }
        // llama_set_logits_topk: a row keeps its card results (its host logits, if read later, are placed by topk_src)
        if (topk_live && !topk_full && i0 < topk_src.size() && i1 < topk_src.size()) {
            std::swap(topk_src[i0], topk_src[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

// LLAMA_MTP_HEAD_DEVICE (draft head copies on another device than the LM head, see llama_model::mtp_draft_head_init):
// every tensor with a buffer that a draft graph reads must be on a device this context has a backend for, else the
// scheduler aborts ("pre-allocated tensor ... in a buffer ... that cannot run the operation"); and no weight may sit on
// the LM head's device, else its op runs there (a hop per draft step). Throws with the tensor named instead of either.
// Returns one line on where the graph's weights are, for the load log.
static std::string llama_mtp_head_device_check(ggml_cgraph * gf, const std::vector<ggml_backend_t> & backends,
        const llama_mtp_draft_head & dh) {
    std::unordered_set<const ggml_tensor *> seen;
    std::map<std::string, std::pair<int, size_t>> per_dev; // device name -> weight tensors, bytes
    std::string on_head;
    auto visit = [&](const ggml_tensor * t) {
        if (t == nullptr || !seen.insert(t).second) {
            return;
        }
        const ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
        ggml_backend_buffer_t buf = base->buffer;
        if (buf == nullptr) {
            return; // a compute tensor: the scheduler places it
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
        bool readable = false;
        for (ggml_backend_t b : backends) {
            if (ggml_backend_supports_buft(b, buft)) {
                readable = true;
                break;
            }
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        const char * dev_name = ggml_backend_buffer_is_host(buf) || dev == nullptr ? "host" : ggml_backend_dev_name(dev);
        if (!readable) {
            throw std::runtime_error(format("LLAMA_MTP_HEAD_DEVICE: a draft graph reads '%s' (%.1f MiB, buffer %s on %s), "
                    "and the draft context has no backend for that device: the scheduler would abort; load refused",
                    base->name, ggml_nbytes(base) / 1048576.0, ggml_backend_buffer_name(buf), dev_name));
        }
        if (ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return; // KV cache, inputs, samplers' state: on this context's own devices
        }
        auto & e = per_dev[dev_name];
        e.first  += 1;
        e.second += ggml_nbytes(base);
        if (dev != nullptr && dev == dh.dev_head && !ggml_backend_buffer_is_host(buf)) {
            on_head += on_head.empty() ? "" : ", ";
            on_head += base->name;
        }
    };
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        visit(node);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            visit(node->src[j]);
        }
    }
    if (!on_head.empty()) {
        throw std::runtime_error(format("LLAMA_MTP_HEAD_DEVICE: a draft graph reads weights on %s, the LM head's device "
                "(%s): their ops would run there every draft step; pass -devd %s so that the draft model sits on the "
                "draft head's device; load refused", ggml_backend_dev_name(dh.dev_head), on_head.c_str(),
                ggml_backend_dev_name(dh.dev)));
    }
    std::string txt;
    for (const auto & [name, e] : per_dev) {
        txt += format("%s%s %d (%.1f MiB)", txt.empty() ? "" : ", ", name.c_str(), e.first, e.second / 1048576.0);
    }
    return txt;
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    gc_clear();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // LLAMA_MTP_HEAD_DEVICE: before the scheduler sees the graph (it aborts on a tensor no backend can read)
    if (gf && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.mtp_draft_head && model.mtp_draft_head->dev != nullptr) {
        const std::string where = llama_mtp_head_device_check(gf, backend_ptrs, *model.mtp_draft_head);
        if (mtp_hdev_log_pending) {
            mtp_hdev_log_pending = false;
            LLAMA_LOG_WARN("%s: LLAMA_MTP_HEAD_DEVICE: draft graph (%u tokens, %u outputs, %s) reads weights on: %s; none on %s "
                    "(the LM head's device)\n", __func__, n_tokens, n_outputs,
                    sampling.samplers.empty() ? "no backend samplers yet: full head copy" : "backend samplers: draft head copy",
                    where.c_str(), ggml_backend_dev_name(model.mtp_draft_head->dev_head));
        }
    }

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.logits_dev      =*/ ids_mode != 0 ? logits_dev : nullptr,
        /*.logits_dev_row0 =*/ ids_mode != 0 ? &ids_row0  : nullptr,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    llama_ht_scope ht_compute(llama_host_timing_on() ? &ht_us[LLAMA_HOST_TIMING_COMPUTE] : nullptr);

    int n_threads       = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // GLM bug pass I4 (5 Nov 2026): a compute buffer that grows after load means the reserve missed a graph shape,
    // and a card loaded near full is lost mid-run. Say when, with the graph's shape, so the shape can be reserved.
    {
        static std::map<const llama_context *, std::vector<size_t>> seen_all;
        auto & seen = seen_all[this];
        if (seen.size() != backend_ptrs.size()) {
            seen.assign(backend_ptrs.size(), 0);
            for (size_t i = 0; i < backend_ptrs.size() && i < backend_buf_exp_size.size(); ++i) {
                seen[i] = backend_buf_exp_size[i];
            }
        }
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t cur = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (cur > seen[i]) {
                const ggml_tensor * last = ggml_graph_n_nodes(gf) > 0 ? ggml_graph_node(gf, -1) : nullptr;
                LLAMA_LOG_WARN("%s: compute buffer %s grew %.1f -> %.1f MiB (graph %d nodes, batched %d, last node %s ne0 %lld ne1 %lld)\n",
                    __func__, ggml_backend_name(backend_ptrs[i]), seen[i] / 1048576.0, cur / 1048576.0, ggml_graph_n_nodes(gf), (int) batched,
                    last ? last->name : "-", last ? (long long) last->ne[0] : 0LL, last ? (long long) last->ne[1] : 0LL);
                seen[i] = cur;
            }
        }
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    direct_scope dsc(this); // gen-overlap r2
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    direct_scope dsc(this); // gen-overlap r2
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            gc_clear();
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

//
// gen-overlap r2 (LLAMA_SRV_STAGGER, 20 Nov 2026): lanes and direct backend mode
//
// A lane is a second (third, ...) set of the per-decode host state of this context: the output buffer with its views
// and the output id mapping, and the h_nextn device rows (the MTP drafter reads the rows of the lane's last verify).
// The memory module, the scheduler and its compute buffers are shared by all lanes. That is safe when every device runs
// the work that touches its memory in call order (GGML_SCHED_ORDERED + GGML_SYCL_WORKER, as for the pipelined prompt
// batches): a later lane's graph on card k runs after the earlier lane's graph on card k and after the read job that
// copies its output to card k+1. A lane switch therefore invalidates graph reuse (the scheduler's splits belong to the
// last allocated graph) and tells the backends the lane number as their sync tag (GGML_SYCL_SYNC_OWN), so that
// synchronize() waits for the active lane's jobs only.

void llama_context::lane_swap(lane_state & l) {
    std::swap(buf_output,      l.buf_output);
    std::swap(logits,          l.logits);
    std::swap(embd,            l.embd);
    std::swap(embd_nextn,      l.embd_nextn);
    std::swap(embd_layer_inp,  l.embd_layer_inp);
    std::swap(embd_batch_idxs, l.embd_batch_idxs);
    std::swap(sampling.logits,           l.s_logits);
    std::swap(sampling.sampled,          l.s_sampled);
    std::swap(sampling.probs,            l.s_probs);
    std::swap(sampling.candidates,       l.s_candidates);
    std::swap(sampling.logits_count,     l.s_logits_count);
    std::swap(sampling.probs_count,      l.s_probs_count);
    std::swap(sampling.candidates_count, l.s_candidates_count);
    std::swap(n_outputs,       l.n_outputs);
    std::swap(output_ids,      l.output_ids);
    std::swap(output_swaps,    l.output_swaps);
    std::swap(ctx_h_nextn_dev, l.ctx_h_nextn_dev);
    std::swap(buf_h_nextn_dev, l.buf_h_nextn_dev);
    std::swap(h_nextn_dev,     l.h_nextn_dev);
    std::swap(ev_h_nextn_written, l.ev_h_nextn_written);
    std::swap(ev_h_nextn_read,    l.ev_h_nextn_read);
    std::swap(ev_h_nextn_written_recorded, l.ev_h_nextn_written_recorded);
    std::swap(ev_h_nextn_read_recorded,    l.ev_h_nextn_read_recorded);
    std::swap(n_queued_tokens,    l.n_queued_tokens);
    std::swap(t_compute_start_us, l.t_compute_start_us);
    // stagger-chain: the release's ids read-back state (llama_set_ids_readback) and the host-timing read-back marker.
    // Without this the lanes shared the logits_dev rows, the argmax codes and the "row still on the card" map: lane B's
    // decode overwrote lane A's rows before A's step was collected (LLAMA_SRV_SPEC_IDS_ONLY + LLAMA_SRV_STAGGER), and
    // synchronize() of lane A waited for lane B's marker under LLAMA_HOST_TIMING
    std::swap(ids_cap,            l.ids_cap);
    std::swap(ctx_logits_dev,     l.ctx_logits_dev);
    std::swap(buf_logits_dev,     l.buf_logits_dev);
    std::swap(logits_dev,         l.logits_dev);
    std::swap(ids_row0,           l.ids_row0);
    std::swap(ids_rows_seen,      l.ids_rows_seen);
    std::swap(ids_check_pending,  l.ids_check_pending);
    std::swap(ids_code,           l.ids_code);
    std::swap(ids_have,           l.ids_have);
    std::swap(ids_dev_row,        l.ids_dev_row);
    std::swap(ids_used,           l.ids_used);
    std::swap(ev_ht_out,          l.ev_ht_out);
    std::swap(ev_ht_out_dev,      l.ev_ht_out_dev);
    std::swap(ev_ht_out_recorded, l.ev_ht_out_recorded);
    std::swap(logits_host,        l.logits_host);
}

// stagger-chain: logits rows of a lane > 0 for the device argmax read-back (called with that lane active).
// n_rows < 2: none (that lane reads its logits back as without the read-back; no argmax codes are used for it)
bool llama_context::lane_ids_alloc(int32_t n_rows) {
    logits_dev = nullptr;
    buf_logits_dev.reset();
    ctx_logits_dev.reset();
    ids_cap = 0;
    ids_code.clear();
    ids_have.clear();
    ids_dev_row.clear();
    ids_used.clear();
    ids_check_pending = false;
    if (ids_mode == 0 || n_rows < 2) {
        return true;
    }
    ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr) {
        return false;
    }
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_logits_dev.reset(ggml_init(params));
    logits_dev = ggml_new_tensor_2d(ctx_logits_dev.get(), GGML_TYPE_F32, model.vocab.n_tokens(), (int64_t) n_rows + 1);
    ggml_set_name(logits_dev, "logits_dev");
    buf_logits_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_logits_dev.get(), ggml_backend_dev_buffer_type(dev)));
    if (!buf_logits_dev) {
        logits_dev = nullptr;
        ctx_logits_dev.reset();
        return false;
    }
    const size_t n = cparams.n_outputs_max;
    ids_code.assign(n, 0);
    ids_have.assign(n, 0);
    ids_dev_row.assign(n, -1);
    ids_used.assign(n, 0);
    ids_cap = n_rows;
    return true;
}

void llama_context::lane_set_tag(int32_t tag) {
    std::vector<void (*)(int)> done;
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto * fn = (void (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_sync_tag");
        if (fn && std::find(done.begin(), done.end(), fn) == done.end()) {
            fn(tag);
            done.push_back(fn);
        }
    }
}

int32_t llama_context::h_nextn_seq_row0() const {
    return h_nextn_dev != nullptr ? (int32_t) (h_nextn_dev->ne[1] - (int64_t) cparams.n_seq_max) : (int32_t) cparams.n_batch;
}

bool llama_context::set_lanes(int32_t n_lanes, int32_t n_rows) {
    if (n_lanes < 1 || !lanes.empty() || cparams.pipeline_parallel || layer_inp_dev != nullptr || sched_alt) {
        LLAMA_LOG_WARN("%s: lanes not available (n_lanes = %d, existing = %zu, pipeline_parallel = %d, layer input buffer = %d, lockstep = %d)\n",
                __func__, n_lanes, lanes.size(), (int) cparams.pipeline_parallel, (int) (layer_inp_dev != nullptr), (int) (bool) sched_alt);
        return false;
    }
    if (n_lanes == 1) {
        return true;
    }
    synchronize();
    lanes.resize(n_lanes);
    lane_cur  = 0;
    lane_rows = n_rows > 0 ? std::min<int32_t>(n_rows, (int32_t) cparams.n_batch) : 0;
    const bool nextn_dev = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    for (int32_t k = 1; k < n_lanes; k++) {
        // lane k starts empty: its output buffer is allocated by its first decode (output_reserve)
        lanes[k].embd_layer_inp.assign(embd_layer_inp.size(), buffer_view<float>{nullptr, 0});
        if (nextn_dev) {
            set_lane(k);
            const bool ok = h_nextn_dev_alloc() && cparams.embeddings_nextn_dev;
            set_lane(0);
            if (!ok) {
                LLAMA_LOG_ERROR("%s: lane %d: the h_nextn device rows could not be allocated\n", __func__, k);
                return false;
            }
        }
        if (ids_mode != 0) {
            // stagger-chain: own logits rows per lane for the device argmax read-back (LLAMA_LANE_IDS_ROWS, default 8,
            // ~0.95 MiB per row for a 248K vocabulary on the output device; 0 = lanes > 0 read their logits back)
            static const int32_t ids_rows_lane = [] { const char * e = getenv("LLAMA_LANE_IDS_ROWS"); return e ? atoi(e) : 8; }();
            const int32_t rows = (int32_t) std::min<int64_t>(ids_rows_lane, ids_cap);
            set_lane(k);
            const bool ok = lane_ids_alloc(rows);
            set_lane(0);
            if (!ok) {
                LLAMA_LOG_ERROR("%s: lane %d: the logits rows of the argmax read-back (%d rows) could not be allocated\n", __func__, k, (int) rows);
                return false;
            }
            LLAMA_LOG_INFO("%s: lane %d: argmax read-back with %d logits rows on the card\n", __func__, k, rows >= 2 ? (int) rows : 0);
        }
    }
    LLAMA_LOG_INFO("%s: %d lanes (memory and compute buffers shared; per lane: outputs%s)\n", __func__, n_lanes,
            nextn_dev ? " + h_nextn device rows" : "");
    return true;
}

bool llama_context::set_lane(int32_t lane) {
    if (lanes.empty()) {
        return lane == 0;
    }
    if (lane < 0 || lane >= (int32_t) lanes.size()) {
        return false;
    }
    if (lane == lane_cur) {
        return true;
    }
    lane_swap(lanes[lane_cur]); // the active state goes to its own entry
    lane_swap(lanes[lane]);     // and the new lane's state comes in
    lane_cur = lane;
    gf_res_prev_active = nullptr; // the scheduler's splits belong to the last allocated graph: no reuse across lanes
    lane_set_tag(lane);
    return true;
}

void llama_context::set_backend_direct(bool direct) {
    synchronize();
    direct_fns.clear();
    if (direct) {
        for (const auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto * fn = reg ? (void (*)(bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_direct") : nullptr;
            if (fn && std::find(direct_fns.begin(), direct_fns.end(), fn) == direct_fns.end()) {
                direct_fns.push_back(fn);
            }
        }
    }
    backend_direct = direct && !direct_fns.empty();
    // the context whose h_nextn rows this one reads moves its row copies to the same mode (get/set_h_nextn_rows)
    if (cparams.ctx_state_src != nullptr) {
        cparams.ctx_state_src->h_nextn_reader = backend_direct ? this : nullptr;
    }
    LLAMA_LOG_INFO("%s: direct backend mode %s (%zu registries)%s\n", __func__, backend_direct ? "on" : "off", direct_fns.size(),
            cparams.ctx_state_src != nullptr ? ", h_nextn row copies of the source context follow" : "");
}

bool llama_set_lanes(llama_context * ctx, int32_t n_lanes, int32_t n_rows) {
    return ctx->set_lanes(n_lanes, n_rows);
}

int32_t llama_get_embeddings_nextn_seq_row0(const llama_context * ctx) {
    return ctx->h_nextn_seq_row0();
}

bool llama_set_lane(llama_context * ctx, int32_t lane) {
    return ctx->set_lane(lane);
}

void llama_set_logits_host(llama_context * ctx, bool on) {
    ctx->set_logits_host(on);
}

int32_t llama_get_lane(const llama_context * ctx) {
    return ctx->get_lane();
}

void llama_set_backend_direct(llama_context * ctx, bool direct) {
    ctx->set_backend_direct(direct);
}

//
// speculative tape (opt-in, see llama.h)
//

llama_memory_recurrent * llama_context::spec_tape_mem() {
    if (spec_tape_mr != nullptr) {
        return spec_tape_mr;
    }
    // only the qwen4exp recurrent layers (conv + gated delta net + PLE history) are handled by the rebuild graph
    if (model.arch != LLM_ARCH_QWEN4EXP || !memory) {
        return nullptr;
    }
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get());
    if (hyb == nullptr) {
        return nullptr;
    }
    spec_tape_mr = hyb->get_mem_recr();
    return spec_tape_mr;
}

// run a small graph of the speculative tape (rebuild, device checkpoint save / restore) on the scheduler of the context;
// the decode graph's allocation is given up, the next decode builds and allocates its graph again
int32_t llama_context::spec_tape_run(const std::function<ggml_cgraph * (ggml_context *)> & build) {
    // gen-overlap r3 (B70-R20: device-checkpoint save 200-490 ms per edit request under LLAMA_SRV_STAGGER): with
    // lanes the leading wait is not needed either (call order per card protects the shared compute buffer, as for
    // the lanes' decodes), and it waited for this sequence's tape rebuild queued at the last collect, which sits
    // behind the other lanes' queued verify work
    if (lanes.size() <= 1) {
        synchronize();
    }

    const size_t n_tensors = 65536;
    const size_t buf_size  = ggml_tensor_overhead()*n_tensors + ggml_graph_overhead_custom(LLAMA_TAPE_RB_GRAPH_NODES, false);
    std::vector<uint8_t> buf(buf_size);

    ggml_init_params ip = { buf_size, buf.data(), /*no_alloc =*/ true };
    ggml_context_ptr ctx0 { ggml_init(ip) };
    if (!ctx0) {
        return llama_memory_recurrent::TAPE_E_GRAPH;
    }

    ggml_cgraph * gf = build(ctx0.get());
    if (gf == nullptr) {
        return llama_memory_recurrent::TAPE_E_GRAPH;
    }

    gf_res_prev_active = nullptr;
    spec_tape_res.clear();

    ggml_backend_sched_reset(sched.get());
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        ggml_backend_sched_reset(sched.get());
        return llama_memory_recurrent::TAPE_E_GRAPH;
    }

    // gen-overlap r2: with lanes (LLAMA_SRV_STAGGER) the tape / device-checkpoint graph is queued, not waited for: its
    // jobs carry private copies of the graph and run in call order on every card, so the following verify or
    // rebuild of this sequence sees its result; waiting here waited for the other lanes' work queued before it
    // (B70-R17: ckpt-save 33 -> 689 ms per edit request)
    const ggml_status st = lanes.size() > 1
        ? ggml_backend_sched_graph_compute_async(sched.get(), gf)
        : ggml_backend_sched_graph_compute(sched.get(), gf);
    ggml_backend_sched_reset(sched.get());

    return st == GGML_STATUS_SUCCESS ? (int32_t) llama_memory_recurrent::TAPE_OK : (int32_t) llama_memory_recurrent::TAPE_E_GRAPH;
}

int32_t llama_context::spec_tape_rebuild(llama_seq_id seq_id, uint32_t n_keep, bool keep_armed) {
    llama_memory_recurrent * mr = spec_tape_mr;
    if (mr == nullptr || seq_id < 0 || (size_t) seq_id >= mr->tape_arms.size()) {
        return llama_memory_recurrent::TAPE_E_NOT_ARMED;
    }

    // with a device checkpoint the old state is read from it (the cache holds the verify batch state);
    // without, the host checkpoint has been loaded into the cell
    const auto & arm = mr->tape_arms[seq_id];
    const bool from_save = arm.on && arm.dev_saved;

    uint32_t cell = 0;
    int32_t rc = llama_memory_recurrent::TAPE_OK;
    if (from_save) {
        if (arm.bad || n_keep == 0 || n_keep > arm.n_seen || n_keep > arm.n_rows) {
            return llama_memory_recurrent::TAPE_E_INCOMPLETE;
        }
        // B70-C30: the tail cell may have been moved by another ubatch's cell re-order since the save
        if (mr->tape_follow_tail(seq_id) < 0) {
            return llama_memory_recurrent::TAPE_E_CELL;
        }
        rc = mr->tape_check_saved(seq_id, cell);
    } else {
        rc = mr->tape_check(seq_id, n_keep, cell);
    }
    if (rc != llama_memory_recurrent::TAPE_OK) {
        return rc;
    }

    // B70-C43: one graph holds the ops of at most llama_tape_rb_segs_per_part() verify ubatches ("segments") over every
    // recurrent layer; a rebuild over more runs in several parts, each its own graph compute (llama-tape-rebuild.h)
    std::vector<llama_tape_rb_seg> segs;
    if (!llama_qwen4exp_tape_cover(*mr, seq_id, n_keep, segs)) {
        return llama_memory_recurrent::TAPE_E_INCOMPLETE;
    }
    uint32_t n_layer_tape = 0;
    for (const auto & t : mr->tape) {
        n_layer_tape += t.x != nullptr ? 1 : 0;
    }
    const auto parts = llama_tape_rb_parts((uint32_t) segs.size(), llama_tape_rb_segs_per_part(n_layer_tape, LLAMA_TAPE_RB_GRAPH_NODES));
    if (parts.empty()) {
        return llama_memory_recurrent::TAPE_E_GRAPH;
    }

    for (const auto & [seg0, seg1] : parts) {
        rc = spec_tape_run([&](ggml_context * ctx0) {
            return llama_qwen4exp_tape_rebuild_graph(ctx0, model, *mr, seq_id, cell, n_keep, from_save, seg0, seg1);
        });
        if (rc != llama_memory_recurrent::TAPE_OK) {
            // the cell may be half written: the caller restores the checkpoint (host or device) before its fallback
            return rc;
        }
    }

    spec_tape_n_rebuilds++;
    spec_tape_n_parts += parts.size();
    spec_tape_n_segs  += segs.size();
    spec_tape_max_segs = std::max<uint64_t>(spec_tape_max_segs, segs.size());
    if (parts.size() > 1) {
        spec_tape_n_split++;
    }

    mr->tape_commit(seq_id, cell, n_keep, keep_armed);

    return llama_memory_recurrent::TAPE_OK;
}

// copy the recurrent rows of one cache row into / out of the device checkpoint of seq_id
static ggml_cgraph * llama_spec_tape_save_graph(ggml_context * ctx0, const llama_memory_recurrent & mr, llama_seq_id seq_id,
        uint32_t cache_row, bool to_save) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 4096, false);
    for (size_t il = 0; il < mr.tape.size(); ++il) {
        const auto & t = mr.tape[il];
        if (t.x == nullptr) {
            continue;
        }
        const std::pair<ggml_tensor *, ggml_tensor *> pairs[3] = {
            { mr.s_l[il], t.save_s }, { mr.r_l[il], t.save_r }, { mr.p_l[il], t.save_p },
        };
        for (const auto & [cache, save] : pairs) {
            if (cache == nullptr) {
                continue;
            }
            if (save == nullptr || save->ne[0] != cache->ne[0] || save->type != cache->type) {
                return nullptr;
            }
            ggml_tensor * c = ggml_view_1d(ctx0, cache, cache->ne[0], (size_t) cache_row*cache->nb[1]);
            ggml_tensor * v = ggml_view_1d(ctx0, save,  save->ne[0],  (size_t) seq_id*save->nb[1]);
            ggml_build_forward_expand(gf, to_save ? ggml_cpy(ctx0, c, v) : ggml_cpy(ctx0, v, c));
        }
    }
    return gf;
}

int32_t llama_context::spec_tape_save(llama_seq_id seq_id) {
    llama_memory_recurrent * mr = spec_tape_mr;
    if (mr == nullptr) {
        return llama_memory_recurrent::TAPE_E_NOT_ARMED;
    }
    int32_t rc = mr->tape_save_alloc();
    if (rc != llama_memory_recurrent::TAPE_OK) {
        return rc;
    }

    uint32_t  src_row = 0;
    uint32_t  cell    = 0;
    llama_pos pos     = -1;
    rc = mr->tape_save_src(seq_id, src_row, cell, pos);
    if (rc != llama_memory_recurrent::TAPE_OK) {
        return rc;
    }

    rc = spec_tape_run([&](ggml_context * ctx0) {
        return llama_spec_tape_save_graph(ctx0, *mr, seq_id, src_row, true);
    });
    if (rc != llama_memory_recurrent::TAPE_OK) {
        return rc;
    }

    mr->tape_save_done(seq_id, cell, pos);
    return llama_memory_recurrent::TAPE_OK;
}

int32_t llama_context::spec_tape_restore(llama_seq_id seq_id) {
    llama_memory_recurrent * mr = spec_tape_mr;
    if (mr == nullptr || seq_id < 0 || (size_t) seq_id >= mr->tape_arms.size()) {
        return llama_memory_recurrent::TAPE_E_NOT_ARMED;
    }
    const auto & arm = mr->tape_arms[seq_id];
    if (!arm.on || !arm.dev_saved) {
        return llama_memory_recurrent::TAPE_E_NOT_ARMED;
    }
    // the cell must still be the saved one and hold this sequence alone (B70-C30: or the sequence's current tail
    // cell after another ubatch's cell re-order moved it; tape_follow_tail checks it and updates save_cell)
    if (mr->tape_follow_tail(seq_id) < 0) {
        return llama_memory_recurrent::TAPE_E_CELL;
    }
    const int32_t tail = mr->cells[seq_id].tail;
    if (tail < 0 || (uint32_t) tail != arm.save_cell || mr->cells[tail].seq_id.size() != 1) {
        return llama_memory_recurrent::TAPE_E_CELL;
    }

    const uint32_t save_cell = arm.save_cell;
    const int32_t rc = spec_tape_run([&](ggml_context * ctx0) {
        // into plane 0 of the cell
        return llama_spec_tape_save_graph(ctx0, *mr, seq_id, save_cell, false);
    });
    if (rc != llama_memory_recurrent::TAPE_OK) {
        return rc;
    }

    mr->tape_restore_done(seq_id);
    return llama_memory_recurrent::TAPE_OK;
}

int32_t llama_spec_tape_arm(llama_context * ctx, llama_seq_id seq_id, llama_pos pos0, int32_t n_rows, int32_t rows_max) {
    llama_memory_recurrent * mr = ctx->spec_tape_mem();
    if (mr == nullptr || n_rows <= 0 || rows_max <= 0) {
        return llama_memory_recurrent::TAPE_E_UNSUPPORTED;
    }
    return mr->tape_arm(seq_id, pos0, (uint32_t) n_rows, (uint32_t) rows_max);
}

void llama_spec_tape_disarm(llama_context * ctx, llama_seq_id seq_id) {
    if (ctx->spec_tape_mr != nullptr) {
        ctx->spec_tape_mr->tape_disarm(seq_id);
    }
}

int32_t llama_spec_tape_rebuild(llama_context * ctx, llama_seq_id seq_id, int32_t n_keep, bool keep_armed) {
    if (n_keep <= 0) {
        return llama_memory_recurrent::TAPE_E_INCOMPLETE;
    }
    return ctx->spec_tape_rebuild(seq_id, (uint32_t) n_keep, keep_armed);
}

size_t llama_spec_tape_read_state(llama_context * ctx, llama_seq_id seq_id, int32_t plane, uint8_t * dst, size_t size) {
    llama_memory_recurrent * mr = ctx->spec_tape_mem();
    if (mr == nullptr || plane < 0) {
        return 0;
    }
    if (dst != nullptr) {
        ctx->synchronize();
    }
    return mr->tape_read_state(seq_id, (uint32_t) plane, dst, size);
}

void llama_spec_tape_stats(const llama_context * ctx, int64_t * out5) {
    if (out5 == nullptr) {
        return;
    }
    out5[0] = (int64_t) ctx->spec_tape_n_rebuilds;
    out5[1] = (int64_t) ctx->spec_tape_n_parts;
    out5[2] = (int64_t) ctx->spec_tape_n_segs;
    out5[3] = (int64_t) ctx->spec_tape_n_split;
    out5[4] = (int64_t) ctx->spec_tape_max_segs;
}

size_t llama_spec_tape_bytes_per_seq(const llama_context * ctx) {
    return ctx->spec_tape_mr != nullptr ? ctx->spec_tape_mr->tape_bytes_per_seq() : 0;
}

int32_t llama_spec_tape_save(llama_context * ctx, llama_seq_id seq_id) {
    return ctx->spec_tape_save(seq_id);
}

int32_t llama_spec_tape_restore(llama_context * ctx, llama_seq_id seq_id) {
    return ctx->spec_tape_restore(seq_id);
}

size_t llama_spec_tape_describe(const llama_context * ctx, char * buf, size_t buf_size) {
    if (ctx->spec_tape_mr == nullptr) {
        return 0;
    }
    const std::string d = ctx->spec_tape_mr->tape_describe();
    if (buf != nullptr && buf_size > 0) {
        snprintf(buf, buf_size, "%s", d.c_str());
    }
    return d.size();
}

bool llama_host_timing_get(const llama_context * ctx, int64_t * out, int32_t n) {
    if (!llama_host_timing_on() || ctx == nullptr || out == nullptr) {
        return false;
    }
    const int32_t m = std::min<int32_t>(n, LLAMA_HOST_TIMING_COUNT);
    for (int32_t i = 0; i < m; ++i) {
        out[i] = ctx->ht_us[i];
    }
    return true;
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

bool llama_set_ids_readback(llama_context * ctx, int32_t mode, int32_t n_rows) {
    return ctx->set_ids_readback(mode, n_rows);
}

bool llama_set_logits_topk(llama_context * ctx, int32_t k) {
    return ctx->set_logits_topk(k);
}

bool llama_get_logits_topk_ith(llama_context * ctx, int32_t i, int32_t * n, const int32_t ** ids, const float ** vals, float * bound) {
    ctx->synchronize();

    return ctx->get_logits_topk_ith(i, n, ids, vals, bound);
}

llama_token llama_get_argmax_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_argmax_ith(i);
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

bool llama_set_mtp_chain(llama_context * ctx, int32_t n) {
    return ctx->set_mtp_chain(n);
}

int32_t llama_get_mtp_chain_fed(llama_context * ctx, int32_t * ids, int32_t n) {
    return ctx->get_mtp_chain_fed(ids, n);
}

// arc/draft-chain
bool llama_mtp_dchain_init(llama_context * ctx) {
    return ctx->dchain_init();
}

bool llama_mtp_dchain_begin(llama_context * ctx, int32_t n_passes) {
    return ctx->dchain_begin(n_passes);
}

int32_t llama_mtp_dchain_end(llama_context * ctx) {
    return ctx->dchain_end();
}

bool llama_mtp_dchain_get(llama_context * ctx, int32_t pass, int32_t i_batch, llama_mtp_dchain_tok * out, const float ** h_row) {
    return ctx->dchain_get(pass, i_batch, out, h_row);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

// LLAMA_RS_STRIDE (opt-in, see llama.h): the recurrent part of a memory, if it has one
static const llama_memory_recurrent * llama_memory_recr_part(llama_memory_t mem) {
    if (mem == nullptr) {
        return nullptr;
    }
    if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        return hyb->get_mem_recr();
    }
    return dynamic_cast<const llama_memory_recurrent *>(mem);
}

uint32_t llama_memory_rs_stride_rows(llama_memory_t mem) {
    const llama_memory_recurrent * mr = llama_memory_recr_part(mem);
    return mr != nullptr ? mr->rs_stride_rows : 0;
}

llama_pos llama_memory_seq_rm_floor(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0) {
    const llama_memory_recurrent * mr = llama_memory_recr_part(mem);
    return mr != nullptr ? mr->seq_rm_floor(seq_id, p0) : -1;
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
