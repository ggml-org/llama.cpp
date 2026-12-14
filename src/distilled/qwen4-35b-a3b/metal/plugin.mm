#include "gguf.h"
#include "llama-distilled.h"
#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {

static const char * k_qwen4_35b_metal_spec =
    "id=qwen4-35b-a3b-metal;dev=metal;ver=1;"
    "arch=qwen4exp;l=40;e=2048;ff=512|0;hq=16;hkv=2;hd=256;rot=64;"
    "gdn=16x32x128c4i4;v=248320;tied=0;hdmd=0;"
    "hc=4x256;idx=4x128k2048p4;moe=256x8;ple=1;mtp=0|1;"
    "w=f32,f16,bf16,q4_0,q8_0,q6_K,iq4_nl;"
    "layout=none|metal-v1;"
    "ct=def;causal=1;kv=f16:f16|q8_0:q8_0;ctx<=131072;seq<=16;"
    "rope=none:10000000:1|linear:10000000:1;"
    "embd=0;einp=0;mnd=0;nextn=0;linp=0;lora=0;cvec=0;smpl=host;rss=0|1;trn=0";

static bool ends_with(const char * s, const char * suffix) {
    const size_t sl = std::strlen(s);
    const size_t su = std::strlen(suffix);
    return sl >= su && std::memcmp(s + sl - su, suffix, su) == 0;
}

static bool ple_dtype_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return true;
        default:
            return false;
    }
}

static bool plugin_probe_model(
        const llama_distilled_model_sig * sig,
        const gguf_context              * gguf_ctx,
        const llama_model_params        * params) {
    if (!sig || sig->has_hadamard) {
        return false;
    }
    if (sig->n_expert != Q4M_N_EXPERT || sig->n_expert_used != Q4M_N_EXPERT_USED) {
        return false;
    }
    if (sig->n_ff_exp != Q4M_N_FF_EXP || sig->n_ff_shexp != Q4M_N_FF_SHEXP) {
        return false;
    }
    if (params && params->n_gpu_layers == 0) {
        return false;
    }
    if (gguf_ctx) {
        const int64_t layout_kid = gguf_find_key(gguf_ctx, "distilled.layout");
        const bool is_repacked =
            layout_kid >= 0 &&
            gguf_get_kv_type(gguf_ctx, layout_kid) == GGUF_TYPE_STRING &&
            std::strcmp(gguf_get_val_str(gguf_ctx, layout_kid), "metal-v1") == 0;

        if (is_repacked) {
            const int64_t ple_tid = gguf_find_tensor(gguf_ctx, "per_layer_token_embd.weight");
            if (ple_tid >= 0 && !ple_dtype_supported(gguf_get_tensor_type(gguf_ctx, ple_tid))) {
                return false;
            }
            const int64_t sc_tid = gguf_find_tensor(gguf_ctx, "per_layer_token_embd.scale");
            if (sc_tid >= 0) {
                const ggml_type st = gguf_get_tensor_type(gguf_ctx, sc_tid);
                if (st != GGML_TYPE_F32 && st != GGML_TYPE_F16 && st != GGML_TYPE_BF16) {
                    return false;
                }
            }
        } else {
            const bool load_mtp = params && params->load_mtp;
            const int64_t n_t = gguf_get_n_tensors(gguf_ctx);
            for (int64_t i = 0; i < n_t; ++i) {
                const char * name = gguf_get_tensor_name(gguf_ctx, i);
                if (!name) continue;
                if (!load_mtp && std::strncmp(name, "blk.40.", 7) == 0) {
                    continue;
                }
                const ggml_type t = gguf_get_tensor_type(gguf_ctx, i);
                if (std::strcmp(name, "token_embd.weight") == 0 || std::strcmp(name, "output.weight") == 0) {
                    if (t != GGML_TYPE_Q8_0 && t != GGML_TYPE_Q6_K) {
                        return false;
                    }
                } else if (std::strcmp(name, "per_layer_token_embd.weight") == 0) {
                    if (!ple_dtype_supported(t)) {
                        return false;
                    }
                } else if (std::strcmp(name, "per_layer_token_embd.scale") == 0) {
                    if (t != GGML_TYPE_F32 && t != GGML_TYPE_F16 && t != GGML_TYPE_BF16) {
                        return false;
                    }
                } else if (ends_with(name, "ple_conv1d.weight")) {
                    if (t != GGML_TYPE_F16 && t != GGML_TYPE_F32) {
                        return false;
                    }
                } else if (ends_with(name, "ffn_gate_inp.weight") || ends_with(name, "ffn_gate_inp_shexp.weight")) {
                    if (t != GGML_TYPE_F32 && t != GGML_TYPE_BF16 && t != GGML_TYPE_F16) {
                        return false;
                    }
                } else if (ends_with(name, "_norm.weight") ||
                           ends_with(name, "ple_norm_key.weight") ||
                           ends_with(name, "ple_norm_query.weight") ||
                           ends_with(name, "ple_norm_conv.weight") ||
                           ends_with(name, "ssm_conv1d.weight") ||
                           ends_with(name, "ssm_a") ||
                           ends_with(name, "ssm_dt.bias") ||
                           ends_with(name, "nextn.enorm.weight") ||
                           ends_with(name, "nextn.hnorm.weight")) {
                    if (t != GGML_TYPE_F32) {
                        return false;
                    }
                }
            }
        }
    }
    return q4_metal::probe_metal_device();
}

static bool plugin_probe_context(
        llama_distilled_model_t          model,
        const llama_distilled_exec_sig * sig) {
    auto * dm = reinterpret_cast<q4_metal::distilled_model *>(model);
    if (!dm || !sig) {
        return false;
    }
    if (sig->n_ctx == 0 || sig->n_ctx > 131072u || sig->n_seq_max > Q4M_MAX_SEQS) {
        return false;
    }
    const bool kv_f16 = (sig->type_k == GGML_TYPE_F16  && sig->type_v == GGML_TYPE_F16);
    const bool kv_q8  = (sig->type_k == GGML_TYPE_Q8_0 && sig->type_v == GGML_TYPE_Q8_0);
    if (!kv_f16 && !kv_q8) {
        return false;
    }
    if (dm->weights.device != nil) {
        const uint32_t n_seq      = std::max<uint32_t>(1u, sig->n_seq_max);
        const uint32_t kv_cap     = (sig->n_ctx + 3u) & ~3u;
        const uint32_t snap_slots = (n_seq <= 4u) ? Q4M_GDN_SNAP_SLOTS : 0u;
        const bool     ctx_mtp    = dm->weights.has_mtp && (snap_slots > 0u);
        const size_t   state_b    = q4m_calc_state_bytes(n_seq, kv_cap, snap_slots, ctx_mtp, kv_f16);
        if (state_b > (size_t) [dm->weights.device maxBufferLength]) {
            return false;
        }
    }
    return true;
}

static llama_distilled_model_t plugin_model_load(
        const llama_distilled_model_sig * /*sig*/,
        const gguf_context              * /*gguf_ctx*/,
        const char                      * path_model,
        const char * const              * splits,
        size_t                            n_splits,
        const llama_model_params        * params) {
    auto * dm = new (std::nothrow) q4_metal::distilled_model();
    if (!dm) {
        return nullptr;
    }
    dm->no_alloc = params && params->no_alloc;

    std::vector<std::string> split_vec;
    if (splits && n_splits > 0) {
        split_vec.reserve(n_splits);
        for (size_t i = 0; i < n_splits; ++i) {
            if (splits[i]) {
                split_vec.emplace_back(splits[i]);
            }
        }
    }

    std::string err;
    const bool load_mtp = params && params->load_mtp;
    if (!q4_metal::load_qwen4_35b_metal_weights(path_model, split_vec, dm->no_alloc, load_mtp, dm->weights, err)) {
        std::fprintf(stderr, "qwen4-metal: weight load failed: %s\n", err.c_str());
        delete dm;
        return nullptr;
    }

    return reinterpret_cast<llama_distilled_model_t>(dm);
}

static void plugin_model_free(llama_distilled_model_t model) {
    delete reinterpret_cast<q4_metal::distilled_model *>(model);
}

static llama_distilled_context_t plugin_context_init(
        llama_distilled_model_t          model,
        const llama_distilled_exec_sig * sig,
        const llama_context_params     * params) {
    auto * dm = reinterpret_cast<q4_metal::distilled_model *>(model);
    if (!dm) {
        return nullptr;
    }
    auto * dc = new (std::nothrow) q4_metal::distilled_context();
    if (!dc) {
        return nullptr;
    }
    std::string err;
    if (!dc->init(dm, sig, params, err)) {
        std::fprintf(stderr, "qwen4-metal: context init failed: %s\n", err.c_str());
        delete dc;
        return nullptr;
    }
    return reinterpret_cast<llama_distilled_context_t>(dc);
}

static void plugin_context_free(llama_distilled_context_t ctx) {
    delete reinterpret_cast<q4_metal::distilled_context *>(ctx);
}

static void plugin_get_footprint(
        llama_distilled_model_t        model,
        llama_distilled_context_t      ctx,
        llama_distilled_mem_footprint * out) {
    if (!out) {
        return;
    }
    *out = {};
    if (auto * dm = reinterpret_cast<q4_metal::distilled_model *>(model)) {
        out->host_bytes         = dm->weights.ple_bytes;
        out->device_model_bytes = dm->weights.embd_bytes + dm->weights.trunk_bytes +
                                  dm->weights.experts_bytes + dm->weights.mtp_output_q4_bytes;
    }
    if (auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx)) {
        out->device_context_bytes = dc->state_bytes();
        out->device_compute_bytes = dc->compute_bytes();
    }
}

static int32_t plugin_decode(
        llama_distilled_context_t          ctx,
        const llama_distilled_batch_view * batch,
        float                            * logits_out) {
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->decode(batch, logits_out) : -1;
}

static void plugin_mem_clear(llama_distilled_context_t ctx, bool data) {
    if (auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx)) {
        dc->mem_clear(data);
    }
}

static bool plugin_mem_seq_rm(llama_distilled_context_t ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->mem_seq_rm(seq_id, p0, p1) : false;
}

static void plugin_mem_seq_cp(llama_distilled_context_t ctx, llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    if (auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx)) {
        dc->mem_seq_cp(src, dst, p0, p1);
    }
}

static void plugin_mem_seq_keep(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    if (auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx)) {
        dc->mem_seq_keep(seq_id);
    }
}

static llama_pos plugin_mem_seq_pos_min(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->mem_seq_pos_min(seq_id) : -1;
}

static llama_pos plugin_mem_seq_pos_max(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->mem_seq_pos_max(seq_id) : -1;
}

static size_t plugin_state_seq_get_size(llama_distilled_context_t ctx, llama_seq_id seq_id, uint32_t flags) {
    if (flags != 0u) return 0;
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->state_seq_get_size(seq_id) : 0;
}

static size_t plugin_state_seq_get_data(llama_distilled_context_t ctx, llama_seq_id seq_id, uint8_t * dst, size_t size, uint32_t flags) {
    if (flags != 0u) return 0;
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->state_seq_get_data(seq_id, dst, size) : 0;
}

static size_t plugin_state_seq_set_data(llama_distilled_context_t ctx, llama_seq_id seq_id, const uint8_t * src, size_t size, uint32_t flags) {
    if (flags != 0u) return 0;
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->state_seq_set_data(seq_id, src, size) : 0;
}

static bool q4m_has_mtp(llama_distilled_context_t ctx) {
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->has_mtp() : false;
}

static int32_t plugin_mtp_draft(
        llama_distilled_context_t             ctx,
        const llama_distilled_mtp_draft_req * req,
        llama_distilled_mtp_draft_out       * out) {
    auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx);
    return dc ? dc->mtp_draft(req, out) : -1;
}

static void plugin_mtp_accept(
        llama_distilled_context_t ctx,
        llama_seq_id              seq_id,
        uint32_t                  n_accepted) {
    if (auto * dc = reinterpret_cast<q4_metal::distilled_context *>(ctx)) {
        dc->mtp_accept(seq_id, n_accepted);
    }
}

static int32_t plugin_repack_model(
        const char * path_in,
        const char * path_out,
        const char * options,
        char       * err_buf,
        size_t       err_cap) {
    if (!path_in || !path_out) {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "null path_in or path_out");
        }
        return -1;
    }
    std::string err;
    const int32_t rc = q4_metal::repack_qwen4_metal_gguf(path_in, path_out, options, err);
    if (rc < 0 && err_buf && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "%s", err.c_str());
    }
    return rc;
}

static const llama_distilled_iface k_qwen4_35b_metal_iface = {
    /* .abi_version        = */ LLAMA_DISTILLED_ABI_VERSION,
    /* .struct_size        = */ sizeof(llama_distilled_iface),
    /* .name               = */ "qwen4-35b-a3b-metal",
    /* .spec               = */ k_qwen4_35b_metal_spec,
    /* .probe_model        = */ plugin_probe_model,
    /* .probe_context      = */ plugin_probe_context,
    /* .model_load         = */ plugin_model_load,
    /* .model_free         = */ plugin_model_free,
    /* .context_init       = */ plugin_context_init,
    /* .context_free       = */ plugin_context_free,
    /* .get_footprint      = */ plugin_get_footprint,
    /* .decode             = */ plugin_decode,
    /* .mem_clear          = */ plugin_mem_clear,
    /* .mem_seq_rm         = */ plugin_mem_seq_rm,
    /* .mem_seq_cp         = */ plugin_mem_seq_cp,
    /* .mem_seq_keep       = */ plugin_mem_seq_keep,
    /* .mem_seq_pos_min    = */ plugin_mem_seq_pos_min,
    /* .mem_seq_pos_max    = */ plugin_mem_seq_pos_max,
    /* .state_seq_get_size = */ plugin_state_seq_get_size,
    /* .state_seq_get_data = */ plugin_state_seq_get_data,
    /* .state_seq_set_data = */ plugin_state_seq_set_data,
    /* .has_mtp            = */ q4m_has_mtp,
    /* .mtp_draft          = */ plugin_mtp_draft,
    /* .mtp_accept         = */ plugin_mtp_accept,
    /* .repack_model       = */ plugin_repack_model,
};

} // namespace

extern "C" LLAMA_DISTILLED_EXPORT const llama_distilled_iface * llama_distilled_init(void) {
    return &k_qwen4_35b_metal_iface;
}

extern "C" LLAMA_DISTILLED_EXPORT const llama_distilled_iface * llama_distilled_get_variant(size_t idx) {
    return idx == 0 ? &k_qwen4_35b_metal_iface : nullptr;
}
