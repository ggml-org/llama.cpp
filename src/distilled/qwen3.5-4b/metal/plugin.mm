#include "llama-distilled.h"
#include "engine.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <new>
#include <string>
#include <vector>

namespace {

static const char * k_qwen35_4b_metal_spec =
    "id=qwen35-4b-metal;dev=metal;ver=1;"
    "arch=qwen35;l=32;e=2560;ff=9216;hq=16;hkv=4;hd=256;rot=64;"
    "gdn=16x32x128c4i4;v=248320;tied=0|1;hdmd=0;"
    "w=f32,q4_0,q4_1,q8_0,q6_K;"
    "ct=def;causal=1;kv=f16:f16|q8_0:q8_0;ctx<=131072;seq<=16;"
    "rope=none:10000000:1|linear:10000000:1;"
    "embd=0;einp=0;mnd=0;nextn=0;linp=0;lora=0;cvec=0;smpl=host;rss=0;trn=0";

static bool plugin_probe_model(
        const llama_distilled_model_sig * sig,
        const gguf_context              * gguf_ctx,
        const llama_model_params        * params) {
    if (!sig || sig->has_hadamard) {
        return false;
    }
    if (params && params->load_mtp) {
        return false;
    }
    if (params && params->n_gpu_layers == 0) {
        return false;
    }
    if (!q35_metal::probe_metal_device()) {
        return false;
    }
    if (gguf_ctx) {
        bool is_split = false;
        const int64_t split_kid = gguf_find_key(gguf_ctx, "split.count");
        if (split_kid >= 0 && gguf_get_kv_type(gguf_ctx, split_kid) == GGUF_TYPE_UINT16) {
            is_split = gguf_get_val_u16(gguf_ctx, split_kid) > 1;
        }
        auto check_t = [&](const std::string & name, ggml_type dt0, ggml_type dt1 = GGML_TYPE_COUNT) -> bool {
            const int64_t tid = gguf_find_tensor(gguf_ctx, name.c_str());
            if (tid < 0) {
                return is_split;
            }
            const ggml_type dt = gguf_get_tensor_type(gguf_ctx, tid);
            return dt == dt0 || (dt1 != GGML_TYPE_COUNT && dt == dt1);
        };

        if (!check_t("token_embd.weight",  GGML_TYPE_Q6_K) ||
            !check_t("output_norm.weight", GGML_TYPE_F32)) {
            return false;
        }
        const int64_t out_tid = gguf_find_tensor(gguf_ctx, "output.weight");
        if (out_tid >= 0 && gguf_get_tensor_type(gguf_ctx, out_tid) != GGML_TYPE_Q6_K) {
            return false;
        }
        for (uint32_t il = 0; il < Q35M_N_LAYER; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            if (!check_t(pfx + "attn_norm.weight",           GGML_TYPE_F32) ||
                !check_t(pfx + "post_attention_norm.weight", GGML_TYPE_F32) ||
                !check_t(pfx + "ffn_gate.weight",            GGML_TYPE_Q4_0) ||
                !check_t(pfx + "ffn_up.weight",              GGML_TYPE_Q4_0) ||
                !check_t(pfx + "ffn_down.weight",            GGML_TYPE_Q4_0, GGML_TYPE_Q4_1)) {
                return false;
            }
            if (q35m_is_gdn_layer(il)) {
                if (gguf_find_tensor(gguf_ctx, (pfx + "attn_qkv_gate.weight").c_str()) >= 0) {
                    if (!check_t(pfx + "attn_qkv_gate.weight", GGML_TYPE_Q4_0)) {
                        return false;
                    }
                } else {
                    if (!check_t(pfx + "attn_qkv.weight",  GGML_TYPE_Q4_0) ||
                        !check_t(pfx + "attn_gate.weight", GGML_TYPE_Q4_0)) {
                        return false;
                    }
                }
                if (!check_t(pfx + "ssm_alpha.weight",  GGML_TYPE_Q8_0) ||
                    !check_t(pfx + "ssm_beta.weight",   GGML_TYPE_Q8_0) ||
                    !check_t(pfx + "ssm_conv1d.weight", GGML_TYPE_F32)  ||
                    !check_t(pfx + "ssm_a",             GGML_TYPE_F32)  ||
                    !check_t(pfx + "ssm_dt.bias",       GGML_TYPE_F32)  ||
                    !check_t(pfx + "ssm_norm.weight",   GGML_TYPE_F32)  ||
                    !check_t(pfx + "ssm_out.weight",    GGML_TYPE_Q8_0)) {
                    return false;
                }
            } else {
                if (!check_t(pfx + "attn_q.weight",      GGML_TYPE_Q4_0) ||
                    !check_t(pfx + "attn_k.weight",      GGML_TYPE_Q4_0) ||
                    !check_t(pfx + "attn_v.weight",      GGML_TYPE_Q4_0) ||
                    !check_t(pfx + "attn_q_norm.weight", GGML_TYPE_F32)  ||
                    !check_t(pfx + "attn_k_norm.weight", GGML_TYPE_F32)  ||
                    !check_t(pfx + "attn_output.weight", GGML_TYPE_Q4_0)) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool plugin_probe_context(
        llama_distilled_model_t          model,
        const llama_distilled_exec_sig * sig) {
    auto * dm = reinterpret_cast<q35_metal::distilled_model *>(model);
    if (!dm || !sig) {
        return false;
    }
    if (sig->n_ctx == 0 || sig->n_ctx > 131072u || sig->n_seq_max > Q35M_MAX_SEQS) {
        return false;
    }
    const bool kv_f16 = (sig->type_k == GGML_TYPE_F16  && sig->type_v == GGML_TYPE_F16);
    const bool kv_q8  = (sig->type_k == GGML_TYPE_Q8_0 && sig->type_v == GGML_TYPE_Q8_0);
    if (!kv_f16 && !kv_q8) {
        return false;
    }
    @autoreleasepool {
        id<MTLDevice> dev = dm->weights.device != nil ? dm->weights.device : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return false;
        }
        const uint32_t n_seq         = std::max<uint32_t>(1u, std::min<uint32_t>(Q35M_MAX_SEQS, sig->n_seq_max));
        const uint32_t kv_cap        = q35m_kv_cap_for_ctx(sig->n_ctx);
        const size_t   state_b       = q35m_calc_state_bytes(n_seq, kv_cap, kv_f16);
        const size_t   scratch_b     = q35m_calc_scratch_bytes(4u);
        const size_t   max_scratch_b = q35m_calc_max_scratch_buf_bytes(4u);
        const size_t   max_buf       = (size_t) [dev maxBufferLength];
        if (state_b > max_buf || max_scratch_b > max_buf) {
            return false;
        }
        const size_t max_ws  = (size_t) [dev recommendedMaxWorkingSetSize];
        const size_t total_b = dm->weights.embd_bytes + dm->weights.layers_bytes + state_b + scratch_b;
        if (max_ws > 0u && total_b > max_ws) {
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
    auto * dm = new (std::nothrow) q35_metal::distilled_model();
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
    if (!q35_metal::load_qwen35_4b_metal_weights(path_model, split_vec, dm->no_alloc, dm->weights, err)) {
        std::fprintf(stderr, "qwen35-metal: weight load failed: %s\n", err.c_str());
        delete dm;
        return nullptr;
    }

    return reinterpret_cast<llama_distilled_model_t>(dm);
}

static void plugin_model_free(llama_distilled_model_t model) {
    delete reinterpret_cast<q35_metal::distilled_model *>(model);
}

static llama_distilled_context_t plugin_context_init(
        llama_distilled_model_t          model,
        const llama_distilled_exec_sig * sig,
        const llama_context_params     * params) {
    auto * dm = reinterpret_cast<q35_metal::distilled_model *>(model);
    if (!dm) {
        return nullptr;
    }
    auto * dc = new (std::nothrow) q35_metal::distilled_context();
    if (!dc) {
        return nullptr;
    }
    std::string err;
    if (!dc->init(dm, sig, params, err)) {
        std::fprintf(stderr, "qwen35-metal: context init failed: %s\n", err.c_str());
        delete dc;
        return nullptr;
    }
    return reinterpret_cast<llama_distilled_context_t>(dc);
}

static void plugin_context_free(llama_distilled_context_t ctx) {
    delete reinterpret_cast<q35_metal::distilled_context *>(ctx);
}

static void plugin_get_footprint(
        llama_distilled_model_t        model,
        llama_distilled_context_t      ctx,
        llama_distilled_mem_footprint * out) {
    if (!out) {
        return;
    }
    const size_t struct_size = out->struct_size;
    *out = {};
    out->struct_size = struct_size;
    if (auto * dm = reinterpret_cast<q35_metal::distilled_model *>(model)) {
        out->device_model_bytes = dm->weights.embd_bytes + dm->weights.layers_bytes;
    }
    if (auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx)) {
        out->device_context_bytes = dc->state_bytes();
        out->device_compute_bytes = dc->compute_bytes();
    }
}

static int32_t plugin_decode(
        llama_distilled_context_t          ctx,
        const llama_distilled_batch_view * batch,
        float                            * logits_out) {
    auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx);
    return dc ? dc->decode(batch, logits_out) : -1;
}

static void plugin_mem_clear(llama_distilled_context_t ctx, bool data) {
    if (auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx)) {
        dc->mem_clear(data);
    }
}

static bool plugin_mem_seq_rm(llama_distilled_context_t ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx);
    return dc ? dc->mem_seq_rm(seq_id, p0, p1) : false;
}

static void plugin_mem_seq_cp(llama_distilled_context_t ctx, llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    if (auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx)) {
        dc->mem_seq_cp(src, dst, p0, p1);
    }
}

static void plugin_mem_seq_keep(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    if (auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx)) {
        dc->mem_seq_keep(seq_id);
    }
}

static llama_pos plugin_mem_seq_pos_min(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx);
    return dc ? dc->mem_seq_pos_min(seq_id) : -1;
}

static llama_pos plugin_mem_seq_pos_max(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx);
    return dc ? dc->mem_seq_pos_max(seq_id) : -1;
}

static size_t plugin_state_seq_get_size(llama_distilled_context_t ctx, llama_seq_id seq_id, uint32_t flags) {
    if (flags != 0u) {
        return 0;
    }
    auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx);
    return dc ? dc->state_seq_get_size(seq_id) : 0;
}

static size_t plugin_state_seq_get_data(llama_distilled_context_t ctx, llama_seq_id seq_id, uint8_t * dst, size_t size, uint32_t flags) {
    if (flags != 0u) {
        return 0;
    }
    auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx);
    return dc ? dc->state_seq_get_data(seq_id, dst, size) : 0;
}

static size_t plugin_state_seq_set_data(llama_distilled_context_t ctx, llama_seq_id seq_id, const uint8_t * src, size_t size, uint32_t flags) {
    if (flags != 0u) {
        return 0;
    }
    auto * dc = reinterpret_cast<q35_metal::distilled_context *>(ctx);
    return dc ? dc->state_seq_set_data(seq_id, src, size) : 0;
}

static const llama_distilled_iface k_qwen35_4b_metal_iface = {
    /* .abi_version        = */ LLAMA_DISTILLED_ABI_VERSION,
    /* .struct_size        = */ sizeof(llama_distilled_iface),
    /* .name               = */ "qwen35-4b-metal",
    /* .spec               = */ k_qwen35_4b_metal_spec,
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
    /* .has_mtp            = */ nullptr,
    /* .mtp_draft          = */ nullptr,
    /* .mtp_accept         = */ nullptr,
    /* .repack_model       = */ nullptr,
};

} // namespace

extern "C" LLAMA_DISTILLED_EXPORT const llama_distilled_iface * llama_distilled_init(void) {
    return &k_qwen35_4b_metal_iface;
}

extern "C" LLAMA_DISTILLED_EXPORT const llama_distilled_iface * llama_distilled_get_variant(size_t idx) {
    return idx == 0 ? &k_qwen35_4b_metal_iface : nullptr;
}
