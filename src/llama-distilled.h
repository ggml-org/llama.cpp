#pragma once

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct gguf_context;

#define LLAMA_DISTILLED_ABI_VERSION 1

#if defined(_WIN32)
#    define LLAMA_DISTILLED_EXPORT __declspec(dllexport)
#else
#    define LLAMA_DISTILLED_EXPORT __attribute__((visibility("default")))
#endif

struct llama_distilled_model_sig {
    size_t       struct_size;
    uint64_t     hash;
    const char * spec;
    const char * arch_name;
    uint32_t     n_layer;
    uint32_t     n_embd;
    uint32_t     n_ff;
    uint32_t     n_vocab;
    uint32_t     n_head;
    uint32_t     n_head_kv;
    uint32_t     n_embd_head_k;
    uint32_t     n_embd_head_v;
    uint32_t     n_rot;
    uint32_t     ssm_d_conv;
    uint32_t     ssm_d_inner;
    uint32_t     ssm_d_state;
    uint32_t     ssm_dt_rank;
    uint32_t     ssm_n_group;
    uint32_t     hc_mult;
    uint32_t     hc_low_rank;
    uint32_t     indexer_n_head;
    uint32_t     indexer_head_size;
    uint32_t     indexer_top_k;
    uint32_t     indexer_kpool;
    bool         tied_output;
    bool         has_hadamard;
    uint32_t     n_expert;
    uint32_t     n_expert_used;
    uint32_t     n_ff_exp;
    uint32_t     n_ff_shexp;
    uint32_t     n_layer_nextn;
    bool         has_ple;
};

struct llama_distilled_exec_sig {
    size_t       struct_size;
    uint64_t     hash;
    const char * spec;
    int32_t      type_k;
    int32_t      type_v;
    int32_t      rope_scaling;
    float        rope_freq_base;
    float        rope_freq_scale;
    uint32_t     n_ctx;
    uint32_t     n_seq_max;
};

typedef struct llama_distilled_model   * llama_distilled_model_t;
typedef struct llama_distilled_context * llama_distilled_context_t;

struct llama_distilled_batch_view {
    size_t               struct_size;
    int32_t              n_tokens;
    int32_t              n_outputs;
    const llama_token  * tokens;
    const llama_pos    * pos;
    const int32_t      * n_seq_id;
    const llama_seq_id * const * seq_id;
    const int8_t       * output;
};

struct llama_distilled_mem_footprint {
    size_t struct_size;
    size_t host_bytes;
    size_t device_model_bytes;
    size_t device_context_bytes;
    size_t device_compute_bytes;
};

struct llama_distilled_iface {
    uint32_t     abi_version;
    size_t       struct_size;
    const char * name;
    const char * spec;

    bool (*probe_model)(
            const struct llama_distilled_model_sig * sig,
            const struct gguf_context              * gguf_ctx,
            const struct llama_model_params        * params);

    bool (*probe_context)(
            llama_distilled_model_t                 model,
            const struct llama_distilled_exec_sig * sig);

    llama_distilled_model_t (*model_load)(
            const struct llama_distilled_model_sig * sig,
            const struct gguf_context              * gguf_ctx,
            const char                             * path_model,
            const char * const                     * splits,
            size_t                                   n_splits,
            const struct llama_model_params        * params);

    void (*model_free)(llama_distilled_model_t model);

    llama_distilled_context_t (*context_init)(
            llama_distilled_model_t                 model,
            const struct llama_distilled_exec_sig * sig,
            const struct llama_context_params     * params);

    void (*context_free)(llama_distilled_context_t ctx);

    void (*get_footprint)(
            llama_distilled_model_t               model,
            llama_distilled_context_t             ctx,
            struct llama_distilled_mem_footprint * out);

    int32_t (*decode)(
            llama_distilled_context_t                ctx,
            const struct llama_distilled_batch_view * batch,
            float                                   * logits_out);

    void      (*mem_clear)      (llama_distilled_context_t ctx, bool data);
    bool      (*mem_seq_rm)     (llama_distilled_context_t ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void      (*mem_seq_cp)     (llama_distilled_context_t ctx, llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1);
    void      (*mem_seq_keep)   (llama_distilled_context_t ctx, llama_seq_id seq_id);
    llama_pos (*mem_seq_pos_min)(llama_distilled_context_t ctx, llama_seq_id seq_id);
    llama_pos (*mem_seq_pos_max)(llama_distilled_context_t ctx, llama_seq_id seq_id);

    size_t (*state_seq_get_size)(llama_distilled_context_t ctx, llama_seq_id seq_id, uint32_t flags);
    size_t (*state_seq_get_data)(llama_distilled_context_t ctx, llama_seq_id seq_id, uint8_t * dst, size_t size, uint32_t flags);
    size_t (*state_seq_set_data)(llama_distilled_context_t ctx, llama_seq_id seq_id, const uint8_t * src, size_t size, uint32_t flags);

    // optional fused MTP callbacks (nullable for plugins without MTP)
    bool (*has_mtp)(llama_distilled_context_t ctx);
    int32_t (*mtp_draft)(
            llama_distilled_context_t                    ctx,
            const struct llama_distilled_mtp_draft_req * req,
            struct llama_distilled_mtp_draft_out       * out);
    void (*mtp_accept)(
            llama_distilled_context_t ctx,
            llama_seq_id              seq_id,
            uint32_t                  n_accepted);

    // optional offline/auto model repacker (nullable for plugins without offline repack)
    // returns: 0 = repacked successfully, 1 = input already repacked (no-op), <0 = error
    int32_t (*repack_model)(
            const char * path_in,
            const char * path_out,
            const char * options,
            char       * err_buf,
            size_t       err_cap);
};

#define LLAMA_DISTILLED_HAS_CB(iface, field) \
    ((iface) && \
     (iface)->struct_size >= offsetof(struct llama_distilled_iface, field) + sizeof((iface)->field) && \
     (iface)->field)

typedef const struct llama_distilled_iface * (*llama_distilled_init_fn)(void);
typedef const struct llama_distilled_iface * (*llama_distilled_get_variant_fn)(size_t idx);

LLAMA_DISTILLED_EXPORT const struct llama_distilled_iface * llama_distilled_init(void);
LLAMA_DISTILLED_EXPORT const struct llama_distilled_iface * llama_distilled_get_variant(size_t idx);

LLAMA_API int32_t llama_distilled_repack_model(
        const char * path_in,
        const char * path_out,
        const char * plugin_name,
        const char * options,
        bool         in_place,
        char       * out_path_buf,
        size_t       out_path_cap,
        char       * err_buf,
        size_t       err_cap);

#ifdef __cplusplus
}

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct llama_adapter_cvec;
struct llama_batch_ext;
struct llama_cparams;
struct llama_memory_i;
struct llama_model_base;
struct llama_model_loader;
class  llama_batch_allocr;

struct llama_distilled_model_state {
    std::mutex                                 mtx;
    const llama_distilled_iface *              iface           = nullptr;
    std::vector<const llama_distilled_iface *> module_variants;
    llama_distilled_model_t                    handle          = nullptr;
    int32_t                                    active_contexts = 0;
    uint32_t                                   in_flight_inits = 0;
    std::string                                model_spec;

    std::string                                fname;
    std::vector<std::string>                   splits;
    llama_model_params                         mparams         = {};
    std::vector<llama_model_kv_override>       kv_overrides_copy;
    bool                                       fallback_loaded = false;

    ~llama_distilled_model_state();
};

std::string llama_distilled_read_layout(const gguf_context * gguf_ctx);

LLAMA_API uint64_t llama_distilled_fnv1a(const char * str);

LLAMA_API int llama_distilled_match_spec(
        const char  * runtime_spec,
        const char  * plugin_spec,
        std::string * reject_reason = nullptr);

std::string llama_distilled_build_model_spec(
        const llama_model  & model,
        const gguf_context * gguf_ctx,
        bool                 load_mtp);

std::string llama_distilled_build_exec_spec(
        const llama_cparams & cparams,
        ggml_type             type_k,
        ggml_type             type_v,
        bool                  has_einp,
        bool                  has_mnd,
        bool                  has_lora,
        bool                  has_cvec,
        bool                  has_dev_samplers);

bool llama_distilled_model_is_active(const llama_model & model);

bool llama_distilled_model_memory_breakdown(
        const llama_model                           & model,
        std::map<ggml_backend_buffer_type_t, size_t> & out);

bool llama_distilled_context_compute_bytes(
        const llama_model           & model,
        const llama_distilled_iface * iface,
        llama_distilled_context_t     dctx,
        size_t                      & out_bytes);

bool llama_distilled_can_apply_cvec(
        const llama_model         & model,
        llama_distilled_context_t   dctx);

bool llama_distilled_try_load(
        llama_model_base               & model,
        llama_model_loader             & ml,
        const std::string              & fname,
        const std::vector<std::string> & splits,
        const llama_model_params       & params);

bool llama_distilled_init_context(
        const llama_model               & model,
        const llama_cparams             & cparams,
        const llama_context_params      & params,
        bool                              has_dev_samplers,
        const llama_distilled_iface    ** out_iface,
        llama_distilled_context_t       * out_ctx,
        std::unique_ptr<llama_memory_i> & out_memory,
        ggml_type                       * out_type_k,
        ggml_type                       * out_type_v);

int llama_distilled_decode(
        const llama_model           & model,
        const llama_cparams         & cparams,
        const llama_distilled_iface * iface,
        llama_distilled_context_t     dctx,
        ggml_type                     type_k,
        ggml_type                     type_v,
        uint32_t                    & guard_mask,
        const llama_batch_ext       & batch_inp,
        llama_batch_allocr          & balloc,
        const llama_adapter_cvec    & cvec,
        bool                          has_lora,
        bool                          has_samplers,
        ggml_abort_callback           abort_callback,
        void                        * abort_callback_data,
        float                       * logits_dst);

void llama_distilled_free_context(
        const llama_model           & model,
        const llama_distilled_iface * iface,
        llama_distilled_context_t     ctx);

#endif
