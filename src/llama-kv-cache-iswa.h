#pragma once

#include "llama-kv-cache.h"

#include <vector>

//
// llama_kv_cache_iswa
//

// utilizes two instances of llama_kv_cache
//   the first instance is for the non-SWA layers of the model and the second instance is for the SWA layers

class llama_kv_cache_iswa : public llama_memory_i {
public:
    llama_kv_cache_iswa(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share);

    llama_kv_cache_iswa(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share);

    ~llama_kv_cache_iswa() noexcept override;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    bool supports_sparse_kv() const override;

    bool get_kv_layer_types(
            uint32_t layer_idx,
            ggml_type * out_type_k,
            ggml_type * out_type_v,
            bool * out_v_trans) const override;

    int32_t seq_inject_sparse_kv(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_kv_layer_view * layers,
            uint32_t n_layers) override;

    int32_t seq_extract_sparse_kv(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_kv_layer_mut_view * layers,
            uint32_t n_layers) const override;

    std::unique_ptr<llama_memory_hydrated_snapshot> capture_hydrated_snapshot(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens) const override;

    int32_t restore_hydrated_snapshot(
            llama_seq_id seq_id,
            const llama_memory_hydrated_snapshot & snap) override;

    //
    // llama_kv_cache_iswa specific API
    //

    llama_kv_cache * get_base() const;
    llama_kv_cache * get_swa () const;

private:
    friend class llama_memory_hybrid_iswa;

    bool supports_sparse_kv_ex(bool allow_mrope_1d, bool allow_ple_tok_hist) const;

    int32_t validate_sparse_inject_ex(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_kv_layer_view * layers,
            uint32_t n_layers,
            const llama_token * tok_hist,
            uint32_t n_tok_hist,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist) const;

    int32_t reserve_sparse_kv_inject_scratch(
            llama_seq_id seq_id,
            uint32_t n_tokens,
            const llama_kv_layer_view * layers,
            uint32_t n_layers,
            llama_pinned_upload_ring * ext_uploader = nullptr);

    int32_t seq_inject_sparse_kv_ex(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_kv_layer_view * layers,
            uint32_t n_layers,
            const llama_token * tok_hist,
            uint32_t n_tok_hist,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            llama_pinned_upload_ring * ext_uploader = nullptr,
            llama_inject_validation validation = llama_inject_validation::REQUIRED);

    bool capture_hydrated_parts(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            std::unique_ptr<llama_kv_hydrated_part> & out_base,
            std::unique_ptr<llama_kv_hydrated_part> & out_swa,
            bool & out_has_swa) const;

    int32_t validate_restore_hydrated_parts(
            llama_seq_id seq_id,
            const llama_kv_hydrated_part & base_part,
            const llama_kv_hydrated_part * swa_part,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist) const;

    int32_t restore_hydrated_parts_ex(
            llama_seq_id seq_id,
            const llama_kv_hydrated_part & base_part,
            const llama_kv_hydrated_part * swa_part,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            bool prevalidated = false,
            llama_pinned_upload_ring * ext_uploader = nullptr);

    int32_t validate_sparse_extract_ex(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_kv_layer_mut_view * layers,
            uint32_t n_layers,
            llama_token * out_tok_hist,
            uint32_t n_tok_hist,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            std::vector<llama_memory_byte_range> * out_dst_ranges = nullptr) const;
    void release_device_buffers_for_unconfirmed_dma() noexcept;

    int32_t seq_extract_sparse_kv_ex(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_kv_layer_mut_view * layers,
            uint32_t n_layers,
            llama_token * out_tok_hist,
            uint32_t n_tok_hist,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            llama_pinned_download_ring * ext_downloader = nullptr) const;

    void state_clear(llama_seq_id seq_id);

    const bool unified;

    std::unique_ptr<llama_kv_cache> kv_base;
    std::unique_ptr<llama_kv_cache> kv_swa;

    mutable llama_pinned_upload_ring uploader;
    mutable llama_pinned_download_ring downloader;
    std::vector<llama_kv_layer_view> iswa_base_layers;
    std::vector<llama_kv_layer_view> iswa_swa_layers;
};

class llama_kv_cache_iswa_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    llama_kv_cache_iswa_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_iswa_context(
            llama_kv_cache_iswa * kv);

    // used to create an update context
    llama_kv_cache_iswa_context(
            llama_kv_cache_iswa * kv,
            llama_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    llama_kv_cache_iswa_context(
            llama_kv_cache_iswa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_swa,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_iswa_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_iswa_context specific API
    //

    const llama_kv_cache_context * get_base() const;
    const llama_kv_cache_context * get_swa()  const;

private:
    //llama_kv_cache_iswa * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_base;
    const llama_memory_context_ptr ctx_swa;

    const llama_memory_status status;
};
