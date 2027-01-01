#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false,
        // keep the K/V of the filtered layers (all if filter_mmap is null) in a file in this dir, mapped to host memory
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~llama_kv_cache() noexcept override;

    // the K/V of layer il are in the file-backed host buffer
    bool layer_in_file(int32_t il) const { return kv_file_layers.count(il) > 0; }

    // t (or the tensor it views) is in a --kv-offload-dir file, also in a no-alloc load
    static bool tensor_in_file(const ggml_tensor * t);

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

    uint32_t n_layers_in_file() const override;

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

    size_t   last_sparse_upload_sync_count()               const { return uploader.last_sync_count(); }
    size_t   last_sparse_upload_async_transfer_count()     const { return uploader.last_async_transfer_count(); }
    size_t   last_sparse_upload_sync_transfer_count()      const { return uploader.last_sync_transfer_count(); }
    size_t   last_sparse_upload_direct_pinned_tile_count() const { return uploader.last_direct_pinned_tile_count(); }
    bool     has_sparse_upload_pinned_ring(uint32_t layer_idx, llama_seq_id seq_id) const;
    size_t   last_sparse_download_sync_count()             const { return downloader.last_sync_count(); }
    size_t   last_sparse_download_async_transfer_count()   const { return downloader.last_async_transfer_count(); }
    size_t   last_sparse_download_sync_transfer_count()    const { return downloader.last_sync_transfer_count(); }
    size_t   last_sparse_download_max_threads()            const { return downloader.last_flush_max_threads(); }
    size_t   last_sparse_download_slice_count()            const { return downloader.last_flush_slice_count(); }
    bool     has_sparse_download_pinned_buf(uint32_t layer_idx, llama_seq_id seq_id) const;
    size_t   sparse_download_buf_capacity(uint32_t layer_idx, llama_seq_id seq_id) const;
    uint64_t sparse_inject_validate_calls()                const { return sparse_inject_validate_count.load(std::memory_order_relaxed); }
    uint64_t sparse_idx_inject_validate_calls()            const { return sparse_idx_inject_validate_count.load(std::memory_order_relaxed); }

    int32_t reserve_sparse_kv_inject_scratch(
            llama_seq_id seq_id,
            uint32_t n_tokens,
            const llama_kv_layer_view * req_layers,
            uint32_t n_layers,
            llama_pinned_upload_ring * ext_uploader = nullptr);

    // see swa_keep_all
    void set_swa_keep_all(bool value) { swa_keep_all = value; }

    //
    // llama_kv_cache specific API
    //

    bool has_layer(uint32_t il) const { return map_layer_ids.find((int32_t) il) != map_layer_ids.end(); }

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // if allow_swa_recycle == false, only empty cells are eligible (never recycle SWA-masked occupied cells)
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont, bool allow_swa_recycle = true) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
    friend class llama_kv_cache_iswa;
    friend class llama_memory_hybrid;
    friend class llama_memory_hybrid_iswa;
    friend class llama_memory_hybrid_idx;

    bool owns_layer(uint32_t il) const {
        const auto it = map_layer_ids.find((int32_t) il);
        return it != map_layer_ids.end() && layers[it->second].il == il;
    }
    bool is_valid_sparse_seq_id(llama_seq_id seq_id) const {
        return seq_id >= 0 && (uint32_t) seq_id < n_seq_max && (size_t) seq_id < seq_to_stream.size();
    }
    bool has_pending_ops() const { return !sc_info.empty() || get_has_shift(); }
    bool supports_sparse_kv_ex(bool allow_mrope_1d, bool allow_ple_tok_hist) const;
    int32_t validate_sparse_inject(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_kv_layer_view * req_layers,
            uint32_t n_layers) const;
    int32_t validate_sparse_inject_ex(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_kv_layer_view * req_layers,
            uint32_t n_layers,
            const llama_token * tok_hist,
            uint32_t n_tok_hist,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist) const;
    int32_t seq_inject_sparse_kv_ex(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_kv_layer_view * req_layers,
            uint32_t n_layers,
            const llama_token * tok_hist,
            uint32_t n_tok_hist,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            slot_info * out_sinfo = nullptr,
            llama_pinned_upload_ring * ext_uploader = nullptr,
            llama_inject_validation validation = llama_inject_validation::REQUIRED);
    int32_t validate_sparse_extract(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_kv_layer_mut_view * req_layers,
            uint32_t n_layers,
            std::vector<uint32_t> * out_pos_cells = nullptr) const;
    int32_t validate_sparse_extract_ex(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_kv_layer_mut_view * req_layers,
            uint32_t n_layers,
            llama_token * out_tok_hist,
            uint32_t n_tok_hist,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            std::vector<uint32_t> * out_pos_cells = nullptr,
            std::vector<llama_memory_byte_range> * out_dst_ranges = nullptr) const;
    int32_t seq_extract_sparse_kv_ex(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_kv_layer_mut_view * req_layers,
            uint32_t n_layers,
            llama_token * out_tok_hist,
            uint32_t n_tok_hist,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            llama_pinned_download_ring * ext_downloader = nullptr) const;
    bool supports_sparse_idx(uint32_t idx_dim, uint32_t kpool) const;
    int32_t validate_sparse_idx_inject(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_idx_layer_view * req_layers,
            uint32_t n_layers,
            uint32_t exp_idx_dim,
            uint32_t exp_kpool,
            bool * out_all_pooled = nullptr) const;
    int32_t reserve_sparse_idx_inject_scratch(
            llama_seq_id seq_id,
            uint32_t n_tokens,
            const llama_idx_layer_view * req_layers,
            uint32_t n_layers,
            uint32_t exp_idx_dim,
            uint32_t n_pos_per_embd_parent,
            llama_pinned_upload_ring * ext_uploader = nullptr);
    int32_t seq_inject_sparse_idx_with_sinfo(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_idx_layer_view * req_layers,
            uint32_t n_layers,
            uint32_t exp_idx_dim,
            uint32_t exp_kpool,
            uint32_t n_pos_per_embd_parent,
            const llama_token * tok_hist,
            const slot_info & sinfo_in,
            llama_pinned_upload_ring * ext_uploader = nullptr,
            llama_inject_validation validation = llama_inject_validation::REQUIRED);

    std::unique_ptr<llama_kv_hydrated_part> capture_hydrated_part(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist) const;

    std::unique_ptr<llama_kv_hydrated_part> capture_hydrated_idx_part(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens) const;

    int32_t validate_restore_hydrated_part(
            llama_seq_id seq_id,
            const llama_kv_hydrated_part & part,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist) const;

    int32_t restore_hydrated_part_ex(
            llama_seq_id seq_id,
            const llama_kv_hydrated_part & part,
            bool allow_mrope_1d,
            bool allow_ple_tok_hist,
            slot_info * out_sinfo = nullptr,
            bool prevalidated = false,
            llama_pinned_upload_ring * ext_uploader = nullptr);

    int32_t validate_restore_hydrated_idx_part(
            llama_seq_id seq_id,
            const llama_kv_hydrated_part & part) const;

    int32_t restore_hydrated_idx_part_with_sinfo(
            llama_seq_id seq_id,
            const llama_kv_hydrated_part & part,
            uint32_t n_pos_per_embd_parent,
            const llama_token * tok_hist,
            const slot_info & sinfo_in);
    int32_t validate_sparse_idx_extract(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_idx_layer_mut_view * req_layers,
            uint32_t n_layers,
            uint32_t exp_idx_dim,
            uint32_t exp_kpool,
            llama_pos seq_stale_pos,
            std::vector<uint32_t> * out_pos_cells = nullptr,
            std::vector<llama_memory_byte_range> * out_dst_ranges = nullptr) const;
    void release_device_buffers_for_unconfirmed_dma() noexcept;
    int32_t seq_extract_sparse_idx(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_idx_layer_mut_view * req_layers,
            uint32_t n_layers,
            uint32_t exp_idx_dim,
            uint32_t exp_kpool,
            llama_pos seq_stale_pos,
            llama_pinned_download_ring * ext_downloader = nullptr) const;
    uint32_t get_n_layers() const { return (uint32_t) layers.size(); }

    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // full-size SWA cache (--swa-full): do not recycle or skip cells outside the window, the attention mask still uses n_swa
    bool swa_keep_all = false;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // K/V of the sparse attention layers in a file mapped to host memory (--kv-offload-dir)
    struct kv_file_map {
        void * addr = nullptr;
        size_t size = 0;
        int    fd   = -1;
        ~kv_file_map();
    };
    std::unique_ptr<kv_file_map> kv_file;
    std::set<int32_t>            kv_file_layers;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);

    struct idx_cell_run {
        uint32_t cell_from;
        uint32_t cell_to;
        uint32_t tok_off;
    };

    mutable llama_pinned_upload_ring uploader;
    mutable llama_pinned_download_ring downloader;
    mutable std::atomic<uint64_t> sparse_inject_validate_count{0};
    mutable std::atomic<uint64_t> sparse_idx_inject_validate_count{0};
    std::vector<idx_cell_run>   kv_inject_runs;
    std::vector<llama_pos>      kv_inject_pos;
    std::vector<int32_t>        kv_inject_n_seq_id;
    std::vector<llama_seq_id *> kv_inject_seq_id;
    std::vector<llama_token>    kv_inject_tok;
    std::vector<float>          idx_inject_zero_f32;
    std::vector<uint8_t>        idx_inject_zero_bytes;
    std::vector<idx_cell_run>   idx_inject_runs;
    std::vector<llama_pos>      idx_inject_pos;
    std::vector<int32_t>        idx_inject_n_seq_id;
    std::vector<llama_seq_id *> idx_inject_seq_id;
    std::vector<llama_token>    idx_inject_tok;
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
