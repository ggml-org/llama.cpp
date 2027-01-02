#pragma once

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

//
// DSV4 / DSV4.1 KV cache on k-pools
//
// A compressed row of a DSV4 layer is a learned pool of `ratio` consecutive positions of a sequence (CSA/LID with
// overlap: of 2*ratio positions, the previous block and its own). The cache keeps:
//
//   raw  - the window cache: one cell per token, unified or one stream per sequence as the context asks
//   side - per compressor layer the [kv | score] rows the compressor computed for each token, one row per raw window
//          cell (the same row index as the raw K)
//   pool - the compressed rows: one cell per completed block, pos = block index. Sequences whose members are the same
//          cells share the pool cell (a prefix copied with seq_cp, tokens decoded for several sequences at once)
//
// A pool is computed once, in the ubatch whose token completes its block, from its member rows in the side storage.
// Rolling a sequence back only removes cells: a later ubatch recomputes the partial block from the window.
//
// The graph reads per slice: a slice is a group of tokens with the same sequences (an equal split ubatch has one per
// sequence set). Each slice reads the rows of its first sequence, either as a view of the cache (one slice, rows in
// cell order) or through a list of rows that the graph gathers.
//

// per compressor layer: F32 [kv | score] rows, one per raw window cell
class llama_dsv4_side {
public:
    llama_dsv4_side(
            const llama_model & model,
                         bool   no_alloc,
                         bool   offload,
                     uint32_t   n_rows,
                     uint32_t   n_embd,
                   const char * name,
        const llama_memory_i::layer_filter_cb & filter);

    bool     has_layer(int32_t il) const;
    uint32_t get_n_rows() const { return n_rows; }

    // [2*n_embd, n_rows]
    ggml_tensor * get(int32_t il) const;

    // rows [2*n_embd, n] stored at idxs (I64 [n]); the result is the whole storage after the write
    ggml_tensor * cpy(ggml_context * ctx, ggml_tensor * rows, ggml_tensor * idxs, int32_t il) const;

    void clear();

    // the rows in this order, grouped in runs
    void state_write_rows(llama_io_write_i & io, const std::vector<uint32_t> & rows) const;
    void state_read_rows (llama_io_read_i  & io, const std::vector<uint32_t> & rows);

    // host-staged copy of rows [src0, src0 + n) to [dst0, dst0 + n) in every layer (non-unified seq_cp)
    void copy_rows(uint32_t src0, uint32_t dst0, uint32_t n);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    const uint32_t n_rows;
    const uint32_t n_embd;

    llama_memory_bufs ctxs_bufs;

    std::vector<ggml_tensor *> layers;
    std::unordered_map<int32_t, int32_t> map_layer_ids;
};

class llama_kv_cache_dsv4 : public llama_memory_i {
public:
    llama_kv_cache_dsv4(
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
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse);

    ~llama_kv_cache_dsv4() = default;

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

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache_dsv4 specific API
    //

    // a block type: CSA (with its LID twin on DSV4) or HCA
    struct comp_type {
        uint32_t ratio   = 0;
        bool     overlap = false; // members are the previous block and the own block
        llama_kv_cache  * kv   = nullptr;
        llama_dsv4_side * side = nullptr; // null when ratio == 1: the pool is the token itself

        uint32_t n_members() const { return overlap ? 2*ratio : ratio; }
    };

    llama_kv_cache_iswa * get_raw() const { return kv_raw.get(); }
    llama_kv_cache      * get_csa() const { return kv_csa.get(); }
    llama_kv_cache      * get_hca() const { return kv_hca.get(); }
    llama_kv_cache      * get_lid() const { return kv_lid.get(); }

    llama_dsv4_side * get_side_csa() const { return side_csa.get(); }
    llama_dsv4_side * get_side_hca() const { return side_hca.get(); }
    llama_dsv4_side * get_side_lid() const { return side_lid.get(); }

    comp_type get_type_csa() const;
    comp_type get_type_hca() const;

    // layer whose compressed-KV storage `il` reads, -1 = no compressed KV
    int32_t get_comp_read_layer(int32_t il) const { return comp_read[il]; }

    uint32_t get_n_seq_max() const { return n_seq_max; }

    // reads are views of the streams of the slices, else rows of a unified stream shared by several sequences
    bool get_reads_view() const { return !unified || n_seq_max == 1; }

    bool is_v41() const { return v41; }

    // how far back from a position the window must reach for the next token: attention window or pool members
    uint32_t get_span() const;

    // true if no token at a position >= p_min attends to the window cell at position p
    bool is_out_of_window(llama_pos p, llama_pos p_min) const;

    // V4.1 prefill pruning: the layers after get_prune_layer() skip the tokens of a batch that are get_prune_keep()
    // or more positions before the sequence's first output, so their raw K is not written there. -1 = no pruning
    int32_t get_prune_layer() const { return prune_layer; }
    int64_t get_prune_keep()  const { return (int64_t) n_swa + n_rs_seq; }

    // the batch pruned the positions of seq_id up to pos (inclusive)
    void set_pruned(llama_seq_id seq_id, llama_pos pos);

private:
    llama_hparams hparams_raw;
    llama_hparams hparams_csa;
    llama_hparams hparams_hca;
    llama_hparams hparams_lid;

    const uint32_t n_seq_max;
    const uint32_t n_rs_seq;
    const bool     unified;
    const bool     v41;

    uint32_t ratio_csa = 0;
    uint32_t ratio_hca = 0;

    // the model's attention window (the raw cache keeps more, see get_span)
    uint32_t n_swa = 0;

    int32_t prune_layer = -1;

    // per sequence: the last position that may lack the raw K of the pruned layers, -1 = none. A rollback is exact
    // only if the window of the next token stays above it
    std::vector<llama_pos> pruned_max;

    // [n_layer] storage layer -> layer whose rows it holds (itself, or the source of a mirror)
    std::vector<int32_t> comp_il_src;

    // [n_layer] layer -> layer whose compressed-KV storage it reads (itself, its V4.1 kv source or a mirror), -1 = none
    std::vector<int32_t> comp_read;

    std::unique_ptr<llama_kv_cache_iswa> kv_raw;
    std::unique_ptr<llama_kv_cache>      kv_csa;
    std::unique_ptr<llama_kv_cache>      kv_hca;
    std::unique_ptr<llama_kv_cache>      kv_lid;

    std::unique_ptr<llama_dsv4_side> side_csa;
    std::unique_ptr<llama_dsv4_side> side_hca;
    std::unique_ptr<llama_dsv4_side> side_lid;

    // the raw window cells saved for seq_id, as global rows, in the order llama_kv_cache::state_write writes them
    std::vector<uint32_t> state_rows(llama_seq_id seq_id) const;

    // the lowest p0 of a partial seq_rm, -1 for an empty sequence
    llama_pos seq_rm_min(llama_seq_id seq_id) const;

    // drop seq_id from the pools that hold a position >= p0 (all of them for p0 <= 0)
    void pools_rm(llama_seq_id seq_id, llama_pos p0);
};

class llama_kv_cache_dsv4_context;

// window cache access for the graph
class llama_kv_cache_dsv4_raw_context {
public:
    explicit llama_kv_cache_dsv4_raw_context(const llama_kv_cache_dsv4_context * ctx) : ctx(ctx) {}

    uint32_t get_n_kv() const;

    // [n_embd_head, 1, n_kv, n_slices]; rows: I32 [n_kv*n_slices] or null for the view of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, ggml_tensor * rows) const;
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    std::vector<ggml_tensor *> get_k_rot() const;

    void set_input_k_idxs(ggml_tensor * dst) const;

    // token history of the raw (window) cells, for host-side n-gram hashing (deepseek41 Engram)
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // the mask columns of slice `slice` whose rows hold positions [p0, p1) of seq_id
    void get_cols_in_pos_range(uint32_t slice, llama_seq_id seq_id, llama_pos p0, llama_pos p1, std::vector<uint32_t> & res) const;

private:
    const llama_kv_cache_dsv4_context * ctx;
};

// compressed cache access for the graph
class llama_kv_cache_dsv4_comp_context {
public:
    llama_kv_cache_dsv4_comp_context(const llama_kv_cache_dsv4_context * ctx, int type) : ctx(ctx), type(type) {}

    uint32_t get_n_kv() const;

    // [n_embd_head, 1, n_kv, n_slices], the storage type; rows: I32 [n_kv*n_slices] or null for the view of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, ggml_tensor * rows) const;

    // the whole storage of `il` as rows: [n_embd, size*n_stream]
    ggml_tensor * get_k_rows(ggml_context * ctx, int32_t il) const;

    // new pool rows [n_embd, n] at the global rows idxs (I64 [n])
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;

    std::vector<ggml_tensor *> get_k_rot() const;

private:
    llama_kv_cache * get_kv() const;

    const llama_kv_cache_dsv4_context * ctx;
    int type; // 0 csa, 1 hca, 2 lid (reads the csa layout)
};

class llama_kv_cache_dsv4_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // pools of one block type in one ubatch
    struct pool_plan {
        // APE row of each token, pos % ratio
        std::vector<int32_t> state_pos;

        // member rows of each pool, [n_members, n_pool]: rows of the side storage, or for ratio 1 the token of the
        // ubatch. Overlap: all previous halves first, then all own halves
        std::vector<int32_t> read_idxs;

        // per member of read_idxs: 0, or -inf for a member before position 0 (its row is a stand-in)
        std::vector<float> read_mask;

        // destination of each pool: global row of the pool cache (a free cell for the padding)
        std::vector<int64_t> write_idxs;

        // RoPE position of each pool: its first own member
        std::vector<int32_t> write_pos;

        // real pools to put in the pool cache: cell, block, sequences
        struct cell {
            uint32_t strm;
            uint32_t idx;
            llama_pos b;
            std::vector<llama_seq_id> seqs;
        };
        std::vector<cell> cells;
    };

    // what the graph of the current ubatch reads from one cache
    struct read_info {
        int64_t  n_slices = 1;
        int64_t  n_kv     = 0;
        bool     view     = true; // view of cells [0, n_kv) of the streams [strm, strm + n_slices), else rows
        uint32_t strm     = 0;

        std::vector<int32_t>   rows; // [n_kv, n_slices] global rows, padding repeats a valid row
        std::vector<llama_pos> pos;  // [n_kv, n_slices] position / block of each column, -1 = never visible
        std::vector<int32_t>   n_visible; // comp: visible pools of each token
    };

    llama_kv_cache_dsv4_context(llama_memory_status status);

    // full cache (reserve)
    llama_kv_cache_dsv4_context(llama_kv_cache_dsv4 * kv);

    // update
    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            llama_context * lctx,
            bool optimize);

    // batch
    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_swa,
            std::vector<llama_ubatch> ubatches,
            std::vector<pool_plan> plans_csa,
            std::vector<pool_plan> plans_hca);

    virtual ~llama_kv_cache_dsv4_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_dsv4_context specific API
    //

    const llama_kv_cache_dsv4_raw_context  * get_raw() const { return &ctx_raw; }
    const llama_kv_cache_dsv4_comp_context * get_csa() const { return &ctx_csa; }
    const llama_kv_cache_dsv4_comp_context * get_hca() const { return &ctx_hca; }
    const llama_kv_cache_dsv4_comp_context * get_lid() const { return &ctx_lid; }

    const llama_dsv4_side * get_side_csa() const { return kv->get_side_csa(); }
    const llama_dsv4_side * get_side_hca() const { return kv->get_side_hca(); }
    const llama_dsv4_side * get_side_lid() const { return kv->get_side_lid(); }

    // pools and reads of the current ubatch (for a reserve: of the worst case of `ubatch`)
    const pool_plan & get_plan_csa(const llama_ubatch & ubatch) const;
    const pool_plan & get_plan_hca(const llama_ubatch & ubatch) const;

    const read_info & get_read_raw(const llama_ubatch & ubatch) const;
    const read_info & get_read_csa(const llama_ubatch & ubatch) const;
    const read_info & get_read_hca(const llama_ubatch & ubatch) const;

    // the reads of the graph being built (in a reserve: the last ubatch shape asked for)
    const read_info & cur_read_raw() const { return reserve ? res_read_raw : read_raw; }
    const read_info & cur_read_csa() const { return reserve ? res_read_csa : read_csa; }
    const read_info & cur_read_hca() const { return reserve ? res_read_hca : read_hca; }

    // token groups of the graph
    int64_t get_n_slices(const llama_ubatch & ubatch) const;

    // per sequence: first position and first output position of the whole batch (deepseek41 pruning)
    const std::vector<llama_pos> & get_output_pos() const { return output_pos; }
    const std::vector<llama_pos> & get_p_min() const { return p_min; }

    int32_t get_comp_read_layer(int32_t il) const { return kv->get_comp_read_layer(il); }

    llama_kv_cache_dsv4 * get_kv() const { return kv; }

    const llama_kv_cache::slot_info & get_sinfo_swa() const;

    bool is_reserve() const { return reserve; }

private:
    llama_kv_cache_dsv4 * kv = nullptr;

    llama_memory_status status;

    size_t i_next = 0;

    slot_info_vec_t sinfos_base;
    slot_info_vec_t sinfos_swa;

    std::vector<llama_ubatch> ubatches;

    std::vector<pool_plan> plans_csa;
    std::vector<pool_plan> plans_hca;

    // update contexts of the caches
    std::vector<llama_memory_context_ptr> ctx_upd;

    // reads of the current ubatch, filled by apply()
    read_info read_raw;
    read_info read_csa;
    read_info read_hca;

    // reserve: worst-case plans and reads built on demand for the ubatch of the graph
    bool reserve = false;
    mutable pool_plan res_plan_csa;
    mutable pool_plan res_plan_hca;
    mutable read_info res_read_raw;
    mutable read_info res_read_csa;
    mutable read_info res_read_hca;
    mutable uint32_t  res_n_tokens = UINT32_MAX;
    mutable uint32_t  res_n_seqs   = UINT32_MAX;
    void build_reserve(const llama_ubatch & ubatch) const;

    llama_kv_cache_dsv4_raw_context  ctx_raw;
    llama_kv_cache_dsv4_comp_context ctx_csa;
    llama_kv_cache_dsv4_comp_context ctx_hca;
    llama_kv_cache_dsv4_comp_context ctx_lid;

    std::vector<llama_pos> output_pos;
    std::vector<llama_pos> p_min;

    void build_reads();
};
