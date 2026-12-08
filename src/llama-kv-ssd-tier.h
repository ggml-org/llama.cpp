// 3-tier lossless sparse KV cache (VRAM staging -> shared aligned RAM L2 -> NVMe SSD L3).
//
// Designed for block-sparse attention models (qwen4exp QSA, glm5-next) using llama_memory_hybrid_idx.
// Stores quantized or F16 K/V rows in 4 KiB-aligned blocks (packing `cells_per_block` cells of K+V
// per block so a single NVMe read fetches both K and V).
#pragma once

#include "ggml.h"
#include "llama-kv-ssd-store.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class llama_kv_ssd_tier {
public:
    struct params {
        std::string ssd_dir;           // empty -> OS temp dir (/var/tmp on POSIX)
        size_t      ram_mib       = 1024;
        uint32_t    n_layers      = 0;
        uint32_t    kv_size       = 0; // cells per stream
        uint32_t    n_stream      = 1;
        uint32_t    cells_per_blk = 4; // matches QSA kpool (4)
        ggml_type   type_k        = GGML_TYPE_Q8_0;
        ggml_type   type_v        = GGML_TYPE_Q8_0;
        uint32_t    n_embd_k_gqa  = 0;
        uint32_t    n_embd_v_gqa  = 0;
    };

    struct stats {
        uint64_t ram_hits         = 0;
        uint64_t ssd_misses       = 0;
        uint64_t ssd_reads        = 0;
        uint64_t ssd_writes       = 0;
        uint64_t ssd_read_bytes   = 0;
        uint64_t ssd_write_bytes  = 0;
        uint64_t ssd_read_us      = 0;
        uint64_t ssd_write_us     = 0;
        uint64_t stage_truncs     = 0;
        uint32_t ioring_layers    = 0;
        uint32_t reg_layers       = 0;
    };

    llama_kv_ssd_tier() = default;
    ~llama_kv_ssd_tier();

    llama_kv_ssd_tier(const llama_kv_ssd_tier &) = delete;
    llama_kv_ssd_tier & operator=(const llama_kv_ssd_tier &) = delete;

    bool init(const params & p, std::string * err = nullptr);
    void clear();

    bool     is_ready()       const { return ready_; }
    uint32_t n_layers()       const { return p_.n_layers; }
    uint32_t kv_size()        const { return p_.kv_size; }
    uint32_t n_stream()       const { return p_.n_stream; }
    uint32_t cells_per_blk()  const { return p_.cells_per_blk; }
    size_t   k_row_bytes()    const { return k_row_bytes_; }
    size_t   v_row_bytes()    const { return v_row_bytes_; }
    size_t   block_bytes()    const { return block_bytes_; }
    size_t   ram_slots()      const { return n_ram_slots_; }
    size_t   ram_bytes()      const { return ram_bytes_; }
    ggml_type type_k()        const { return p_.type_k; }
    ggml_type type_v()        const { return p_.type_v; }

    struct op_ctx {
        llama_kv_ssd_tier * tier      = nullptr;
        uint32_t            layer_idx = 0;
        int64_t             q_start   = 0;
        int64_t             n_q       = 0;
        int64_t             n_kv      = 0;
        int64_t             n_stage   = 0;
        int64_t             kpool     = 0;
    };

    // Returns a pointer to a stable op_ctx owned by this tier (valid for the lifetime of the tier).
    op_ctx * get_op_ctx(uint32_t layer_idx, int64_t q_start, int64_t n_q, int64_t n_kv, int64_t n_stage, int64_t kpool);

    stats get_stats() const;

    // Store newly computed K and V rows (already in type_k / type_v layout) at global cell indices.
    // `k_src` has `n_tokens` contiguous rows of `k_row_bytes()` bytes; `v_src` of `v_row_bytes()`.
    // `k_idxs` holds `n_tokens` global cell indices (int64_t, matching llama_kv_cache::cpy_k).
    bool store_rows(uint32_t layer_idx,
                    const void * k_src,
                    const void * v_src,
                    const int64_t * k_idxs,
                    int64_t n_tokens);

    // Prepare sparse K/V gather for queries [q_start, q_start + n_q) of a QSA layer.
    // Selects unique live cells from `top_k`, `score`, `pool_idxs`, `tail_idxs`, fetches any
    // missing blocks from NVMe into L2 RAM, writes packed K rows into `k_stage_dst` (n_stage rows),
    // and caches the active cell list & per-query mask for the immediately following `gather_v_stage`
    // and `fill_mask_stage` calls on the same `layer_idx`.
    bool prepare_and_gather_k(uint32_t layer_idx,
                              const int32_t * top_k,      // [n_top_pool, n_tokens_total]
                              int64_t n_top_pool,
                              const float *   score,      // [n_pool, n_tokens_total]
                              int64_t n_pool,
                              const int32_t * pool_idxs,  // [kpool, n_pool]
                              int64_t kpool,
                              const int32_t * tail_idxs,  // [kpool - 1, n_tokens_total]
                              int64_t n_kv,
                              int64_t q_start,
                              int64_t n_q,
                              int64_t n_stage,
                              void *  k_stage_dst);       // [n_stage] rows of k_row_bytes()

    // Copy V rows corresponding to the cells prepared by `prepare_and_gather_k` into `v_stage_dst`.
    // Thread-safe across [ith, nth) shards for the same layer_idx after prepare_and_gather_k completes.
    bool gather_v_stage(uint32_t layer_idx, int64_t n_stage, void * v_stage_dst, int ith = 0, int nth = 1);

    // Write the compact attention mask [n_stage, n_q] (F16 or F32): 0.0 for selected cells, -inf elsewhere.
    // Thread-safe across [ith, nth) shards for the same layer_idx after prepare_and_gather_k completes.
    bool fill_mask_stage(uint32_t layer_idx, int64_t n_stage, int64_t n_q, ggml_type mask_type, void * mask_dst, int ith = 0, int nth = 1);

    // State persistence helpers (used by llama_kv_cache::state_write_data / state_read_data / state_clear
    // for --cache-ram checkpoints and /slots/{id}?action=save|restore).
    // `cell_from` inclusive, `cell_to` exclusive, in global cell indices [0 .. kv_size * n_stream).
    // If `src == nullptr` in write_cell_range, the range is zeroed.
    bool read_cell_range (uint32_t layer_idx, bool is_v, uint32_t cell_from, uint32_t cell_to, void * dst);
    bool write_cell_range(uint32_t layer_idx, bool is_v, uint32_t cell_from, uint32_t cell_to, const void * src);

private:
    struct block_meta {
        int32_t ram_slot = -1;
        uint8_t flags    = 0; // bit 0: on SSD, bit 1: dirty in RAM
    };

    struct slot_meta {
        int32_t  layer_idx = -1;
        uint32_t block_id  = 0;
        uint64_t pin_gen   = 0;
        uint8_t  ref_bit   = 0;
    };

    struct layer_stage_state {
        std::vector<uint32_t> stage_cells; // [n_active] global cell indices
        std::vector<int32_t>  stage_slots; // [n_active] L2 RAM slot for each cell's block
        std::vector<uint8_t>  query_mask;  // [n_q * n_active] 1 if query sees stage cell, 0 otherwise
        int64_t               n_q      = 0;
        int64_t               n_active = 0;
    };

    static constexpr uint8_t FLAG_ON_SSD = 1u << 0;
    static constexpr uint8_t FLAG_DIRTY  = 1u << 1;

    int32_t alloc_ram_slot_locked(uint64_t cur_gen);
    bool    flush_dirty_batch_locked(int32_t start_slot, uint64_t cur_gen);
    bool    ensure_blocks_in_ram_locked(uint32_t layer_idx,
                                        const uint32_t * block_ids,
                                        size_t count,
                                        uint64_t cur_gen);

    uint8_t * slot_ptr(int32_t slot) const {
        return ram_base_ + static_cast<size_t>(slot) * block_bytes_;
    }

    params p_{};
    bool   ready_            = false;
    size_t k_row_bytes_      = 0;
    size_t v_row_bytes_      = 0;
    size_t cell_stride_      = 0;
    size_t block_bytes_      = 0;
    uint32_t total_cells_    = 0;
    uint32_t blocks_per_lyr_ = 0;

    uint8_t * ram_base_      = nullptr;
    size_t    ram_bytes_     = 0;
    size_t    n_ram_slots_   = 0;
    size_t    clock_hand_    = 0;
    uint64_t  pin_gen_       = 1;

    // 4 KiB-aligned staging buffer for coalescing contiguous dirty block writes to SSD.
    uint8_t * write_stage_        = nullptr;
    size_t    write_stage_blocks_ = 128;

    std::vector<slot_meta>                      slots_;
    std::vector<std::vector<block_meta>>        blocks_; // [n_layers][blocks_per_lyr_]
    std::vector<std::unique_ptr<llama_kv_ssd_store>> stores_;
    std::vector<layer_stage_state>              stage_;

    // Reusable scratch for deduplicating cells and coalescing reads (protected by mu_).
    std::vector<int32_t>  cell_to_stage_;
    std::vector<uint32_t> cell_gen_;
    uint32_t              dedup_gen_ = 1;

    std::vector<uint32_t> tmp_miss_blocks_;
    std::vector<llama_kv_ssd_store::read_req> tmp_reqs_;
    std::deque<op_ctx>    op_ctxs_;

    mutable std::mutex mu_;

    std::atomic<uint64_t> stat_ram_hits_{0};
    std::atomic<uint64_t> stat_ssd_misses_{0};
    std::atomic<uint64_t> stat_ssd_reads_{0};
    std::atomic<uint64_t> stat_ssd_writes_{0};
    std::atomic<uint64_t> stat_ssd_read_bytes_{0};
    std::atomic<uint64_t> stat_ssd_write_bytes_{0};
    std::atomic<uint64_t> stat_ssd_read_us_{0};
    std::atomic<uint64_t> stat_ssd_write_us_{0};
    std::atomic<uint64_t> stat_stage_truncs_{0};
};
