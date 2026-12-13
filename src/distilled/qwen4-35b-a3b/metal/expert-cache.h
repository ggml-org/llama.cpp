#pragma once

#include "loader.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace q4_metal {

struct doorbell_step {
    uint32_t layer      = 0;
    uint32_t dedup_off  = 0; // byte offset in buf_db_dedup
    uint32_t slot_off   = 0; // byte offset in buf_exp_slots
    bool     use_ids_t1 = false; // true: read 8 expert IDs directly from moe_ids_ptr (T == 1)
    uint32_t routed_y   = Q4M_N_EXPERT_USED;
    uint32_t routed_z   = 1u;
    uint32_t dn_y       = 1u;
};

enum class ring_layer_src : uint8_t {
    CACHED_HIT = 0, // already intact in cache_buf (0 SSD reads)
    CACHE_FILL = 1, // Bresenham slab stream directly into unallocated cache_buf slots
    RING_BUF   = 2, // stream into ring_buf[ring_buf_idx]
};

struct ring_layer_plan {
    ring_layer_src src             = ring_layer_src::RING_BUF;
    uint8_t        ring_buf_idx    = 0;
    int32_t        cache_base_slot = -1;
    uint64_t       done_event_val  = 0;
};

class expert_cache {
public:
    expert_cache() = default;
    ~expert_cache();

    expert_cache(const expert_cache &)             = delete;
    expert_cache & operator=(const expert_cache &) = delete;

#ifdef __OBJC__
    bool init(
            id<MTLDevice>         device,
            const model_weights * weights,
            bool                  no_alloc,
            std::string         & err);

    id<MTLBuffer> cache_buf() const { return cache_buf_; }
    id<MTLBuffer> ring_buf(uint32_t /*idx*/) const { return has_ring_ ? cache_buf_ : nil; }
    size_t        ring_buf_off(uint32_t idx) const { return ring_buf_off_[idx % std::max<uint32_t>(1u, n_ring_bufs_)]; }

    void start_decode_doorbell(
            id<MTLSharedEvent>    ev_g2c,
            id<MTLSharedEvent>    ev_c2g,
            uint64_t              base_g2c,
            uint64_t              base_c2g,
            const uint8_t       * dedup_base,
            const uint32_t      * moe_ids_ptr,
            uint8_t             * slot_tbl_base,
            const doorbell_step * steps,
            uint32_t              n_steps);

    void start_cache_prefill_doorbell(
            id<MTLSharedEvent>    ev_g2c,
            id<MTLSharedEvent>    ev_c2g,
            uint64_t              base_g2c,
            uint64_t              base_c2g,
            const uint32_t      * moe_ids_ptr,
            uint32_t              n_tokens,
            uint8_t             * slot_tbl_base,
            const doorbell_step * steps,
            uint32_t              n_steps);

    void start_ring_prefill(
            id<MTLSharedEvent>       ev_g2c,
            const ring_layer_plan    plan[Q4M_N_LAYER],
            uint8_t                * slot_tbl_base,
            bool                     is_final_chunk = false,
            const uint32_t         * prefill_hist   = nullptr);
#endif

    void shutdown();

    void build_ring_plan(
            ring_layer_plan   plan[Q4M_N_LAYER],
            uint64_t        & ev_g2c_cursor,
            uint8_t         * slot_tbl_base,
            bool              is_final_chunk = false);

    bool wait_ring_layer_ready(uint32_t il);
    void finish_ring_prefill();
    void stop_doorbell();

    void evict_ring_tail_slots();
    bool load_layer_to_ring(uint32_t layer, uint32_t ring_idx);

    bool     has_ring()                 const { return has_ring_; }
    uint32_t max_cache_prefill_tokens() const { return max_cache_prefill_T_; }
    size_t   total_bytes()              const { return cache_bytes_; }

    bool                               had_io_error()   const { return db_io_error_.load(std::memory_order_acquire); }
    std::shared_ptr<std::atomic<bool>> abort_flag_ptr() const { return db_abort_; }

private:
    static constexpr uint32_t k_max_pools      = 8u;
    static constexpr uint32_t k_max_io_threads = 16u;
    static constexpr uint32_t k_io_batch_ring  = 8u;
    static constexpr uint32_t k_max_ring_bufs  = 4u;

    struct slot_pool {
        uint32_t stride           = 0;
        uint64_t base_byte_off    = 0;
        uint32_t slot_base        = 0;
        uint32_t n_slots          = 0;
        uint32_t n_slots_non_ring = 0;
        uint32_t n_layers         = 0;
        uint32_t next_free        = 0;
        uint32_t clock_hand       = 0;
    };

    enum class job_kind : uint8_t {
        PREAD_RAW            = 0, // direct F_NOCACHE pread into dst
        VANILLA_SLICE        = 1, // pread 1 expert gate/up/down slice + NEON AoS->SoA repack
        VANILLA_RING_BATCH   = 2, // pread + repack [exp_begin..exp_begin+exp_count) into ring_buf
        VANILLA_CACHE_BATCH  = 3, // pread + repack [exp_begin..exp_begin+exp_count) into cache_buf slots
        REPACKED_CACHE_BATCH = 4, // direct pread [exp_begin..exp_begin+exp_count) into cache_buf slots
        RING_HARVEST_COPY    = 5, // memcpy 1 expert from ring_buf (SoA) into cache_buf slot
    };

    struct io_job {
        job_kind  kind      = job_kind::PREAD_RAW;
        uint8_t   role      = 0; // 0 = gate, 1 = up, 2 = down
        int       fd        = -1;
        uint8_t * dst       = nullptr;
        size_t    nbytes    = 0;
        uint64_t  file_off  = 0;
        uint32_t  layer     = 0;
        uint32_t  exp_begin = 0;
        uint32_t  exp_count = 0;
        uint32_t  base_slot = 0;
    };

    struct io_batch {
        std::vector<io_job>   jobs;
        std::atomic<size_t>   next_job  { 0 };
        std::atomic<size_t>   jobs_done { 0 };
        std::atomic<bool>     failed    { false };
        std::atomic<uint32_t> refs      { 0 };
    };

    enum class db_mode : uint32_t {
        DECODE_2PHASE = 0,
        CACHE_PREFILL = 1,
        RING_PREFILL  = 2,
    };

    uint64_t  slot_byte_off(uint32_t s) const;
    uint8_t * slot_ptr(uint32_t s) const;
    uint32_t  alloc_or_evict_slot(uint16_t layer, uint16_t exp_id);

    bool exec_io_job(const io_job & j, std::vector<uint8_t> & scratch) const;
    void start_io_pool();
    void stop_io_pool();
    bool dispatch_io_jobs(const io_job * jobs, size_t n_jobs);

    void start_doorbell_thread();
    void stop_doorbell_thread();
    void run_doorbell_step();
    void run_decode_2phase();
    void run_cache_prefill();
    void run_ring_prefill();

    const model_weights * weights_ = nullptr;
#ifdef __OBJC__
    id<MTLBuffer>      cache_buf_   = nil;
    id<MTLSharedEvent> db_ev_g2c_   = nil;
    id<MTLSharedEvent> db_ev_c2g_   = nil;
#else
    void *             cache_buf_   = nullptr;
    void *             db_ev_g2c_   = nullptr;
    void *             db_ev_c2g_   = nullptr;
#endif
    uint8_t * cache_base_                      = nullptr;
    uint8_t * ring_base_[k_max_ring_bufs]      = {};
    size_t    cache_bytes_                     = 0;
    size_t    ring_bytes_                      = 0;
    size_t    ring_tail_off_                   = 0;
    size_t    ring_buf_off_[k_max_ring_bufs]   = {};
    size_t    ring_one_bytes_[k_max_ring_bufs] = {};
    uint32_t  n_ring_bufs_                     = 0;

    uint32_t  n_exp_layers_        = Q4M_N_LAYER;
    uint32_t  n_pools_             = 0;
    slot_pool pools_[k_max_pools];
    uint32_t  layer_pool_[Q4M_MAX_EXP_LAYER] = {};
    uint32_t  n_slots_             = 0;
    uint32_t  max_cache_prefill_T_ = 32;
    bool      has_ring_            = false;

    int32_t  ring_layer_base_slot_[Q4M_MAX_EXP_LAYER] = {};
    bool     ring_plan_cache_[Q4M_MAX_EXP_LAYER]      = {};
    std::vector<uint32_t> free_slots_[k_max_pools];

    int32_t               slot_of_[Q4M_MAX_EXP_LAYER][Q4M_N_EXPERT];
    std::vector<uint16_t> slot_layer_;
    std::vector<uint16_t> slot_exp_;
    std::vector<uint8_t>  slot_pool_;
    std::vector<uint8_t>  clock_ref_;
    std::vector<uint64_t> slot_pin_gen_;
    uint64_t              pinned_gen_ = 0;

    uint64_t stat_hits_               = 0;
    uint64_t stat_misses_             = 0;
    uint64_t stat_evictions_          = 0;
    uint64_t stat_ring_layers_read_   = 0;
    uint64_t stat_ring_layers_cached_ = 0;
    uint64_t stat_harvested_          = 0;
    double   stat_harvest_ms_         = 0.0;
    double   stat_io_wait_ms_         = 0.0;

    // Persistent F_NOCACHE pread + NEON repack worker pool (wait-free on idle threads)
    uint32_t                n_io_threads_    = 8u;
    std::thread             io_threads_[k_max_io_threads];
    bool                    io_pool_started_ = false;
    std::mutex              io_mtx_;
    std::condition_variable io_cv_start_;
    bool                    io_quit_         = false;
    uint64_t                io_epoch_        = 0;
    io_batch                io_batches_[k_io_batch_ring];
    std::vector<uint8_t>    db_scratch_; // doorbell thread's own scratch for direct job participation

    // Persistent doorbell responder thread
    std::thread             db_thread_;
    bool                    db_thread_started_ = false;
    std::mutex              db_mtx_;
    std::condition_variable db_cv_start_;
    std::condition_variable db_cv_done_;
    bool                    db_quit_           = false;
    bool                    db_active_         = false;
    uint64_t                db_epoch_          = 0;
    db_mode                 db_mode_           = db_mode::DECODE_2PHASE;
    uint64_t                db_base_g2c_       = 0;
    uint64_t                db_base_c2g_       = 0;
    const uint8_t         * db_dedup_base_     = nullptr;
    const uint32_t        * db_moe_ids_ptr_    = nullptr;
    uint32_t                db_n_tokens_       = 0;
    uint8_t               * db_slot_tbl_base_  = nullptr;
    std::vector<doorbell_step> db_steps_;
    ring_layer_plan         db_ring_plan_[Q4M_N_LAYER];
    bool                    db_is_final_chunk_ = false;
    const uint32_t        * db_prefill_hist_   = nullptr;
    std::atomic<bool>                  db_stop_     { false };
    std::shared_ptr<std::atomic<bool>> db_abort_    = std::make_shared<std::atomic<bool>>(false);
    std::atomic<bool>                  db_io_error_ { false };

    // Ring prefill layer-ready notification
    std::mutex              ring_mtx_;
    std::condition_variable ring_cv_;
    std::atomic<uint32_t>   ring_ready_layer_  { 0 };
};

} // namespace q4_metal
