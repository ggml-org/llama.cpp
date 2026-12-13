#pragma once

#include "driver.h"
#include "loader.h"
#include "qwen4-protocol.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace q4_hex {

class expert_cache {
public:
    expert_cache() = default;
    ~expert_cache();

    expert_cache(const expert_cache &)            = delete;
    expert_cache & operator=(const expert_cache &) = delete;

    static size_t select_budget_mb(uint64_t reserved_other_bytes, bool already_allocated = false);

    bool init(
        const distilled_weights * weights,
        uint64_t                  reserved_other_bytes,
        bool                      no_alloc,
        std::string &             err);

    bool map_to_domain(int domain, uint64_t htp_handle, std::string & err);
    bool map_to_domains(const int * domains, const uint64_t * handles, uint32_t n_npu, std::string & err);
    void release_all(const uint64_t * handles, uint32_t n_handles);
    void release(uint64_t htp_handle);

    uint32_t             n_slabs()        const { return n_slabs_; }
    uint32_t             units_per_slab() const { return units_per_slab_; }
    const rpcmem_arena & slab(uint32_t s) const { return slabs_[s]; }
    size_t               total_bytes()    const;
    uint32_t             slot_stride()    const { return slot_stride_; }
    uint32_t             n_slots()        const { return n_slots_; }
    bool                 is_resident()    const { return resident_; }
    uint32_t             layer_unit_base(uint32_t il) const { return layer_unit_base_[il]; }
    uint32_t             layer_unit_step(uint32_t il) const { return layer_unit_step_[il]; }
    bool                 has_ring()       const { return has_ring_; }
    int32_t              ring_slab(uint32_t idx) const { return ring_slab_[idx & 1u]; }
    uint64_t             ring_off(uint32_t idx)  const { return ring_off_[idx & 1u]; }

    void evict_ring_tail_slots();
    void prepare_ring_cache(q4_exp_doorbell * db);
    void start_doorbell(
        q4_exp_doorbell * db,
        uint32_t          mode,
        uint16_t *        tok_embd_dst        = nullptr,
        bool              is_final_ring_chunk = false,
        const uint32_t *  prefill_hist        = nullptr);
    void finish_ring_prefill();
    void stop_doorbell();
    bool had_io_error() const { return db_io_error_.load(std::memory_order_acquire); }

private:
    enum class ring_layer_src : uint8_t {
        CACHED_HIT = 0,
        CACHE_FILL = 1,
        RING_BUF   = 2,
    };

    struct ring_layer_plan {
        ring_layer_src src             = ring_layer_src::RING_BUF;
        int32_t        cache_base_slot = -1;
    };

    struct pread_job {
        q4_file_handle  fd;
        bool            is_direct;
        uint8_t *       dst;
        size_t          nbytes;
        uint64_t        file_off;
        uint16_t        req_idx;
        uint8_t         vanilla_mode; // 0 = direct, 1 = single tensor tile, 2 = vanilla ring batch, 3 = vanilla cache batch, 4 = harvest memcpy
        uint8_t         vanilla_role; // 0 = gate, 1 = up, 2 = down (for vanilla_mode == 1)
        uint16_t        layer;
        uint16_t        exp_begin;
        uint16_t        exp_count;
        const uint8_t * src       = nullptr; // for harvest memcpy (vanilla_mode == 4)
        uint32_t        base_unit = 0u;      // for vanilla cache batch (vanilla_mode == 3)
        uint32_t        unit_step = 1u;      // for vanilla cache batch (vanilla_mode == 3)
    };

    bool exec_pread_job(const pread_job & j) const;

    void start_io_pool();
    void stop_io_pool();
    void start_doorbell_thread();
    void stop_doorbell_thread();
    bool dispatch_pread_jobs(const pread_job * jobs, size_t n_jobs, q4_exp_doorbell * notify_db = nullptr);

    uint32_t  slot_to_unit(uint32_t s) const;
    uint8_t * unit_ptr(uint32_t u) const;
    uint8_t * ring_ptr(uint32_t idx) const;
    bool      is_big_layer(uint32_t il) const;
    uint32_t  alloc_or_evict_slot(uint16_t layer, uint16_t exp_id);
    void      run_doorbell_loop(q4_exp_doorbell * db, uint32_t mode);

    const distilled_weights * weights_             = nullptr;
    rpcmem_arena              slabs_[Q4_MAX_EXP_SLABS];
    uint32_t                  slab_units_[Q4_MAX_EXP_SLABS] = {};
    uint32_t                  n_slabs_             = 0u;
    uint32_t                  units_per_slab_      = 0u;
    uint32_t                  total_units_         = 0u;
    uint32_t                  slot_stride_         = 0u;
    uint32_t                  n_slots_             = 0u; // total logical slots (small + big)
    uint32_t                  n_small_slots_       = 0u; // 1-unit slots [0 .. n_small_slots_ - 1]
    uint32_t                  n_big_slots_         = 0u; // big_slot_units_-unit slots starting at n_small_slots_
    uint32_t                  n_small_non_ring_    = 0u;
    uint32_t                  n_big_non_ring_      = 0u;
    uint32_t                  small_unit_base_     = 0u;
    uint32_t                  big_unit_base_       = 0u;
    uint32_t                  big_slot_units_      = 1u;
    uint32_t                  ring_tail_unit_      = 0u;
    int32_t                   ring_slab_[2]        = { -1, -1 };
    uint64_t                  ring_off_[2]         = { 0u, 0u };
    uint64_t                  ring_one_bytes_      = 0u;
    int32_t                   pin_max_il_          = -1;
    bool                      has_ring_            = false;
    bool                      resident_            = false;
    uint32_t                  layer_unit_base_[Q4_MAX_EXP_LAYER] = {};
    uint32_t                  layer_unit_step_[Q4_MAX_EXP_LAYER] = {};
    int32_t                   ring_layer_base_slot_[Q4_MAX_EXP_LAYER] = {};
    bool                      ring_plan_cache_[Q4_MAX_EXP_LAYER]      = {};
    ring_layer_plan           ring_plan_[Q4_MAX_LAYER];
    std::vector<uint32_t>     free_slots_small_;
    std::vector<uint32_t>     free_slots_big_;

    int32_t                   slot_of_[Q4_MAX_EXP_LAYER][Q4_N_EXPERT]; // logical slot index (< n_small_slots_ or >= n_small_slots_)
    std::vector<uint16_t>     slot_layer_;
    std::vector<uint16_t>     slot_exp_;
    std::vector<uint8_t>      clock_ref_;
    std::vector<uint64_t>     slot_pin_gen_;
    uint32_t                  clock_hand_          = 0u;
    uint32_t                  next_free_slot_      = 0u;
    uint32_t                  big_clock_hand_      = 0u;
    uint32_t                  big_next_free_slot_  = 0u;
    uint64_t                  pinned_gen_          = 0u;
    uint64_t                  stat_hits_           = 0u;
    uint64_t                  stat_misses_         = 0u;
    uint64_t                  stat_evictions_      = 0u;
    uint64_t                  stat_ring_layers_read_   = 0u;
    uint64_t                  stat_ring_layers_cached_ = 0u;
    uint64_t                  stat_harvested_      = 0u;
    double                    stat_harvest_ms_     = 0.0;

    // Persistent O_DIRECT pread + NEON repack worker pool
    static constexpr uint32_t k_max_io_threads     = 16u;
    uint32_t                  n_io_threads_        = 8u;
    std::thread               io_threads_[k_max_io_threads];
    bool                      io_pool_started_     = false;
    std::mutex                io_mtx_;
    std::condition_variable   io_cv_start_;
    std::condition_variable   io_cv_done_;
    bool                      io_quit_             = false;
    uint64_t                  io_epoch_            = 0u;
    const pread_job *         io_jobs_             = nullptr;
    size_t                    io_n_jobs_           = 0u;
    q4_exp_doorbell *         io_notify_db_        = nullptr;
    std::atomic<uint32_t>     io_miss_rem_[Q4_MAX_UNIQUE_EXPS];
    std::atomic<size_t>       io_next_job_         { 0u };
    std::atomic<bool>         io_failed_           { false };
    uint32_t                  io_done_workers_     = 0u;

    // Persistent doorbell responder thread (waits on condvar between steps)
    std::thread               db_thread_;
    bool                      db_thread_started_   = false;
    std::mutex                db_mtx_;
    std::condition_variable   db_cv_start_;
    std::condition_variable   db_cv_done_;
    bool                      db_quit_             = false;
    bool                      db_active_           = false;
    uint64_t                  db_epoch_            = 0u;
    uint16_t *                db_tok_embd_dst_     = nullptr;
    q4_exp_doorbell *         db_ptr_              = nullptr;
    uint32_t                  db_mode_             = 0u;
    bool                      db_is_final_chunk_   = false;
    const uint32_t *          db_prefill_hist_     = nullptr;
    std::atomic<bool>         db_stop_             { false };
    std::atomic<bool>         db_io_error_         { false };
};

} // namespace q4_hex
