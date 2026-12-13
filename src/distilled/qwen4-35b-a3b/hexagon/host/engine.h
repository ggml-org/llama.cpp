#pragma once

#include "driver.h"
#include "expert-cache.h"
#include "loader.h"
#include "llama-distilled.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4_hex {

using q4_mtp_out_buf = q4_mtp_draft_out;

struct q4_mtp_predraft_cache {
    bool             valid       = false;
    uint32_t         seq_id      = 0u;
    uint32_t         n_draft_max = 0u;
    uint32_t         top_k       = 0u;
    uint32_t         sample_mode = 0u;
    float            p_min       = 0.0f;
    uint64_t         rng_seed    = 0u;
    q4_mtp_draft_out out         = {};
};

struct distilled_model {
    distilled_weights weights;
    bool              no_alloc = false;
};

class distilled_context {
public:
    distilled_context() = default;
    ~distilled_context();

    distilled_context(const distilled_context &)            = delete;
    distilled_context & operator=(const distilled_context &) = delete;

    static uint64_t estimate_state_bytes(uint32_t n_layer, bool has_mtp, uint32_t n_seq_max, uint32_t seq_kv_cap, bool kv_is_q8);
    static uint64_t estimate_io_bytes(uint32_t seq_kv_cap, uint32_t max_ubatch);

    bool init(
        distilled_model *                model,
        const llama_distilled_exec_sig * esig,
        const llama_context_params *     cparams,
        std::string &                    err);

    size_t state_arena_bytes() const {
        size_t tot = 0u;
        for (uint32_t r = 0; r < Q4_MAX_NPU; ++r) {
            tot += state_arena_[r].size;
        }
        return tot;
    }
    size_t compute_arena_bytes() const {
        size_t tot = io_arena_.size + comm_arena_.size + exp_cache_.total_bytes();
        for (uint32_t r = 0; r < Q4_MAX_NPU; ++r) {
            tot += scratch_arena_[r].size;
        }
        return tot;
    }

    int32_t decode(const llama_distilled_batch_view * batch, float * logits_out);

    void      mem_clear(bool data);
    bool      mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void      mem_seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1);
    void      mem_seq_keep(llama_seq_id seq_id);
    llama_pos mem_seq_pos_min(llama_seq_id seq_id) const;
    llama_pos mem_seq_pos_max(llama_seq_id seq_id) const;

    size_t state_seq_get_size(llama_seq_id seq_id) const;
    size_t state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size);

    bool    has_mtp() const { return model_ != nullptr && model_->weights.dir.has_mtp != 0u; }
    int32_t mtp_draft(const llama_distilled_mtp_draft_req * req, llama_distilled_mtp_draft_out * out);
    void    mtp_accept(llama_seq_id seq_id, uint32_t n_accepted);

private:
    int32_t decode_slice(
        const llama_distilled_batch_view * batch,
        int32_t                            tok_begin,
        int32_t                            tok_count,
        uint32_t                           seq_id,
        float *                            logits_dst,
        int32_t &                          out_written,
        bool                               has_more_in_batch = false);

    int32_t alloc_kv_slot(uint32_t seq, llama_pos pos);
    void    recompute_seq_max_slot(uint32_t seq);
    void    init_step_req(q4_step_req & req, uint32_t opcode) const;
    bool    exec_npu_mem_op(uint32_t mem_op, int32_t seq_src, int32_t seq_dst, int32_t p0, int32_t p1, uint32_t snap_ring_idx);
    void    compute_ple_rows(uint32_t seq_id, const int32_t * toks, const int32_t * poss, uint32_t n_tokens);
    bool    prepare_ple_input(uint32_t seq_id, const int32_t * toks, const int32_t * poss, uint32_t n_tokens, uint16_t * dst_f16);

    distilled_model * model_      = nullptr;
    htp_driver_group  drv_;
    rpcmem_arena      state_arena_[Q4_MAX_NPU];
    rpcmem_arena      scratch_arena_[Q4_MAX_NPU];
    rpcmem_arena      io_arena_;
    rpcmem_arena      comm_arena_;
    expert_cache      exp_cache_;

    uint32_t          n_seq_max_   = 1u;
    uint32_t          seq_kv_cap_  = 0u;
    uint32_t          max_ubatch_  = Q4_MAX_UBATCH;
    uint32_t          n_batch_ctx_ = Q4_MAX_UBATCH;

    q4_state_layout   state_layout_ = {};
    q4_io_layout      io_layout_    = {};

    std::vector<uint32_t>                             seq_max_slot_;
    std::vector<std::vector<int32_t>>                 seq_kv_pos_;
    std::vector<bool>                                 seq_kv_seq_;
    std::vector<std::vector<int32_t>>                 seq_mtp_kv_pos_;
    std::vector<int32_t>                              seq_mtp_kv_len_;
    std::vector<std::vector<int32_t>>                 seq_tok_hist_;
    std::vector<std::array<int32_t, Q4_GDN_SNAP_SLOTS>> seq_snap_pos_;
    std::vector<uint32_t>                             seq_snap_cursor_;
    std::vector<bool>                                 seq_has_recr_;
    std::vector<uint32_t>                             ple_row_scratch_;

    bool                  mtp_enabled_          = false;
    uint32_t              mtp_last_n_draft_     = 0u;
    uint32_t              mtp_last_top_k_       = 10u;
    uint32_t              mtp_last_sample_mode_ = 0u;
    float                 mtp_last_p_min_       = 0.0f;
    uint64_t              mtp_last_rng_seed_    = 0u;
    q4_mtp_predraft_cache mtp_cache_;
};

} // namespace q4_hex
