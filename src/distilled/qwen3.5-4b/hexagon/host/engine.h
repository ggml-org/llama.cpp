#pragma once

#include "driver.h"
#include "loader.h"
#include "llama-distilled.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace q35_hex {

static constexpr uint32_t Q35_MAX_LOGITS_PER_STEP = Q35_MAX_OUTPUTS_PER_STEP;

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

    static uint64_t estimate_state_bytes(uint32_t n_seq_max, uint32_t seq_kv_cap, uint32_t kv_type);
    static uint64_t estimate_io_bytes(uint32_t n_seq_max, uint32_t seq_kv_cap, uint32_t max_ubatch);

    bool init(
        distilled_model *                 model,
        const llama_distilled_exec_sig *  esig,
        const llama_context_params *      cparams,
        std::string &                     err);

    size_t state_arena_bytes() const { return state_arena_.size; }
    size_t io_arena_bytes()    const { return io_arena_.size + scratch_arena_.size + comm_arena_.size; }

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

private:
    int32_t decode_slice(
        const llama_distilled_batch_view * batch,
        int32_t                            tok_begin,
        int32_t                            tok_count,
        uint32_t                           seq_id,
        float *                            logits_dst,
        int32_t &                          out_written);

    int32_t alloc_kv_slot(uint32_t seq, llama_pos pos);
    void    recompute_seq_max_slot(uint32_t seq);
    void    init_step_req(q35_step_req & req, uint32_t opcode) const;
    bool    submit_step_all(const q35_step_req & req, std::string & err);
    bool    exec_npu_mem_op(uint32_t mem_op, int32_t seq_src, int32_t seq_dst, int32_t p0, int32_t p1);

    distilled_model *  model_       = nullptr;
    htp_driver_group   drv_;
    rpcmem_arena       state_arena_;
    rpcmem_arena       scratch_arena_;
    rpcmem_arena       io_arena_;
    rpcmem_arena       comm_arena_;

    uint32_t           n_seq_max_   = 1u;
    uint32_t           seq_kv_cap_  = 0u;
    uint32_t           max_ubatch_  = Q35_MAX_UBATCH;

    q35_state_layout   state_layout_ = {};
    q35_io_layout      io_layout_    = {};

    std::vector<std::pair<uint32_t, int>> mapped_weight_domains_;

    std::vector<uint32_t>              seq_max_slot_;
    std::vector<std::vector<int32_t>>  seq_kv_pos_;
    std::vector<bool>                  seq_kv_seq_;
    std::vector<bool>                  seq_has_recr_;
};

} // namespace q35_hex
