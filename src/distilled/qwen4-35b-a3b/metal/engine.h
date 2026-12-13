#pragma once

#include "llama-distilled.h"
#include "loader.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace q4_metal {

struct distilled_model {
    model_weights weights;
    bool          no_alloc = false;

    ~distilled_model() {
        free_qwen4_35b_metal_weights(weights);
    }
};

struct distilled_context {
    struct impl;
    impl * p = nullptr;

    distilled_context();
    ~distilled_context();

    distilled_context(const distilled_context &)             = delete;
    distilled_context & operator=(const distilled_context &) = delete;

    bool init(
            distilled_model                * model,
            const llama_distilled_exec_sig * sig,
            const llama_context_params     * params,
            std::string                    & err);

    size_t state_bytes() const;
    size_t compute_bytes() const;

    int32_t decode(const llama_distilled_batch_view * batch, float * logits_out);

    void      mem_clear(bool data);
    bool      mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void      mem_seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1);
    void      mem_seq_keep(llama_seq_id seq_id);
    llama_pos mem_seq_pos_min(llama_seq_id seq_id) const;
    llama_pos mem_seq_pos_max(llama_seq_id seq_id) const;

    size_t state_seq_get_size(llama_seq_id seq_id) const;
    size_t state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size) const;
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size);

    bool    has_mtp() const;
    int32_t mtp_draft(const llama_distilled_mtp_draft_req * req, llama_distilled_mtp_draft_out * out);
    void    mtp_accept(llama_seq_id seq_id, uint32_t n_accepted);
};

bool probe_metal_device();

} // namespace q4_metal
