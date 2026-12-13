#pragma once

#include "driver.h"
#include "qwen4-protocol.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4_hex {

#if defined(_WIN32)
using q4_file_handle = void *;
inline constexpr q4_file_handle k_invalid_file_handle = nullptr;
#else
using q4_file_handle = int;
inline constexpr q4_file_handle k_invalid_file_handle = -1;
#endif

struct direct_file {
    q4_file_handle fd        = k_invalid_file_handle;
    size_t         size      = 0;
    bool           is_direct = false;

    direct_file() = default;
    ~direct_file();

    direct_file(const direct_file &)            = delete;
    direct_file & operator=(const direct_file &) = delete;

    direct_file(direct_file && o) noexcept;
    direct_file & operator=(direct_file && o) noexcept;

    bool open_readonly(const std::string & path, std::string & err);
    void close_file();
};

struct unpinned_table {
    uint32_t file_idx = 0;
    uint64_t file_off = 0;
    uint64_t nbytes   = 0;
    uint32_t dtype    = 0;
    uint32_t ne0      = 0;
    uint64_t ne1      = 0;
};

struct ple_config {
    bool     enabled         = false;
    uint32_t layer_idx       = Q4_PLE_LAYER;
    uint32_t ngram_size      = Q4_PLE_NGRAM_SIZE;
    uint32_t heads_per_ngram = 8u;
    uint32_t n_heads         = Q4_PLE_N_HEADS;
    uint32_t head_dim        = Q4_PLE_HEAD_DIM;
    uint32_t conv_kernel     = Q4_PLE_CONV_KERNEL;
    uint32_t eos_token_id    = 0u;
    uint32_t image_token_id  = 0u;
    float    table_scale     = 1.0f;

    std::array<uint64_t, 8>  layer_multipliers = {};
    std::array<uint32_t, 32> head_offsets      = {};
    std::array<uint32_t, 32> head_vocab_sizes  = {};

    unpinned_table table;
};

struct vanilla_exp_tensor {
    uint32_t file_idx    = 0;
    uint64_t file_off    = 0;
    uint64_t slice_bytes = 0; // bytes for one expert [ne0, ne1]
    uint32_t ggml_type   = 0;
    uint32_t ne0         = 0;
    uint32_t ne1         = 0;
};

struct vanilla_exp_src {
    vanilla_exp_tensor gate;
    vanilla_exp_tensor up;
    vanilla_exp_tensor down;
    uint32_t           n_experts = 0;
};

class q4_gather_pool;

struct distilled_weights {
    distilled_weights();
    ~distilled_weights();

    distilled_weights(const distilled_weights &)            = delete;
    distilled_weights & operator=(const distilled_weights &) = delete;

    size_t                   arena_bytes     = 0;
    q4_weight_dir            dir             = {};
    uint32_t                 n_slabs         = 0;
    rpcmem_arena             slabs[Q4_MAX_WEIGHT_SLABS];
    bool                     is_vanilla_gguf = false;

    std::vector<direct_file> files;
    unpinned_table           tok_embd;
    ple_config               ple;

    uint32_t                 n_exp_layers                 = 0;
    uint32_t                 exp_file_idx[Q4_MAX_EXP_LAYER]   = {};
    uint64_t                 exp_file_off[Q4_MAX_EXP_LAYER]   = {};
    uint64_t                 exp_file_bytes[Q4_MAX_EXP_LAYER] = {};
    q4_exp_layout            exp_layout[Q4_MAX_EXP_LAYER]     = {};
    vanilla_exp_src          exp_vanilla[Q4_MAX_EXP_LAYER]    = {};

    float                           rms_eps = Q4_RMS_EPS;
    std::unique_ptr<q4_gather_pool> gather;
};

bool pread_direct_exact(q4_file_handle fd, bool is_direct, void * dst, size_t nbytes, uint64_t file_off);
const uint8_t * pread_direct_aligned_view(q4_file_handle fd, bool is_direct, size_t nbytes, uint64_t file_off);

bool load_qwen4_35b_weights(
    const char *                     path_model,
    const std::vector<std::string> & splits,
    bool                             no_alloc,
    bool                             load_mtp,
    distilled_weights &              out,
    std::string &                    err);

bool gather_tok_embd_f16(
    const distilled_weights & w,
    const int32_t *           tokens,
    uint32_t                  n_tokens,
    uint16_t *                dst_f16);

bool gather_ple_f16(
    const distilled_weights & w,
    const uint32_t *          row_ids,
    uint32_t                  n_tokens,
    uint16_t *                dst_f16);

bool gather_tok_and_ple_f16(
    const distilled_weights & w,
    const int32_t *           tokens,
    const uint32_t *          ple_row_ids,
    uint32_t                  n_tokens,
    uint16_t *                dst_tok_f16,
    uint16_t *                dst_ple_f16);

} // namespace q4_hex
