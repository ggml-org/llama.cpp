#pragma once

#include "qwen4-metal-config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace q4_metal {

struct tensor_slice {
    uint64_t off   = 0;
    uint32_t dtype = Q4M_TYPE_F32;
    uint32_t ne0   = 0;
    uint32_t ne1   = 0;
};

struct hc_weights {
    tensor_slice norm;        // [2048, 4] F32
    tensor_slice down_inject; // [8192, 260] (merged) or [8192, 256] (down only)
    tensor_slice inject;      // [8192, 4] (only when separate)
    tensor_slice up;          // [256, 8192]
    bool         has_merged = false;
    bool         has_inject = false;
};

struct layer_weights {
    bool is_gdn = false;
    bool is_ple = false;

    hc_weights hc_attn;
    hc_weights hc_ffn;

    // GDN weights (in trunk_buf)
    tensor_slice wqkvz;       // [2048, 12288] (8192 qkv || 4096 z)
    tensor_slice wba;         // [2048, 64]    (32 beta || 32 alpha)
    tensor_slice ssm_conv1d;  // [4, 8192]     F32
    tensor_slice ssm_a;       // [32]          F32
    tensor_slice ssm_dt;      // [32]          F32
    tensor_slice ssm_norm;    // [128]         F32
    tensor_slice ssm_out;     // [4096, 2048]

    // Full-Attn + QSA Indexer weights (in trunk_buf)
    tensor_slice wqkvg;        // [2048, 9216] (8192 q+gate || 512 k || 512 v)
    tensor_slice attn_q_norm;  // [256] F32
    tensor_slice attn_k_norm;  // [256] F32
    tensor_slice wo;           // [4096, 2048]
    tensor_slice index_q_proj; // [2048, 512]
    tensor_slice index_k_proj; // [2048, 128]
    tensor_slice index_q_norm; // [128] F32
    tensor_slice index_k_norm; // [128] F32

    // PLE weights (blk.1 only, in trunk_buf)
    tensor_slice ple_key;        // [2048, 8192]
    tensor_slice ple_value;      // [2048, 2048]
    tensor_slice ple_norm_key;   // [2048, 4] F32
    tensor_slice ple_norm_query; // [2048, 4] F32
    tensor_slice ple_norm_conv;  // [2048, 4] F32
    tensor_slice ple_conv1d;     // [4, 8192] F32

    // MoE router + shared expert (in trunk_buf)
    tensor_slice moe_router;    // [2048, 256] F32
    tensor_slice moe_sh_gate_w; // [2048]      F32
    tensor_slice moe_sh_gate;   // [2048, 512]
    tensor_slice moe_sh_up;     // [2048, 512]
    tensor_slice moe_sh_down;   // [512, 2048]

    // MoE routed experts (in expert_bufs[il])
    tensor_slice moe_gate_exps; // [2048, 512*256] or merged [2048, 1024*256]
    tensor_slice moe_up_exps;   // [2048, 512*256] (unused if merged)
    tensor_slice moe_down_exps; // [512, 2048*256]
    bool         moe_merged_gu = false;
};

struct ple_config {
    bool     enabled          = false;
    uint32_t layer_idx        = Q4M_PLE_LAYER;
    uint32_t ngram_size       = Q4M_PLE_NGRAM_SIZE;
    uint32_t heads_per_ngram  = 8u;
    uint32_t n_heads          = Q4M_PLE_N_HEADS;
    uint32_t head_dim         = Q4M_PLE_HEAD_DIM;
    uint32_t eos_token_id     = 0u;
    float    table_scale      = 1.0f;

    std::array<uint64_t, 8>  layer_multipliers = {};
    std::array<uint32_t, 32> head_offsets      = {};
    std::array<uint32_t, 32> head_vocab_sizes  = {};

    uint32_t        table_dtype = Q4M_TYPE_IQ4_NL;
    uint64_t        table_rows  = 0;
};

struct mtp_weights {
    layer_weights layer;       // blk.40 full-attn + QSA + HC + MoE
    tensor_slice  eh_proj;     // [4096, 2048]
    tensor_slice  enorm;       // [2048] F32
    tensor_slice  hnorm;       // [2048, 4] F32
    hc_weights    hc_head;     // nextn.hc_head_norm/down/up
};

struct nocache_file {
    int         fd   = -1;
    std::string path;

    nocache_file() = default;
    ~nocache_file();
    nocache_file(const nocache_file &) = delete;
    nocache_file & operator=(const nocache_file &) = delete;
    nocache_file(nocache_file && o) noexcept;
    nocache_file & operator=(nocache_file && o) noexcept;
};

struct expert_file_desc {
    uint32_t gate_file_idx  = 0;
    uint32_t up_file_idx    = 0;
    uint32_t down_file_idx  = 0;
    bool     is_repacked    = false;
    bool     is_merged_gu   = false;

    // Full layer arena on disk (metal-v1 contiguous ring fast path)
    uint64_t arena_file_off = 0;
    size_t   arena_bytes    = 0;

    // Per-tensor file offsets (expert 0) and per-expert byte strides
    uint64_t gate_file_off  = 0;
    uint64_t up_file_off    = 0;
    uint64_t down_file_off  = 0;
    size_t   gate_exp_bytes = 0;
    size_t   up_exp_bytes   = 0;
    size_t   down_exp_bytes = 0;

    // Cache slot layout (gate at 0, up/down 256B aligned)
    uint32_t slot_up_off    = 0;
    uint32_t slot_down_off  = 0;
    uint32_t slot_exp_bytes = 0;

    // Dtypes and shapes for vanilla inline NEON AoS->SoA repack
    uint32_t gate_dtype     = Q4M_TYPE_IQ4_NL;
    uint32_t up_dtype       = Q4M_TYPE_IQ4_NL;
    uint32_t down_dtype     = Q4M_TYPE_IQ4_NL;
    uint32_t gate_ne0       = Q4M_N_EMBD;
    uint32_t gate_ne1       = Q4M_N_FF_EXP;
    uint32_t up_ne0         = Q4M_N_EMBD;
    uint32_t up_ne1         = Q4M_N_FF_EXP;
    uint32_t down_ne0       = Q4M_N_FF_EXP;
    uint32_t down_ne1       = Q4M_N_EMBD;

    // Full-layer ring buffer offsets (match lw.moe_*_exps.off)
    uint64_t ring_gate_off  = 0;
    uint64_t ring_up_off    = 0;
    uint64_t ring_down_off  = 0;
    size_t   ring_bytes     = 0;
};

struct model_weights {
#ifdef __OBJC__
    id<MTLDevice> device                   = nil;
    id<MTLBuffer> embd_buf                 = nil; // token_embd + output
    id<MTLBuffer> trunk_buf                = nil; // all non-expert trunk weights + hc_head + mtp non-expert
    id<MTLBuffer> expert_bufs[Q4M_N_LAYER] = {};  // per-layer MoE routed experts
    id<MTLBuffer> mtp_expert_buf           = nil; // blk.40 MoE routed experts (optional)
    id<MTLBuffer> mtp_output_q4_buf        = nil; // Q4_0 shadow output.weight for MTP draft only
#else
    void * device                   = nullptr;
    void * embd_buf                 = nullptr;
    void * trunk_buf                = nullptr;
    void * expert_bufs[Q4M_N_LAYER] = {};
    void * mtp_expert_buf           = nullptr;
    void * mtp_output_q4_buf        = nullptr;
#endif
    size_t embd_bytes          = 0;
    size_t trunk_bytes         = 0;
    size_t experts_bytes       = 0;
    size_t mtp_output_q4_bytes = 0;
    size_t ple_bytes           = 0;
    const uint8_t * ple_ptr    = nullptr; // host mmap per_layer_token_embd table (not pinned in Metal)
    std::shared_ptr<void> ple_mmap;

    float rms_eps              = Q4M_RMS_EPS;
    float expert_weights_scale = 1.0f;
    bool  has_mtp              = false;

    // Expert streaming state (when streaming_experts == true, expert_bufs[0..39] are nil)
    bool  streaming_experts    = false;
    bool  pin_mtp_exps         = true;
    bool  is_repacked          = false;
    size_t expert_cache_budget_mb = 0;
    uint32_t n_exp_layers      = Q4M_N_LAYER;
    expert_file_desc exp_desc[Q4M_MAX_EXP_LAYER];
    std::vector<nocache_file> exp_files;

    tensor_slice tok_embd; // in embd_buf
    tensor_slice output;   // in embd_buf
    hc_weights   hc_head;  // in trunk_buf

    layer_weights layers[Q4M_N_LAYER];
    mtp_weights   mtp;
    ple_config    ple;
};

bool load_qwen4_35b_metal_weights(
        const std::string              & path_model,
        const std::vector<std::string> & splits,
        bool                             no_alloc,
        bool                             load_mtp,
        model_weights                  & out,
        std::string                    & err);

void free_qwen4_35b_metal_weights(model_weights & w);

// Shared quant layout, IO, and AoS->SoA repack helpers (used by loader and expert_cache)
bool     q4m_is_verbose();
bool     q4m_pread_exact(int fd, void * dst, size_t nbytes, uint64_t file_off);
size_t   q4m_dtype_row_bytes(uint32_t dtype, uint32_t ne0);
uint32_t q4m_soa_qs_bytes(uint32_t dtype);
void     q4m_repack_soa_blocks(uint8_t * dst_qs, uint8_t * dst_d, const uint8_t * src, size_t n_blocks, uint32_t qs_per_block);
void     q4m_repack_tensor_to_soa(uint8_t * dst, const uint8_t * src, uint32_t dtype, uint32_t ne0, uint32_t n_rows);

// Repack a stock Qwen4-35B-A3B GGUF into a 16 KB page-aligned Metal SoA GGUF
// suitable for zero-copy mmap loading. Returns 0 on success, 1 if already
// repacked (no-op), or <0 on error.
int32_t repack_qwen4_metal_gguf(
        const std::string & path_in,
        const std::string & path_out,
        const char        * options,
        std::string       & err);

} // namespace q4_metal
