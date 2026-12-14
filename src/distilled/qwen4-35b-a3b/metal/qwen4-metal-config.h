#ifndef QWEN4_METAL_CONFIG_H
#define QWEN4_METAL_CONFIG_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#else
#include <stddef.h>
#include <stdint.h>
#endif

// Qwen4-35B-A3B (arch=qwen4exp) fixed architecture constants
#define Q4M_N_LAYER             40u
#define Q4M_N_EMBD              2048u
#define Q4M_N_VOCAB             248320u

#define Q4M_FULL_ATTN_INTERVAL  4u
#define Q4M_N_ATTN_LAYERS       10u
#define Q4M_N_GDN_LAYERS        30u

#define Q4M_RMS_EPS             1e-6f
#define Q4M_ROPE_FREQ_BASE      10000000.0f

// Hyper-Connections (HC)
#define Q4M_HC_MULT             4u
#define Q4M_HC_DIM              8192u  // 4 * 2048
#define Q4M_HC_LR               256u
#define Q4M_HC_DOWN_INJ_DIM     260u   // 256 (lo) + 4 (inject)

// MoE (256 experts, top-8 active, ff=512 + 1 shared expert ff=512)
#define Q4M_N_EXPERT            256u
#define Q4M_N_EXPERT_USED       8u
#define Q4M_N_EXPERT_SLOTS      9u     // 8 routed + 1 shared
#define Q4M_N_FF_EXP            512u
#define Q4M_N_FF_SHEXP          512u
#define Q4M_MAX_EXP_LAYER       41u    // 40 main layers + 1 optional blk.40 MTP
#define Q4M_EXP_HIT_BIT         0x8000000000000000ULL
#define Q4M_LAYER_SLOT_TBL_STRIDE 2304u // 256B aligned >= sizeof(q4m_layer_slot_table)
#define Q4M_MOE_DEDUP_STRIDE    1024u  // 256B aligned >= sizeof(q4m_moe_dedup)

// Full Attention (10 layers: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
#define Q4M_ATTN_N_HEAD         16u
#define Q4M_ATTN_N_HEAD_KV      2u
#define Q4M_ATTN_HEAD_DIM       256u
#define Q4M_ATTN_N_ROT          64u
#define Q4M_ATTN_QKVG_DIM       9216u  // 8192 + 512 + 512
#define Q4M_ATTN_SCALE          0.0625f // 1 / sqrt(256)

// Sparse Indexer (QSA)
#define Q4M_IDX_N_HEAD          4u
#define Q4M_IDX_HEAD_DIM        128u
#define Q4M_IDX_Q_DIM           512u   // 4 * 128
#define Q4M_IDX_TOP_K           2048u
#define Q4M_IDX_KPOOL           4u
#define Q4M_IDX_TOP_POOLS       512u   // 2048 / 4
#define Q4M_IDX_SCALE           0.08838834764831845f // 1 / sqrt(128)

// Gated DeltaNet (30 layers)
#define Q4M_GDN_V_HEADS         32u
#define Q4M_GDN_HEAD_DIM        128u
#define Q4M_GDN_CONV_HIST       3u
#define Q4M_GDN_D_INNER         4096u  // 32 * 128
#define Q4M_GDN_CONV_CH         8192u  // 2048 (Q) + 2048 (K) + 4096 (V)
#define Q4M_GDN_QKVZ_DIM        12288u // 8192 (QKV) + 4096 (Z)
#define Q4M_GDN_BA_DIM          64u    // 32 (beta) + 32 (alpha)
#define Q4M_GDN_SCALE           0.08838834764831845f // 1 / sqrt(128)

// PLE (blk.1)
#define Q4M_PLE_LAYER           1u
#define Q4M_PLE_N_HEADS         16u
#define Q4M_PLE_HEAD_DIM        128u
#define Q4M_PLE_EMB_DIM         2048u  // 16 * 128
#define Q4M_PLE_NGRAM_SIZE      3u
#define Q4M_PLE_CONV_HIST       9u     // (4 - 1) * 3

#define Q4M_MAX_SEQS            16u
#define Q4M_MAX_UBATCH          2048u
#define Q4M_FA_DECODE_SPLITS    16u
#define Q4M_GDN_SNAP_SLOTS      4u
#define Q4M_MTP_MAX_DRAFT       32u

// Planar KV cache entry byte strides (per token per KV head)
#define Q4M_KV_Q8_STRIDE        272u
#define Q4M_KV_F16_STRIDE       512u

// Supported weight quantization types (matching ggml_type values)
#define Q4M_TYPE_F32            0u
#define Q4M_TYPE_F16            1u
#define Q4M_TYPE_Q4_0           2u
#define Q4M_TYPE_Q8_0           8u
#define Q4M_TYPE_Q6_K           14u
#define Q4M_TYPE_IQ4_NL         20u
#define Q4M_TYPE_BF16           30u

#ifndef __METAL_VERSION__
static inline bool q4m_is_gdn_layer(uint32_t il) {
    return ((il + 1u) % Q4M_FULL_ATTN_INTERVAL) != 0u;
}

static inline uint32_t q4m_attn_ord(uint32_t il) {
    return il / Q4M_FULL_ATTN_INTERVAL;
}

static inline uint32_t q4m_gdn_ord(uint32_t il) {
    return il - (il / Q4M_FULL_ATTN_INTERVAL);
}

static inline size_t q4m_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline size_t q4m_align256(size_t v) {
    return q4m_align_up(v, 256u);
}

struct q4m_state_layout {
    size_t conv_off_in_seq;
    size_t conv_snap_off_in_seq;
    size_t ssm_off_in_seq;
    size_t snap_off_in_seq;
    size_t ple_conv_off_in_seq;
    size_t ple_snap_off_in_seq;
    size_t k_off_in_seq;
    size_t v_off_in_seq;
    size_t idx_raw_off_in_seq;
    size_t idx_pool_off_in_seq;
    size_t h_pending_off_in_seq;
    size_t h_last_off_in_seq;
    size_t seq_stride_bytes;
    size_t total_bytes;
};

static inline q4m_state_layout q4m_calc_state_layout(
        uint32_t n_seq_max,
        uint32_t kv_cap,
        uint32_t snap_slots,
        bool     has_mtp,
        bool     kv_f16) {
    const size_t n_seq        = n_seq_max > 0u ? (size_t) n_seq_max : 1u;
    const size_t n_attn_total = has_mtp ? (Q4M_N_ATTN_LAYERS + 1u) : Q4M_N_ATTN_LAYERS;
    const size_t kv_stride    = kv_f16 ? (size_t) Q4M_KV_F16_STRIDE : (size_t) Q4M_KV_Q8_STRIDE;

    const size_t conv_b      = (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float);
    const size_t conv_snap_b = (size_t) snap_slots * conv_b;
    const size_t ssm_b       = (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t);
    const size_t snap_b      = (size_t) snap_slots * ssm_b;
    const size_t ple_conv_b  = (size_t) Q4M_PLE_CONV_HIST * Q4M_HC_DIM * sizeof(float);
    const size_t ple_snap_b  = (size_t) snap_slots * ple_conv_b;
    const size_t kv_plane_b  = n_attn_total * Q4M_ATTN_N_HEAD_KV * kv_cap * kv_stride;
    const size_t idx_raw_b   = n_attn_total * kv_cap * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
    const size_t idx_pool_b  = n_attn_total * (kv_cap / Q4M_IDX_KPOOL) * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
    const size_t h_pend_b    = has_mtp ? (Q4M_HC_DIM * sizeof(float)) : 0u;
    const size_t h_last_b    = has_mtp ? (Q4M_GDN_SNAP_SLOTS * Q4M_HC_DIM * sizeof(float)) : 0u;

    q4m_state_layout lay = {};
    size_t off = 0;
    lay.conv_off_in_seq      = off; off = q4m_align256(off + conv_b);
    lay.conv_snap_off_in_seq = off; off = q4m_align256(off + conv_snap_b);
    lay.ssm_off_in_seq       = off; off = q4m_align256(off + ssm_b);
    lay.snap_off_in_seq      = off; off = q4m_align256(off + snap_b);
    lay.ple_conv_off_in_seq  = off; off = q4m_align256(off + ple_conv_b);
    lay.ple_snap_off_in_seq  = off; off = q4m_align256(off + ple_snap_b);
    lay.k_off_in_seq         = off; off = q4m_align256(off + kv_plane_b);
    lay.v_off_in_seq         = off; off = q4m_align256(off + kv_plane_b);
    lay.idx_raw_off_in_seq   = off; off = q4m_align256(off + idx_raw_b);
    lay.idx_pool_off_in_seq  = off; off = q4m_align256(off + idx_pool_b);
    lay.h_pending_off_in_seq = off; off = q4m_align256(off + h_pend_b);
    lay.h_last_off_in_seq    = off; off = q4m_align256(off + h_last_b);
    lay.seq_stride_bytes     = off;
    lay.total_bytes          = off * n_seq;
    return lay;
}

static inline size_t q4m_calc_state_bytes(
        uint32_t n_seq_max,
        uint32_t kv_cap,
        uint32_t snap_slots,
        bool     has_mtp,
        bool     kv_f16) {
    return q4m_calc_state_layout(n_seq_max, kv_cap, snap_slots, has_mtp, kv_f16).total_bytes;
}
#endif

// Kernel argument structs (shared layout between host ObjC++ and Metal shaders)

struct q4m_kargs_embd {
    uint64_t w_off;
    uint32_t n_tokens;
    uint32_t n_embd;
};

struct q4m_kargs_gemv {
    uint64_t w_off;
    uint32_t ne00;       // K (input dim)
    uint32_t ne01;       // N (output dim)
    uint32_t n_tokens;   // T
    uint32_t dst_stride; // output row stride in floats
    uint32_t flags;      // bit 0: add residual, bit 1: fused hc_combine into res_hc
    uint32_t _pad;
};

struct q4m_kargs_gemm {
    uint64_t w_off;
    uint32_t M;          // N (output dim, rows of W)
    uint32_t N;          // T (n_tokens)
    uint32_t K;          // input dim
    uint32_t dst_stride; // output row stride in floats
    uint32_t flags;      // bit 0: add residual
    uint32_t _pad;
};

struct q4m_kargs_hc {
    uint64_t w_norm_off; // [2048, 4] F32
    uint64_t w_down_off; // [8192, 260] or [8192, 256]
    uint64_t w_up_off;   // [256, 8192]
    uint64_t w_inj_off;  // optional separate [8192, 4] if has_merged_down_inj == 0
    uint32_t n_tokens;
    uint32_t has_inject;          // 1 for layer HC, 0 for head HC
    uint32_t has_merged_down_inj; // 1 if w_down_off has 260 rows, 0 if separate w_inj_off
    uint32_t down_dtype;
    uint32_t up_dtype;
    uint32_t inj_dtype;
    float    eps;
    uint32_t xn_mode;             // 0 = f32 only, 1 = f32 + f16, 2 = f16 only
};

struct q4m_kargs_ple {
    uint64_t norm_key_off;
    uint64_t norm_query_off;
    uint64_t norm_conv_off;
    uint64_t conv1d_off;
    uint64_t conv_st_off;   // in state_buf
    uint64_t conv_snap_off; // in state_buf (0 if disabled)
    uint32_t n_tokens;
    uint32_t conv1d_dtype;
    uint32_t snap_ring_idx;
    uint32_t snap_enable;
    float    eps;
    uint32_t _pad;
};

struct q4m_kargs_moe {
    uint64_t router_off;   // in trunk_buf: [2048, 256] F32
    uint64_t sh_gate_off;  // in trunk_buf: [2048] F32
    uint64_t gate_exp_off; // in expert_buf: [2048, 512, 256] or merged [2048, 1024, 256]
    uint64_t up_exp_off;   // in expert_buf: [2048, 512, 256] (0 if merged)
    uint64_t down_exp_off; // in expert_buf: [512, 2048, 256]
    uint64_t sh_g_off;     // in trunk_buf: [2048, 512]
    uint64_t sh_u_off;     // in trunk_buf: [2048, 512]
    uint64_t sh_d_off;     // in trunk_buf: [512, 2048]
    uint32_t n_tokens;
    uint32_t gate_dtype;
    uint32_t up_dtype;
    uint32_t down_dtype;
    uint32_t sh_g_dtype;
    uint32_t sh_u_dtype;
    uint32_t sh_d_dtype;
    uint32_t router_dtype;
    uint32_t sh_gate_dtype;
    uint32_t is_merged_gu; // 1 if gate_up_exps is merged [2048, 1024, 256]
    float    w_scale;      // expert_weights_scale (1.0f if 0)
    uint32_t cache_mode;   // 0 = resident/ring contiguous, 1 = indirect exp_slots in cache_buf
    uint32_t phase_mask;   // 0 = all, 1 = shared only, 2 = routed hits only, 3 = routed misses only
    uint32_t _pad[3];
};

// Per-layer indirect slot table for streaming expert cache (2112 bytes; stride 2304 B)
struct q4m_layer_slot_table {
    uint64_t off[Q4M_N_EXPERT]; // bits [0..62] = byte offset in cache_buf; bit 63 = Q4M_EXP_HIT_BIT
    uint32_t hit_cnt;
    uint32_t miss_cnt;
    uint64_t _pad;
    uint32_t ind_hit_gu[3];     // indirect threadgroup dims for Phase 2 GU
    uint32_t _pad1;
    uint32_t ind_miss_gu[3];    // indirect threadgroup dims for Phase 3 GU
    uint32_t _pad2;
    uint32_t ind_miss_dn[3];    // indirect threadgroup dims for Phase 3 DOWN
    uint32_t _pad3;
};

struct q4m_kargs_gdn {
    uint64_t conv_st_off;   // byte offset of this layer+seq conv_state in state_buf
    uint64_t ssm_st_off;    // byte offset of this layer+seq ssm_state in state_buf
    uint64_t snap_st_off;   // byte offset of ssm rollback snapshot base (0 if disabled)
    uint64_t conv_snap_off; // byte offset of conv rollback snapshot base (0 if disabled)
    uint64_t conv_w_off;    // ssm_conv1d.weight offset in trunk_buf
    uint64_t ssm_a_off;     // ssm_a offset in trunk_buf
    uint64_t ssm_dt_off;    // ssm_dt.bias offset in trunk_buf
    uint64_t ssm_norm_off;  // ssm_norm.weight offset in trunk_buf
    uint32_t n_tokens;
    uint32_t snap_ring_idx; // starting ring slot for snapshot write (0..Q4M_GDN_SNAP_SLOTS-1)
    uint32_t snap_enable;   // 1 to write per-token rollback snapshots
    float    eps;
};

struct q4m_kargs_attn_prep {
    uint64_t k_cache_off;   // byte offset of this layer+seq K cache in state_buf
    uint64_t v_cache_off;   // byte offset of this layer+seq V cache in state_buf
    uint64_t q_norm_off;    // byte offset in trunk_buf
    uint64_t k_norm_off;    // byte offset in trunk_buf
    uint32_t n_tokens;
    uint32_t kv_cap;        // max positions per seq in KV cache
    float    eps;
    float    rope_freq_base;
};

struct q4m_kargs_idx {
    uint64_t idx_raw_off;   // [kv_cap, 128] half in state_buf
    uint64_t idx_pool_off;  // [kv_cap/4, 128] half in state_buf
    uint64_t k_norm_off;    // [128] F32 in trunk_buf
    uint64_t q_norm_off;    // [128] F32 in trunk_buf
    uint32_t n_tokens;
    uint32_t kv_len;        // total valid KV positions after this batch
    uint32_t q_pos_base;    // first query token position
    uint32_t kv_cap;
    float    eps;
    float    rope_freq_base;
};

struct q4m_kargs_fa {
    uint64_t k_cache_off;   // byte offset in state_buf
    uint64_t v_cache_off;   // byte offset in state_buf
    uint32_t n_tokens;      // T (query tokens)
    uint32_t kv_len;        // total valid KV positions (pos_max + 1)
    uint32_t kv_cap;        // allocated KV stride per head
    uint32_t n_splits;      // for split-K decode
    uint32_t q_pos_base;    // first query token's KV position
    uint32_t is_sparse;     // 1 when kv_len > Q4M_IDX_TOP_K
};

struct q4m_kargs_mtp_eh {
    uint64_t tok_embd_off;  // in embd_buf
    uint64_t enorm_off;     // in trunk_buf ([2048] F32)
    uint64_t hnorm_off;     // in trunk_buf ([2048, 4] F32)
    uint32_t tok_dtype;
    uint32_t n_tokens;
    float    eps;
    uint32_t _pad;
};

struct q4m_kargs_sample {
    uint64_t rng_seed;
    uint32_t step;          // draft step index (0..n_draft_max-1)
    uint32_t top_k;         // <= 16
    uint32_t sample_mode;   // 0 = greedy, 1 = top-k stochastic
    uint32_t n_vocab;       // Q4M_N_VOCAB
};

// Expert-ID deduplication table across T = 2..4 verify tokens (784 bytes)
struct q4m_moe_dedup {
    uint32_t uniq_cnt;
    uint32_t _pad[3];
    uint32_t uniq_exp[32];
    uint32_t uniq_mask[32];
    uint32_t uniq_slot[32 * 4];
};

// Grouped dual-path tile table for prefill MoE (T > 4, ubatch <= 2048):
//   hot tiles:  16..64 tokens/tile (max 512 tiles = 256 + 16384/64), run via Metal 4 64x64 matmul2d
//   cold tiles: 1..8 tokens/tile   (max 512 tiles = 256*2),          run via 8x8 MMA
#define Q4M_MOE_MAX_TILES     512u
#define Q4M_MOE_MAX_HOT_TILES 512u
struct q4m_moe_grp {
    uint32_t n_tiles;
    uint32_t n_hot_tiles;
    uint32_t _pad[2];
    uint32_t tile_exp[Q4M_MOE_MAX_TILES];
    uint32_t tile_start[Q4M_MOE_MAX_TILES];
    uint32_t tile_len[Q4M_MOE_MAX_TILES];
    uint32_t hot_exp[Q4M_MOE_MAX_HOT_TILES];
    uint32_t hot_start[Q4M_MOE_MAX_HOT_TILES];
    uint32_t hot_len[Q4M_MOE_MAX_HOT_TILES];
    uint32_t sorted_pairs[Q4M_MAX_UBATCH * Q4M_N_EXPERT_USED];
};

#endif // QWEN4_METAL_CONFIG_H
