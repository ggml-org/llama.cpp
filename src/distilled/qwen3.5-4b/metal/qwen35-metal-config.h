#ifndef QWEN35_METAL_CONFIG_H
#define QWEN35_METAL_CONFIG_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#else
#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdbool.h>
#endif
#endif

// Qwen3.5-4B fixed architecture constants
#define Q35M_N_LAYER            32u
#define Q35M_N_EMBD             2560u
#define Q35M_N_FF               9216u
#define Q35M_N_VOCAB            248320u

#define Q35M_FULL_ATTN_INTERVAL 4u
#define Q35M_N_ATTN_LAYERS      8u
#define Q35M_N_GDN_LAYERS       24u

#define Q35M_RMS_EPS            1e-6f
#define Q35M_ROPE_FREQ_BASE     10000000.0f

// Full Attention (8 layers: 3, 7, 11, 15, 19, 23, 27, 31)
#define Q35M_ATTN_N_HEAD        16u
#define Q35M_ATTN_N_HEAD_KV     4u
#define Q35M_ATTN_HEAD_DIM      256u
#define Q35M_ATTN_N_ROT         64u
#define Q35M_ATTN_Q_DIM         4096u  // 16 * 256
#define Q35M_ATTN_QG_DIM        8192u  // 16 * 256 * 2 (interleaved [Q_head, Gate_head])
#define Q35M_ATTN_KV_DIM        1024u  // 4 * 256
#define Q35M_ATTN_QKVG_DIM      10240u // 8192 + 1024 + 1024
#define Q35M_ATTN_SCALE         0.0625f // 1 / sqrt(256)

// Gated DeltaNet (24 layers)
#define Q35M_GDN_V_HEADS        32u
#define Q35M_GDN_HEAD_DIM       128u
#define Q35M_GDN_D_CONV         4u
#define Q35M_GDN_CONV_HIST      3u
#define Q35M_GDN_D_INNER        4096u  // 32 * 128
#define Q35M_GDN_CONV_CH        8192u  // 2048 (Q) + 2048 (K) + 4096 (V)
#define Q35M_GDN_QKVZ_DIM       12288u // 8192 (QKV) + 4096 (Z)
#define Q35M_GDN_AB_DIM         64u    // 32 (alpha) + 32 (beta)
#define Q35M_GDN_SCALE          0.08838834764831845f // 1 / sqrt(128)

#define Q35M_MAX_SEQS           16u
#define Q35M_MAX_UBATCH         1024u
#define Q35M_FA_DECODE_SPLITS   32u
#define Q35M_FA_PARTIAL_STRIDE  (Q35M_ATTN_HEAD_DIM + 4u)
#define Q35M_KV_Q8_STRIDE       272u
#define Q35M_KV_F16_STRIDE      512u

#ifndef __METAL_VERSION__
// Supported weight quantization types (matching ggml_type values)
enum q35m_dtype : uint32_t {
    Q35M_TYPE_F32  = 0,
    Q35M_TYPE_Q4_0 = 2,
    Q35M_TYPE_Q4_1 = 3,
    Q35M_TYPE_Q8_0 = 8,
    Q35M_TYPE_Q6_K = 14,
};

static inline bool q35m_is_gdn_layer(uint32_t il) {
    return ((il + 1u) % Q35M_FULL_ATTN_INTERVAL) != 0u;
}

static inline uint32_t q35m_attn_ord(uint32_t il) {
    return il / Q35M_FULL_ATTN_INTERVAL;
}

static inline uint32_t q35m_gdn_ord(uint32_t il) {
    return il - (il / Q35M_FULL_ATTN_INTERVAL);
}

static inline size_t q35m_align256(size_t v) {
    return (v + 255u) & ~((size_t) 255u);
}

static inline size_t q35m_conv_state_bytes(void) {
    return (size_t) Q35M_N_GDN_LAYERS * Q35M_GDN_CONV_HIST * Q35M_GDN_CONV_CH * sizeof(float);
}

static inline size_t q35m_ssm_state_bytes(void) {
    return (size_t) Q35M_N_GDN_LAYERS * Q35M_GDN_V_HEADS * Q35M_GDN_HEAD_DIM * Q35M_GDN_HEAD_DIM * sizeof(uint16_t);
}

static inline uint32_t q35m_kv_cap_for_ctx(uint32_t n_ctx) {
    const uint32_t aligned = (n_ctx + 63u) & ~63u;
    return aligned < 64u ? 64u : aligned;
}

struct q35m_state_layout {
    size_t conv_off;
    size_t ssm_off;
    size_t k_off;
    size_t v_off;
    size_t seq_stride;
    size_t total_bytes;
};

static inline struct q35m_state_layout q35m_calc_state_layout(uint32_t n_seq_max, uint32_t kv_cap, bool kv_is_f16) {
    const size_t n_seq  = n_seq_max == 0u ? 1u : (n_seq_max > Q35M_MAX_SEQS ? Q35M_MAX_SEQS : n_seq_max);
    const size_t stride = kv_is_f16 ? Q35M_KV_F16_STRIDE : Q35M_KV_Q8_STRIDE;
    const size_t conv_b = q35m_conv_state_bytes();
    const size_t ssm_b  = q35m_ssm_state_bytes();
    const size_t kv_b   = (size_t) Q35M_N_ATTN_LAYERS * Q35M_ATTN_N_HEAD_KV * (size_t) kv_cap * stride;
    struct q35m_state_layout l;
    l.conv_off    = 0u;
    l.ssm_off     = q35m_align256(l.conv_off + conv_b);
    l.k_off       = q35m_align256(l.ssm_off  + ssm_b);
    l.v_off       = q35m_align256(l.k_off    + kv_b);
    l.seq_stride  = q35m_align256(l.v_off    + kv_b);
    l.total_bytes = l.seq_stride * n_seq;
    return l;
}

static inline size_t q35m_calc_state_bytes(uint32_t n_seq_max, uint32_t kv_cap, bool kv_is_f16) {
    return q35m_calc_state_layout(n_seq_max, kv_cap, kv_is_f16).total_bytes;
}

static inline size_t q35m_calc_wy_bytes(void) {
    const size_t U = Q35M_MAX_UBATCH;
    const size_t wy_chunks = U / 32u;
    return 4u * Q35M_GDN_V_HEADS * U * Q35M_GDN_HEAD_DIM * sizeof(uint16_t)
         + Q35M_GDN_V_HEADS * wy_chunks * 1024u * sizeof(uint16_t)
         + Q35M_GDN_V_HEADS * wy_chunks * sizeof(float);
}

static inline size_t q35m_calc_fa_partial_bytes(void) {
    return (size_t) 4u * Q35M_ATTN_N_HEAD * Q35M_FA_DECODE_SPLITS * Q35M_FA_PARTIAL_STRIDE * sizeof(float);
}

static inline size_t q35m_calc_scratch_bytes(uint32_t logits_cap) {
    const size_t U  = Q35M_MAX_UBATCH;
    const size_t lc = logits_cap < 4u ? 4u : logits_cap;
    return U * Q35M_N_EMBD       * sizeof(float)
         + U * Q35M_N_EMBD       * sizeof(float)
         + U * Q35M_GDN_QKVZ_DIM * sizeof(float)
         + U * Q35M_GDN_AB_DIM   * sizeof(float)
         + U * Q35M_GDN_CONV_CH  * sizeof(float)
         + U * Q35M_GDN_D_INNER  * sizeof(float)
         + q35m_calc_wy_bytes()
         + q35m_calc_fa_partial_bytes()
         + U * sizeof(int32_t)
         + U * sizeof(int32_t)
         + U * sizeof(int32_t)
         + lc * Q35M_N_VOCAB * sizeof(float);
}

static inline size_t q35m_calc_max_scratch_buf_bytes(uint32_t logits_cap) {
    const size_t U  = Q35M_MAX_UBATCH;
    const size_t lc = logits_cap < 4u ? 4u : logits_cap;
    const size_t bufs[] = {
        U * Q35M_N_EMBD       * sizeof(float),
        U * Q35M_GDN_QKVZ_DIM * sizeof(float),
        U * Q35M_GDN_AB_DIM   * sizeof(float),
        U * Q35M_GDN_CONV_CH  * sizeof(float),
        U * Q35M_GDN_D_INNER  * sizeof(float),
        q35m_calc_wy_bytes(),
        q35m_calc_fa_partial_bytes(),
        U * sizeof(int32_t),
        lc * Q35M_N_VOCAB     * sizeof(float),
    };
    size_t max_b = 0u;
    for (size_t i = 0u; i < sizeof(bufs) / sizeof(bufs[0]); ++i) {
        if (bufs[i] > max_b) {
            max_b = bufs[i];
        }
    }
    return max_b;
}
#endif

// Kernel argument structs (shared layout between host ObjC++ and Metal shaders)

struct q35m_kargs_embd {
    uint32_t n_tokens;
    uint32_t n_embd;
};

struct q35m_kargs_rmsnorm {
    uint32_t n_tokens;
    uint32_t n_embd;
    float    eps;
    uint32_t w_off; // byte offset in weights_buf
};

struct q35m_kargs_gemv {
    uint32_t ne00;       // K (input dim)
    uint32_t ne01;       // N (output dim)
    uint32_t n_tokens;   // T (1..4)
    uint32_t w_off;      // byte offset in weights_buf
    uint32_t dst_stride; // output row stride in floats
    uint32_t flags;      // bit 0: add residual
};

struct q35m_kargs_gemm {
    uint32_t M;         // N (output dim, rows of W)
    uint32_t N;         // T (n_tokens)
    uint32_t K;         // input dim
    uint32_t w_off;     // byte offset in weights_buf
    uint32_t dst_stride;// output row stride in floats
    uint32_t flags;     // bit 0: add residual
};

struct q35m_kargs_gdn {
    uint64_t conv_st_off; // byte offset of this layer+seq conv_state in state_buf
    uint64_t ssm_st_off;  // byte offset of this layer+seq ssm_state in state_buf
    uint32_t n_tokens;
    uint32_t conv_w_off;  // ssm_conv1d.weight offset in weights_buf
    uint32_t ssm_a_off;   // ssm_a offset in weights_buf
    uint32_t ssm_dt_off;  // ssm_dt.bias offset in weights_buf
    uint32_t ssm_norm_off;// ssm_norm.weight offset in weights_buf
    float    eps;
};

struct q35m_kargs_attn_prep {
    uint64_t k_cache_off; // byte offset of this layer+seq K cache in state_buf
    uint64_t v_cache_off; // byte offset of this layer+seq V cache in state_buf
    uint32_t n_tokens;
    uint32_t q_norm_off;  // byte offset in weights_buf
    uint32_t k_norm_off;  // byte offset in weights_buf
    uint32_t kv_cap;      // max positions per seq in KV cache
    float    eps;
    float    rope_freq_base;
};

struct q35m_kargs_fa {
    uint64_t k_cache_off; // byte offset in state_buf
    uint64_t v_cache_off; // byte offset in state_buf
    uint32_t n_tokens;    // T (query tokens)
    uint32_t kv_len;      // total valid KV positions (pos_max + 1)
    uint32_t kv_cap;      // allocated KV stride per head
    uint32_t n_splits;    // for split-K decode
    uint32_t q_pos_base;  // first query token's KV position (for causal mask)
    uint32_t _pad;
};

#endif // QWEN35_METAL_CONFIG_H
