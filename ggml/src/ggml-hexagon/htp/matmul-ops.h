#ifndef HTP_MATMUL_OPS_H
#define HTP_MATMUL_OPS_H

#include <stdint.h>
#include <stddef.h>
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-vtcm.h"

#ifdef __cplusplus
extern "C" {
#endif

// --- HMX Tile Constraints ---
#define HTP_MM_HMX_TILE_N_COLS        32
#define HTP_MM_HMX_TILE_N_ROWS        32
#define HTP_MM_HMX_TILE_SIZE          (32 * 32 * sizeof(__fp16)) // 2048 bytes
#define HTP_MM_HMX_TILE_N_ELMS        1024
#define HTP_MM_HMX_MIN_NROWS          4
#define HTP_MM_HMX_WEIGHT_B_TILE_SIZE 1024
#define HTP_MM_HMX_BIAS_BANK_SIZE     256
#define HTP_MM_HMX_W8A8_KGROUP        2048u
#define HTP_MM_HMX_W8A8_KGROUP_TILES  64u

#define HTP_MM_WEIGHT_TILE_K_Q2_0             64
#define HTP_MM_WEIGHT_TILE_SIZE_Q2_0          HTP_TENSOR_TILE_SIZE_Q2_0
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0  640

// --- Activation Tiled Block Sizes (including padding) ---
#define HTP_MM_ACT_BLOCK_K             128
#define HTP_MM_ACT_TILE_SIZE_Q8_0      1152
#define HTP_MM_ACT_TILE_SIZE_Q8_1      1280
#define HTP_MM_ACT_TILE_SIZE_F16       2048

#define HTP_MM_MAX_PREFETCH 16

// --- Solver Cost Model Penalty Weights (HMX-specific) ---
#define HTP_MM_HMX_COST_W_DEQUANT 3 // cost penalty for quantized weight loading/dequantization
#define HTP_MM_HMX_COST_A_CONVERT 2 // cost penalty for activation loading/conversion

// --- DMA Activation Transfer Configuration ---
#define HTP_MM_DMA_ACT_ROWS_PER_STEP 2
#define HTP_MM_DMA_ACT_MULTIPLIER    (2 * HTP_MM_DMA_ACT_ROWS_PER_STEP)

enum htp_mm_kernel_type {
    HTP_MM_KERNEL_UNSUPPORTED = 0,

    // HMX paths
    HTP_MM_KERNEL_HMX_F16_2D,
    HTP_MM_KERNEL_HMX_F16_BATCHED,
    HTP_MM_KERNEL_HMX_W8A8_2D,
    HTP_MM_KERNEL_HMX_W8A8_BATCHED,

    // HVX floating-point paths
    HTP_MM_KERNEL_HVX_F16_F16_VTCM,
    HTP_MM_KERNEL_HVX_F32_F32_VTCM,
    HTP_MM_KERNEL_HVX_BF16_F32_VTCM,

    // HVX quantized paths
    HTP_MM_KERNEL_HVX_QUANT_ROW,      // standard row-wise parallel quantization
    HTP_MM_KERNEL_HVX_QUANT_BLOCK,    // parallel block-wise quantization

    // HVX tiny-K batched path
    HTP_MM_KERNEL_HVX_SMALLK,
};

static inline bool htp_mm_kernel_is_hmx_w8a8(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_W8A8_2D || kt == HTP_MM_KERNEL_HMX_W8A8_BATCHED;
}

static inline bool htp_mm_kernel_is_hmx_f16(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_2D || kt == HTP_MM_KERNEL_HMX_F16_BATCHED;
}

static inline bool htp_mm_kernel_is_hmx_2d(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_2D || kt == HTP_MM_KERNEL_HMX_W8A8_2D;
}

static inline bool htp_mm_kernel_is_hmx_batched(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_BATCHED || kt == HTP_MM_KERNEL_HMX_W8A8_BATCHED;
}

static inline bool htp_is_hmx_w8a8_weight_type(int wtype) {
    return wtype == HTP_TYPE_Q4_0    || wtype == HTP_TYPE_Q8_0  ||
           wtype == HTP_TYPE_IQ4_NL  || wtype == HTP_TYPE_MXFP4 ||
           wtype == HTP_TYPE_Q5_0    || wtype == HTP_TYPE_Q1_0  ||
           wtype == HTP_TYPE_Q2_0    || wtype == HTP_TYPE_NVFP4 ||
           wtype == HTP_TYPE_Q3_K    || wtype == HTP_TYPE_Q6_K  ||
           wtype == HTP_TYPE_IQ2_XXS || wtype == HTP_TYPE_Q4_1  ||
           wtype == HTP_TYPE_Q4_K    || wtype == HTP_TYPE_Q5_1  ||
           wtype == HTP_TYPE_Q5_K    || wtype == HTP_TYPE_Q2_K  ||
           wtype == HTP_TYPE_F8_E4M3 || wtype == HTP_TYPE_IQ4_XS;
}

static inline uint32_t htp_hmx_w8a8_min_k(int wtype) {
    switch (wtype) {
        case HTP_TYPE_IQ2_XXS:
        case HTP_TYPE_Q2_K:
        case HTP_TYPE_Q3_K:
        case HTP_TYPE_Q4_K:
        case HTP_TYPE_Q5_K:
        case HTP_TYPE_Q6_K:
            return 256u;
        case HTP_TYPE_Q1_0:
            return 128u;
        default:
            return 64u;
    }
}

enum htp_mm_fused_scale_mode {
    HTP_MM_FUSED_SCALE_PER_TENSOR         = 0,
    HTP_MM_FUSED_SCALE_PER_CHANNEL        = 1,
    HTP_MM_FUSED_SCALE_PER_EXPERT         = 2,
    HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT = 3,
};

static inline uint32_t htp_mm_scale_mode_get(uint16_t packed_mode, uint32_t w_idx) {
    return (packed_mode >> (2u * w_idx)) & 3u;
}

static inline bool htp_mm_scale_is_per_channel(uint32_t mode) {
    return mode == HTP_MM_FUSED_SCALE_PER_CHANNEL || mode == HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT;
}

static inline size_t htp_mm_fused_scale_vtcm_bytes(uint32_t ne01, uint32_t ne02, uint32_t smode, bool for_hmx) {
    switch (smode) {
        case HTP_MM_FUSED_SCALE_PER_TENSOR:
            return 128;
        case HTP_MM_FUSED_SCALE_PER_CHANNEL:
            return hex_round_up((size_t) ne01 * sizeof(float), 128);
        case HTP_MM_FUSED_SCALE_PER_EXPERT:
            return for_hmx ? 128 : hex_round_up((size_t) ne02 * sizeof(float), 128);
        case HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT:
            return for_hmx
                ? hex_round_up((size_t) ne01 * sizeof(float), 128)
                : hex_round_up((size_t) ne01 * (size_t) ne02 * sizeof(float), 128);
        default:
            return 0;
    }
}

static inline size_t htp_mm_fused_norm_vtcm_bytes(uint32_t k) {
    return hex_align_up((size_t) k * sizeof(float), 128);
}

enum htp_mm_flags {
    HTP_MM_FLAG_PIPELINE = (1u << 0), // Pipelined execution
    HTP_MM_FLAG_FWHT     = (1u << 1), // Online block-32 FWHT rotation along K
    HTP_MM_FLAG_GROUPED  = (1u << 2), // Grouped batched HMX-F16 layout
    HTP_MM_FLAG_SWAP     = (1u << 3), // Swap small-K operands (short = src1)
    HTP_MM_FLAG_PAD_K    = (1u << 4), // Zero-pad flat weight K to 32 in VTCM
};

// Op-specific struct for precomputed matmul params
struct htp_mm_kernel_params {
    // Kernel selection and mode variants
    uint8_t  kernel_type;        // enum htp_mm_kernel_type
    uint8_t  flags;              // bitmask of enum htp_mm_flags
    uint8_t  glu_op;             // HTP_OP_GLU_* for fused MUL_MAT_NX_GLU (0 if none)
    uint8_t  norm_w_idx;         // Input index of norm weight in octx->src[] (0 if none)

    // Execution resources and fusion counts
    uint8_t  n_hmx;              // 1 = use HMX, 0 = use HVX
    uint8_t  n_hvx;              // Number of HVX threads
    uint8_t  n_act_hvx;          // Number of HVX threads for activation preparation
    uint8_t  n_prefetch;         // Prefetch lookahead buffers/rows in VTCM
    uint8_t  n_weights;          // Number of weights for fused NX
    uint8_t  scale_mask;         // Bitmask of weights 0..n_weights-1 with fused scale
    uint16_t scale_mode;         // Packed 2-bit mode per weight (enum htp_mm_fused_scale_mode)

    // Tiling and VTCM layout
    uint32_t m_chunk;            // Row chunk size (M chunk)
    uint32_t n_chunk;            // Col chunk size (N chunk)
    uint32_t tile_size;          // Weight tile size
    uint32_t aligned_tile_size;  // Aligned weight tile size (padded to 128)
    uint32_t act_row_size;       // Row size for activation scratchpad
    uint32_t vtcm_size;          // Total required scratchpad size in VTCM
    uint32_t vtcm_bias_size;     // Bias scratchpad size in VTCM (fused only)
    uint32_t vtcm_scale_size;    // Weight scale scratchpad size in VTCM (fused only)
    uint32_t hmx_n_groups;       // Number of K superblocks for W8A8 HMX kernels (1 for FP16)

    // Precomputed division values
    struct fastdiv_values div_ne12_ne1;
    struct fastdiv_values div_ne1;
    struct fastdiv_values div_r2;
    struct fastdiv_values div_r3;
    struct fastdiv_values div_ne12;
    struct fastdiv_values div_n_act_hvx;
    struct fastdiv_values div_ne00_padded;
    struct fastdiv_values div_hmx_n_groups;
    struct fastdiv_values div_n_k_tiles;

    // Fused RMS_NORM_MUL[_GLU] -> activation prep
    float    norm_eps;           // RMSNorm epsilon
    uint8_t  vtcm_wtype;         // Worst-case weight type used for VTCM sizing (enum htp_data_type)
    uint8_t  norm_glu_op;        // HTP_OP_GLU_* for fused RMS_NORM_MUL_GLU (0 if none; gate at norm_w_idx + 1)
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_matmul_kernel_params is too large for kernel_params blob");
static_assert(HTP_OP_MAX_OUTPUTS <= 8, "HTP_OP_MAX_OUTPUTS exceeds scale_mask (8 bits) and scale_mode (8 x 2 bits)");
#else
_Static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_matmul_kernel_params is too large for kernel_params blob");
_Static_assert(HTP_OP_MAX_OUTPUTS <= 8, "HTP_OP_MAX_OUTPUTS exceeds scale_mask (8 bits) and scale_mode (8 x 2 bits)");
#endif

struct mmid_row_mapping {
    uint32_t i1;
    uint32_t i2;
};

// Search for optimal (mc, nc) chunk sizes within VTCM budget.
static inline int htp_mm_hmx_compute_chunks(size_t   vtcm_total,
                              size_t   overhead,
                              size_t   per_n_cost,
                              size_t   per_m_cost,
                              size_t   per_mn_cost,
                              size_t   m,
                              size_t   n,
                              size_t   m_align,
                              size_t   m_block_cost,
                              size_t   n_block_cost,
                              size_t * m_chunk_out,
                              size_t * n_chunk_out,
                              size_t * total_out) {
    if (m == 0 || n == 0 || m_align == 0) return -1;
    if (vtcm_total <= overhead) return -1;
    if (per_n_cost == 0 || per_m_cost == 0 || per_mn_cost == 0) return -1;

    const size_t usable = vtcm_total - overhead;

    size_t best_cost = SIZE_MAX;
    size_t best_tail_waste = SIZE_MAX;
    size_t best_mn   = 0;
    size_t best_m = 0, best_n = 0;

    const size_t max_nc_budget = (usable / per_n_cost);
    const size_t n_max = hex_align_down(hex_smin((size_t)n, max_nc_budget), HTP_MM_HMX_TILE_N_COLS);
    for (size_t nc = n_max; nc >= HTP_MM_HMX_TILE_N_COLS; nc -= HTP_MM_HMX_TILE_N_COLS) {
        size_t n_fixed = 0, ncmn = 0, mc_denom = 0;
        if (hex_mul_overflow(nc, per_n_cost, &n_fixed)) continue;
        if (n_fixed >= usable) goto next_nc;

        if (hex_mul_overflow(nc, per_mn_cost, &ncmn)) goto next_nc;
        if (hex_add_overflow(per_m_cost, ncmn, &mc_denom) || mc_denom == 0) goto next_nc;

        {
            size_t remain = usable - n_fixed;
            size_t mc = remain / mc_denom;
            mc = hex_align_down(mc, m_align);
            mc = hex_smin(mc, m);

            if (mc == 0) {
                goto next_nc;
            }

            size_t mblocks = ((size_t) m + mc - 1) / mc;
            size_t nblocks = ((size_t) n + nc - 1) / nc;
            size_t cost    = mblocks * m_block_cost + nblocks * n_block_cost;
            size_t rem     = n % nc;
            size_t tail_waste = (rem == 0) ? 0 : (nc - rem);
            size_t mn      = mc * nc;
            if (cost < best_cost ||
                (cost == best_cost && tail_waste < best_tail_waste) ||
                (cost == best_cost && tail_waste == best_tail_waste && mn > best_mn)) {
                best_cost       = cost;
                best_tail_waste = tail_waste;
                best_mn         = mn;
                best_m          = mc;
                best_n          = nc;
            }
        }

next_nc:
        if (nc == HTP_MM_HMX_TILE_N_COLS) break;  // avoid size_t underflow
    }

    if (best_m == 0 || best_n == 0) return -1;

    // Compute exact total (with overflow checks)
    size_t t0 = 0, t1 = 0, t2 = 0, mn = 0, total = 0;
    if (hex_mul_overflow(best_n, per_n_cost, &t0)) return -1;
    if (hex_mul_overflow(best_m, per_m_cost, &t1)) return -1;
    if (hex_mul_overflow(best_m, best_n, &mn))     return -1;
    if (hex_mul_overflow(mn, per_mn_cost, &t2))    return -1;
    if (hex_add_overflow(t0, t1, &total))          return -1;
    if (hex_add_overflow(total, t2, &total))       return -1;
    if (hex_add_overflow(total, overhead, &total)) return -1;

    *m_chunk_out = best_m;
    *n_chunk_out = best_n;
    *total_out   = total;
    return 0;
}

// weight types whose tiles carry a per-block offset (x = d * q + m): the activations need block sums (q8_1)
// (Q2_K: per-16 k sums, q8_1_s16)
static inline bool htp_mm_weight_has_offset(int weight_type) {
    return weight_type == HTP_TYPE_Q4_1 || weight_type == HTP_TYPE_Q4_K || weight_type == HTP_TYPE_Q5_K ||
           weight_type == HTP_TYPE_Q2_K || weight_type == HTP_TYPE_Q2_0 || weight_type == HTP_TYPE_Q5_1;
}

enum htp_mm_hvx_act_format {
    HTP_MM_HVX_ACT_F16      = 0,
    HTP_MM_HVX_ACT_Q8_1_S16 = 1,
    HTP_MM_HVX_ACT_Q8_1     = 2,
    HTP_MM_HVX_ACT_Q8_0     = 3,
};

static inline int htp_mm_tiled_weight_type(int wtype) {
    return (wtype == HTP_TYPE_F32 || wtype == HTP_TYPE_BF16) ? HTP_TYPE_F16 : wtype;
}

static inline enum htp_mm_hvx_act_format htp_mm_get_hvx_act_format(int weight_type) {
    weight_type = htp_mm_tiled_weight_type(weight_type);
    if (weight_type == HTP_TYPE_F16 || weight_type == HTP_TYPE_F8_E4M3) return HTP_MM_HVX_ACT_F16;
    if (weight_type == HTP_TYPE_Q2_K)                                  return HTP_MM_HVX_ACT_Q8_1_S16;
    if (htp_mm_weight_has_offset(weight_type))                         return HTP_MM_HVX_ACT_Q8_1;
    return HTP_MM_HVX_ACT_Q8_0;
}

static inline bool htp_mm_hvx_is_packed_tile_type(int wtype) {
    return wtype == HTP_TYPE_Q4_0   ||
           wtype == HTP_TYPE_IQ4_NL ||
           wtype == HTP_TYPE_IQ4_XS ||
           wtype == HTP_TYPE_Q8_0;
}

static inline bool htp_mm_hvx_use_packed_tiles(int wtype, uint32_t k) {
    if (!htp_mm_hvx_is_packed_tile_type(wtype)) {
        return false;
    }
    const uint32_t tk = htp_tensor_get_tile_k(wtype);
    return (k & (2u * tk - 1u)) == 0u;
}

static inline uint32_t htp_mm_hvx_aligned_tile_size(int wtype, uint32_t k) {
    return htp_mm_hvx_use_packed_tiles(wtype, k)
        ? htp_tensor_get_tile_size(wtype)
        : htp_tensor_get_tile_padded_size(wtype);
}

static inline size_t htp_mm_tiled_raw_bytes_per_col_tile(int wtype, uint32_t k) {
    wtype = htp_mm_tiled_weight_type(wtype);
    const uint32_t tk = htp_tensor_get_tile_k(wtype);
    return tk ? ((size_t) ((k + tk - 1u) / tk) * htp_tensor_get_tile_padded_size(wtype)) : 0;
}

static inline size_t htp_mm_hvx_tiled_raw_bytes_per_col_tile(int wtype, uint32_t k) {
    wtype = htp_mm_tiled_weight_type(wtype);
    const uint32_t tk = htp_tensor_get_tile_k(wtype);
    return tk ? ((size_t) ((k + tk - 1u) / tk) * htp_mm_hvx_aligned_tile_size(wtype, k)) : 0;
}

// --- Activation/Row Size Helpers ---
static inline size_t htp_mm_q8_0_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_0;
}

static inline size_t htp_mm_q8_1_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_1;
}

static inline size_t htp_mm_f16_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_F16;
}

static inline size_t htp_mm_tiled_act_row_size(int weight_type, uint32_t ne) {
    switch (htp_mm_get_hvx_act_format(weight_type)) {
        case HTP_MM_HVX_ACT_F16:      return htp_mm_f16_tiled_row_size(ne);
        case HTP_MM_HVX_ACT_Q8_1_S16:
        case HTP_MM_HVX_ACT_Q8_1:     return htp_mm_q8_1_tiled_row_size(ne);
        case HTP_MM_HVX_ACT_Q8_0:     return htp_mm_q8_0_tiled_row_size(ne);
    }
    return htp_mm_q8_0_tiled_row_size(ne);
}

static inline size_t htp_mm_act_raw_row_size(uint32_t ne, size_t act_elem_size) {
    return hex_round_up(ne, HTP_MM_ACT_BLOCK_K) * act_elem_size;
}

static inline size_t htp_mm_round_up(size_t n, size_t m) {
    return ((n + m - 1) / m) * m;
}

static inline bool htp_mm_hmx_pipeline(uint32_t m) {
    return m > 32;
}

static inline void htp_mm_hmx_get_2d_chunk_costs_ex(
    int kernel_type, int wtype, uint32_t k, bool pipeline, uint32_t aligned_tile_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
    const size_t row_stride = htp_tensor_get_row_size(wtype, k);
    const uint32_t n_weight_tiles = k / htp_tensor_get_tile_k(wtype);
    const size_t qweight_row_stride = is_quant ? (size_t)(n_weight_tiles * aligned_tile_size) / 32 : 0;

    if (htp_mm_kernel_is_hmx_w8a8(kernel_type)) {
        const size_t n_groups = (k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
        const size_t w_unpacked_per_n = (size_t) k * sizeof(uint8_t) + n_groups * 20;

        *size_per_n_out  = (pipeline ? 2 : 1) * ((is_quant ? qweight_row_stride : row_stride) + w_unpacked_per_n);
        *size_per_m_out  = (size_t) k * sizeof(uint8_t) + n_groups * sizeof(float);
        *size_per_mn_out = (pipeline ? 2 : 1) * n_groups * sizeof(uint16_t);
        return;
    }

    const size_t vec_dot_size = k * sizeof(uint16_t);
    *size_per_n_out = (pipeline ? 2 : 1) * (is_quant ? qweight_row_stride : row_stride) +
                      (pipeline ? 2 * vec_dot_size : vec_dot_size);
    *size_per_m_out = vec_dot_size;
    *size_per_mn_out = (pipeline ? 2 : 1) * sizeof(uint16_t);
}

static inline void htp_mm_hmx_get_2d_chunk_costs(
    int wtype, uint32_t k, bool pipeline, uint32_t aligned_tile_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    htp_mm_hmx_get_2d_chunk_costs_ex(HTP_MM_KERNEL_HMX_F16_2D, wtype, k, pipeline, aligned_tile_size,
                                     size_per_n_out, size_per_m_out, size_per_mn_out);
}

static inline void htp_mm_hmx_get_batched_chunk_costs(
    uint32_t k, uint32_t group_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const size_t vec_dot_size = k * sizeof(uint16_t);
    *size_per_n_out = 3 * vec_dot_size;
    *size_per_m_out = group_size * vec_dot_size;
    *size_per_mn_out = sizeof(uint16_t);
}

static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    return (wtype == HTP_TYPE_IQ2_XXS) ? hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE) : 0;
}

static inline size_t htp_mm_hmx_get_2d_overhead(int wtype, bool pipeline, bool is_matmul_id) {
    size_t num_regions = pipeline ? 8 : (is_matmul_id ? 4 : 6);
    return num_regions * HTP_MM_HMX_TILE_SIZE + 256 + htp_mm_hmx_lut_bytes(wtype);
}

static inline size_t htp_mm_hmx_get_batched_overhead(void) {
    return 5 * HTP_MM_HMX_TILE_SIZE + 256;
}

struct htp_mm_hmx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_weight[2];     // [1] is only used when pipelined
    size_t off_act;
    size_t off_act_scales;    // INT HMX activation group scales d_a
    size_t off_act_f32;       // fp32 activation conversion scratch
    size_t off_dst[2];        // [1] is only used when pipelined
    size_t off_dst_up[2];     // double-buffered up HMX output for fused GLU ([1] when pipelined)
    size_t off_wt_scales_gate[2]; // per-chunk gate weight scales for fused GLU
    size_t off_wt_scales_up[2];   // per-chunk up weight scales for fused GLU ([1] when pipelined)
    size_t off_res_in[2];     // double-buffered 2D residual/bias input slice (pipelined 2D MUL_MAT_ADD)
    size_t off_res_out[2];    // double-buffered output DMA writeback slice (pipelined HMX 2D)
    size_t off_scratch[2];    // dequantization scratch pads
    size_t off_scales;        // HMX scales (256 bytes)
    size_t off_bias;          // bias in VTCM
    size_t off_scale;         // weight scale in VTCM
    size_t off_norm;          // fused RMSNorm weight in VTCM (F32)
    size_t off_lut;           // IQ2_XXS grid + sign tables (2D only)

    // Cached sizes of regions for HMX kernel use
    size_t weight_area_bytes;
    size_t act_area_bytes;
    size_t act_scales_bytes;
    size_t act_f32_bytes;
    size_t output_area_bytes;
    size_t wt_scales_bytes;
    size_t res_in_bytes;
    size_t res_out_bytes;
    size_t scratch_bytes[2];
    size_t weight_tiles_bytes;
    size_t weight_bias_offset;
    size_t weight_scales_offset;
    size_t act_head_stride;
    size_t bias_bytes;
    size_t scale_bytes;
    size_t norm_bytes;
    size_t lut_bytes;

    size_t total_bytes;
    bool   can_preissue_weight;
};

struct htp_mm_hvx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_act;           // vtcm_act (activation)
    size_t off_src0;          // vtcm_src0 (weight/Wk)
    size_t off_bias;          // vtcm_bias (bias / fused add only)
    size_t off_scale;         // vtcm_scale (fused weight scale)
    size_t off_norm;          // vtcm_norm (fused RMSNorm weight in F32)
    size_t off_dst;           // vtcm_dst (output scratch)
    size_t off_act_raw;       // vtcm_act_raw (raw activation DMA staging)
    size_t off_gate_raw;      // vtcm_gate_raw (raw gate DMA staging for norm-glu)
    size_t off_lut;           // vtcm_lut (IQ2_XXS grid + sign tables)

    // Cached sizes
    size_t src0_bytes;
    size_t act_bytes;
    size_t bias_bytes;
    size_t scale_bytes;
    size_t norm_bytes;
    size_t dst_bytes;
    size_t act_raw_bytes;
    size_t gate_raw_bytes;
    size_t lut_bytes;

    size_t total_bytes;
};

static inline void htp_mm_hmx_vtcm_layout_build_core(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    bool is_glu,
    size_t scale_size,
    size_t norm_size
) {
    size_t off = 0;
    L->lut_bytes             = 0;
    L->off_lut               = 0;
    L->off_scale             = 0;
    L->scale_bytes           = 0;
    L->off_norm              = 0;
    L->norm_bytes            = 0;
    L->off_act_scales        = 0;
    L->can_preissue_weight   = false;
    L->act_scales_bytes      = 0;
    L->off_dst_up[0]         = 0;
    L->off_dst_up[1]         = 0;
    L->off_wt_scales_gate[0] = 0;
    L->off_wt_scales_gate[1] = 0;
    L->off_wt_scales_up[0]   = 0;
    L->off_wt_scales_up[1]   = 0;
    L->wt_scales_bytes       = 0;
    L->off_res_in[0]         = 0;
    L->off_res_in[1]         = 0;
    L->off_res_out[0]        = 0;
    L->off_res_out[1]        = 0;
    L->res_in_bytes          = 0;
    L->res_out_bytes         = 0;
    L->weight_tiles_bytes    = 0;
    L->weight_bias_offset    = 0;
    L->weight_scales_offset  = 0;

    if (kernel_type == HTP_MM_KERNEL_HMX_F16_BATCHED) {
        const size_t vec_dot_size     = k * sizeof(uint16_t);
        const size_t act_head_stride   = mc * k;
        const size_t weight_area_size  = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t activation_area_size = hex_align_up(group_size * act_head_stride * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);
        const size_t output_area_size  = hex_align_up(group_size * mc * nc * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);
        const size_t scratch_area_size = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t res_out_size      = (res_out_elem_size > 0)
            ? hex_align_up(mc * hex_align_up(nc * res_out_elem_size, 128), HTP_MM_HMX_TILE_SIZE) : 0;
        const size_t min_f32_size = hex_align_up(act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float), 128);

        // Group A: Permanent activation tiles and scales
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC(off_group_a, off_act, activation_area_size);
        VTCM_LAYOUT_ALLOC(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE); // Padded to 2K for alignment and future persistent data
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE), bias_size > 0);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_b, off_weight[0], weight_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_weight[1], weight_area_size, false);
        VTCM_LAYOUT_ALLOC(off_group_b, off_dst[0], output_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst[1], output_area_size, false);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[0], scratch_area_size);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[1], scratch_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_out[0], res_out_size, res_out_size > 0);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B, starting at off_group_a)
        const size_t max_f32_size = act_hvx * 64 * k * sizeof(float);
        const size_t act_f32_size = hex_align_up(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128);
        size_t off_group_c = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_c, off_act_f32, act_f32_size);

        const size_t group_c_size = off_group_c - off_group_a;

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = activation_area_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->res_out_bytes     = res_out_size;
        L->scratch_bytes[0]  = scratch_area_size;
        L->scratch_bytes[1]  = scratch_area_size;
        L->act_head_stride   = act_head_stride;
        L->bias_bytes        = bias_size;

        off = off_group_a + hex_smax(group_b_size, group_c_size);
    } else {
        // HTP_MM_KERNEL_HMX_F16_2D / W8A8
        const bool is_w8a8 = htp_mm_kernel_is_hmx_w8a8(kernel_type);
        const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
        const size_t row_stride = htp_tensor_get_row_size(wtype, k);
        const uint32_t n_weight_tiles = k / htp_tensor_get_tile_k(wtype);

        const uint32_t dma_act_mult = is_w8a8 ? 8u : HTP_MM_DMA_ACT_MULTIPLIER;
        const size_t min_f32_size = hex_align_up((size_t) act_hvx * dma_act_mult * k * sizeof(float), 128);
        const size_t weight_area_size = is_quant
            ? hex_align_up((nc / 32) * n_weight_tiles * aligned_tile_size, HTP_MM_HMX_TILE_SIZE)
            : hex_align_up(nc * row_stride, HTP_MM_HMX_TILE_SIZE);

        size_t act_area_size    = 0;
        size_t act_scales_size  = 0;
        size_t output_area_size = 0;
        size_t scratch0_size    = 0;

        if (is_w8a8) {
            const size_t n_groups = (k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
            const size_t mc_pad   = hex_align_up(mc, 64);
            const size_t nc_pad   = hex_align_up(nc, 32);

            act_area_size    = hex_align_up(mc_pad * k * sizeof(uint8_t), HTP_MM_HMX_TILE_SIZE);
            act_scales_size  = hex_align_up(n_groups * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
            output_area_size = hex_align_up(n_groups * mc_pad * nc_pad * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);

            const size_t w_tiles_bytes  = hex_align_up(nc_pad * k * sizeof(uint8_t), 256);
            const size_t w_bias_bytes   = hex_align_up((nc_pad / 32) * n_groups * 512, 256);
            const size_t w_scales_bytes = hex_align_up(nc_pad * n_groups * sizeof(float), 256);

            L->weight_tiles_bytes   = w_tiles_bytes;
            L->weight_bias_offset   = w_tiles_bytes;
            L->weight_scales_offset = w_tiles_bytes + w_bias_bytes;
            L->wt_scales_bytes      = is_glu ? hex_align_up(w_scales_bytes, HTP_MM_HMX_TILE_SIZE) : 0;
            scratch0_size           = hex_align_up(w_tiles_bytes + w_bias_bytes + (is_glu ? 0 : w_scales_bytes), HTP_MM_HMX_TILE_SIZE);
        } else {
            const size_t vec_dot_size = k * sizeof(uint16_t);
            act_area_size    = hex_align_up(mc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
            output_area_size = hex_align_up(mc * nc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
            scratch0_size    = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        }

        const size_t scratch1_size = pipeline ? scratch0_size : 0;
        const size_t res_in_size   = (pipeline && res_in_elem_size > 0)
            ? hex_align_up(mc * hex_align_up(nc * res_in_elem_size, 128), HTP_MM_HMX_TILE_SIZE) : 0;
        const size_t res_out_size  = (res_out_elem_size > 0)
            ? hex_align_up(mc * hex_align_up(nc * res_out_elem_size, 128), HTP_MM_HMX_TILE_SIZE) : 0;

        // Group A: Scales and activation tiles (must not overlap with Group B or C)
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE, !is_w8a8);
        VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_act_scales, act_scales_size, act_scales_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE), bias_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_scale, hex_align_up(scale_size, HTP_MM_HMX_TILE_SIZE), scale_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_norm, hex_align_up(norm_size, HTP_MM_HMX_TILE_SIZE), norm_size > 0);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_b, off_weight[0], weight_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_weight[1], weight_area_size, pipeline);
        const size_t off_after_weights = off_group_b;
        VTCM_LAYOUT_ALLOC(off_group_b, off_dst[0], output_area_size);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[0], scratch0_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_scratch[1], scratch0_size, pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst[1], output_area_size, pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst_up[0], output_area_size, is_glu);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst_up[1], output_area_size, is_glu && pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_wt_scales_gate[0], L->wt_scales_bytes, is_glu);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_wt_scales_gate[1], L->wt_scales_bytes, is_glu && pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_wt_scales_up[0], L->wt_scales_bytes, is_glu);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_wt_scales_up[1], L->wt_scales_bytes, is_glu && pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_in[0], res_in_size, res_in_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_in[1], res_in_size, res_in_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_out[0], res_out_size, res_out_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_out[1], res_out_size, pipeline && res_out_size > 0);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B).
        // Place after weight staging when space permits so chunk-0 weight DMA overlaps activation quant.
        const size_t max_f32_size  = act_hvx * 64 * k * sizeof(float);
        const size_t avail_after_w = off_group_b - off_after_weights;
        size_t act_f32_size;
        size_t group_c_size;
        if (is_w8a8 && avail_after_w >= min_f32_size) {
            act_f32_size           = hex_align_down(hex_smin(max_f32_size, avail_after_w), 128);
            L->off_act_f32         = off_after_weights;
            group_c_size           = group_b_size;
            L->can_preissue_weight = true;
        } else {
            act_f32_size           = hex_align_up(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128);
            size_t off_group_c     = off_group_a;
            VTCM_LAYOUT_ALLOC(off_group_c, off_act_f32, act_f32_size);
            group_c_size           = off_group_c - off_group_a;
        }

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = act_area_size;
        L->act_scales_bytes  = act_scales_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->res_in_bytes      = res_in_size;
        L->res_out_bytes     = res_out_size;
        L->scratch_bytes[0]  = scratch0_size;
        L->scratch_bytes[1]  = scratch1_size;
        L->act_head_stride   = 0;
        L->bias_bytes        = bias_size;
        L->scale_bytes       = scale_size;
        L->norm_bytes        = norm_size;

        off = off_group_a + hex_smax(group_b_size, group_c_size);

        L->lut_bytes = htp_mm_hmx_lut_bytes(wtype);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_lut, L->lut_bytes, L->lut_bytes > 0);
    }

    L->total_bytes = off;
}

static inline void htp_mm_hmx_vtcm_layout_build_ex_scaled(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t norm_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, scale_size, norm_size);
}

static inline void htp_mm_hmx_vtcm_layout_build_ex(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, 0, 0);
}

static inline void htp_mm_hmx_vtcm_layout_build_glu(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t res_out_elem_size,
    size_t scale_size,
    size_t norm_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, 0, 0, res_out_elem_size, true, scale_size, norm_size);
}

static inline void htp_mm_hmx_vtcm_layout_build(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size
) {
    htp_mm_hmx_vtcm_layout_build_ex(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, 0, 0);
}

static inline void htp_mm_hvx_vtcm_layout_build_ex(
    struct htp_mm_hvx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t ne10,       // k
    uint32_t act_nrows,  // m_total
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    size_t scale_size,
    size_t norm_size,
    size_t gate_elem_size,
    uint32_t n_prefetch,
    bool is_matmul_id,
    bool is_fused_nx
) {
    const size_t raw_elem_size = (act_elem_size == sizeof(__fp16)) ? sizeof(__fp16) : sizeof(float);
    const size_t hvx_dst_stage_bytes = 32u * 128u; // 4KB per HVX for DMA output staging
    size_t src0_sz    = 0;
    size_t act_sz     = 0;
    size_t bias_sz    = bias_row_size > 0 ? htp_mm_round_up(bias_row_size, 128) : 0;
    const size_t scale_sz = scale_size > 0 ? htp_mm_round_up(scale_size, 128) : 0;
    const size_t norm_sz  = norm_size > 0 ? htp_mm_round_up(norm_size, 128) : 0;
    const size_t gate_row_sz = gate_elem_size > 0 ? hex_round_up((size_t) ne10 * gate_elem_size, 128) : 0;
    const size_t gate_raw_sz = gate_elem_size > 0 ? hex_round_up(gate_row_sz * act_nrows, 128) : 0;
    size_t dst_sz     = 0;
    size_t act_raw_sz = 0;
    const size_t lut_sz = (wtype == HTP_TYPE_IQ2_XXS) ? HTP_IQ2XXS_LUT_BYTES : 0;

    if (is_fused_nx) {
        uint32_t aligned_tile_size = htp_mm_hvx_aligned_tile_size(wtype, ne10);
        uint32_t n_k_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        uint32_t tile_row_size = n_k_tiles * aligned_tile_size;
        size_t weight_sz_per_hvx = hex_round_up(n_prefetch * tile_row_size, 128);

        size_t tiled_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
        size_t q_act_sz = hex_round_up(tiled_act_row_size * act_nrows, 128);
        size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);

        size_t dst_per_hvx = (act_nrows == 1)
                           ? hex_smax(htp_mm_round_up((dst_row_size + n_hvx - 1) / n_hvx, 128), hvx_dst_stage_bytes)
                           : hvx_dst_stage_bytes;

        src0_sz    = weight_sz_per_hvx * n_hvx; // shared single-weight prefetch buffer
        act_sz     = q_act_sz;                         // quantized activation buffer
        bias_sz    = 0;
        dst_sz     = dst_per_hvx * n_hvx;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else if (is_matmul_id) {
        const size_t act_row_size_tiled = htp_mm_tiled_act_row_size(wtype, ne10);
        const uint32_t aligned_tile_size = htp_mm_hvx_aligned_tile_size(wtype, ne10);
        const uint32_t n_k_tiles         = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        const uint32_t tile_row_size     = n_k_tiles * aligned_tile_size;
        size_t src0_sz_per_hvx           = htp_mm_round_up(n_prefetch * tile_row_size, 256);

        act_sz = htp_mm_round_up(act_row_size_tiled * act_nrows, 256);

        size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);
        size_t dst_per_hvx  = (act_nrows == 1)
                            ? hex_smax(htp_mm_round_up((dst_row_size + n_hvx - 1) / n_hvx, 128), hvx_dst_stage_bytes)
                            : hvx_dst_stage_bytes;

        src0_sz    = src0_sz_per_hvx * n_hvx;
        dst_sz     = dst_per_hvx * n_hvx;
        bias_sz    = 0;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else {
        const size_t src0_row_size_padded = htp_mm_round_up(src0_row_size, 128);

        switch (kernel_type) {
            case HTP_MM_KERNEL_HVX_F16_F16_VTCM: {
                size_t f16_act_row_size = htp_mm_round_up(ne10 * 2, 128);
                act_sz     = htp_mm_round_up(f16_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_hvx;
                dst_sz     = ((act_nrows == 1) ? hex_smax(htp_mm_round_up(dst_row_size, 128), hvx_dst_stage_bytes) : hvx_dst_stage_bytes) * n_hvx;
                act_raw_sz = hex_round_up(hex_round_up(ne10 * raw_elem_size, 128) * act_nrows, 128);
                break;
            }
            case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            case HTP_MM_KERNEL_HVX_BF16_F32_VTCM: {
                size_t f32_act_row_size = htp_mm_round_up(ne10 * 4, 128);
                act_sz     = htp_mm_round_up(f32_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_hvx;
                dst_sz     = ((act_nrows == 1) ? hex_smax(htp_mm_round_up(dst_row_size, 128), hvx_dst_stage_bytes) : hvx_dst_stage_bytes) * n_hvx;
                act_raw_sz = (raw_elem_size == sizeof(__fp16))
                           ? hex_round_up(hex_round_up(ne10 * sizeof(__fp16), 128) * act_nrows, 128)
                           : 0;
                break;
            }
            case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
            case HTP_MM_KERNEL_HVX_QUANT_ROW: {
                size_t q_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
                uint32_t aligned_tile_size = htp_mm_hvx_aligned_tile_size(wtype, ne10);
                uint32_t n_weight_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
                uint32_t tile_row_size = n_weight_tiles * aligned_tile_size;
                size_t tiled_vtcm_size = htp_mm_round_up(n_prefetch * tile_row_size, 256);

                src0_sz = tiled_vtcm_size * n_hvx;
                act_sz  = htp_mm_round_up(q_act_row_size * act_nrows, 256);

                size_t dst_per_hvx = (act_nrows == 1)
                                   ? hex_smax(htp_mm_round_up((dst_row_size + n_hvx - 1) / n_hvx, 128), hvx_dst_stage_bytes)
                                   : hvx_dst_stage_bytes;
                dst_sz = dst_per_hvx * n_hvx;
                size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);
                act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
                break;
            }
            default:
                break;
        }
    }

    // Group A: Persistent buffers across chunk compute
    size_t off_group_a = 0;
    VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, bias_sz, bias_sz > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_scale, scale_sz, scale_sz > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_norm, norm_sz, norm_sz > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_lut, lut_sz, lut_sz > 0);

    // Group B: Compute-only buffers (starts at off_group_a)
    size_t off_group_b = off_group_a;
    VTCM_LAYOUT_ALLOC(off_group_b, off_src0, src0_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst, dst_sz, dst_sz > 0);
    const size_t group_b_size = off_group_b - off_group_a;

    // Group C: Raw activation staging buffer (overlaps Group B, starts at off_group_a)
    size_t off_group_c = off_group_a;
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_c, off_act_raw, act_raw_sz, act_raw_sz > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_c, off_gate_raw, gate_raw_sz, gate_raw_sz > 0);
    const size_t group_c_size = off_group_c - off_group_a;

    L->src0_bytes     = src0_sz;
    L->act_bytes      = act_sz;
    L->bias_bytes     = bias_sz;
    L->scale_bytes    = scale_sz;
    L->norm_bytes     = norm_sz;
    L->dst_bytes      = dst_sz;
    L->act_raw_bytes  = act_raw_sz;
    L->gate_raw_bytes = gate_raw_sz;
    L->lut_bytes      = lut_sz;
    L->total_bytes    = off_group_a + hex_smax(group_b_size, group_c_size);
}

static inline void htp_mm_hvx_vtcm_layout_build(
    struct htp_mm_hvx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t ne10,       // k
    uint32_t act_nrows,  // m_total
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    bool is_matmul_id,
    bool is_fused_nx
) {
    htp_mm_hvx_vtcm_layout_build_ex(
        L, kernel_type, wtype, ne10, act_nrows, n_hvx,
        dst_row_size, src0_row_size, act_elem_size, bias_row_size, 0, 0, 0, n_prefetch, is_matmul_id, is_fused_nx
    );
}

static inline bool htp_mm_hvx_solve_vtcm_params_ex(
    int kernel_type,
    int wtype,
    uint32_t ne10,
    uint32_t act_nrows,
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    size_t scale_size,
    size_t norm_size,
    size_t gate_elem_size,
    uint32_t n_prefetch,
    size_t vtcm_budget,
    struct htp_mm_hvx_vtcm_layout * L_out,
    uint32_t * m_chunk_out
) {
    const size_t raw_elem_size = (act_elem_size == sizeof(__fp16)) ? sizeof(__fp16) : sizeof(float);
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(
        &L, kernel_type, wtype, ne10, act_nrows, n_hvx,
        dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
    );

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = act_nrows;
        return true;
    }

    const size_t fixed_bytes = L.src0_bytes + L.bias_bytes + L.scale_bytes + L.norm_bytes + L.dst_bytes + L.lut_bytes;
    if (vtcm_budget <= fixed_bytes) {
        return false;
    }

    const size_t avail_act = vtcm_budget - fixed_bytes;
    size_t row_size = 0;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        row_size = htp_mm_tiled_act_row_size(wtype, ne10);
    } else if (kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM) {
        row_size = hex_round_up(ne10 * 2, 128);
    } else {
        row_size = hex_round_up(ne10 * 4, 128);
    }
    if (row_size == 0) {
        return false;
    }

    size_t eff_row_size = row_size;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        eff_row_size += htp_mm_act_raw_row_size(ne10, raw_elem_size);
    }
    if (gate_elem_size > 0) {
        eff_row_size += hex_round_up((size_t) ne10 * gate_elem_size, 128);
    }

    uint32_t m_chunk = (uint32_t) (avail_act / eff_row_size);
    if (m_chunk > 1) {
        m_chunk &= ~1U;
    }
    if (m_chunk > act_nrows) {
        m_chunk = act_nrows;
    }
    if (m_chunk < 1) {
        return false;
    }

    htp_mm_hvx_vtcm_layout_build_ex(
        &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
        dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
    );

    while (m_chunk > 2 && L.total_bytes > vtcm_budget) {
        m_chunk -= 2;
        htp_mm_hvx_vtcm_layout_build_ex(
            &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
            dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
        );
    }

    if (m_chunk > 1 && L.total_bytes > vtcm_budget) {
        m_chunk = 1;
        htp_mm_hvx_vtcm_layout_build_ex(
            &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
            dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
        );
    }

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = m_chunk;
        return true;
    }

    return false;
}

static inline bool htp_mm_hvx_solve_vtcm_params(
    int kernel_type,
    int wtype,
    uint32_t ne10,
    uint32_t act_nrows,
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    size_t vtcm_budget,
    struct htp_mm_hvx_vtcm_layout * L_out,
    uint32_t * m_chunk_out
) {
    return htp_mm_hvx_solve_vtcm_params_ex(
        kernel_type, wtype, ne10, act_nrows, n_hvx,
        dst_row_size, src0_row_size, act_elem_size, bias_row_size, 0, 0, 0, n_prefetch, vtcm_budget,
        L_out, m_chunk_out
    );
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size_core(
    int kernel_type, int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size,
    size_t res_in_elem_size, size_t res_out_elem_size, bool is_glu, size_t scale_size, size_t norm_size
) {
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_core(&L, kernel_type, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size);
    return L.total_bytes;
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size_ex(
    int kernel_type, int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size,
    size_t res_in_elem_size, size_t res_out_elem_size
) {
    return htp_mm_hmx_get_2d_vtcm_size_core(kernel_type, wtype, k, mc, nc, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, 0, 0);
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size
) {
    return htp_mm_hmx_get_2d_vtcm_size_ex(HTP_MM_KERNEL_HMX_F16_2D, wtype, k, mc, nc, pipeline, act_hvx, aligned_tile_size, bias_size, 0, 0);
}

static inline size_t htp_mm_hmx_get_batched_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, uint32_t group_size, bool pipeline, uint32_t act_hvx, size_t bias_size, size_t res_out_elem_size) {
    (void)pipeline;
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_ex(&L, HTP_MM_KERNEL_HMX_F16_BATCHED, wtype, k, mc, nc, group_size, false, act_hvx, 0, bias_size, 0, res_out_elem_size);
    return L.total_bytes;
}

static inline bool htp_mm_hmx_solve_batched_params(
    int wtype,
    uint32_t k,
    uint32_t ne01_padded,
    uint32_t ne11,
    uint32_t group_size,
    int n_hvx,
    bool pipeline,
    size_t bias_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    size_t best_mblocks = SIZE_MAX;
    int best_act_hvx = 0;
    size_t best_m_chunk = 0;
    size_t best_n_chunk = 0;
    size_t best_vtcm_size = 0;

    int act_hvx = n_hvx;
    while (act_hvx >= 1) {
        size_t group_overhead = htp_mm_hmx_get_batched_overhead() + (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0);
        size_t group_size_per_n, group_size_per_m, group_size_per_mn;
        htp_mm_hmx_get_batched_chunk_costs(k, group_size, &group_size_per_n, &group_size_per_m, &group_size_per_mn);
        group_size_per_mn += res_out_elem_size;

        size_t m_chunk_candidate = 0;
        size_t n_chunk_candidate = 0;
        size_t vtcm_size_candidate = 0;

        if (htp_mm_hmx_compute_chunks(vtcm_budget, group_overhead, group_size_per_n, group_size_per_m, group_size_per_mn, hex_align_up(ne11, 32), ne01_padded, HTP_MM_HMX_TILE_N_ROWS,
                               (size_t) ne01_padded * HTP_MM_HMX_COST_W_DEQUANT, (size_t) ne11 * HTP_MM_HMX_COST_A_CONVERT,
                                &m_chunk_candidate, &n_chunk_candidate, &vtcm_size_candidate) == 0) {
            size_t exact_size = htp_mm_hmx_get_batched_vtcm_size(wtype, k, m_chunk_candidate, n_chunk_candidate, group_size, pipeline, act_hvx, bias_size, res_out_elem_size);
            if (exact_size <= vtcm_budget) {
                size_t mblocks = ((size_t) ne11 + m_chunk_candidate - 1) / m_chunk_candidate;
                if (mblocks < best_mblocks || (mblocks == best_mblocks && act_hvx > best_act_hvx)) {
                    best_mblocks = mblocks;
                    best_act_hvx = act_hvx;
                    best_m_chunk = m_chunk_candidate;
                    best_n_chunk = n_chunk_candidate;
                    best_vtcm_size = exact_size;
                }
            }
        }
        if (act_hvx == 1) {
            act_hvx = 0;
        } else {
            act_hvx /= 2;
        }
    }

    if (best_act_hvx > 0) {
        *m_chunk_out = best_m_chunk;
        *n_chunk_out = best_n_chunk;
        *vtcm_size_out = best_vtcm_size;
        *act_hvx_out = best_act_hvx;
        return true;
    }
    return false;
}

static inline bool htp_mm_hmx_solve_2d_params_core(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t norm_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    bool is_glu,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    const bool   is_w8a8    = htp_mm_kernel_is_hmx_w8a8(kernel_type);
    const size_t m_align    = is_w8a8 ? 64u : HTP_MM_HMX_TILE_N_ROWS;
    const size_t n_total    = hex_align_up((size_t) ne01_padded, HTP_MM_HMX_TILE_N_COLS);
    const size_t m_target   = is_matmul_id ? hex_align_up((size_t) m_id_rows, m_align)
                                           : hex_align_up((size_t) ne11_padded, m_align);
    const size_t m_rows     = (m_for_cost > 0) ? (size_t) m_for_cost : m_target;
    if (m_target == 0 || n_total == 0) {
        return false;
    }

    size_t per_n_approx = 0, per_m_approx = 0, per_mn_approx = 0;
    htp_mm_hmx_get_2d_chunk_costs_ex(kernel_type, wtype, k, pipeline, aligned_tile_size,
                                     &per_n_approx, &per_m_approx, &per_mn_approx);
    if (is_glu) {
        const size_t n_groups = (k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
        per_mn_approx += (pipeline ? 2u : 1u) * (is_w8a8 ? (n_groups * sizeof(uint16_t)) : sizeof(__fp16));
    }
    per_mn_approx += (pipeline ? 2u : 1u) * res_out_elem_size + (pipeline ? 2u * res_in_elem_size : 0u);
    const size_t base_overhead = htp_mm_hmx_get_2d_overhead(wtype, pipeline, is_matmul_id) +
                                 (is_w8a8 ? (HTP_MM_HMX_TILE_SIZE + (pipeline ? 2u : 1u) * 768u) : 0u) +
                                 ((is_glu && is_w8a8) ? ((pipeline ? 4u : 2u) * HTP_MM_HMX_TILE_SIZE) : 0u) +
                                 (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0u) +
                                 (scale_size > 0 ? hex_align_up(scale_size, HTP_MM_HMX_TILE_SIZE) : 0u) +
                                 (norm_size > 0 ? hex_align_up(norm_size, HTP_MM_HMX_TILE_SIZE) : 0u);
    if (vtcm_budget <= base_overhead || per_n_approx == 0 || per_m_approx == 0 || per_mn_approx == 0) {
        return false;
    }
    const size_t usable = vtcm_budget - base_overhead;

    const size_t min_par_nc = (size_t) (n_hvx > 0 ? n_hvx : 1) * HTP_MM_HMX_TILE_N_COLS;
    size_t nc_cap = n_total;
    if (pipeline) {
        if (n_total >= 4u * min_par_nc) {
            nc_cap = hex_align_down(n_total / 4u, HTP_MM_HMX_TILE_N_COLS);
        } else if (n_total >= 2u * min_par_nc) {
            nc_cap = hex_align_down(n_total / 2u, HTP_MM_HMX_TILE_N_COLS);
        }
        if (nc_cap > 512u && min_par_nc <= 512u) {
            nc_cap = 512u;
        }
    }
    const size_t nc_hi = hex_align_down(hex_smin(nc_cap, usable / per_n_approx), HTP_MM_HMX_TILE_N_COLS);
    if (nc_hi < HTP_MM_HMX_TILE_N_COLS) {
        return false;
    }
    // Avoid 1-tile (64B fp16) column chunks when >=2 tiles fit, preventing partial-cacheline RFO stores in O-PROC
    const size_t min_nc_pref = (n_total >= 2u * HTP_MM_HMX_TILE_N_COLS && nc_hi >= 2u * HTP_MM_HMX_TILE_N_COLS)
        ? (2u * HTP_MM_HMX_TILE_N_COLS)
        : HTP_MM_HMX_TILE_N_COLS;

    size_t   best_mblocks   = SIZE_MAX;
    size_t   best_ncost     = SIZE_MAX;
    uint64_t best_ddr_cost  = UINT64_MAX;
    int      best_act_hvx   = 0;
    size_t   best_mc        = 0;
    size_t   best_nc        = 0;
    size_t   best_vtcm_size = 0;

    // Model W8A8 pipelined DDR traffic: weight passes and penalty for short strided output bursts
    const uint64_t w_row_bytes   = (uint64_t) htp_tensor_get_row_size(wtype, k);
    const bool     use_w8a8_cost = is_w8a8 && pipeline && w_row_bytes > 0u;
    const size_t   out_es        = (res_out_elem_size > 0u) ? res_out_elem_size : sizeof(float);
    const size_t   io_es         = out_es + res_in_elem_size;
    const uint64_t w_pass_bytes  = (uint64_t) (is_glu ? 2u : 1u) * (uint64_t) n_total * w_row_bytes;
    const uint64_t dst_row_bytes = (uint64_t) n_total * (uint64_t) io_es;
    const uint64_t burst_cap     = 512u;
    const uint64_t burst_pen_max = 96u * (uint64_t) out_es;

    for (int act_hvx = n_hvx; act_hvx >= 1; act_hvx = (act_hvx == 1) ? 0 : (act_hvx / 2)) {
        const uint32_t layout_act_hvx = (uint32_t) act_hvx;

        for (size_t nc = nc_hi; nc >= HTP_MM_HMX_TILE_N_COLS; nc -= HTP_MM_HMX_TILE_N_COLS) {
            if (nc < min_nc_pref && best_act_hvx > 0) {
                break;
            }
            // Skip odd 32-col chunks (unpaired 64C HMX pass, unaligned NT stores, GLU tail); keep nc=96 only for small non-GLU spans
            if (use_w8a8_cost && (nc & (2u * HTP_MM_HMX_TILE_N_COLS - 1u)) != 0u && nc != n_total &&
                (nc >= 4u * HTP_MM_HMX_TILE_N_COLS || (is_glu && nc >= 2u * HTP_MM_HMX_TILE_N_COLS))) {
                continue;
            }
            size_t n_fixed = 0, ncmn = 0, mc_denom = 0;
            if (hex_mul_overflow(nc, per_n_approx, &n_fixed) || n_fixed >= usable) {
                if (nc == HTP_MM_HMX_TILE_N_COLS) break;
                continue;
            }
            if (hex_mul_overflow(nc, per_mn_approx, &ncmn) ||
                hex_add_overflow(per_m_approx, ncmn, &mc_denom) || mc_denom == 0) {
                if (nc == HTP_MM_HMX_TILE_N_COLS) break;
                continue;
            }

            size_t mc = hex_align_down((usable - n_fixed) / mc_denom, m_align);
            mc = hex_smin(mc, m_target);
            while (mc >= m_align) {
                size_t exact = htp_mm_hmx_get_2d_vtcm_size_core(
                    kernel_type, wtype, k, mc, nc, pipeline, layout_act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size);
                if (exact <= vtcm_budget) {
                    const size_t mblocks = (m_rows + mc - 1u) / mc;
                    size_t mc_tight = (mblocks > 1u)
                        ? hex_smin(mc, hex_align_up((m_rows + mblocks - 1u) / mblocks, m_align))
                        : mc;
                    if (mc_tight != mc) {
                        size_t exact_tight = htp_mm_hmx_get_2d_vtcm_size_core(
                            kernel_type, wtype, k, mc_tight, nc, pipeline, layout_act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size);
                        if (exact_tight <= vtcm_budget) {
                            mc    = mc_tight;
                            exact = exact_tight;
                        }
                    }

                    const size_t nblocks    = (n_total + nc - 1u) / nc;
                    const size_t col_tiles  = nc / HTP_MM_HMX_TILE_N_COLS;
                    const size_t hvx_cnt    = (n_hvx > 0) ? (size_t) n_hvx : 1u;
                    const size_t eff_nc     = (col_tiles >= hvx_cnt)
                        ? (((col_tiles + hvx_cnt - 1u) / hvx_cnt) * hvx_cnt * HTP_MM_HMX_TILE_N_COLS)
                        : nc;
                    const size_t pipe_tail  = pipeline ? ((nblocks == 1u) ? (2u * eff_nc) : eff_nc) : 0u;
                    const size_t ncost      = nblocks * eff_nc + pipe_tail + nblocks * HTP_MM_HMX_TILE_N_COLS;

                    bool     better   = false;
                    uint64_t ddr_cost = 0u;
                    if (use_w8a8_cost) {
                        const uint64_t m_span = (uint64_t) hex_smin(mc, m_rows);
                        const uint64_t span   = m_span * dst_row_bytes;
                        if (nc < 2u * HTP_MM_HMX_TILE_N_COLS ||
                            (nc & (2u * HTP_MM_HMX_TILE_N_COLS - 1u)) == 0u ||
                            nc == n_total || span < (4ull << 20)) {
                            const uint64_t w_bytes = (uint64_t) mblocks * w_pass_bytes;
                            uint64_t       o_bytes = 0u;
                            if (nblocks > 1u) {
                                const uint64_t cbytes = (uint64_t) nc * (uint64_t) out_es;
                                if (cbytes < burst_cap && span > (4ull << 20)) {
                                    const uint64_t row_pen = (burst_pen_max * (burst_cap - cbytes)) / burst_cap;
                                    o_bytes = (uint64_t) m_rows * (uint64_t) nblocks * row_pen;
                                }
                            }
                            ddr_cost = w_bytes + o_bytes;
                            better =
                                (ddr_cost < best_ddr_cost) ||
                                (ddr_cost == best_ddr_cost && ncost < best_ncost) ||
                                (ddr_cost == best_ddr_cost && ncost == best_ncost && act_hvx > best_act_hvx) ||
                                (ddr_cost == best_ddr_cost && ncost == best_ncost && act_hvx == best_act_hvx && nc < best_nc);
                        }
                    } else {
                        better =
                            (mblocks < best_mblocks) ||
                            (mblocks == best_mblocks && ncost < best_ncost) ||
                            (mblocks == best_mblocks && ncost == best_ncost && act_hvx > best_act_hvx) ||
                            (mblocks == best_mblocks && ncost == best_ncost && act_hvx == best_act_hvx && nc < best_nc);
                    }

                    if (better) {
                        best_ddr_cost  = ddr_cost;
                        best_mblocks   = mblocks;
                        best_ncost     = ncost;
                        best_act_hvx   = act_hvx;
                        best_mc        = mc;
                        best_nc        = nc;
                        best_vtcm_size = exact;
                    }
                    break;
                }
                mc -= m_align;
            }

            if ((best_mblocks == 1u && best_nc >= n_total) || nc == HTP_MM_HMX_TILE_N_COLS) break;
        }
        if (best_mblocks == 1u && (best_nc >= n_total || best_nc >= 128u)) break;
    }

    if (best_act_hvx > 0) {
        *m_chunk_out   = best_mc;
        *n_chunk_out   = best_nc;
        *act_hvx_out   = best_act_hvx;
        *vtcm_size_out = best_vtcm_size;
        return true;
    }
    return false;
}

static inline bool htp_mm_hmx_solve_2d_params_ex_scaled(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t norm_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, m_id_rows, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, scale_size, norm_size, res_in_elem_size,
                                           res_out_elem_size, false, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

static inline bool htp_mm_hmx_solve_2d_params_ex(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, m_id_rows, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, 0, 0, res_in_elem_size,
                                           res_out_elem_size, false, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

static inline bool htp_mm_hmx_solve_2d_params_glu(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    uint32_t aligned_tile_size,
    size_t res_out_elem_size,
    size_t scale_size,
    size_t norm_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, 0, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, false, aligned_tile_size, 0, scale_size, norm_size, 0,
                                           res_out_elem_size, true, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

static inline bool htp_mm_hmx_solve_2d_params(
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_ex(HTP_MM_KERNEL_HMX_F16_2D, wtype, k, m_id_rows, ne01_padded, ne11_padded, m_for_cost,
                                         n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, 0, res_out_elem_size, vtcm_budget,
                                         m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

// --- Tiny-K batched MUL_MAT (HVX): dst[q,n] = sum_{k<K} S[k,q] * L[k,n] ---
// S is the short operand (Q <= 4 columns of K values), L the long one (N columns of K values, K contiguous).
// Both are F32 or F16.
// A work unit is one batch x one block of CB columns of L.

#define HTP_MM_SMALLK_MAX_K    8
#define HTP_MM_SMALLK_MAX_Q    4
#define HTP_MM_SMALLK_MAX_CB   512   // columns per unit, multiple of 64
#define HTP_MM_SMALLK_MIN_N    32    // smaller L operands stay on the generic kernels

struct htp_mm_smallk_vtcm_layout {
    size_t x_bytes;     // L tile as read from DDR (K-contiguous columns), per buffer
    size_t s_bytes;     // S slice, per buffer
    size_t bc_bytes;    // S values broadcast to full vectors (Q*K vectors)
    size_t xh_bytes;    // F16 L tile transposed to one row of CB halfwords per k (F16 L only)
    size_t soa_bytes;   // L tile as F32, one row of CB values per k
    size_t acc_bytes;   // F32 results, one row of CB values per q
    size_t h16_bytes;   // F16 copy of the results (F16 dst with interleaved output only)
    size_t out_bytes;   // output tile, per buffer (sized for F32 so the layout does not depend on the dst type)

    size_t off_x;
    size_t off_s;
    size_t off_bc;
    size_t off_xh;
    size_t off_soa;
    size_t off_acc;
    size_t off_h16;
    size_t off_out;
    size_t total;
};

// Per-thread buffers are stored as arrays over threads: all sources first, then scratch, then destinations.
static inline void htp_mm_smallk_vtcm_layout_build(
    struct htp_mm_smallk_vtcm_layout * L,
    uint32_t K,
    uint32_t Q,
    uint32_t CB,
    uint32_t n_hvx
) {
    L->x_bytes   = hex_align_up((size_t) CB * K * sizeof(float), 128);
    L->s_bytes   = 128;
    L->bc_bytes  = (size_t) Q * K * 128;
    L->xh_bytes  = (size_t) K * CB * 2;
    L->soa_bytes = (size_t) K * CB * sizeof(float);
    L->acc_bytes = (size_t) Q * CB * sizeof(float);
    L->h16_bytes = (size_t) Q * CB * 2;
    L->out_bytes = (size_t) Q * CB * sizeof(float);

    size_t off = 0;
    L->off_x   = off; off += (size_t) n_hvx * 2 * L->x_bytes;
    L->off_s   = off; off += (size_t) n_hvx * 2 * L->s_bytes;
    L->off_bc  = off; off += (size_t) n_hvx * L->bc_bytes;
    L->off_xh  = off; off += (size_t) n_hvx * L->xh_bytes;
    L->off_soa = off; off += (size_t) n_hvx * L->soa_bytes;
    L->off_acc = off; off += (size_t) n_hvx * L->acc_bytes;
    L->off_h16 = off; off += (size_t) n_hvx * L->h16_bytes;
    L->off_out = off; off += (size_t) n_hvx * 2 * L->out_bytes;
    L->total   = off;
}

// Pick the largest block of columns that fits the VTCM budget and still gives every thread at least two units.
static inline bool htp_mm_smallk_solve(
    uint32_t K,
    uint32_t Q,
    uint32_t N,
    uint32_t n_batch,
    uint32_t n_hvx,
    size_t   vtcm_budget,
    struct htp_mm_smallk_vtcm_layout * L_out,
    uint32_t * cb_out
) {
    const uint32_t n_round = ((N + 63) / 64) * 64;
    const uint32_t cb_cap  = n_round < HTP_MM_SMALLK_MAX_CB ? n_round : HTP_MM_SMALLK_MAX_CB;

    uint32_t best = 0;
    for (uint32_t cb = cb_cap; cb >= 64; cb -= 64) {
        struct htp_mm_smallk_vtcm_layout L;
        htp_mm_smallk_vtcm_layout_build(&L, K, Q, cb, n_hvx);
        if (L.total > vtcm_budget) {
            continue;
        }
        best = cb;
        const uint32_t ncb = (N + cb - 1) / cb;
        if ((uint64_t) n_batch * ncb >= 2ull * n_hvx) {
            break;
        }
    }
    if (best == 0) {
        return false;
    }

    htp_mm_smallk_vtcm_layout_build(L_out, K, Q, best, n_hvx);
    *cb_out = best;
    return true;
}

#ifdef __cplusplus
}
#endif

#endif // HTP_MATMUL_OPS_H
