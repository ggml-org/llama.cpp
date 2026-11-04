#ifndef HTP_UNARY_OPS_H
#define HTP_UNARY_OPS_H

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-vtcm.h"

enum htp_unary_flags {
    HTP_UNARY_FLAG_BCAST_SRC1     = (1u << 0),
    HTP_UNARY_FLAG_SRC0_CONTIG    = (1u << 1),
    HTP_UNARY_FLAG_SRC1_CONTIG    = (1u << 2),
    HTP_UNARY_FLAG_SRC0_SLICE_DMA = (1u << 3),
    HTP_UNARY_FLAG_SCALE_BIAS     = (1u << 4),
    HTP_UNARY_FLAG_SRC2_CONTIG    = (1u << 5),
    HTP_UNARY_FLAG_SRC2_SLICE_DMA = (1u << 6),
};

// Op-specific struct for precomputed unary params
struct htp_unary_kernel_params {
    uint32_t  n_hvx;
    uint32_t  col_tile;
    uint32_t  block;
    uint32_t  flags;              // bitmask of enum htp_unary_flags

    uint32_t  vtcm_size;
    uint32_t  tiles_per_row;
    uint32_t  glu_op;             // HTP_OP_GLU_* for HTP_OP_RMS_NORM_MUL_GLU (0 if none)

    float     in_scale;
    float     in_bias;
    float     out_scale;
    float     out_bias;

    // Fastdiv helpers
    struct fastdiv_values div_ne01;
    struct fastdiv_values div_ne02;
    struct fastdiv_values div_ne012;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_unary_kernel_params) <= 128, "htp_unary_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_unary_kernel_params) <= 128, "htp_unary_kernel_params is too large for kernel_params blob");
#endif

static inline bool htp_op_is_unary(uint32_t opcode) {
    switch (opcode) {
        case HTP_OP_CLAMP:
        case HTP_OP_LEAKY_RELU:
        case HTP_OP_NORM:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_RMS_NORM_MUL_GLU:
        case HTP_OP_SCALE:
        case HTP_OP_SQR:
        case HTP_OP_SQRT:
        case HTP_OP_UNARY_NEG:
        case HTP_OP_UNARY_EXP:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_GELU:
        case HTP_OP_UNARY_GELU_QUICK:
        case HTP_OP_UNARY_GELU_ERF:
        case HTP_OP_UNARY_SOFTPLUS:
        case HTP_OP_UNARY_TANH:
        case HTP_OP_UNARY_ABS:
        case HTP_OP_UNARY_LOG:
        case HTP_OP_UNARY_RELU:
        case HTP_OP_UNARY_STEP:
        case HTP_OP_UNARY_CEIL:
        case HTP_OP_UNARY_SGN:
        case HTP_OP_UNARY_SIN:
        case HTP_OP_UNARY_COS:
        case HTP_OP_L2_NORM:
        case HTP_OP_TRI:
        case HTP_OP_HADAMARD:
            return true;
        default:
            return false;
    }
}

static inline bool htp_unary_is_elementwise(uint32_t opcode) {
    if (!htp_op_is_unary(opcode)) {
        return false;
    }
    switch (opcode) {
        case HTP_OP_NORM:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_RMS_NORM_MUL_GLU:
        case HTP_OP_L2_NORM:
        case HTP_OP_HADAMARD:
        case HTP_OP_TRI:
            return false;
        default:
            return true;
    }
}

struct htp_unary_vtcm_layout {
    size_t total_bytes;
    size_t off_src0;
    size_t off_src1;
    size_t off_src2;
    size_t off_dst;

    size_t src0_row_size_aligned;
    size_t src1_row_size_aligned;
    size_t src2_row_size_aligned;
    size_t dst_row_size_aligned;

    size_t src0_bytes;
    size_t src1_bytes;
    size_t src2_bytes;
    size_t dst_bytes;
};

static inline void htp_unary_vtcm_layout_build(
    struct htp_unary_vtcm_layout * L,
    uint32_t op,
    size_t src0_data_row_size,
    size_t dst_data_row_size,
    size_t src1_data_row_size,
    size_t src2_data_row_size,
    size_t src0_elem_size,
    size_t dst_elem_size,
    size_t src1_elem_size,
    size_t src2_elem_size,
    uint32_t col_tile,
    uint32_t block,
    bool broadcast_src1,
    uint32_t src1_nrows,
    uint32_t n_hvx
) {
    const bool has_src1_mul = (op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU);
    const bool has_src2     = (op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU);

    L->src0_row_size_aligned = hex_round_up(src0_data_row_size, 128);
    L->dst_row_size_aligned  = hex_round_up(dst_data_row_size,  128);
    L->src1_row_size_aligned = has_src1_mul ? hex_round_up(src1_data_row_size, 128) : 0;
    L->src2_row_size_aligned = has_src2 ? hex_round_up(src2_data_row_size, 128) : 0;

    if (col_tile > 0) {
        L->src0_bytes = (size_t) col_tile * src0_elem_size * 2;
        L->dst_bytes  = (size_t) col_tile * dst_elem_size  * 2;
        L->src1_bytes = has_src1_mul ? ((size_t) col_tile * src1_elem_size * 2) : 0;
        L->src2_bytes = has_src2 ? ((size_t) col_tile * src2_elem_size * 2) : 0;
    } else {
        L->src0_bytes = L->src0_row_size_aligned * block * 2;
        L->src2_bytes = has_src2 ? (L->src2_row_size_aligned * block * 2) : 0;
        L->dst_bytes  = L->dst_row_size_aligned  * block * 2;
        if (has_src1_mul) {
            L->src1_bytes = broadcast_src1 ? (L->src1_row_size_aligned * src1_nrows) : (L->src1_row_size_aligned * block * 2);
        } else {
            L->src1_bytes = 0;
        }
    }

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes * n_hvx);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_src1, L->src1_bytes * n_hvx, L->src1_bytes > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_src2, L->src2_bytes * n_hvx, L->src2_bytes > 0);
    VTCM_LAYOUT_ALLOC(off, off_dst,  L->dst_bytes * n_hvx);
    L->total_bytes = off;
}

static inline void htp_unary_solve_layout(
    struct htp_unary_vtcm_layout * L,
    uint32_t op,
    uint32_t ne00,
    uint32_t ne10,
    uint32_t ne11,
    uint32_t max_block,
    bool broadcast_src1,
    uint32_t src1_nrows,
    uint32_t n_hvx,
    size_t vtcm_size,
    size_t src0_elem_size,
    size_t dst_elem_size,
    size_t src1_elem_size,
    size_t src2_elem_size,
    uint32_t * out_col_tile,
    uint32_t * out_vtcm_row_per_hvx
) {
    const bool has_src1_mul = (op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU);
    const bool has_src2     = (op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU);

    const size_t eff_dst_elem_size  = (op == HTP_OP_HADAMARD) ? sizeof(float) : dst_elem_size;
    const size_t src0_data_row_size = ne00 * src0_elem_size;
    const size_t dst_data_row_size  = ne10 * eff_dst_elem_size;
    const size_t src1_data_row_size = has_src1_mul ? (ne11 * src1_elem_size) : 0;
    const size_t src2_data_row_size = has_src2 ? (ne00 * src2_elem_size) : 0;

    const size_t src0_row_size_aligned = hex_round_up(src0_data_row_size, 128);
    const size_t dst_row_size_aligned  = hex_round_up(dst_data_row_size,  128);
    const size_t src1_row_size_aligned = has_src1_mul ? hex_round_up(src1_data_row_size, 128) : 0;
    const size_t src2_row_size_aligned = has_src2 ? hex_round_up(src2_data_row_size, 128) : 0;

    size_t vtcm_size_per_row = 0;
    size_t vtcm_row_per_hvx = 0;

    if (has_src2) {
        size_t src1_vtcm_total = n_hvx * src1_row_size_aligned * src1_nrows;
        size_t available_vtcm  = (vtcm_size > src1_vtcm_total) ? (vtcm_size - src1_vtcm_total) : 0;
        vtcm_size_per_row      = 2 * (src0_row_size_aligned + src2_row_size_aligned + dst_row_size_aligned);
        vtcm_row_per_hvx       = available_vtcm / (n_hvx * vtcm_size_per_row);
    } else if (op == HTP_OP_RMS_NORM_MUL) {
        if (broadcast_src1) {
            size_t available_vtcm = vtcm_size;
            size_t src1_vtcm_total = n_hvx * src1_row_size_aligned * src1_nrows;
            if (available_vtcm > src1_vtcm_total) {
                available_vtcm -= src1_vtcm_total;
            } else {
                available_vtcm = 0;
            }
            vtcm_size_per_row = 2 * (src0_row_size_aligned + dst_row_size_aligned);
            vtcm_row_per_hvx = available_vtcm / (n_hvx * vtcm_size_per_row);
        } else {
            vtcm_size_per_row = 2 * (src0_row_size_aligned + dst_row_size_aligned + src1_row_size_aligned);
            vtcm_row_per_hvx = vtcm_size / (n_hvx * vtcm_size_per_row);
        }
    } else {
        vtcm_size_per_row   = 2 * (src0_row_size_aligned + dst_row_size_aligned);
        vtcm_row_per_hvx    = vtcm_size / (n_hvx * vtcm_size_per_row);
    }

    if (max_block > 0 && vtcm_row_per_hvx > max_block) {
        vtcm_row_per_hvx = max_block;
    }

    const bool is_rms_norm  = (op == HTP_OP_RMS_NORM || op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU);
    const bool is_reduction = (op == HTP_OP_NORM || is_rms_norm || op == HTP_OP_L2_NORM || op == HTP_OP_HADAMARD);
    uint32_t col_tile = 0;

    if (vtcm_row_per_hvx == 0 && (!is_reduction || is_rms_norm)) {
        const size_t per_hvx_budget = vtcm_size / n_hvx;
        const size_t tile_elem_bytes = 2 * (src0_elem_size + eff_dst_elem_size +
                                            (has_src1_mul ? src1_elem_size : 0) +
                                            (has_src2 ? src2_elem_size : 0));
        col_tile = (uint32_t) hex_align_down(per_hvx_budget / tile_elem_bytes, 64);
    }

    const uint32_t block = col_tile ? 0 : (uint32_t) vtcm_row_per_hvx;
    htp_unary_vtcm_layout_build(L, op, src0_data_row_size, dst_data_row_size, src1_data_row_size, src2_data_row_size,
                                src0_elem_size, eff_dst_elem_size, src1_elem_size, src2_elem_size,
                                col_tile, block, broadcast_src1, src1_nrows, n_hvx);

    *out_col_tile = col_tile;
    *out_vtcm_row_per_hvx = (uint32_t) vtcm_row_per_hvx;
}

#endif /* HTP_UNARY_OPS_H */
