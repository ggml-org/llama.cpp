#ifndef HTP_SOFTMAX_OPS_H
#define HTP_SOFTMAX_OPS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <math.h>
#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-vtcm.h"

enum htp_softmax_kernel_type {
    HTP_SOFTMAX_KERNEL_NOMASK = 0,
    HTP_SOFTMAX_KERNEL_MASK_F32,
    HTP_SOFTMAX_KERNEL_MASK_F16,
    HTP_SOFTMAX_KERNEL_SRC16_NOMASK,
    HTP_SOFTMAX_KERNEL_SRC16_MASK_F32,
    HTP_SOFTMAX_KERNEL_SRC16_MASK_F16,
    HTP_SOFTMAX_KERNEL_COUNT,
};

enum htp_softmax_flags {
    HTP_SOFTMAX_FLAG_SRC0_F16 = (1u << 0),
    HTP_SOFTMAX_FLAG_DST_F16  = (1u << 1),
    HTP_SOFTMAX_FLAG_USE_SRC1 = (1u << 2),
    HTP_SOFTMAX_FLAG_SRC1_F16 = (1u << 3),
    HTP_SOFTMAX_FLAG_USE_SRC2 = (1u << 4),
};

struct htp_softmax_kernel_params {
    uint8_t  kernel_type;
    uint8_t  flags;              // bitmask of enum htp_softmax_flags
    uint32_t n_hvx;
    uint32_t vtcm_size;

    uint32_t n_head;
    uint32_t n_head_log2;

    float    scale;
    float    max_bias;
    float    m0;
    float    m1;

    struct fastdiv_values div_ne01;
    struct fastdiv_values div_ne02;
    struct fastdiv_values div_ne12;
    struct fastdiv_values div_ne13;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_softmax_kernel_params) <= 128, "htp_softmax_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_softmax_kernel_params) <= 128, "htp_softmax_kernel_params is too large for kernel_params blob");
#endif

struct htp_softmax_vtcm_layout {
    size_t total_bytes;
    size_t off_src0;
    size_t off_dst;
    size_t off_src1;
    size_t off_work;
    size_t off_src2;

    size_t src0_bytes_per_hvx;
    size_t dst_bytes_per_hvx;
    size_t src1_bytes_per_hvx;
    size_t work_bytes_per_hvx;
    size_t src2_bytes;

    size_t src0_spad_half_size;
    size_t dst_spad_half_size;
    size_t src1_spad_half_size;
};

static inline void htp_softmax_vtcm_layout_build(
    struct htp_softmax_vtcm_layout * L,
    uint32_t ne00,
    uint32_t ne10,
    uint32_t n_head,
    bool src0_f16,
    bool dst_f16,
    bool use_src1,
    bool use_f16,
    bool use_src2,
    uint32_t n_hvx
) {
    size_t src0_row_size = ne00 * (src0_f16 ? 2 : 4);
    size_t dst_row_size  = ne00 * (dst_f16  ? 2 : 4);
    size_t src1_row_size = use_src1 ? (ne10 * (use_f16 ? 2 : 4)) : 0;
    size_t work_row_size = dst_f16 ? (ne00 * sizeof(float)) : 0;

    size_t src0_row_size_aligned = hex_round_up(src0_row_size, 128);
    size_t dst_row_size_aligned  = hex_round_up(dst_row_size,  128);
    size_t src1_row_size_aligned = use_src1 ? hex_round_up(src1_row_size, 128) : 0;
    size_t work_row_size_aligned = dst_f16  ? hex_round_up(work_row_size, 128) : 0;

    L->src0_spad_half_size = src0_row_size_aligned;
    L->dst_spad_half_size  = dst_row_size_aligned;
    L->src1_spad_half_size = src1_row_size_aligned;

    // Double buffering: 2 half-buffers per thread
    L->src0_bytes_per_hvx = src0_row_size_aligned * 2;
    L->dst_bytes_per_hvx  = dst_row_size_aligned  * 2;
    L->src1_bytes_per_hvx = src1_row_size_aligned * 2;
    L->work_bytes_per_hvx = work_row_size_aligned;
    L->src2_bytes         = use_src2 ? hex_round_up(n_head * sizeof(float), 128) : 0;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_dst,  L->dst_bytes_per_hvx  * n_hvx);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_src1, L->src1_bytes_per_hvx * n_hvx, use_src1);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_work, L->work_bytes_per_hvx * n_hvx, dst_f16);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_src2, L->src2_bytes, use_src2);

    L->total_bytes = off;
}

#endif // HTP_SOFTMAX_OPS_H
