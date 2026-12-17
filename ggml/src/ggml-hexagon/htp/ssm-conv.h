#ifndef HTP_SSM_CONV_H
#define HTP_SSM_CONV_H

#include <stdint.h>

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-vtcm.h"

enum htp_ssm_conv_flags {
    HTP_SSM_CONV_FLAG_SILU          = (1u << 0),
    HTP_SSM_CONV_FLAG_TOKEN_MAJOR   = (1u << 1),
    HTP_SSM_CONV_FLAG_L2_NORM       = (1u << 2),
    HTP_SSM_CONV_FLAG_HAS_DST_STATE = (1u << 3),
};

struct htp_ssm_conv_kernel_params {
    uint32_t n_hvx;
    uint32_t d_conv;
    uint32_t d_inner;
    uint32_t n_t;
    uint32_t n_s;
    uint32_t d_inner_tile;

    uint32_t vtcm_size;
    uint32_t flags;              // bitmask of enum htp_ssm_conv_flags
    uint32_t n_t_tile;
    uint32_t n_t_blocks;

    struct fastdiv_values div_d_inner_tile;

    float l2_rms_eps;
    float l2_q_scale;
    float l2_k_scale;
};

struct htp_ssm_conv_vtcm_layout {
    size_t total_bytes;
    size_t off_src0;
    size_t off_src1;
    size_t off_dst;
    size_t src0_bytes_per_hvx;
    size_t src1_bytes_per_hvx;
    size_t dst_bytes_per_hvx;
    size_t src0_bytes;
    size_t src1_bytes;
    size_t dst_bytes;
};

static inline size_t htp_ssm_conv_raw_stride_bytes(uint32_t ncs, size_t src0_elem_size) {
    if (src0_elem_size == 2) {
        return (size_t) hex_round_up(ncs, 2) * 2 + sizeof(float);
    }
    return (size_t) ncs * sizeof(float) + sizeof(float);
}

static inline void htp_ssm_conv_vtcm_layout_build(
    struct htp_ssm_conv_vtcm_layout * L,
    uint32_t d_inner_per_hvx,
    uint32_t d_conv,
    uint32_t n_t,
    uint32_t d_inner_tile,
    uint32_t n_hvx,
    size_t   src0_elem_size
) {
    const size_t src1_raw_bytes = hex_round_up((size_t) d_inner_per_hvx * d_conv * sizeof(float), 128) + 128;
    const size_t src1_T_bytes   = hex_round_up((size_t) d_conv * d_inner_per_hvx * sizeof(float), 128);

    L->src1_bytes_per_hvx = src1_raw_bytes + src1_T_bytes;

    if (n_t == 1) {
        const size_t raw_stride_bytes    = (src0_elem_size == 2) ? ((size_t) hex_round_up(d_conv, 2) * 2) : ((size_t) d_conv * sizeof(float));
        const size_t src0_tile_raw_bytes = hex_round_up((size_t) d_inner_tile * raw_stride_bytes, 128);
        const size_t src0_T_bytes        = hex_round_up((size_t) d_conv * d_inner_tile * sizeof(float), 128);
        L->src0_bytes_per_hvx            = 2 * src0_tile_raw_bytes + src0_T_bytes;
        L->dst_bytes_per_hvx             = 2 * hex_round_up((size_t) d_inner_tile * sizeof(float), 128);
    } else {
        const uint32_t ncs              = d_conv - 1 + n_t;
        const size_t   raw_stride_bytes = htp_ssm_conv_raw_stride_bytes(ncs, src0_elem_size);
        const size_t   src0_block_T     = hex_round_up((size_t) ncs * 32 * sizeof(float), 128);
        const size_t   src0_tile_raw    = hex_round_up((size_t) d_inner_tile * raw_stride_bytes, 128);
        L->src0_bytes_per_hvx           = 2 * src0_tile_raw + src0_block_T;
        L->dst_bytes_per_hvx            = 2 * hex_round_up((size_t) d_inner_tile * n_t * sizeof(float), 128);
    }

    L->src0_bytes = L->src0_bytes_per_hvx * n_hvx;
    L->src1_bytes = L->src1_bytes_per_hvx * n_hvx;
    L->dst_bytes  = L->dst_bytes_per_hvx * n_hvx;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes);
    VTCM_LAYOUT_ALLOC(off, off_src1, L->src1_bytes);
    VTCM_LAYOUT_ALLOC(off, off_dst,  L->dst_bytes);
    L->total_bytes = off;
}

static inline void htp_ssm_conv_token_vtcm_layout_build(
    struct htp_ssm_conv_vtcm_layout * L,
    uint32_t d_inner_per_hvx,
    uint32_t d_conv,
    uint32_t n_t_tile,
    uint32_t d_inner_tile,
    uint32_t n_hvx,
    size_t   x_elem_size,
    size_t   dst_elem_size
) {
    const uint32_t w_stride     = hex_round_up(d_inner_per_hvx, 64);
    const uint32_t c_stride     = hex_round_up(d_inner_tile, 64);
    const size_t   src1_raw     = hex_round_up((size_t) w_stride * d_conv * sizeof(float), 128) + 128;
    const size_t   src1_T       = hex_round_up((size_t) d_conv * w_stride * sizeof(float), 128);
    const size_t   x_row_stride = hex_round_up((size_t) c_stride * x_elem_size, 128);
    const size_t   x_tile_bytes = hex_round_up((size_t) n_t_tile * x_row_stride, 128);
    const size_t   state_raw    = hex_round_up((size_t) c_stride * (d_conv - 1) * sizeof(float), 128) + 128;
    const size_t   hist_bytes   = hex_round_up((size_t) (d_conv - 1) * c_stride * sizeof(float), 128);
    const size_t   d_row_stride = hex_round_up((size_t) c_stride * dst_elem_size, 128);
    const size_t   d_tile_bytes = hex_round_up((size_t) n_t_tile * d_row_stride, 128);
    const size_t   strip_bytes  = hex_round_up((size_t) n_t_tile * 64 * sizeof(float), 128);

    L->src1_bytes_per_hvx = (src1_raw + src1_T) | 128;
    L->src0_bytes_per_hvx = (2 * x_tile_bytes + state_raw + hist_bytes) | 128;
    L->dst_bytes_per_hvx  = (2 * d_tile_bytes + strip_bytes) | 128;

    L->src0_bytes = L->src0_bytes_per_hvx * n_hvx;
    L->src1_bytes = L->src1_bytes_per_hvx * n_hvx;
    L->dst_bytes  = L->dst_bytes_per_hvx * n_hvx;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src0, L->src0_bytes);
    VTCM_LAYOUT_ALLOC(off, off_src1, L->src1_bytes);
    VTCM_LAYOUT_ALLOC(off, off_dst,  L->dst_bytes);
    L->total_bytes = off;
}

#if defined(__cplusplus)
static_assert(sizeof(struct htp_ssm_conv_kernel_params) <= 128, "htp_ssm_conv_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_ssm_conv_kernel_params) <= 128, "htp_ssm_conv_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_SSM_CONV_H
