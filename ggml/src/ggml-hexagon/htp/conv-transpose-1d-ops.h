#ifndef HTP_CONV_TRANSPOSE_1D_OPS_H
#define HTP_CONV_TRANSPOSE_1D_OPS_H

#include "hex-common.h"
#include "htp-vtcm.h"
#include <stdint.h>

struct htp_conv_transpose_1d_vtcm_layout {
    size_t total_bytes;
    size_t off_x;
    size_t off_w;
    size_t off_acc;
    size_t off_out;
    size_t off_tail;

    size_t x_row_bytes;
    size_t w_row_bytes;
    size_t x_buf_bytes;
    size_t w_buf_bytes;
    size_t acc_oc_bytes;
    size_t acc_bytes;
    size_t out_bytes;
    size_t tail_oc_bytes;
    size_t tail_bytes;

    size_t x_per_hvx;
    size_t w_per_hvx;
    size_t acc_per_hvx;
    size_t out_per_hvx;
    size_t tail_per_hvx;
};

static inline bool htp_conv_transpose_1d_vtcm_layout_build(
    struct htp_conv_transpose_1d_vtcm_layout * L,
    uint32_t K,
    uint32_t s0,
    uint32_t t_tile,
    uint32_t ic_blk,
    uint32_t oc_blk,
    uint32_t w_elem_size,
    uint32_t n_hvx,
    size_t   vtcm_budget
) {
    if (K == 0 || s0 == 0 || t_tile == 0 || ic_blk == 0 || oc_blk == 0 || w_elem_size == 0 || n_hvx == 0) {
        return false;
    }

    const uint64_t budget     = (uint64_t) vtcm_budget;
    const uint64_t max_floats = budget / sizeof(float);
    if (budget == 0 || t_tile > max_floats || K > max_floats) {
        return false;
    }
    if ((uint64_t) (t_tile - 1) > (max_floats - K) / s0) {
        return false;
    }
    if (w_elem_size > budget || K > budget / w_elem_size || oc_blk > budget / ((uint64_t) K * w_elem_size)) {
        return false;
    }

    const uint64_t overlap       = (K > s0) ? (uint64_t) (K - s0) : 0;
    const uint64_t out_len       = (uint64_t) (t_tile - 1) * s0 + K;
    const uint64_t x_row_bytes   = hex_round_up((uint64_t) t_tile * sizeof(float), 128);
    const uint64_t w_row_bytes   = hex_round_up((uint64_t) oc_blk * K * w_elem_size, 128);
    const uint64_t out_bytes     = hex_round_up(out_len * sizeof(float), 128);
    const uint64_t tail_oc_bytes = hex_round_up((overlap > 0 ? overlap : 1) * sizeof(float), 128);

    if (x_row_bytes > budget / ic_blk || w_row_bytes > budget / ic_blk ||
        x_row_bytes > budget / K || tail_oc_bytes > budget / oc_blk) {
        return false;
    }

    const uint64_t x_buf_bytes  = (uint64_t) ic_blk * x_row_bytes;
    const uint64_t w_buf_bytes  = (uint64_t) ic_blk * w_row_bytes;
    const uint64_t acc_oc_bytes = (uint64_t) K * x_row_bytes;
    if (acc_oc_bytes > budget / oc_blk) {
        return false;
    }
    const uint64_t acc_bytes  = (uint64_t) oc_blk * acc_oc_bytes;
    const uint64_t tail_bytes = (uint64_t) oc_blk * tail_oc_bytes;

    if (x_buf_bytes > budget / 2 || w_buf_bytes > budget / 2) {
        return false;
    }
    const uint64_t x_per_hvx    = 2 * x_buf_bytes;
    const uint64_t w_per_hvx    = 2 * w_buf_bytes;
    const uint64_t acc_per_hvx  = acc_bytes;
    const uint64_t out_per_hvx  = out_bytes;
    const uint64_t tail_per_hvx = tail_bytes;

    const uint64_t sum_per_hvx = x_per_hvx + w_per_hvx + acc_per_hvx + out_per_hvx + tail_per_hvx;
    if (sum_per_hvx > budget || sum_per_hvx > budget / n_hvx) {
        return false;
    }

    const uint64_t off_x    = 0;
    const uint64_t off_w    = off_x    + hex_round_up(x_per_hvx    * n_hvx, 128);
    const uint64_t off_acc  = off_w    + hex_round_up(w_per_hvx    * n_hvx, 128);
    const uint64_t off_out  = off_acc  + hex_round_up(acc_per_hvx  * n_hvx, 128);
    const uint64_t off_tail = off_out  + hex_round_up(out_per_hvx  * n_hvx, 128);
    const uint64_t total    = off_tail + hex_round_up(tail_per_hvx * n_hvx, 128);

    if (total > budget || total > UINT32_MAX) {
        return false;
    }

    L->x_row_bytes   = (size_t) x_row_bytes;
    L->w_row_bytes   = (size_t) w_row_bytes;
    L->x_buf_bytes   = (size_t) x_buf_bytes;
    L->w_buf_bytes   = (size_t) w_buf_bytes;
    L->acc_oc_bytes  = (size_t) acc_oc_bytes;
    L->acc_bytes     = (size_t) acc_bytes;
    L->out_bytes     = (size_t) out_bytes;
    L->tail_oc_bytes = (size_t) tail_oc_bytes;
    L->tail_bytes    = (size_t) tail_bytes;

    L->x_per_hvx     = (size_t) x_per_hvx;
    L->w_per_hvx     = (size_t) w_per_hvx;
    L->acc_per_hvx   = (size_t) acc_per_hvx;
    L->out_per_hvx   = (size_t) out_per_hvx;
    L->tail_per_hvx  = (size_t) tail_per_hvx;

    L->off_x         = (size_t) off_x;
    L->off_w         = (size_t) off_w;
    L->off_acc       = (size_t) off_acc;
    L->off_out       = (size_t) off_out;
    L->off_tail      = (size_t) off_tail;
    L->total_bytes   = (size_t) total;
    return true;
}

struct htp_conv_transpose_1d_kernel_params {
    uint32_t n_hvx;
    uint32_t t_tile;
    uint32_t ic_blk;
    uint32_t oc_blk;
    uint32_t w_elem_size;
    uint32_t vtcm_size;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_conv_transpose_1d_kernel_params) <= 128,
              "htp_conv_transpose_1d_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_conv_transpose_1d_kernel_params) <= 128,
               "htp_conv_transpose_1d_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_CONV_TRANSPOSE_1D_OPS_H
