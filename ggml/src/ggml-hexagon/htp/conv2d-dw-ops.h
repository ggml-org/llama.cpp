#ifndef HTP_CONV2D_DW_OPS_H
#define HTP_CONV2D_DW_OPS_H

#include <stddef.h>
#include <stdint.h>

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-vtcm.h"

enum htp_conv2d_dw_kernel_type {
    HTP_CONV2D_DW_KERNEL_UNSUPPORTED = 0,
    HTP_CONV2D_DW_KERNEL_CWHN,             // CWHN channel-contiguous layout
    HTP_CONV2D_DW_KERNEL_WHCN_S1,          // WHCN general stride-1
    HTP_CONV2D_DW_KERNEL_WHCN_S2,          // WHCN general stride-2
    HTP_CONV2D_DW_KERNEL_WHCN_S1_K3X3,     // WHCN aligned w%32==0, 3x3 s=1 p=1 d=1
    HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3_W32, // WHCN w=32->ow=16, 3x3 s=2 p=1 d=1 (2 rows per vector)
    HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3_W64, // WHCN w=64->ow=32, 3x3 s=2 p=1 d=1 (1 vector rolling kh)
    HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3,     // WHCN aligned w%32==0 (w>=96), 3x3 s=2 p=1 d=1
    HTP_CONV2D_DW_KERNEL_WHCN_5X5_DMA,     // WHCN 5x5 s=1 p=2 d=1, DMA row halo
    HTP_CONV2D_DW_KERNEL_COUNT,
};

enum htp_conv2d_dw_flags {
    HTP_CONV2D_DW_FLAG_CWHN = (1u << 0),
    HTP_CONV2D_DW_FLAG_F16  = (1u << 1),
};

// WHCN_5X5_DMA VTCM layout shared by host and NPU: per-thread weight area (2 f16 slots + 25 f32 splats, rounded
// up) and the source slot tail for the valign over-read past the last row.
#define HTP_CONV2D_DW5_W_BYTES   (32 * 128)
#define HTP_CONV2D_DW5_SRC_TAIL  (3 * 128)

struct htp_conv2d_dw_kernel_params {
    uint8_t  kernel_type;
    uint8_t  flags;              // bitmask of enum htp_conv2d_dw_flags
    uint8_t  n_hvx;

    uint32_t total_tasks;
    uint32_t vtcm_size;
    uint32_t w;
    uint32_t h;
    uint32_t c;
    uint32_t kw;
    uint32_t kh;
    uint32_t ow;
    uint32_t oh;
    int32_t  s0;
    int32_t  s1;
    int32_t  p0;
    int32_t  p1;
    int32_t  d0;
    int32_t  d1;
    uint32_t oh_chunk;
    uint32_t n_chunks;
    uint32_t row_src_bytes;
    uint32_t row_dst_bytes;
    uint32_t pad_top_stride;
    struct fastdiv_values div_c;
    struct fastdiv_values div_n_chunks;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_conv2d_dw_kernel_params) <= 128, "htp_conv2d_dw_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_conv2d_dw_kernel_params) <= 128, "htp_conv2d_dw_kernel_params is too large for kernel_params blob");
#endif

struct htp_conv2d_dw_vtcm_layout {
    size_t   total_bytes;
    size_t   off_w;
    size_t   off_src;
    size_t   off_dst;
    size_t   src_spad_half_size;
    size_t   dst_spad_half_size;
    size_t   src_bytes_per_hvx;
    size_t   dst_bytes_per_hvx;
};

static inline void htp_conv2d_dw_vtcm_layout_build(
    struct htp_conv2d_dw_vtcm_layout * L,
    uint32_t w,
    uint32_t h,
    uint32_t c,
    uint32_t kh,
    uint32_t ow,
    uint32_t oh_chunk,
    int32_t  s1,
    int32_t  d1,
    bool     cwhn,
    bool     has_pad_rows,
    uint32_t w_size,
    uint32_t n_hvx
) {
    const uint32_t pad_rows      = has_pad_rows ? 4 : 0;
    const uint32_t row_src_f32   = (cwhn ? w * c : w) * (uint32_t) sizeof(float);
    const uint32_t row_dst_f32   = (cwhn ? ow * c : ow) * (uint32_t) sizeof(float);
    const uint32_t max_ih_chunk  = MIN(h, (oh_chunk - 1) * (uint32_t) s1 + (kh - 1) * (uint32_t) d1 + 1);
    const uint32_t max_src_bytes = (max_ih_chunk + pad_rows) * row_src_f32 + 128;
    const uint32_t max_dst_bytes = oh_chunk * row_dst_f32 + 128;

    L->src_spad_half_size = hex_round_up(max_src_bytes + 256, 128);
    L->dst_spad_half_size = hex_round_up(max_dst_bytes + 128, 128);
    L->src_bytes_per_hvx  = 2 * L->src_spad_half_size;
    L->dst_bytes_per_hvx  = 2 * L->dst_spad_half_size;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_w,   hex_round_up(w_size, 128));
    VTCM_LAYOUT_ALLOC(off, off_src, L->src_bytes_per_hvx * n_hvx);
    VTCM_LAYOUT_ALLOC(off, off_dst, L->dst_bytes_per_hvx * n_hvx);
    L->total_bytes = off;
}

struct htp_conv2d_dw5_vtcm_layout {
    size_t total_bytes;
    size_t off_src;
    size_t off_weight;
    size_t off_dst;
    size_t src_row_stride;
    size_t src_slot_bytes;
    size_t dst_slot_bytes;
};

static inline void htp_conv2d_dw5_vtcm_layout_build(
    struct htp_conv2d_dw5_vtcm_layout * L,
    uint32_t w,
    uint32_t h,
    size_t   src_es,
    size_t   dst_es,
    uint32_t n_hvx
) {
    L->src_row_stride = hex_align_up((size_t) (w + 4) * src_es, 128);
    L->src_slot_bytes = hex_align_up((size_t) (h + 4) * L->src_row_stride + HTP_CONV2D_DW5_SRC_TAIL, 128);
    L->dst_slot_bytes = hex_align_up((size_t) w * h * dst_es, 128);

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_src,    (size_t) 2 * n_hvx * L->src_slot_bytes);
    VTCM_LAYOUT_ALLOC(off, off_weight, (size_t) n_hvx * HTP_CONV2D_DW5_W_BYTES);
    VTCM_LAYOUT_ALLOC(off, off_dst,    (size_t) 2 * n_hvx * L->dst_slot_bytes);
    L->total_bytes = off;
}

#endif // HTP_CONV2D_DW_OPS_H
