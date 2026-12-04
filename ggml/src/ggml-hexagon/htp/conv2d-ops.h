#ifndef HTP_CONV2D_OPS_H
#define HTP_CONV2D_OPS_H

#include <stddef.h>
#include <stdint.h>

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-vtcm.h"

enum htp_conv2d_kernel_type {
    HTP_CONV2D_KERNEL_UNSUPPORTED = 0,
    HTP_CONV2D_KERNEL_HMX_WINDOW,       // HMX convolution with sliding-window staging
    HTP_CONV2D_KERNEL_HMX_TILED,        // tiled implicit-GEMM convolution on HMX
};

// HMX_WINDOW output staging buffers per HVX
#define HTP_CONV2D_WIN_OBUF 2

// HMX scales of one row tile at the start of VTCM: 32 (scale, bias) fp16 pairs and 128 zero bytes
#define HTP_CONV2D_HMX_SCALES_SIZE 256

// Max bytes of one staged input buffer (the DMA descriptor row/stride limits are far below VTCM size)
#define HTP_CONV2D_STAGE_MAX ((size_t) 128 * 1024)

struct htp_conv2d_tiled_params {
    uint32_t w_kstride;
    uint32_t k_size;
    uint32_t k_group;
    uint32_t k_group_pad;
    uint32_t n_groups;
    uint32_t n_k_tiles;
    uint32_t n_ow_tiles;
    uint32_t stage_row;
    uint16_t seg_tiles;
    uint16_t n_stage;
    uint32_t cin_chunk;
    uint32_t wk_chunk;
    uint32_t n_cin_chunks;
    uint32_t kd;
    struct fastdiv_values div_ow_tiles;
    struct fastdiv_values div_oh;
    struct fastdiv_values div_khr;  // kernel ne[1], unfolds conv_3d kh = kd * KHr + kh'
    struct fastdiv_values div_ohr;  // dst ne[1], unfolds conv_3d oh = od * OHr + oh'
    struct fastdiv_values div_d1;   // dilation along H
};

struct htp_conv2d_window_params {
    uint32_t fold;
    uint32_t n_cc;
    uint32_t act_rt_last;
    uint32_t sr;
    uint32_t ihs;
    uint32_t max_off;
    uint32_t n_bc;
    uint16_t seg_b;
    uint16_t seg_t;
    uint16_t w_cs;
    uint16_t w_n_seg; // n_tg (kmajor) or n_cs (w_rows)
    struct fastdiv_values div_sr;
    struct fastdiv_values div_ihs;
    struct fastdiv_values div_kw;
    struct fastdiv_values div_tg;
    struct fastdiv_values div_cc;
    struct fastdiv_values div_cs;
};

enum htp_conv2d_flags {
    HTP_CONV2D_FLAG_CWHN     = (1u << 0),
    HTP_CONV2D_FLAG_W_KMAJOR = (1u << 1),
    HTP_CONV2D_FLAG_STAGE_PC = (1u << 2),
};

struct htp_conv2d_kernel_params {
    uint8_t  kernel_type;
    uint8_t  flags;              // bitmask of enum htp_conv2d_flags
    uint8_t  n_hvx;

    uint32_t total_rows;
    uint32_t n_row_tiles;
    uint32_t ct_chunk;
    uint32_t rt_block;
    uint32_t stage_size;
    uint32_t spad_per_hvx;
    uint32_t vtcm_size;

    union {
        struct htp_conv2d_tiled_params  tiled;
        struct htp_conv2d_window_params window;
    };
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_conv2d_kernel_params) <= 128, "htp_conv2d_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_conv2d_kernel_params) <= 128, "htp_conv2d_kernel_params is too large for kernel_params blob");
#endif

struct htp_conv2d_vtcm_layout {
    size_t total_bytes;
    size_t off_scales;
    size_t off_w;
    size_t off_act[2];
    size_t off_out[2];
    size_t off_spad;

    size_t act_size;
};

static inline void htp_conv2d_vtcm_layout_build(
    struct htp_conv2d_vtcm_layout * L,
    uint32_t rt_block,
    size_t   w_size,
    size_t   act_size,
    size_t   out_size,
    size_t   spad_per_hvx,
    uint32_t n_hvx
) {
    const size_t sc = hex_round_up((size_t) rt_block * HTP_CONV2D_HMX_SCALES_SIZE, 2048);
    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_scales, sc);
    VTCM_LAYOUT_ALLOC(off, off_w,      w_size);
    VTCM_LAYOUT_ALLOC(off, off_act[0], act_size);
    VTCM_LAYOUT_ALLOC(off, off_act[1], act_size);
    VTCM_LAYOUT_ALLOC(off, off_out[0], out_size);
    VTCM_LAYOUT_ALLOC(off, off_out[1], out_size);
    VTCM_LAYOUT_ALLOC(off, off_spad,   (size_t) n_hvx * spad_per_hvx);
    L->act_size    = act_size;
    L->total_bytes = off;
}

struct htp_conv2d_tiled_spad_layout {
    size_t total_bytes;
    size_t off_stage[2];
    size_t off_ostage[2];
    size_t off_stage16;
    size_t off_vin;
    size_t off_scratch;
    size_t stages_bytes;
    size_t wpack_bytes;
};

static inline void htp_conv2d_tiled_spad_layout_build(
    struct htp_conv2d_tiled_spad_layout * L,
    size_t   stage_size,
    uint32_t n_stage,
    uint32_t seg_tiles,
    bool     cwhn,
    bool     kmajor,
    uint32_t wk_chunk
) {
    const size_t ostage_half = (size_t) 32 * seg_tiles * 32 * sizeof(float);
    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_stage[0], stage_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_stage[1], stage_size, n_stage > 1);
    VTCM_LAYOUT_ALLOC(off, off_ostage[0], ostage_half);
    VTCM_LAYOUT_ALLOC(off, off_ostage[1], ostage_half);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_stage16, stage_size / 2 + 256, cwhn);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_vin,     32 * 128, cwhn);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_scratch, 32 * 128, cwhn);
    L->stages_bytes = off;

    L->wpack_bytes = kmajor
        ? 2 * (size_t) wk_chunk * 64 * sizeof(float) + 96 * 128
        : 2 * (size_t) 32 * wk_chunk * (sizeof(float) + sizeof(uint16_t));
    L->total_bytes = hex_round_up(MAX(L->stages_bytes, L->wpack_bytes), 2048);
}

struct htp_conv2d_win_spad_layout {
    size_t total_bytes;
    size_t off_stage[2];
    size_t off_obuf;
    size_t stages_bytes;
};

static inline void htp_conv2d_win_spad_layout_build(
    struct htp_conv2d_win_spad_layout * L,
    size_t   stage_size,
    uint32_t seg_t,
    size_t   wscr_bytes
) {
    const size_t obuf_bytes = (size_t) HTP_CONV2D_WIN_OBUF * 32 * seg_t * 32 * sizeof(float);
    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_stage[0], stage_size);
    VTCM_LAYOUT_ALLOC(off, off_stage[1], stage_size);
    VTCM_LAYOUT_ALLOC(off, off_obuf,     obuf_bytes);
    L->stages_bytes = off;
    L->total_bytes  = hex_round_up(MAX(L->stages_bytes, wscr_bytes), 2048);
}

#endif // HTP_CONV2D_OPS_H
