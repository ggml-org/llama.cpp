#ifndef HTP_ARANGE_OPS_H
#define HTP_ARANGE_OPS_H

#include "hex-common.h"
#include "htp-vtcm.h"
#include <stddef.h>
#include <stdint.h>

struct htp_arange_vtcm_layout {
    size_t chunk_bytes;
    size_t off_out;
    size_t total_bytes;
};

static inline void htp_arange_vtcm_layout_build(
    struct htp_arange_vtcm_layout * L,
    size_t   chunk_bytes,
    uint32_t n_hvx
) {
    size_t off = 0;

    L->chunk_bytes = hex_round_up(chunk_bytes, 128);
    // 2 output slots per HVX thread for double-buffered DMA writeback
    VTCM_LAYOUT_ALLOC(off, off_out, (size_t) n_hvx * 2 * L->chunk_bytes);
    L->total_bytes = off;
}

struct htp_arange_kernel_params {
    uint32_t n_hvx;
    uint32_t chunk_elems;
    uint32_t chunk_bytes;
    uint32_t elem_size;
    uint32_t vtcm_size;
    float    start;
    float    step;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_arange_kernel_params) <= 128, "htp_arange_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_arange_kernel_params) <= 128, "htp_arange_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_ARANGE_OPS_H
