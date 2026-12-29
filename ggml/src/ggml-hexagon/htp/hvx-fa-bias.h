#ifndef HVX_FA_BIAS_H
#define HVX_FA_BIAS_H

// Indexed-bias helpers for FLASH_ATTN_EXT (src[6] F16/F32 table, src[7] I32 indices).
// Gathers are async: call hvx_gather_sync() on dst before reading. Out-of-range lanes are not written.

#include <stddef.h>
#include <stdint.h>

#include "hvx-base.h"

// F16 table: bins -> u16 byte offsets (bin * 2, so n_bins <= 32768), one gather of 64 halfwords into dst[0].
static inline void fa_bias_gather64_f16(HVX_Vector * dst, const uint8_t * row, uint32_t region_mu, const HVX_Vector * idx32) {
    const HVX_Vector bins = Q6_Vh_vpacke_VwVw(idx32[1], idx32[0]);  // lanes 0..31 from idx32[0], 32..63 from idx32[1]
    const HVX_Vector offs = Q6_Vh_vadd_VhVh(bins, bins);
    Q6_vgather_ARMVh(dst, (size_t) row, region_mu, offs);
}

// F32 table: two word gathers (bin * 4), dst[0] = lanes 0..31, dst[1] = lanes 32..63.
static inline void fa_bias_gather64_f32(HVX_Vector * dst, const uint8_t * row, uint32_t region_mu, const HVX_Vector * idx32) {
    Q6_vgather_ARMVw(dst + 0, (size_t) row, region_mu, Q6_Vw_vasl_VwR(idx32[0], 2));
    Q6_vgather_ARMVw(dst + 1, (size_t) row, region_mu, Q6_Vw_vasl_VwR(idx32[1], 2));
}

// Bias of 64-lane chunk ci of a gathered row as F16 (rows holds 1 vector per chunk for F16, 2 for F32).
static inline HVX_Vector fa_bias_load(const HVX_Vector * rows, size_t ci, const bool bias_f32) {
    return bias_f32 ? hvx_vec_f32_to_f16(rows[2 * ci], rows[2 * ci + 1]) : rows[ci];
}

#endif // HVX_FA_BIAS_H
