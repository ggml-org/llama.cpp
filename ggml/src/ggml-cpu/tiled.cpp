// scalar reference implementations of the tiled matmul kernels
// arch-fallback.h renames them to the plain names where no native kernel exists

#include "tiled/tiled-kernel.h"

#include "ggml.h"

#include <cstring>

#include "arch-fallback.h"

// Reference implementation, slower than existing vec_dot approach
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK>
static void tiled_run_microtile_scalar(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                       int i0, int j0, int num_k, int slab, float * buf, int buf_stride) {
    constexpr int NB = TILED_TILE_K / SUBBLK;    // subblocks per 256-K block
    constexpr int NS = SUBBLK / 16; // per-16 bsums per subblock

    // num_k/slab: the narrow path holds num_k slabs at row stride num_k*256 (num_k=1, slab=0 = standard)
    // NK: 1 = standard single-slab (offsets 0, strides compile-time); 0 = runtime
    // (num_k/slab from the args). The narrow path is memory-bound, so one runtime
    // version serves all of it.
    const int nkr  = (NK > 0) ? NK : num_k;
    const int seff = (NK > 0) ? 0 : slab;
    const int qk_stride = nkr * TILED_TILE_K;
    const int qk_off = seff * TILED_TILE_K;
    const int nb_stride = NB * nkr;
    const int nb_off = seff * NB;
    const int bs_stride = (nkr == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int bs_off = seff * TILED_MICRO;

    float acc[TILED_MICRO][TILED_MICRO];
    memset(acc, 0, sizeof(acc));

    // subdots at subblock granularity over the 256-K block, exact integer math
    for (int s = 0; s < NB; s++) {
        for (int j = 0; j < TILED_MICRO; j++) {
            const int br = j0 + j;
            const int8_t * q1 = &src1.q[br * qk_stride + qk_off + s * SUBBLK];
            int32_t bsum = 0;
            for (int u = 0; u < NS; u++) {
                bsum += src1.bsums[(bs_off + s * NS + u) * bs_stride + br];
            }

            for (int i = 0; i < TILED_MICRO; i++) {
                const int ar = i0 + i;
                const int d_off = seff * TILED_MICRO + ar;
                const uint8_t * q0 = &src0.q[ar * qk_stride + qk_off + s * SUBBLK];

                int32_t raw = 0;
                for (int e = 0; e < SUBBLK; e++) {
                    raw += (int32_t) q0[e] * (int32_t) q1[e];
                }

                // BIAS: subtract BIAS*bsum (src1's per-subblock code sum) from the exact int raw
                int32_t corr = raw;
                if constexpr (BIAS != 0) {
                    corr -= BIAS * bsum;
                }
                const int32_t scales_raw = (int32_t) src0.scales[ar * nb_stride + nb_off + s] * corr;
                // src0.d/dmin fold in per subblock; src1.d is applied at write-out
                if constexpr (HAS_MIN) {
                    const int32_t mins_bsum = (int32_t) src0.mins[ar * nb_stride + nb_off + s] * bsum;
                    acc[i][j] += (float) src0.d[d_off] * (float) scales_raw
                              - (float) src0.dmin[d_off] * (float) mins_bsum;
                } else {
                    acc[i][j] += (float) src0.d[d_off] * (float) scales_raw;
                }
            }
        }
    }

    // Apply d and write out to buf
    for (int i = 0; i < TILED_MICRO; i++) {
        for (int j = 0; j < TILED_MICRO; j++) {
            buf[(i0 + i) * buf_stride + (j0 + j)] += src1.d[seff * TILED_MICRO + j0 + j] * acc[i][j];
        }
    }
}

// same dispatch as the native entry point, but only the scalar rungs exist here
template <int SUBBLK, bool HAS_MIN, int BIAS, bool ACTBIAS>
void ggml_tiled_run_microtile_generic(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                 int i0, int j0, int num_k, int slab, float * buf, int buf_stride) {
    const bool standard = (num_k == 1);
    if (standard) {
        tiled_run_microtile_scalar<SUBBLK, HAS_MIN, BIAS, 1>(src0, src1, i0, j0, num_k, slab, buf, buf_stride);
    } else {
        tiled_run_microtile_scalar<SUBBLK, HAS_MIN, BIAS, 0>(src0, src1, i0, j0, num_k, slab, buf, buf_stride);
    }
}

// explicit instantiations for the in-use formats (q4_K and q5_K share the constants)
// ACTBIAS is signature symmetry only: the act-bias MAC is a native x86 path, the scalar kernel ignores it
// q4_K / q5_K: BIAS = 0
template void ggml_tiled_run_microtile_generic<32, true, 0, false>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                               int i0, int j0, int num_k, int slab, float * buf, int buf_stride);
// iq4_xs: sign trick (Wmax 127 overflows act-bias)
template void ggml_tiled_run_microtile_generic<32, false, 128, false>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                  int i0, int j0, int num_k, int slab, float * buf, int buf_stride);
// iq2_xxs, iq3_xxs, iq3_s, iq1_s: act-bias (Wmax <= 62)
template void ggml_tiled_run_microtile_generic<32, false, 128, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                  int i0, int j0, int num_k, int slab, float * buf, int buf_stride);
// iq2_xs, iq2_s, iq1_m: act-bias
template void ggml_tiled_run_microtile_generic<16, false, 128, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                  int i0, int j0, int num_k, int slab, float * buf, int buf_stride);
// q6_K: act-bias (Wmax 32)
template void ggml_tiled_run_microtile_generic<16, false, 32, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                 int i0, int j0, int num_k, int slab, float * buf, int buf_stride);
// q3_K: act-bias (Wmax 4)
template void ggml_tiled_run_microtile_generic<16, false, 4, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                int i0, int j0, int num_k, int slab, float * buf, int buf_stride);
// q2_K: BIAS = 0
template void ggml_tiled_run_microtile_generic<16, true, 0, false>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                               int i0, int j0, int num_k, int slab, float * buf, int buf_stride);

// Scalar definitions for unpackers.


void ggml_tiled_unpk_nib4_generic(const uint8_t * src, uint8_t * lo, uint8_t * hi) {
    for (int l = 0; l < 32; l++) { lo[l] = (uint8_t) (src[l] & 0xF); hi[l] = (uint8_t) (src[l] >> 4); }
}
template <int S>
void ggml_tiled_unpk_2bit_generic(const uint8_t * src, uint8_t * dst) {
    for (int l = 0; l < 32; l++) { dst[l] = (uint8_t) ((src[l] >> S) & 3); }
}
template <int S, int D, int M>
void ggml_tiled_unpk_or_generic(uint8_t * dst, const uint8_t * src) {
    for (int l = 0; l < 32; l++) { dst[l] = (uint8_t) (dst[l] | (((src[l] >> S) & M) << D)); }
}
void ggml_tiled_lut8_generic(const uint8_t * lut, const uint8_t * src, uint8_t * dst) {
    for (int j = 0; j < 16; j++) { dst[j] = lut[src[j]]; }
}
void ggml_tiled_unpk_sign32_generic(uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
                              const uint8_t signs[4], uint8_t * dst32) {
    const uint64_t g[4] = { g0, g1, g2, g3 };
    for (int l = 0; l < 4; l++) {
        const uint8_t * v = (const uint8_t *) &g[l];
        const uint8_t s = signs[l];
        for (int j = 0; j < 8; j++) {
            dst32[8 * l + j] = (s & (1 << j)) ? (uint8_t) (128 - v[j]) : (uint8_t) (128 + v[j]);
        }
    }
}
// 8 ternary grid bytes (0 = 0, 1 = +1, 0xFF = -1): dst[j] = 128 + delta + 8 * (int8_t) src[j]
void ggml_tiled_unpk_tern8_generic(const uint8_t * src, int8_t delta, uint8_t * dst) {
    for (int j = 0; j < 8; j++) { dst[j] = (uint8_t) (128 + (int) delta + 8 * (int8_t) src[j]); }
}

// explicit instantiations of the unpack templates, one per argument set used by tiled.cpp
template void ggml_tiled_unpk_2bit_generic<0>(const uint8_t * src, uint8_t * dst);
template void ggml_tiled_unpk_2bit_generic<2>(const uint8_t * src, uint8_t * dst);
template void ggml_tiled_unpk_2bit_generic<4>(const uint8_t * src, uint8_t * dst);
template void ggml_tiled_unpk_2bit_generic<6>(const uint8_t * src, uint8_t * dst);

template void ggml_tiled_unpk_or_generic<0, 4, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<1, 4, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<2, 4, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<3, 4, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<4, 4, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<5, 4, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<6, 4, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<7, 4, 1>(uint8_t * dst, const uint8_t * src);

template void ggml_tiled_unpk_or_generic<0, 4, 3>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<2, 4, 3>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<4, 4, 3>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<6, 4, 3>(uint8_t * dst, const uint8_t * src);

template void ggml_tiled_unpk_or_generic<0, 2, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<1, 2, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<2, 2, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<3, 2, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<4, 2, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<5, 2, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<6, 2, 1>(uint8_t * dst, const uint8_t * src);
template void ggml_tiled_unpk_or_generic<7, 2, 1>(uint8_t * dst, const uint8_t * src);

// no-op on the generic path: the scalar microtile applies BIAS and the dmin term in-kernel, so there is no correction to precompute
template <int SUBBLK>
void ggml_tiled_repack_src0_generic(tiled_tile_src0 * tile, int n_rows, int num_k, int BIAS, bool corr) {
    GGML_UNUSED(tile); GGML_UNUSED(n_rows); GGML_UNUSED(num_k); GGML_UNUSED(BIAS); GGML_UNUSED(corr);
}

template void ggml_tiled_repack_src0_generic<16>(tiled_tile_src0 * tile, int n_rows, int num_k, int BIAS, bool corr);
template void ggml_tiled_repack_src0_generic<32>(tiled_tile_src0 * tile, int n_rows, int num_k, int BIAS, bool corr);

// no-op on the generic path: the scalar microtile reads the natural code layout, so no repacking or act-biasing is needed
void ggml_tiled_repack_src1_generic(tiled_tile_src1 * src1, int row0, int num_k, bool bias) {
    GGML_UNUSED(src1); GGML_UNUSED(row0); GGML_UNUSED(num_k); GGML_UNUSED(bias);
}
