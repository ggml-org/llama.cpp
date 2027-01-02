#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "traits.h"

#include <cmath>
#include <cstring>
#include <cassert>

#define GGML_CPU_CLANG_WORKAROUND
#include "../../repack.h"

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif

#define UNUSED GGML_UNUSED

// Q4_K x Q8_K kernels for POWER10 (ISA 3.1, MMA), using the generic 8x4 layout:
// - block_q4_Kx8: 8 weight rows, interleaved in groups of 4 quants. Low nibbles hold sub-block 2p, high nibbles hold sub-block 2p + 1.
// - block_q8_Kx4: 4 activation rows, interleaved in groups of 4 quants.
// xvi8ger4pp multiplies signed bytes (activations) with unsigned bytes (nibbles 0..15), so no bias or compensation is needed.
// All integer sums are exact: |isum| and |msum| stay below 2^31 for any input (256 * 15 * 63 * 128 = 30965760).
#if defined(__MMA__) && defined(__LITTLE_ENDIAN__)

typedef vector unsigned char v_u8;
typedef vector signed char   v_i8;
typedef vector signed int    v_i32;
typedef vector float         v_f32;

// unpack the 6-bit scales and mins of one sub-block for 8 rows
static inline void q4_Kx8_unpack_scales(const uint8_t * p, v_i32 scales[2], v_i32 mins[2]) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t u[3];
    memcpy(u, p, sizeof(u));

    const vector unsigned int v = {
        u[0] & kmask1,
        (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4),
        u[1] & kmask1,
        ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4),
    };

    // all values are < 64, so the signed unpack is a zero extension
    const vector signed short lo = vec_unpackh((v_i8) v);
    const vector signed short hi = vec_unpackl((v_i8) v);

    scales[0] = vec_unpackh(lo);
    scales[1] = vec_unpackl(lo);
    mins[0]   = vec_unpackh(hi);
    mins[1]   = vec_unpackl(hi);
}

static inline v_f32 fp16x4_to_fp32(const ggml_half * p) {
    const vector unsigned short h = { p[0], p[1], p[2], p[3], 0, 0, 0, 0 };
    return vec_extract_fp32_from_shorth(h);
}

// nearest_int(x * scale), with the multiply and the add fused like the compiler does for the generic code
static inline v_i32 nearest_int_x4(v_f32 x, v_f32 scale) {
    const v_i32 i = (v_i32) vec_madd(x, scale, vec_splats(12582912.f));
    return vec_sub(vec_and(i, vec_splats(0x007fffff)), vec_splats(0x00400000));
}

// 8 weight rows x (4 * RN) activation rows, using 4 * RN of the 8 accumulators
template <int RN>
static inline void gemm_q4_K_8x4_tile(int nb, float * GGML_RESTRICT s, size_t bs,
                                      const block_q4_Kx8 * GGML_RESTRICT b, const block_q8_Kx4 * GGML_RESTRICT a) {
    static_assert(RN == 1 || RN == 2, "unsupported tile size");

    const v_u8 m4b = vec_splats((unsigned char) 0x0F);
    const v_u8 sh4 = vec_splats((unsigned char) 4);

    v_f32 sumf[RN][4][2];
    for (int rn = 0; rn < RN; rn++) {
        for (int m = 0; m < 4; m++) {
            sumf[rn][m][0] = sumf[rn][m][1] = vec_splats(0.0f);
        }
    }

    for (int l = 0; l < nb; l++) {
        const block_q4_Kx8 * bl = b + l;

        const block_q8_Kx4 * al[RN];
        v_i32 isum[RN][4][2];
        v_i32 msum[RN][4][2];
        for (int rn = 0; rn < RN; rn++) {
            al[rn] = a + rn * nb + l;
            for (int m = 0; m < 4; m++) {
                isum[rn][m][0] = isum[rn][m][1] = vec_splats(0);
                msum[rn][m][0] = msum[rn][m][1] = vec_splats(0);
            }
        }

        for (int p = 0; p < 4; p++) {
            __vector_quad acc_lo[RN][2];
            __vector_quad acc_hi[RN][2];

            // the accumulators must stay in registers: unroll explicitly, do not rely on -O3
#pragma GCC unroll 8
            for (int g = 0; g < 8; g++) {
                const uint8_t * qb = bl->qs + p * 256 + g * 32;

                const v_u8 w0 = vec_xl(0, qb);
                const v_u8 w1 = vec_xl(16, qb);

                const v_u8 wlo[2] = { vec_and(w0, m4b), vec_and(w1, m4b) };
                const v_u8 whi[2] = { vec_sr (w0, sh4), vec_sr (w1, sh4) };

#pragma GCC unroll 2
                for (int rn = 0; rn < RN; rn++) {
                    const int8_t * qa = al[rn]->qs + p * 256 + g * 16;

                    const v_u8 alo = (v_u8) vec_xl(0,   qa);
                    const v_u8 ahi = (v_u8) vec_xl(128, qa);

#pragma GCC unroll 2
                    for (int r = 0; r < 2; r++) {
                        if (g == 0) {
                            __builtin_mma_xvi8ger4(&acc_lo[rn][r], alo, wlo[r]);
                            __builtin_mma_xvi8ger4(&acc_hi[rn][r], ahi, whi[r]);
                        } else {
                            __builtin_mma_xvi8ger4pp(&acc_lo[rn][r], alo, wlo[r]);
                            __builtin_mma_xvi8ger4pp(&acc_hi[rn][r], ahi, whi[r]);
                        }
                    }
                }
            }

            v_i32 sc_lo[2], mn_lo[2], sc_hi[2], mn_hi[2];
            q4_Kx8_unpack_scales(bl->scales + p * 24,      sc_lo, mn_lo);
            q4_Kx8_unpack_scales(bl->scales + p * 24 + 12, sc_hi, mn_hi);

#pragma GCC unroll 2
            for (int rn = 0; rn < RN; rn++) {
                const int16_t * bsums = al[rn]->bsums + p * 16;

#pragma GCC unroll 2
                for (int r = 0; r < 2; r++) {
                    v_i32 vlo[4], vhi[4];
                    __builtin_mma_disassemble_acc(vlo, &acc_lo[rn][r]);
                    __builtin_mma_disassemble_acc(vhi, &acc_hi[rn][r]);

#pragma GCC unroll 4
                    for (int m = 0; m < 4; m++) {
                        const v_i32 blo = vec_splats((int) bsums[m * 4 + 0] + bsums[m * 4 + 1]);
                        const v_i32 bhi = vec_splats((int) bsums[m * 4 + 2] + bsums[m * 4 + 3]);

                        isum[rn][m][r] = vec_add(isum[rn][m][r], vec_add(vec_mul(vlo[m], sc_lo[r]), vec_mul(vhi[m], sc_hi[r])));
                        msum[rn][m][r] = vec_add(msum[rn][m][r], vec_add(vec_mul(blo,    mn_lo[r]), vec_mul(bhi,    mn_hi[r])));
                    }
                }
            }
        }

        for (int r = 0; r < 2; r++) {
            const v_f32 d    = fp16x4_to_fp32(bl->d    + r * 4);
            const v_f32 dmin = fp16x4_to_fp32(bl->dmin + r * 4);

            for (int rn = 0; rn < RN; rn++) {
                for (int m = 0; m < 4; m++) {
                    const v_f32 da = vec_splats(al[rn]->d[m]);

                    sumf[rn][m][r] = vec_madd (vec_ctf(isum[rn][m][r], 0), vec_mul(d,    da), sumf[rn][m][r]);
                    sumf[rn][m][r] = vec_nmsub(vec_ctf(msum[rn][m][r], 0), vec_mul(dmin, da), sumf[rn][m][r]);
                }
            }
        }
    }

    for (int rn = 0; rn < RN; rn++) {
        for (int m = 0; m < 4; m++) {
            float * out = s + (rn * 4 + m) * bs;
            vec_xst(sumf[rn][m][0], 0,  out);
            vec_xst(sumf[rn][m][1], 16, out);
        }
    }
}

// (8 * RX) weight rows x 1 activation row. A GER would waste 3/4 of its work here, so use vmsummbm.
template <int RX>
static inline void gemv_q4_K_8x4_tile(int nb, float * GGML_RESTRICT s,
                                      const block_q4_Kx8 * GGML_RESTRICT b, const block_q8_K * GGML_RESTRICT a) {
    const v_u8 m4b = vec_splats((unsigned char) 0x0F);
    const v_u8 sh4 = vec_splats((unsigned char) 4);

    v_f32 sumf[RX][2];
    for (int x = 0; x < RX; x++) {
        sumf[x][0] = sumf[x][1] = vec_splats(0.0f);
    }

    for (int l = 0; l < nb; l++) {
        v_i32 isum[RX][2];
        v_i32 msum[RX][2];
        for (int x = 0; x < RX; x++) {
            isum[x][0] = isum[x][1] = vec_splats(0);
            msum[x][0] = msum[x][1] = vec_splats(0);
        }

        for (int p = 0; p < 4; p++) {
            v_i32 lo[RX][2], hi[RX][2];
            for (int x = 0; x < RX; x++) {
                lo[x][0] = lo[x][1] = hi[x][0] = hi[x][1] = vec_splats(0);
            }

            const v_i8 alo[2] = { vec_xl(0,  a[l].qs + p * 64), vec_xl(16, a[l].qs + p * 64) };
            const v_i8 ahi[2] = { vec_xl(32, a[l].qs + p * 64), vec_xl(48, a[l].qs + p * 64) };

#pragma GCC unroll 8
            for (int g = 0; g < 8; g++) {
                // broadcast group g (4 quants) to all rows
                const v_i8 qlo = (v_i8) vec_splats(((v_i32) alo[g / 4])[g % 4]);
                const v_i8 qhi = (v_i8) vec_splats(((v_i32) ahi[g / 4])[g % 4]);

#pragma GCC unroll 2
                for (int x = 0; x < RX; x++) {
                    const uint8_t * qb = b[x * nb + l].qs + p * 256 + g * 32;

                    const v_u8 w0 = vec_xl(0,  qb);
                    const v_u8 w1 = vec_xl(16, qb);

                    lo[x][0] = vec_msum(qlo, vec_and(w0, m4b), lo[x][0]);
                    lo[x][1] = vec_msum(qlo, vec_and(w1, m4b), lo[x][1]);
                    hi[x][0] = vec_msum(qhi, vec_sr (w0, sh4), hi[x][0]);
                    hi[x][1] = vec_msum(qhi, vec_sr (w1, sh4), hi[x][1]);
                }
            }

            const v_i32 blo = vec_splats((int) a[l].bsums[p * 4 + 0] + a[l].bsums[p * 4 + 1]);
            const v_i32 bhi = vec_splats((int) a[l].bsums[p * 4 + 2] + a[l].bsums[p * 4 + 3]);

#pragma GCC unroll 2
            for (int x = 0; x < RX; x++) {
                const uint8_t * scales = b[x * nb + l].scales + p * 24;

                v_i32 sc_lo[2], mn_lo[2], sc_hi[2], mn_hi[2];
                q4_Kx8_unpack_scales(scales,      sc_lo, mn_lo);
                q4_Kx8_unpack_scales(scales + 12, sc_hi, mn_hi);

#pragma GCC unroll 2
                for (int r = 0; r < 2; r++) {
                    isum[x][r] = vec_add(isum[x][r], vec_add(vec_mul(lo[x][r], sc_lo[r]), vec_mul(hi[x][r], sc_hi[r])));
                    msum[x][r] = vec_add(msum[x][r], vec_add(vec_mul(blo,      mn_lo[r]), vec_mul(bhi,      mn_hi[r])));
                }
            }
        }

        const v_f32 da = vec_splats(a[l].d);
        for (int x = 0; x < RX; x++) {
            const block_q4_Kx8 * bl = b + x * nb + l;
            for (int r = 0; r < 2; r++) {
                const v_f32 d    = fp16x4_to_fp32(bl->d    + r * 4);
                const v_f32 dmin = fp16x4_to_fp32(bl->dmin + r * 4);

                sumf[x][r] = vec_madd (vec_ctf(isum[x][r], 0), vec_mul(d,    da), sumf[x][r]);
                sumf[x][r] = vec_nmsub(vec_ctf(msum[x][r], 0), vec_mul(dmin, da), sumf[x][r]);
            }
        }
    }

    for (int x = 0; x < RX; x++) {
        vec_xst(sumf[x][0], 0,  s + x * 8);
        vec_xst(sumf[x][1], 16, s + x * 8);
    }
}

#endif // __MMA__ && __LITTLE_ENDIAN__

void ggml_quantize_mat_q8_K_4x4(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
#if defined(__MMA__) && defined(__LITTLE_ENDIAN__)
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    const v_i8 ones8 = vec_splats((signed char) 1);

    for (int i = 0; i < nb; i++) {
        for (int m = 0; m < 4; m++) {
            const float * src = x + m * k + i * QK_K;

            v_f32 vmax = vec_xl(0, src);
            v_f32 vmin = vmax;
            for (int j = 4; j < QK_K; j += 4) {
                const v_f32 v = vec_xl(0, src + j);
                vmax = vec_max(vmax, v);
                vmin = vec_min(vmin, v);
            }
            float hi = vmax[0];
            float lo = vmin[0];
            for (int j = 1; j < 4; j++) {
                hi = MAX(hi, vmax[j]);
                lo = MIN(lo, vmin[j]);
            }

            // value with the largest magnitude; on a tie the first one wins, as in the generic code
            float max = hi > -lo ? hi : lo;
            if (hi == -lo) {
                for (int j = 0; j < QK_K; j++) {
                    if (fabsf(src[j]) == hi) {
                        max = src[j];
                        break;
                    }
                }
            }

            const float iscale = max != 0.0f ? -127.f / max : 0.0f;
            y[i].d[m] = max != 0.0f ? 1 / iscale : 0.0f;

            const v_f32 vs = vec_splats(iscale);
            for (int j = 0; j < QK_K; j += 16) {
                const v_i32 i0 = nearest_int_x4(vec_xl(0,  src + j), vs);
                const v_i32 i1 = nearest_int_x4(vec_xl(16, src + j), vs);
                const v_i32 i2 = nearest_int_x4(vec_xl(32, src + j), vs);
                const v_i32 i3 = nearest_int_x4(vec_xl(48, src + j), vs);

                const v_i8 q = vec_packs(vec_packs(i0, i1), vec_packs(i2, i3));

                // one group of 4 quants goes to every 16 bytes
                const vector unsigned int qw = (vector unsigned int) q;
                for (int g = 0; g < 4; g++) {
                    const uint32_t w = qw[g];
                    memcpy(y[i].qs + (j + g * 4) * 4 + m * 4, &w, sizeof(w));
                }

                // sum of 16: sum(q) = sum((q + 128) * 1) - 2048
                const vector unsigned char qu = vec_xor((v_u8) q, vec_splats((unsigned char) 0x80));
                const v_i32 s4 = vec_msum(ones8, qu, vec_splats(0));
                const int   sb = j / 16;
                y[i].bsums[(sb / 4) * 16 + m * 4 + sb % 4] = (int16_t) (s4[0] + s4[1] + s4[2] + s4[3] - 2048);
            }
        }
    }
#else
    ggml_quantize_mat_q8_K_4x4_generic(x, vy, k);
#endif
}

void ggml_gemv_q4_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
#if defined(__MMA__) && defined(__LITTLE_ENDIAN__)
    const int nb = n / QK_K;

    assert(n % QK_K == 0);
    assert(nc % 8 == 0);

    UNUSED(bs);
    UNUSED(nr);

    const block_q8_K   * a = (const block_q8_K *) vy;
    const block_q4_Kx8 * b = (const block_q4_Kx8 *) vx;

    const int nx = nc / 8;

    int x = 0;
    for (; x + 1 < nx; x += 2) {
        gemv_q4_K_8x4_tile<2>(nb, s + x * 8, b + x * nb, a);
    }
    if (x < nx) {
        gemv_q4_K_8x4_tile<1>(nb, s + x * 8, b + x * nb, a);
    }
#else
    ggml_gemv_q4_K_8x4_q8_K_generic(n, s, bs, vx, vy, nr, nc);
#endif
}

void ggml_gemm_q4_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
#if defined(__MMA__) && defined(__LITTLE_ENDIAN__)
    const int nb = n / QK_K;

    assert(n % QK_K == 0);
    assert(nr % 4 == 0);
    assert(nc % 8 == 0);

    const block_q8_Kx4 * a = (const block_q8_Kx4 *) vy;
    const block_q4_Kx8 * b = (const block_q4_Kx8 *) vx;

    const int ny = nr / 4;
    const int nx = nc / 8;

    int y = 0;
    for (; y + 1 < ny; y += 2) {
        for (int x = 0; x < nx; x++) {
            gemm_q4_K_8x4_tile<2>(nb, s + y * 4 * bs + x * 8, bs, b + x * nb, a + y * nb);
        }
    }
    if (y < ny) {
        for (int x = 0; x < nx; x++) {
            gemm_q4_K_8x4_tile<1>(nb, s + y * 4 * bs + x * 8, bs, b + x * nb, a + y * nb);
        }
    }
#else
    ggml_gemm_q4_K_8x4_q8_K_generic(n, s, bs, vx, vy, nr, nc);
#endif
}
