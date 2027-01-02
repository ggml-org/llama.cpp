#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "mmq-few.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "quantize-unpack.cuh"

#include <type_traits>

// mul_mat_q_few for NVIDIA uses the int8 MMA fragment layout and cp.async, mul_mat_q_few_hip for AMD the MFMA resp. WMMA layout. Not on MUSA.
#if !defined(GGML_USE_MUSA)

using namespace ggml_cuda_mma;

// Few-row MMQ: int8 MMA mat-mul for 2-24 src1 columns (block scaled FP4 MMA for NVFP4 with 4-bit src1, FP16 MMA with FP16 src1 for F8_E4M3).
// A CUDA block has 16 src0 rows (32 for 2 column groups on large matrices, not with 4-bit src1).
// Its warps split K in units of 256 values and copy raw src0 rows into their own cp.async ring, src1 is quantized to the MMA fragment layout.
// MUL_MAT_ID: one column group per expert and CUDA block, for short rows the warps split the rows instead of K (64 rows per block).

static constexpr int MMQ_FEW_MAX_NCG = 3;  // max. number of column groups
static constexpr int MMQ_FEW_NROWS   = 16; // src0 rows of one MMA tile
static constexpr int MMQ_FEW_NWARPS  = 4;

template <ggml_type type>
static constexpr __host__ __device__ int mmq_few_unit_size_of() {
    return QK_K/ggml_cuda_type_traits<type>::qk*ggml_cuda_type_traits<type>::bs;
}

// src0 bytes per 256 values, 0 for the types without a few-row decoder.
static constexpr __host__ __device__ int mmq_few_unit_size(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:    return mmq_few_unit_size_of<GGML_TYPE_Q8_0>();
        case GGML_TYPE_Q3_K:    return mmq_few_unit_size_of<GGML_TYPE_Q3_K>();
        case GGML_TYPE_Q4_K:    return mmq_few_unit_size_of<GGML_TYPE_Q4_K>();
        case GGML_TYPE_Q5_K:    return mmq_few_unit_size_of<GGML_TYPE_Q5_K>();
        case GGML_TYPE_Q6_K:    return mmq_few_unit_size_of<GGML_TYPE_Q6_K>();
        case GGML_TYPE_IQ2_XXS: return mmq_few_unit_size_of<GGML_TYPE_IQ2_XXS>();
        case GGML_TYPE_IQ2_XS:  return mmq_few_unit_size_of<GGML_TYPE_IQ2_XS>();
        case GGML_TYPE_IQ2_S:   return mmq_few_unit_size_of<GGML_TYPE_IQ2_S>();
        case GGML_TYPE_IQ3_XXS: return mmq_few_unit_size_of<GGML_TYPE_IQ3_XXS>();
        case GGML_TYPE_IQ3_S:   return mmq_few_unit_size_of<GGML_TYPE_IQ3_S>();
        case GGML_TYPE_IQ4_NL:  return mmq_few_unit_size_of<GGML_TYPE_IQ4_NL>();
        case GGML_TYPE_IQ4_XS:  return mmq_few_unit_size_of<GGML_TYPE_IQ4_XS>();
        case GGML_TYPE_MXFP4:   return mmq_few_unit_size_of<GGML_TYPE_MXFP4>();
        case GGML_TYPE_NVFP4:   return mmq_few_unit_size_of<GGML_TYPE_NVFP4>();
        case GGML_TYPE_F8_E4M3: return QK_K;
        default:                return 0;
    }
}

// Q4_K and Q5_K also need the src1 sums for their mins.
static constexpr __host__ __device__ mmq_q8_1_ds_layout mmq_few_ds_layout(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
}

// Units of 256 values per ring stage: 1 for Q6_K, 3 column groups (fewer free registers) and 32-row tiles (2 blocks per SM), else 2.
// fp4: NVFP4 with 4-bit src1, which has enough free registers for 2 units with 3 column groups.
// F8_E4M3: 1 unit, else a block needs 72 KB of shared memory and only one fits into an SM.
static constexpr __host__ __device__ int mmq_few_nunits_stage(const ggml_type type, const int ncg, const int nmt, const bool fp4) {
    // Two units with two column groups spill registers on sm_80.
    if (ncg == 2 && (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_S)) {
        return 1;
    }
    return type == GGML_TYPE_Q6_K || type == GGML_TYPE_F8_E4M3 || (ncg > 2 && !fp4) || nmt > 1 ? 1 : 2;
}

// A third ring stage only makes Q6_K faster, the other types get slower on large matrices.
static constexpr __host__ __device__ int mmq_few_nstages(const ggml_type type) {
    return type == GGML_TYPE_Q6_K ? 3 : 2;
}

// The src0 data of a ring stage does not fill whole 16 byte chunks, it is copied from the preceding 16 byte boundary.
static constexpr __host__ __device__ bool mmq_few_unaligned(const ggml_type type, const int nunits_stage) {
    return (nunits_stage*mmq_few_unit_size(type)) % 16 != 0;
}

// for unaligned data the max. over the 8 possible start offsets
static constexpr __host__ __device__ int mmq_few_nchunks(const ggml_type type, const int nunits_stage) {
    const int nbytes = nunits_stage*mmq_few_unit_size(type);
    return mmq_few_unaligned(type, nunits_stage) ? (14 + nbytes + 15)/16 : nbytes/16;
}

// Unaligned rows are padded to an odd number of 16 byte chunks against bank conflicts, for aligned rows the padding costs more than it saves.
// F8_E4M3: the 8 lanes of each phase of a 16-byte load read 64 bytes from each of 2 adjacent rows, a padding of 64 bytes puts the 2 rows into different banks.
static constexpr __host__ __device__ int mmq_few_sram_stride(const ggml_type type, const int nunits_stage) {
    const int nchunks = mmq_few_nchunks(type, nunits_stage);
    if (type == GGML_TYPE_F8_E4M3) {
        return 16*nchunks + 64;
    }
    return mmq_few_unaligned(type, nunits_stage) && nchunks % 2 == 0 ? 16*(nchunks + 1) : 16*nchunks;
}

static constexpr __host__ __device__ int mmq_few_nbytes_shared(const ggml_type type, const int ncg, const int nmt, const bool fp4) {
    return MMQ_FEW_NWARPS*mmq_few_nstages(type)*nmt*MMQ_FEW_NROWS*mmq_few_sram_stride(type, mmq_few_nunits_stage(type, ncg, nmt, fp4));
}

// With Q6_K and Q8_0 two CUDA blocks with 32-row tiles would not fit into an SM.
static constexpr __host__ __device__ bool mmq_few_tall_supported(const ggml_type type) {
    return type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
           type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4;
}

// The MUL_MAT_ID src1 quantizer keeps the natural value order, the NVFP4 decoder needs the nvfp4 order (see quantize_mmq_few_q8_1).
static constexpr __host__ __device__ bool mmq_few_id_supported(const ggml_type type) {
    return type != GGML_TYPE_NVFP4;
}

// MUL_MAT_ID with fewer than 2 units of 256 values per warp: the warps split the rows, each warp has its own 16 rows.
static constexpr __host__ __device__ bool mmq_few_ksplit(const bool has_ids, const int nunits) {
    return !has_ids || nunits >= 2*MMQ_FEW_NWARPS;
}

#if defined(CP_ASYNC_AVAILABLE)

// The src1 fragments of a lane for one unit of 256 values, see quantize.cuh.
struct mmq_few_y_frag {
    int4 qs[4];
    int4 ds[4];
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_frag & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.qs[j] = y[j*WARP_SIZE + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.ds[j] = y[4*WARP_SIZE + 4*(threadIdx.x % 4) + j];
    }
}

// The src1 fragments of a lane for NVFP4 with 4-bit src1, see MMQ_FEW_FP4_INT4: the B fragments of the 4 blocks of 64 values and the scales of column g.
struct mmq_few_y_fp4 {
    int4 qs[2];
    int4 sc;
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_fp4 & yf, const int4 * y) {
    yf.qs[0] = y[threadIdx.x];
    yf.qs[1] = y[WARP_SIZE + threadIdx.x];
    yf.sc    = y[2*WARP_SIZE + threadIdx.x/4];
}

// The src1 fragments of a lane for F8_E4M3, see MMQ_FEW_F16_INT4: the B fragments of the 4 blocks of 64 values and the scales of the columns 2t and 2t + 1.
struct mmq_few_y_f16 {
    int4   h[8];
    float2 d;
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_f16 & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        yf.h[j] = y[j*WARP_SIZE + threadIdx.x];
    }
    yf.d = ((const float2 *) (y + 8*WARP_SIZE))[threadIdx.x % 4];
}

static __device__ __forceinline__ int2 mmq_few_get_b(const mmq_few_y_frag & yf, const int s) {
    const int4 q = yf.qs[s/2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ float2 mmq_few_get_d(const mmq_few_y_frag & yf, const int s) {
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        const float * d = (const float *) &yf.ds[s/2];
        return make_float2(d[2*(s % 2) + 0], d[2*(s % 2) + 1]);
    } else {
        const half2 * ds = (const half2 *) &yf.ds[s/2];
        return make_float2(__low2float(ds[2*(s % 2) + 0]), __low2float(ds[2*(s % 2) + 1]));
    }
}

static __device__ __forceinline__ float2 mmq_few_get_sum(const mmq_few_y_frag & yf, const int s) {
    const half2 * ds = (const half2 *) &yf.ds[s/2];
    return make_float2(__high2float(ds[2*(s % 2) + 0]), __high2float(ds[2*(s % 2) + 1]));
}

// C.x[0], C.x[1]: row g, columns 2t and 2t+1. C.x[2], C.x[3]: row g+8.
static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma(const int (&lo)[2], const int (&hi)[2], const int2 b) {
    tile<16, 8, int> A;
    A.x[0] = lo[0];
    A.x[1] = lo[1];
    A.x[2] = hi[0];
    A.x[3] = hi[1];
    tile<8, 8, int> B;
    B.x[0] = b.x;
    B.x[1] = b.y;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma_k16(const int (&a)[2], const int b) {
    tile<16, 4, int> A;
    A.x[0] = a[0];
    A.x[1] = a[1];
    tile<8, 4, int> B;
    B.x[0] = b;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

// sum_d += d * (C * ls) of sub-block s for all column groups, ls are the src0 row scales
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&ls)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const tile<16, 8, int> C = mmq_few_mma(lo, hi, mmq_few_get_b(yf[c], s));

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C.x[0]*ls[0]);
        sum_d[c][1] += d.y * float(C.x[1]*ls[0]);
        sum_d[c][2] += d.x * float(C.x[2]*ls[1]);
        sum_d[c][3] += d.y * float(C.x[3]*ls[1]);
    }
}

// Same with one k=16 MMA per half of sub-block s, sc_lo and sc_hi are the scales of the halves (int, or float for NVFP4).
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&sc_lo)[2], const scale_t (&sc_hi)[2], const mmq_few_y_frag (&yf)[ncg], const int s,
        float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const int2 b = mmq_few_get_b(yf[c], s);
        const tile<16, 8, int> C_lo = mmq_few_mma_k16(lo, b.x);
        const tile<16, 8, int> C_hi = mmq_few_mma_k16(hi, b.y);

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C_lo.x[0]*sc_lo[0] + C_hi.x[0]*sc_hi[0]);
        sum_d[c][1] += d.y * float(C_lo.x[1]*sc_lo[0] + C_hi.x[1]*sc_hi[0]);
        sum_d[c][2] += d.x * float(C_lo.x[2]*sc_lo[1] + C_hi.x[2]*sc_hi[1]);
        sum_d[c][3] += d.y * float(C_lo.x[3]*sc_lo[1] + C_hi.x[3]*sc_hi[1]);
    }
}

// The int8 scales of the halves are bytes 0 and 1 of sc[r].
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const int (&sc)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
    const int sc_lo[2] = {(int8_t) sc[0], (int8_t) sc[1]};
    const int sc_hi[2] = {(int8_t) (sc[0] >> 8), (int8_t) (sc[1] >> 8)};
    mmq_few_mma_k16_add<type>(lo, hi, sc_lo, sc_hi, yf, s, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_add_scaled(float (&sum)[ncg][4], const float (&d)[2], const float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l];
        }
    }
}

// vec_dot: one unit of 256 values of the 16 rows of a warp, x[0] and x[1] are the rows g and g+8 of lane (g, t).
// The lane decodes the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each sub-block, its A fragments.

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q45_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
    const int t = threadIdx.x % 4;

    int   qs[2][4][2];
    [[maybe_unused]] int qh[2][2]; // Q5_K: bit s holds the high bit of sub-block s
    int   sc[2][2];
    int   mn[2][2];
    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_t * bx = (const block_t *) x[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qs[r][j][0] = get_int_b4(bx->qs + 32*j,      t);
            qs[r][j][1] = get_int_b4(bx->qs + 32*j + 16, t);
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
            qh[r][0] = get_int_b4(bx->qh,      t);
            qh[r][1] = get_int_b4(bx->qh + 16, t);
        }
        const int4 hdr = *(const int4 *) bx; // dm and the 12 scale bytes
        const int scales[3] = {hdr.y, hdr.z, hdr.w};
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
        const float2 dm = __half22float2(bx->dm);
        d[r]    = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[ncg][4] = {{0.0f}};
    float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int j     = s/2;
        const int shift = 4*(s % 2);
        int lo[2];
        int hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
            hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_K) {
                lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
                hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
            }
        }
        const int   ls[2] = {(sc[0][s/4] >> (8*(s % 4))) & 0xFF, (sc[1][s/4] >> (8*(s % 4))) & 0xFF};
        const float m0    = (mn[0][s/4] >> (8*(s % 4))) & 0xFF;
        const float m1    = (mn[1][s/4] >> (8*(s % 4))) & 0xFF;
        mmq_few_mma_add<type>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float2 sm = mmq_few_get_sum(yf[c], s);
            sum_m[c][0] += m0 * sm.x;
            sum_m[c][1] += m0 * sm.y;
            sum_m[c][2] += m1 * sm.x;
            sum_m[c][3] += m1 * sm.y;
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l] - dmin[l/2]*sum_m[c][l];
        }
    }
}

// Q6_K and Q3_K have a scale per 16 values: one k=16 MMA per half of a sub-block.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q6_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_q6_K *) x[r])->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int ql[2][2][2]; // [row][ql offset 0 or 32][lo or hi]
        int qh[2][2];
        int sc[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q6_K * bx = (const block_q6_K *) x[r];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ql[r][k][0] = get_int_b2(bx->ql + 64*n + 32*k,      t);
                ql[r][k][1] = get_int_b2(bx->ql + 64*n + 32*k + 16, t);
            }
            qh[r][0] = get_int_b2(bx->qh + 32*n,      t);
            qh[r][1] = get_int_b2(bx->qh + 32*n + 16, t);
            sc[r][0] = get_int_b2(bx->scales + 8*n, 0);
            sc[r][1] = get_int_b2(bx->scales + 8*n, 1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4(((ql[r][j % 2][0] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[r][0] >> (2*j)) & 0x03030303) << 4), 0x20202020);
                hi[r] = __vsub4(((ql[r][j % 2][1] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[r][1] >> (2*j)) & 0x03030303) << 4), 0x20202020);
            }
            const int sc_s[2] = {sc[0][j/2] >> (16*(j % 2)), sc[1][j/2] >> (16*(j % 2))}; // scales 2s and 2s+1
            mmq_few_mma_k16_add<GGML_TYPE_Q6_K>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q3_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    int   hm[2][2];
    int   sc[2][4]; // the 16 scales of a row as int8, minus 32
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_q3_K * bx = (const block_q3_K *) x[r];
        hm[r][0] = ~get_int_b2(bx->hmask,      t); // a set bit means that 4 is subtracted
        hm[r][1] = ~get_int_b2(bx->hmask + 16, t);
#pragma unroll
        for (int ksc = 0; ksc < 4; ++ksc) {
            sc[r][ksc] = unpack_scales_q3_K(bx->scales, ksc);
        }
        d[r] = __half2float(bx->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int qs[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q3_K * bx = (const block_q3_K *) x[r];
            qs[r][0] = get_int_b2(bx->qs + 32*n,      t);
            qs[r][1] = get_int_b2(bx->qs + 32*n + 16, t);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4((qs[r][0] >> (2*j)) & 0x03030303, ((hm[r][0] >> s) & 0x01010101) << 2);
                hi[r] = __vsub4((qs[r][1] >> (2*j)) & 0x03030303, ((hm[r][1] >> s) & 0x01010101) << 2);
            }
            const int sc_s[2] = {sc[0][s/2] >> (16*(s % 2)), sc[1][s/2] >> (16*(s % 2))}; // scales 2s and 2s+1
            mmq_few_mma_k16_add<GGML_TYPE_Q3_K>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq4_xs(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
    int   scales_h[2];
    int   scales_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_iq4_xs * bx = (const block_iq4_xs *) x[r];
        d[r]        = __half2float(bx->d);
        scales_h[r] = bx->scales_h;
        scales_l[r] = get_int_b4(bx->scales_l, 0);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq4_xs * bx = (const block_iq4_xs *) x[r];
            const int2 v = get_int_from_table_16(get_int_b4(bx->qs + 16*s, t), kvalues_iq4nl);
            lo[r] = v.x;
            hi[r] = v.y;
            ls[r] = (((scales_l[r] >> (4*s)) & 0x0F) | (((scales_h[r] >> (2*s)) & 0x03) << 4)) - 32;
        }
        mmq_few_mma_add<GGML_TYPE_IQ4_XS>(lo, hi, ls, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

// Q8_0, IQ4_NL and MXFP4 have a block with its own scale per 32 values.
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q8_0_iq4_nl(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int   lo[2];
        int   hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (type == GGML_TYPE_Q8_0) {
                const block_q8_0 * bx = (const block_q8_0 *) x[r] + s;
                lo[r] = get_int_b2(bx->qs,      t);
                hi[r] = get_int_b2(bx->qs + 16, t);
                d[r]  = __half2float(bx->d);
            } else if constexpr (type == GGML_TYPE_IQ4_NL) {
                const block_iq4_nl * bx = (const block_iq4_nl *) x[r] + s;
                const int2 v = get_int_from_table_16(get_int_b2(bx->qs, t), kvalues_iq4nl);
                lo[r] = v.x;
                hi[r] = v.y;
                d[r]  = __half2float(bx->d);
            } else {
                const uint32_t * xw = (const uint32_t *) x[r];
                const int byte_off  = s*int(sizeof(block_mxfp4)) + 1 + 4*t;
                const int word      = byte_off / 4;
                const int rem       = (s*int(sizeof(block_mxfp4)) + 1) % 4;
                const uint32_t q4   = rem == 0 ? xw[word] : __funnelshift_r(xw[word], xw[word + 1], 8*rem);
                const int2 v        = get_int_from_table_16(q4, kvalues_mxfp4);
                lo[r] = v.x;
                hi[r] = v.y;
                d[r]  = ggml_cuda_e8m0_to_fp32(((const block_mxfp4 *) x[r] + s)->e) * 0.5f;
            }
        }
        mmq_few_mma_add<type>(lo, hi, d, yf, s, sum);
    }
}

static __device__ __forceinline__ uint32_t mmq_few_unpack_ksigns8(const uint8_t v) {
    const uint32_t p = __popc(v) & 1u;
    return (uint32_t) (v ^ (p << 7));
}

// Negate bytes selected by bits [0..3] of s4. All IQ2/IQ3 grid entries are positive (1..62), so adding ones never carries across bytes.
static __device__ __forceinline__ int mmq_few_apply_signs4_iq(const uint32_t grid, const uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    return (int) ((grid ^ (ones * 0xFFu)) + ones);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq2_xxs(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t      = threadIdx.x % 4;
    const int t_half = t >> 1;
    const int t_odd  = t & 1;
    const uint2 * grid64 = (const uint2 *) iq2xxs_grid;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_iq2_xxs *) x[r])->d) * 0.125f;
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq2_xxs * bx = (const block_iq2_xxs *) x[r];
            const uint8_t * qs8      = (const uint8_t *) bx->qs + 8*s;
            const uint32_t aux32     = (uint32_t) get_int_b2(bx->qs, 2*s + 1);
            const uint2 gp_lo        = grid64[qs8[t_half]];
            const uint2 gp_hi        = grid64[qs8[2 + t_half]];
            const uint32_t grid_lo   = t_odd ? gp_lo.y : gp_lo.x;
            const uint32_t grid_hi   = t_odd ? gp_hi.y : gp_hi.x;
            const uint32_t s8_lo     = mmq_few_unpack_ksigns8((uint8_t) (aux32 >> (7*t_half)));
            const uint32_t s8_hi     = mmq_few_unpack_ksigns8((uint8_t) (aux32 >> (7*(2 + t_half))));
            const uint32_t sign_lo   = t_odd ? (s8_lo >> 4) : (s8_lo & 0x0Fu);
            const uint32_t sign_hi   = t_odd ? (s8_hi >> 4) : (s8_hi & 0x0Fu);
            lo[r] = mmq_few_apply_signs4_iq(grid_lo, sign_lo);
            hi[r] = mmq_few_apply_signs4_iq(grid_hi, sign_hi);
            ls[r] = (int) ((aux32 >> 27) | 1u);
        }
        mmq_few_mma_add<GGML_TYPE_IQ2_XXS>(lo, hi, ls, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq2_xs(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t      = threadIdx.x % 4;
    const int t_half = t >> 1;
    const int t_odd  = t & 1;
    const uint2 * grid64 = (const uint2 *) iq2xs_grid;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_iq2_xs *) x[r])->d) * 0.125f;
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int sc_lo[2];
        int sc_hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq2_xs * bx = (const block_iq2_xs *) x[r];
            const uint16_t q_lo     = bx->qs[4*s + t_half];
            const uint16_t q_hi     = bx->qs[4*s + 2 + t_half];
            const uint2 gp_lo       = grid64[q_lo & 0x1FFu];
            const uint2 gp_hi       = grid64[q_hi & 0x1FFu];
            const uint32_t grid_lo  = t_odd ? gp_lo.y : gp_lo.x;
            const uint32_t grid_hi  = t_odd ? gp_hi.y : gp_hi.x;
            const uint32_t s8_lo    = mmq_few_unpack_ksigns8((uint8_t) (q_lo >> 9));
            const uint32_t s8_hi    = mmq_few_unpack_ksigns8((uint8_t) (q_hi >> 9));
            const uint32_t sign_lo  = t_odd ? (s8_lo >> 4) : (s8_lo & 0x0Fu);
            const uint32_t sign_hi  = t_odd ? (s8_hi >> 4) : (s8_hi & 0x0Fu);
            lo[r] = mmq_few_apply_signs4_iq(grid_lo, sign_lo);
            hi[r] = mmq_few_apply_signs4_iq(grid_hi, sign_hi);
            const int sc = bx->scales[s];
            sc_lo[r] = 2*(sc & 0x0F) + 1;
            sc_hi[r] = 2*(sc >> 4) + 1;
        }
        mmq_few_mma_k16_add<GGML_TYPE_IQ2_XS>(lo, hi, sc_lo, sc_hi, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq2_s(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t      = threadIdx.x % 4;
    const int t_half = t >> 1;
    const int t_odd  = t & 1;
    const uint2 * grid64 = (const uint2 *) iq2s_grid;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_iq2_s *) x[r])->d) * 0.125f;
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int sc_lo[2];
        int sc_hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq2_s * bx = (const block_iq2_s *) x[r];
            const int qh           = bx->qh[s];
            const uint8_t q_lo_b   = bx->qs[4*s + t_half];
            const uint8_t q_hi_b   = bx->qs[4*s + 2 + t_half];
            const uint2 gp_lo      = grid64[q_lo_b | ((qh << (8 - 2*t_half)) & 0x300)];
            const uint2 gp_hi      = grid64[q_hi_b | ((qh << (4 - 2*t_half)) & 0x300)];
            const uint32_t grid_lo = t_odd ? gp_lo.y : gp_lo.x;
            const uint32_t grid_hi = t_odd ? gp_hi.y : gp_hi.x;
            const uint8_t sb_lo    = bx->qs[QK_K/8 + 4*s + t_half];
            const uint8_t sb_hi    = bx->qs[QK_K/8 + 4*s + 2 + t_half];
            const uint32_t sign_lo = t_odd ? (sb_lo >> 4) : (sb_lo & 0x0Fu);
            const uint32_t sign_hi = t_odd ? (sb_hi >> 4) : (sb_hi & 0x0Fu);
            lo[r] = mmq_few_apply_signs4_iq(grid_lo, sign_lo);
            hi[r] = mmq_few_apply_signs4_iq(grid_hi, sign_hi);
            const int sc = bx->scales[s];
            sc_lo[r] = 2*(sc & 0x0F) + 1;
            sc_hi[r] = 2*(sc >> 4) + 1;
        }
        mmq_few_mma_k16_add<GGML_TYPE_IQ2_S>(lo, hi, sc_lo, sc_hi, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq3_xxs(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t      = threadIdx.x % 4;
    const int t_half = t >> 1;
    const int t_odd  = t & 1;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_iq3_xxs *) x[r])->d) * 0.25f;
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq3_xxs * bx = (const block_iq3_xxs *) x[r];
            const uint32_t aux32     = (uint32_t) get_int_b2(bx->qs, QK_K/16 + s);
            const uint32_t grid_lo   = iq3xxs_grid[bx->qs[8*s + t]];
            const uint32_t grid_hi   = iq3xxs_grid[bx->qs[8*s + 4 + t]];
            const uint32_t s8_lo     = mmq_few_unpack_ksigns8((uint8_t) (aux32 >> (7*t_half)));
            const uint32_t s8_hi     = mmq_few_unpack_ksigns8((uint8_t) (aux32 >> (7*(2 + t_half))));
            const uint32_t sign_lo   = t_odd ? (s8_lo >> 4) : (s8_lo & 0x0Fu);
            const uint32_t sign_hi   = t_odd ? (s8_hi >> 4) : (s8_hi & 0x0Fu);
            lo[r] = mmq_few_apply_signs4_iq(grid_lo, sign_lo);
            hi[r] = mmq_few_apply_signs4_iq(grid_hi, sign_hi);
            ls[r] = 2*(int) (aux32 >> 28) + 1;
        }
        mmq_few_mma_add<GGML_TYPE_IQ3_XXS>(lo, hi, ls, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq3_s(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_iq3_s *) x[r])->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq3_s * bx = (const block_iq3_s *) x[r];
            const int qh = bx->qh[s];
            // the values [4k, 4k + 4) of a sub-block come from grid entry k, with the signs in bits 4*(k%2) of byte k/2
            const int k_lo = t;
            const int k_hi = 4 + t;
            const int grid_lo = iq3s_grid[bx->qs[8*s + k_lo] | (((qh >> k_lo) & 1) << 8)];
            const int grid_hi = iq3s_grid[bx->qs[8*s + k_hi] | (((qh >> k_hi) & 1) << 8)];
            const int sign_lo = (bx->signs[4*s + k_lo/2] >> (4*(k_lo % 2))) & 0x0F;
            const int sign_hi = (bx->signs[4*s + k_hi/2] >> (4*(k_hi % 2))) & 0x0F;
            const int mask_lo = __vcmpne4(((sign_lo & 0x03) << 7) | ((sign_lo & 0x0C) << 21), 0x00000000);
            const int mask_hi = __vcmpne4(((sign_hi & 0x03) << 7) | ((sign_hi & 0x0C) << 21), 0x00000000);
            lo[r] = __vsub4(grid_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(grid_hi ^ mask_hi, mask_hi);
            ls[r] = 1 + 2*((bx->scales[s/2] >> (4*(s % 2))) & 0x0F);
        }
        mmq_few_mma_add<GGML_TYPE_IQ3_S>(lo, hi, ls, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

// The doubled E2M1 values of the 4 nibbles in the low 16 bits of q as int8, like get_int_from_table_16.
static __device__ __forceinline__ int mmq_few_e2m1_x4(const int q) {
    const uint32_t * table32 = (const uint32_t *) kvalues_fp4;
    const uint32_t low  = __byte_perm(table32[0], table32[1], q);
    const uint32_t high = __byte_perm(table32[2], table32[3], q);
    return __byte_perm(low, high, 0x3210 | ((q & 0x8888) >> 1));
}

// NVFP4 has a UE4M3 scale per 16 values: one k=16 MMA per half of a sub-block, the E2M1 values are converted to int8 with a table.
// Byte i of 16 values holds the values i and i + 8. Lane t takes the bytes 2t and 2t + 1, so src1 has the values 2t, 2t + 8, 2t + 1, 2t + 9 in this order (nvfp4_order in quantize.cu).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_nvfp4(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int ib = 0; ib < QK_K/QK_NVFP4; ++ib) {
        int   q[2][4];
        float sc[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_nvfp4 * bx = (const block_nvfp4 *) x[r] + ib;
#pragma unroll
            for (int j = 0; j < QK_NVFP4/QK_NVFP4_SUB; ++j) {
                q[r][j]  = mmq_few_e2m1_x4(*(const uint16_t *) (bx->qs + 8*j + 2*t));
            }
            // The 4 UE4M3 scales, not halved like in ggml_cuda_ue4m3_to_fp32 (the write-back halves). As there, the NaN codes 0x7F and 0xFF give 0.
#ifdef FP8_AVAILABLE
            // 2 scales per conversion
            uint32_t d4 = get_int_b4(bx->d, 0);
            const uint32_t nan = ((d4 & 0x7F7F7F7F) + 0x01010101) & 0x80808080; // 0x80 in the bytes 0x7F and 0xFF
            d4 &= ~(nan | (nan - (nan >> 7)));                                  // these bytes to 0
            const float2 s01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (d4 & 0xFFFF), __NV_E4M3)));
            const float2 s23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (d4 >> 16),    __NV_E4M3)));
            sc[r][0] = s01.x;
            sc[r][1] = s01.y;
            sc[r][2] = s23.x;
            sc[r][3] = s23.y;
#else
#pragma unroll
            for (int j = 0; j < QK_NVFP4/QK_NVFP4_SUB; ++j) {
                sc[r][j] = 2.0f*ggml_cuda_ue4m3_to_fp32(bx->d[j]);
            }
#endif // FP8_AVAILABLE
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int   lo[2]    = {q[0][2*h + 0], q[1][2*h + 0]};
            const int   hi[2]    = {q[0][2*h + 1], q[1][2*h + 1]};
            const float sc_lo[2] = {sc[0][2*h + 0], sc[1][2*h + 0]};
            const float sc_hi[2] = {sc[0][2*h + 1], sc[1][2*h + 1]};
            mmq_few_mma_k16_add<GGML_TYPE_NVFP4>(lo, hi, sc_lo, sc_hi, yf, 2*ib + h, sum);
        }
    }
}

// NVFP4 with 4-bit src1: one block scaled FP4 m16n8k64 MMA per block of 64 values, the 32 bit words of src0 and src1 are the MMA fragments.
// Lanes with t % 2 == 0 give the scales of row g, lanes with t % 2 == 1 those of row g + 8, see mma_block_scaled_fp4.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_nvfp4_fp4(const char * const (&x)[2], const mmq_few_y_fp4 (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const char * x_sc = t % 2 == 0 ? x[0] : x[1]; // x[t % 2] would put x into local memory

#pragma unroll
    for (int ib = 0; ib < QK_K/QK_NVFP4; ++ib) {
        const block_nvfp4 * bx0 = (const block_nvfp4 *) x[0] + ib;
        const block_nvfp4 * bx1 = (const block_nvfp4 *) x[1] + ib;
        tile<16, 8, int> A;
        A.x[0] = get_int_b4(bx0->qs, t);
        A.x[1] = get_int_b4(bx1->qs, t);
        A.x[2] = get_int_b4(bx0->qs, t + 4);
        A.x[3] = get_int_b4(bx1->qs, t + 4);
        const uint32_t scale_A = get_int_b4(((const block_nvfp4 *) x_sc + ib)->d, 0);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const int * qs = (const int *) &yf[c].qs[ib/2];
            tile<8, 8, int> B;
            B.x[0] = qs[2*(ib % 2) + 0];
            B.x[1] = qs[2*(ib % 2) + 1];
            const uint32_t scale_B = ((const int *) &yf[c].sc)[ib];
            mma_block_scaled_fp4<GGML_TYPE_NVFP4>(*(tile<16, 8, float> *) sum[c], A, B, scale_A, scale_B);
        }
    }
}

// The 2 E4M3 values in the low 16 bits of q as half2, exact.
static __device__ __forceinline__ int mmq_few_e4m3x2_to_half2(const int q) {
#ifdef FP8_AVAILABLE
    // sm_89 and newer: one instruction, older GPUs: software conversion in the CUDA headers
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (q & 0xFFFF), __NV_E4M3);
    return int(h.x) | (int(h.y) << 16);
#else
    // CUDA < 11.8 has no cuda_fp8.h
    const half2 h = __floats2half2_rn(ggml_cuda_f8_e4m3_to_fp32(q & 0xFF), ggml_cuda_f8_e4m3_to_fp32((q >> 8) & 0xFF));
    return *(const int *) &h;
#endif // FP8_AVAILABLE
}

// F8_E4M3: FP16 m16n8k16 MMAs with FP32 accumulation, the E4M3 values are converted to FP16. The scale of src1 is per unit and column.
// In each block of 64 values the lane takes the 16 bytes [16t, 16t + 16) of its rows, int j of them is MMA j. src1 has the same k order (MMQ_FEW_F16_INT4).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_f8(const char * const (&x)[2], const mmq_few_y_f16 (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    tile<16, 8, float> C[ncg];
#pragma unroll
    for (int b = 0; b < QK_K/64; ++b) {
        const int4 q0 = *(const int4 *) (x[0] + 64*b + 16*t);
        const int4 q1 = *(const int4 *) (x[1] + 64*b + 16*t);
        const int  q[2][4] = {{q0.x, q0.y, q0.z, q0.w}, {q1.x, q1.y, q1.z, q1.w}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // A: k = 2t, 2t + 1 of the rows g and g + 8 (low 16 bits), then k = 2t + 8, 2t + 9 (high 16 bits)
            tile<16, 8, half2> A;
            int * Ai = (int *) A.x;
            Ai[0] = mmq_few_e4m3x2_to_half2(q[0][j]);
            Ai[1] = mmq_few_e4m3x2_to_half2(q[1][j]);
            Ai[2] = mmq_few_e4m3x2_to_half2(q[0][j] >> 16);
            Ai[3] = mmq_few_e4m3x2_to_half2(q[1][j] >> 16);
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const int * h = (const int *) &yf[c].h[2*b + j/2];
                tile<8, 8, half2> B;
                int * Bi = (int *) B.x;
                Bi[0] = h[2*(j % 2) + 0];
                Bi[1] = h[2*(j % 2) + 1];
                mma(C[c], A, B);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        sum[c][0] += yf[c].d.x*C[c].x[0];
        sum[c][1] += yf[c].d.y*C[c].x[1];
        sum[c][2] += yf[c].d.x*C[c].x[2];
        sum[c][3] += yf[c].d.y*C[c].x[3];
    }
}

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4) {
        mmq_few_vec_dot_q8_0_iq4_nl<type, ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        mmq_few_vec_dot_q3_K<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        mmq_few_vec_dot_q45_K<type, ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        mmq_few_vec_dot_q6_K<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        mmq_few_vec_dot_iq2_xxs<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        mmq_few_vec_dot_iq2_xs<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        mmq_few_vec_dot_iq2_s<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        mmq_few_vec_dot_iq3_xxs<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        mmq_few_vec_dot_iq3_s<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        mmq_few_vec_dot_iq4_xs<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_NVFP4) {
        mmq_few_vec_dot_nvfp4<ncg>(x, yf, sum);
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
    }
}

// Writes the sums of a warp to dst, a tensor of type type_dst. Without has_ids, dst points to the sample and channel of the block.
template <ggml_type type, int ncg, int nmt, bool has_ids, bool fp4, ggml_type type_dst>
static __device__ __forceinline__ void mmq_few_write_back(
        const float (&sum)[nmt][ncg][4], ggml_cuda_float_type_t<type_dst> * dst, const int row0, const int nrows_x, const int ncols,
        const int ncols_dst, const int stride_col_dst, const int stride_channel_dst, const int * pair, const float * y_scale, const float scale_x) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
#pragma unroll
    for (int m = 0; m < nmt; ++m) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + MMQ_FEW_NROWS*m + tile<16, 8, int>::get_i(l);
                const int j = c*MMQ_FEW_NCOLS + tile<16, 8, int>::get_j(l);
                if (i < nrows_x && j < ncols) {
                    if constexpr (has_ids) {
                        const int   e   = pair[2 + j]; // token*n_expert_used + slot
                        const float val = type == GGML_TYPE_F8_E4M3 ? scale_x*sum[m][c][l] : sum[m][c][l];
                        dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(val);
                    } else if constexpr (type == GGML_TYPE_NVFP4) {
                        dst[int64_t(j)*stride_col_dst + i] = ggml_cuda_cast<dst_t>((fp4 ? y_scale[j]*scale_x : scale_x)*sum[m][c][l]);
                    } else if constexpr (type == GGML_TYPE_F8_E4M3) {
                        dst[int64_t(j)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(scale_x*sum[m][c][l]);
                    } else {
                        dst[int64_t(j)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(sum[m][c][l]);
                    }
                }
            }
        }
    }
    GGML_UNUSED_VARS(ncols_dst, stride_channel_dst, pair, y_scale, scale_x);
}

#endif // defined(CP_ASYNC_AVAILABLE)

// has_ids: MUL_MAT_ID, blockIdx.y is a pair of quantize_mmq_few_id, its expert is the src0 channel and dst dims 1 and 2 are slot and token.
// fp4: NVFP4 src0 with 4-bit src1, which has a scale per column in y_scale. x_scale is an optional scale of all of src0 (NVFP4, F8_E4M3).
template <ggml_type type, int ncg, int nmt, bool has_ids, bool fp4>
__launch_bounds__(MMQ_FEW_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_q_few(
        const char * x, const int4 * y_ptr, const float * y_scale, const float * x_scale, void * dst,
        const int nunits, const int nrows_x, const int ncols_dst, const int64_t stride_row_x, const int stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int stride_sample_dst, const bool x_is_constant, const int * pairs,
        const ggml_type type_dst) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int nwarps    = MMQ_FEW_NWARPS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == WARP_SIZE, "unsupported warp size");
    static_assert(!has_ids || (ncg == 1 && nmt == 1), "unsupported MUL_MAT_ID config");
    static_assert(!fp4 || (type == GGML_TYPE_NVFP4 && !has_ids), "4-bit src1 is only supported for NVFP4 MUL_MAT");

    constexpr bool f16_y = type == GGML_TYPE_F8_E4M3; // FP16 src1
    using y_frag_t = std::conditional_t<fp4, mmq_few_y_fp4, std::conditional_t<f16_y, mmq_few_y_f16, mmq_few_y_frag>>;
    constexpr int y_int4 = fp4 ? MMQ_FEW_FP4_INT4 : (f16_y ? MMQ_FEW_F16_INT4 : MMQ_FEW_Q8_1_INT4);

    constexpr int  unit_size    = mmq_few_unit_size(type);
    constexpr int  nrows        = nmt*MMQ_FEW_NROWS;
    constexpr int  nunits_stage = mmq_few_nunits_stage(type, ncg, nmt, fp4);
    constexpr int  nstages      = mmq_few_nstages(type);
    constexpr bool unaligned    = mmq_few_unaligned(type, nunits_stage);
    constexpr int  nchunks      = mmq_few_nchunks(type, nunits_stage);
    constexpr int  sram_stride  = mmq_few_sram_stride(type, nunits_stage);
    constexpr int  nbytes_stage = nrows*sram_stride;
    constexpr int  ncopies      = nrows*nchunks;
    static_assert(unit_size > 0, "unsupported type");

    extern __shared__ char data_mmq_few[];
    char * ring = data_mmq_few + threadIdx.y*nstages*nbytes_stage;

    const bool ksplit   = mmq_few_ksplit(has_ids, nunits);
    const int  row0_blk = blockIdx.x*(ksplit ? nrows : nwarps*nrows);
    const int  row0     = ksplit ? row0_blk : row0_blk + threadIdx.y*nrows;
    const int  iu_begin = ksplit ? nunits_stage*threadIdx.y : 0;
    const int  iu_step  = ksplit ? nunits_stage*nwarps : nunits_stage;

    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int nchannels   = gridDim.y;

    int ncols = ncols_dst;
    int64_t offset_dst = 0; // with has_ids, the pairs give the dst rows
    [[maybe_unused]] const int * pair = nullptr;
    if constexpr (has_ids) {
        ggml_cuda_pdl_sync(); // the pairs come from the preceding kernel
        pair  = pairs + channel_dst*MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        x += int64_t(pair[0])*stride_channel_x;
    } else {
        x   += int64_t(sample_dst/sample_ratio)*stride_sample_x + int64_t(channel_dst/channel_ratio)*stride_channel_x;
        offset_dst = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    }
    const int4 * GGML_CUDA_RESTRICT y = y_ptr + (int64_t(sample_dst)*nchannels + channel_dst)*nunits*ncg*y_int4;

    // No bounds check for the units, the gate makes nunits a multiple of nunits_stage.
    // The extra bytes of unaligned data are inside the allocation, which ggml aligns and pads to 128 bytes.
    auto load_stage = [&](const int stage, const int iu0) {
        const unsigned int dst_stage = ggml_cuda_cvta_generic_to_shared(ring + stage*nbytes_stage);
#pragma unroll
        for (int c0 = 0; c0 < ncopies; c0 += warp_size) {
            const int c  = c0 + threadIdx.x;
            const int i  = c / nchunks;
            const int ic = c % nchunks;
            if (ncopies % warp_size == 0 || c < ncopies) {
                const int row = min(row0 + i, nrows_x - 1);
                const char * src = x + int64_t(row)*stride_row_x + int64_t(iu0)*unit_size;
                if constexpr (unaligned) {
                    const int off = (uintptr_t) src % 16;
                    if (16*ic < off + nunits_stage*unit_size) {
                        cp_async_cg_16<0>(dst_stage + i*sram_stride + 16*ic, src - off + 16*ic);
                    }
                } else {
                    cp_async_cg_16<0>(dst_stage + i*sram_stride + 16*ic, src + 16*ic);
                }
            }
        }
    };

    // offsets of the rows of this lane from their 16 byte boundary
    int off_row[2*nmt] = {0};
    if constexpr (unaligned) {
#pragma unroll
        for (int r = 0; r < 2*nmt; ++r) {
            const int row = min(row0 + int(threadIdx.x)/4 + 8*r, nrows_x - 1);
            off_row[r] = (uintptr_t) (x + int64_t(row)*stride_row_x) % 16;
        }
    }

    // Only weights, which no preceding kernel writes, are read before the PDL wait.
    if (!x_is_constant) {
        ggml_cuda_pdl_sync();
    }

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    // DGX Spark DRAM serves the short row pieces of the stage copies slowly, so the rows of the block are first prefetched into L2 in address order.
    {
        const int     tid       = threadIdx.y*warp_size + threadIdx.x;
        const int     nrows_blk = min(ksplit ? nrows : nwarps*nrows, nrows_x - row0_blk);
        const int64_t row_bytes = int64_t(nunits)*unit_size;
        const bool    contig    = stride_row_x == row_bytes;
        for (int ir = 0; ir < (contig ? 1 : nrows_blk); ++ir) {
            const uintptr_t p0 = (uintptr_t) (x + int64_t(row0_blk + ir)*stride_row_x);
            const uintptr_t p1 = p0 + (contig ? nrows_blk*row_bytes : row_bytes);
            for (uintptr_t p = (p0 & ~uintptr_t(127)) + 128*tid; p < p1; p += 128*nwarps*warp_size) {
                ggml_cuda_prefetch_l2((const void *) p);
            }
        }
    }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

#pragma unroll
    for (int stage = 0; stage < nstages - 1; ++stage) {
        const int iu0 = iu_begin + stage*iu_step;
        if (iu0 < nunits) {
            load_stage(stage, iu0);
        }
        cp_async_commit_group();
    }
    if (x_is_constant) {
        ggml_cuda_pdl_sync();
    }

    auto load_y = [&](y_frag_t (&yf)[ncg], const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[c], y + (int64_t(iu)*ncg + c)*y_int4);
        }
    };

    // The next src1 fragments are loaded right after the MMAs that use the current ones, an earlier load is slower.
    y_frag_t yf[nunits_stage][ncg];
    if (iu_begin < nunits) {
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
            load_y(yf[k], iu_begin + k);
        }
    }

    float sum[nmt][ncg][4] = {{{0.0f}}};

    for (int iter = 0, iu0 = iu_begin; iu0 < nunits; ++iter, iu0 += iu_step) {
        const int iu_load = iu0 + (nstages - 1)*iu_step;
        if (iu_load < nunits) {
            load_stage((iter + nstages - 1) % nstages, iu_load);
        }
        cp_async_commit_group();

        const bool has_next = iu0 + iu_step < nunits;

        cp_async_wait_group<nstages - 1>();
        ggml_cuda_syncwarp();

        const char * xs = ring + (iter % nstages)*nbytes_stage;
        const int off_stage = unaligned ? (iu0*unit_size) % 16 : 0;
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                const char * const xr[2] = {
                    xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 0)*sram_stride + (off_row[2*m + 0] + off_stage) % 16 + k*unit_size,
                    xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 8)*sram_stride + (off_row[2*m + 1] + off_stage) % 16 + k*unit_size,
                };
                if constexpr (fp4) {
                    mmq_few_vec_dot_nvfp4_fp4<ncg>(xr, yf[k], sum[m]);
                } else if constexpr (f16_y) {
                    mmq_few_vec_dot_f8<ncg>(xr, yf[k], sum[m]);
                } else {
                    mmq_few_vec_dot<type, ncg>(xr, yf[k], sum[m]);
                }
            }
            if (has_next) {
                load_y(yf[k], iu0 + iu_step + k);
            }
        }

        ggml_cuda_syncwarp(); // the stage is overwritten in the next iteration
    }
    cp_async_wait_all();

    ggml_cuda_pdl_lc();

    // reduce the sums over the warps as one flat array
    if (ksplit) {
        constexpr int nsum = nmt*ncg*4;
        float * sum_flat = &sum[0][0][0];

        float * buf_sum = (float *) data_mmq_few;
        __syncthreads();
        if (threadIdx.y > 0) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                buf_sum[((threadIdx.y - 1)*nsum + i)*warp_size + threadIdx.x] = sum_flat[i];
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                sum_flat[i] += buf_sum[(w*nsum + i)*warp_size + threadIdx.x];
            }
        }
    }

    [[maybe_unused]] float scale_x = 1.0f;
    if constexpr (type == GGML_TYPE_NVFP4) {
        scale_x = (fp4 ? 1.0f : 0.5f)*(x_scale ? *x_scale : 1.0f); // 8-bit src1: halved here, as the decoder halves neither the UE4M3 scales nor the doubled E2M1 values
        if constexpr (fp4) {
            y_scale += (int64_t(sample_dst)*nchannels + channel_dst)*ncg*MMQ_FEW_NCOLS;
        }
    } else if constexpr (type == GGML_TYPE_F8_E4M3) {
        scale_x = x_scale ? x_scale[has_ids ? pair[0] : 0] : 1.0f;
    }

    // The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
    switch (type_dst) {
        case GGML_TYPE_F32:
            mmq_few_write_back<type, ncg, nmt, has_ids, fp4, GGML_TYPE_F32>(
                sum, (float *) dst + offset_dst, row0, nrows_x, ncols, ncols_dst, stride_col_dst, stride_channel_dst, pair, y_scale, scale_x);
            break;
        case GGML_TYPE_BF16:
            mmq_few_write_back<type, ncg, nmt, has_ids, fp4, GGML_TYPE_BF16>(
                sum, (nv_bfloat16 *) dst + offset_dst, row0, nrows_x, ncols, ncols_dst, stride_col_dst, stride_channel_dst, pair, y_scale, scale_x);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }
#else
    GGML_UNUSED_VARS(x, y_ptr, y_scale, x_scale, dst, nunits, nrows_x, ncols_dst, stride_row_x, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_dst, x_is_constant, pairs, type_dst);
    NO_DEVICE_CODE;
#endif // defined(CP_ASYNC_AVAILABLE)
}

// AMD version for up to 16 src1 columns, with MFMA on CDNA and WMMA on RDNA3 and RDNA4.
// The warps of a block split K in units of 256 values. A lane loads the raw src0 data of its row and decodes the values of its MMA fragments.
// The lane goes through a unit in MMQ_FEW_HIP_NSTEP steps of one sub-block of 32 values, MMQ_FEW_HIP_NI ints per step:
//   CDNA:  the multi-block MFMAs multiply a different sub-block per block, the lane group g = l/16 decodes 2 sub-blocks.
//          ncg == 0: 4-block MFMA 16x16x4 for 16 src1 columns. ncg > 0: 16-block MFMA 4x4x4 for 4*ncg src1 columns.
//          With few columns the 16-block MFMA saves most of the work on C, with 16 columns it needs 4 times the MFMAs and registers.
//   RDNA3: the WMMA needs the same A and B in both half-warps, a lane decodes all 8 sub-blocks.
//   RDNA4: the lane half h = l/16 decodes the half of each sub-block that its WMMA fragments hold.
// The src0 scales of a sub-block are applied to the int32 MMA results, the src1 scales come through the LDS of the warp.

static constexpr __host__ __device__ bool mmq_few_hip_supported(const ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

static constexpr int MMQ_FEW_HIP_MAX_NWARPS = 8;

#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

#if defined(AMD_MFMA_AVAILABLE)
static constexpr int MMQ_FEW_HIP_NSTEP = 2; // sub-blocks per lane and unit
static constexpr int MMQ_FEW_HIP_NI    = 8; // ints per sub-block and lane
static constexpr int MMQ_FEW_HIP_NCB   = 4; // C registers per lane, block and column group
static constexpr int MMQ_FEW_HIP_NDS   = 1; // float4 of src1 d and sum per lane and unit

template <int ncg>
using mmq_few_hip_tile_ab = tile_blocks<ncg == 0 ? 4 : 16, ncg == 0 ? 16 : 4, 1, int>;
template <int ncg>
using mmq_few_hip_tile_c  = tile_blocks<ncg == 0 ? 4 : 16, ncg == 0 ? 16 : 4, ncg == 0 ? 16 : 4, int, DATA_LAYOUT_J_MAJOR>;
#else
static constexpr int MMQ_FEW_HIP_NSTEP = 8;
#if defined(AMD_WMMA_256B_AVAILABLE)
static constexpr int MMQ_FEW_HIP_NI    = 8;
template <int ncg>
using mmq_few_hip_tile_ab = tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
#else
static constexpr int MMQ_FEW_HIP_NI    = 4;
template <int ncg>
using mmq_few_hip_tile_ab = tile<16, 4, int, DATA_LAYOUT_I_MAJOR>;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
static constexpr int MMQ_FEW_HIP_NCB   = 8;
static constexpr int MMQ_FEW_HIP_NDS   = 2;

template <int ncg>
using mmq_few_hip_tile_c = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
#endif // defined(AMD_MFMA_AVAILABLE)

// ints of A and B per lane and MMA
static constexpr int MMQ_FEW_HIP_NE = mmq_few_hip_tile_ab<0>::ne;

template <int ncg>
static constexpr int mmq_few_hip_ncgr() {
    return ncg == 0 ? 1 : ncg;
}

// sum registers per lane and tile
template <int ncg>
static constexpr int mmq_few_hip_nc() {
    return mmq_few_hip_ncgr<ncg>()*MMQ_FEW_HIP_NCB;
}

// blocks of C
template <int ncg>
static constexpr int mmq_few_hip_nblk() {
#if defined(AMD_MFMA_AVAILABLE)
    return ncg == 0 ? 4 : 1;
#else
    return 1;
#endif // defined(AMD_MFMA_AVAILABLE)
}

// CDNA ncg == 0 and RDNA: the row is l%16. CDNA ncg > 0: lane l has block l/4, 16 lanes hold 4 rows and 4 lane groups.
// A row then takes fewer L1 cache lines per 16 lanes.
template <int ncg>
static __device__ __forceinline__ int mmq_few_hip_row() {
#if defined(AMD_MFMA_AVAILABLE)
    return ncg == 0 ? threadIdx.x % 16 : 4*(threadIdx.x / 16) + threadIdx.x % 4;
#else
    return threadIdx.x % 16;
#endif // defined(AMD_MFMA_AVAILABLE)
}

// CDNA: the lane group, which decodes the sub-blocks of one block of C. RDNA: the half of the warp.
template <int ncg>
static __device__ __forceinline__ int mmq_few_hip_slot() {
#if defined(AMD_MFMA_AVAILABLE)
    return ncg == 0 ? threadIdx.x / 16 : (threadIdx.x / 4) % 4;
#else
    return threadIdx.x / 16;
#endif // defined(AMD_MFMA_AVAILABLE)
}

// the src1 column of sum register v, with the 16-block MFMA only lane group 0 stores the reduced sums
template <int ncg>
static __device__ __forceinline__ int mmq_few_hip_col(const int v) {
#if defined(AMD_MFMA_AVAILABLE)
    return ncg == 0 ? 4*(threadIdx.x / 16) + v : v;
#else
    return mmq_few_hip_tile_c<ncg>::get_i(v);
#endif // defined(AMD_MFMA_AVAILABLE)
}
template <int ncg>
static __device__ __forceinline__ bool mmq_few_hip_store_ok() {
    return ncg == 0 || mmq_few_hip_slot<ncg>() == 0;
}

// the sub-block of step k of lane group g
template <ggml_type type>
static __device__ __forceinline__ int mmq_few_hip_sub(const int g, const int k) {
#if defined(AMD_MFMA_AVAILABLE)
    return type == GGML_TYPE_Q6_K ? 4*(g/2) + 2*k + g % 2 : 2*g + k;
#else
    GGML_UNUSED(g);
    return k;
#endif // defined(AMD_MFMA_AVAILABLE)
}

// the lane group of the sub-blocks in block bb of C
template <int ncg>
static __device__ __forceinline__ int mmq_few_hip_sb(const int bb) {
    return ncg == 0 ? bb : mmq_few_hip_slot<ncg>();
}

// C = A @ B over n ints of A and B per lane
template <int ncg, int n>
static __device__ __forceinline__ void mmq_few_hip_mma(mmq_few_hip_tile_c<ncg> & C, const int * a, const int * b) {
#pragma unroll
    for (int l = 0; l < C.ne; ++l) {
        C.x[l] = 0;
    }
#pragma unroll
    for (int i = 0; i < n; i += MMQ_FEW_HIP_NE) {
        mmq_few_hip_tile_ab<ncg> A;
        mmq_few_hip_tile_ab<ncg> B;
#pragma unroll
        for (int e = 0; e < MMQ_FEW_HIP_NE; ++e) {
            A.x[e] = a[i + e];
            B.x[e] = b[i + e];
        }
        mma(C, A, B);
    }
}

// n ints from the 4 byte aligned p
template <int n>
static __device__ __forceinline__ void mmq_few_hip_load_ints(int * dst, const int * p) {
    __builtin_memcpy(dst, __builtin_assume_aligned(p, 4), n*sizeof(int));
}

// The raw src0 data of a lane for one unit and tile, loaded one unit ahead of its use (nstages == 2).
// With the 2 byte aligned Q6_K the decoder shifts the 4 byte aligned words by the offset w[nw - 1].
template <ggml_type type>
static constexpr int mmq_few_hip_x_nw() {
    constexpr int NI = MMQ_FEW_HIP_NI;
    constexpr int NG = MMQ_FEW_HIP_NSTEP/2; // pairs of sub-blocks per lane
    switch (type) {
        case GGML_TYPE_Q4_K:   return 4 + NG*NI;          // header, qs
        case GGML_TYPE_Q5_K:   return 4 + NG*NI + NI;     // header, qs, qh
        case GGML_TYPE_Q8_0:   return NI == 4 ? 36 : 17*NG;
        case GGML_TYPE_IQ4_NL: return NI == 4 ? 36 :  9*NG;
        case GGML_TYPE_MXFP4:  return NG == 1 ?  9 : 34;
        case GGML_TYPE_Q6_K:   return NI == 4 ? 43 : NG == 1 ? 25 : 55;
        default:               return 1;
    }
}

template <ggml_type type>
struct mmq_few_hip_x {
    int w[mmq_few_hip_x_nw<type>()];
};

// Q4_K, Q5_K: the qs of pair j of sub-blocks at w[4 + NI*j], the qh at w[4 + NG*NI].
// Q8_0, IQ4_NL: the blocks 2j and 2j + 1. Q8_0 on RDNA4: the qs of the half at w[9j] (5 words) and w[9j + 5] (4 words).
// MXFP4: CDNA: the 9 words with the blocks 2g and 2g + 1, they start at byte 2*(g % 2). RDNA: the whole unit, block b at byte 17b.
// Q6_K CDNA: ql (9 words), qh (9), scales (5), d and offset. RDNA3: words [0, 52) of the block, the last scale word, d and offset.
// Q6_K RDNA4: the 2 pieces of 8 bytes of the half of each ql and qh pair, 3 words each, then the scales, d and offset.
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_hip_load_x(mmq_few_hip_x<type> & xr, const char * x) {
    constexpr int NI = MMQ_FEW_HIP_NI;
    constexpr int NG = MMQ_FEW_HIP_NSTEP/2;
    const int g = mmq_few_hip_slot<ncg>();
    // byte offset of the data of the lane in a pair of sub-blocks resp. the pair of the lane group
    const int h16 = NI == 4 ? 16*g : 0;
    const int pg  = NG == 1 ? g : 0;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
        const block_t * bx = (const block_t *) __builtin_assume_aligned(x, 16);
        mmq_few_hip_load_ints<4>(xr.w, (const int *) bx); // dm and the 12 scale bytes
#pragma unroll
        for (int j = 0; j < NG; ++j) {
#pragma unroll
            for (int i = 0; i < NI; i += 4) {
                mmq_few_hip_load_ints<4>(xr.w + 4 + NI*j + i, (const int *) (bx->qs + 32*(pg + j) + h16) + i);
            }
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
#pragma unroll
            for (int i = 0; i < NI; i += 4) {
                mmq_few_hip_load_ints<4>(xr.w + 4 + NG*NI + i, (const int *) (bx->qh + h16) + i);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        // the pairs of blocks of 34 bytes at word 17j
        const int * p = (const int *) __builtin_assume_aligned(x, 16) + 17*pg;
#pragma unroll
        for (int j = 0; j < NG; ++j) {
            if constexpr (NI == 4) {
                // the qs [16h, 16h + 16) of block 2j at byte 16h + 2, the ones of block 2j + 1 at byte 36 + 16h
                mmq_few_hip_load_ints<5>(xr.w + 9*j + 0, p + 17*j + 4*g);
                mmq_few_hip_load_ints<4>(xr.w + 9*j + 5, p + 17*j + 9 + 4*g);
            } else {
                mmq_few_hip_load_ints<4>(xr.w + 17*j +  0, p + 17*j +  0);
                mmq_few_hip_load_ints<4>(xr.w + 17*j +  4, p + 17*j +  4);
                mmq_few_hip_load_ints<4>(xr.w + 17*j +  8, p + 17*j +  8);
                mmq_few_hip_load_ints<4>(xr.w + 17*j + 12, p + 17*j + 12);
                xr.w[17*j + 16] = p[17*j + 16];
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        // the pairs of blocks of 18 bytes at word 9j, both halves of RDNA4 need all qs for their nibble
        constexpr int NP = NI == 4 ? 4 : NG;
        const int * p = (const int *) __builtin_assume_aligned(x, 16) + 9*pg;
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            mmq_few_hip_load_ints<4>(xr.w + 9*j + 0, p + 9*j + 0);
            mmq_few_hip_load_ints<4>(xr.w + 9*j + 4, p + 9*j + 4);
            xr.w[9*j + 8] = p[9*j + 8];
        }
    } else if constexpr (type == GGML_TYPE_MXFP4) {
        // blocks of 17 bytes, the units are 4 byte aligned
        const int * p = (const int *) x;
        if constexpr (NG == 1) {
            p += 17*(g/2) + 8*(g % 2);
            mmq_few_hip_load_ints<4>(xr.w + 0, p + 0);
            mmq_few_hip_load_ints<4>(xr.w + 4, p + 4);
            xr.w[8] = p[8];
        } else {
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                mmq_few_hip_load_ints<4>(xr.w + i, p + i);
            }
            mmq_few_hip_load_ints<2>(xr.w + 32, p + 32);
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        // Q6_K units are only 2 byte aligned: read 4 byte aligned words, the decoder shifts them by the offset
        constexpr int nw  = mmq_few_hip_x_nw<type>();
        const int     off = (uintptr_t) x % 4;
        const int *   p   = (const int *) (x - off);
        if constexpr (NI == 4) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { // ql: pair e/2, piece e%2
                mmq_few_hip_load_ints<3>(xr.w + 3*e, p + 8*(e/2) + 4*(e % 2) + 2*g);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) { // qh
                mmq_few_hip_load_ints<3>(xr.w + 24 + 3*e, p + 32 + 8*(e/2) + 4*(e % 2) + 2*g);
            }
            mmq_few_hip_load_ints<4>(xr.w + 36, p + 48);
        } else if constexpr (NG == 1) {
            mmq_few_hip_load_ints<9>(xr.w +  0, p + 8*g);           // ql bytes [32g, 32g + 32)
            mmq_few_hip_load_ints<9>(xr.w +  9, p + 32 + 8*(g/2));  // qh bytes [32*(g/2), 32*(g/2) + 32)
            mmq_few_hip_load_ints<4>(xr.w + 18, p + 48);            // scales
        } else {
            mmq_few_hip_load_ints<48>(xr.w, p);
            mmq_few_hip_load_ints<4>(xr.w + 48, p + 48);
        }
        xr.w[nw - 3] = p[off == 0 ? 51 : 52]; // only used with off == 2, stays inside the unit
        xr.w[nw - 2] = *(const uint16_t *) &((const block_q6_K *) x)->d;
        xr.w[nw - 1] = off;
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
    }
}

// The src1 data of a lane for one unit, see quantize.cuh. The columns beyond ne1 are zero.
// The d and sum values of a unit are read with 1 (CDNA) resp. 2 (RDNA) loads per lane, then go through the LDS of the warp to the lanes that need them.
template <int ncg>
struct mmq_few_hip_y {
    int    qs[mmq_few_hip_ncgr<ncg>()][MMQ_FEW_HIP_NSTEP][MMQ_FEW_HIP_NI]; // B of step k of column group cg in qs[cg][k]
    float4 ds[MMQ_FEW_HIP_NDS];
};

template <int ncg>
static __device__ __forceinline__ void mmq_few_hip_load_y(mmq_few_hip_y<ncg> & yr, const int4 * y) {
#if defined(AMD_MFMA_AVAILABLE)
    if constexpr (ncg == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int4 q = y[k*64 + threadIdx.x];
            yr.qs[0][k/2][4*(k % 2) + 0] = q.x;
            yr.qs[0][k/2][4*(k % 2) + 1] = q.y;
            yr.qs[0][k/2][4*(k % 2) + 2] = q.z;
            yr.qs[0][k/2][4*(k % 2) + 3] = q.w;
        }
    } else {
        // 16 consecutive lanes read 256 consecutive bytes, 4 lane groups of 4 columns
#pragma unroll
        for (int cg = 0; cg < ncg; ++cg) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int4 q = y[((cg*2 + c)*2 + k)*16 + threadIdx.x % 16];
                    yr.qs[cg][c][4*k + 0] = q.x;
                    yr.qs[cg][c][4*k + 1] = q.y;
                    yr.qs[cg][c][4*k + 2] = q.z;
                    yr.qs[cg][c][4*k + 3] = q.w;
                }
            }
        }
    }
#else
    const int m = threadIdx.x % 16;
    const int h = threadIdx.x / 16;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#pragma unroll
        for (int k = 0; k < MMQ_FEW_HIP_NI/4; ++k) {
            const int4 q = y[(s*MMQ_FEW_HIP_NCOLS + m)*2 + (MMQ_FEW_HIP_NI == 8 ? k : h)];
            yr.qs[0][s][4*k + 0] = q.x;
            yr.qs[0][s][4*k + 1] = q.y;
            yr.qs[0][s][4*k + 2] = q.z;
            yr.qs[0][s][4*k + 3] = q.w;
        }
    }
#endif // defined(AMD_MFMA_AVAILABLE)
#pragma unroll
    for (int k = 0; k < MMQ_FEW_HIP_NDS; ++k) {
        yr.ds[k] = ((const float4 *) (y + 256))[k*ggml_cuda_get_physical_warp_size() + threadIdx.x];
    }
}

// ds[4*s + k]: d of sub-block s of the columns 4k + r (CDNA) resp. of the C registers 4*(k % 2) + r of half k/2 (RDNA), ds[32 + 4*s + k]: sum (DS4)
template <int ncg>
static __device__ __forceinline__ const float4 * mmq_few_hip_store_ds(const mmq_few_hip_y<ncg> & yr, float4 * ds_warp) {
    __builtin_amdgcn_wave_barrier(); // the previous unit is read
#pragma unroll
    for (int k = 0; k < MMQ_FEW_HIP_NDS; ++k) {
        ds_warp[k*ggml_cuda_get_physical_warp_size() + threadIdx.x] = yr.ds[k];
    }
    __builtin_amdgcn_wave_barrier();
    return ds_warp;
}

// the d (o == 0) or sum (o == 32) of sub-block s for the C registers of a block of column group cg
template <int ncg>
static __device__ __forceinline__ void mmq_few_hip_get_ds(const float4 * ds, const int o, const int s, const int cg, float (&v)[MMQ_FEW_HIP_NCB]) {
#if defined(AMD_MFMA_AVAILABLE)
    const float4 a = ds[o + 4*s + (ncg == 0 ? threadIdx.x / 16 : cg)];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
#else
    GGML_UNUSED(cg);
    const float4 a = ds[o + 4*s + 2*(threadIdx.x / 16) + 0];
    const float4 b = ds[o + 4*s + 2*(threadIdx.x / 16) + 1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
#endif // defined(AMD_MFMA_AVAILABLE)
}

// vec_dot: one unit of 256 values of a tile of 16 rows.
// Step k decodes the ints b of sub-block mmq_few_hip_sub(slot, k) of the lane, block bb of C then holds sub-block mmq_few_hip_sub(mmq_few_hip_sb(bb), k).

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_hip_vec_dot_q45_K(
        const mmq_few_hip_x<type> & xr, const mmq_few_hip_y<ncg> & yr, const float4 * ds, float (&sum)[mmq_few_hip_nc<ncg>()]) {
    constexpr int NI   = MMQ_FEW_HIP_NI;
    constexpr int NG   = MMQ_FEW_HIP_NSTEP/2;
    constexpr int NCB  = MMQ_FEW_HIP_NCB;
    constexpr int ncgr = mmq_few_hip_ncgr<ncg>();
    const int g = mmq_few_hip_slot<ncg>();
    const int  * w         = xr.w;
    const int    scales[3] = {w[1], w[2], w[3]};
    const int    sc[2]     = {unpack_scales_q45_K(scales, 0), unpack_scales_q45_K(scales, 1)};
    const int    mn[2]     = {unpack_scales_q45_K(scales, 2), unpack_scales_q45_K(scales, 3)};
    const float2 dm        = __half22float2(*(const half2 *) &w[0]);

    float sum_d[ncgr][NCB] = {};
    float sum_m[ncgr][NCB] = {};
#pragma unroll
    for (int k = 0; k < MMQ_FEW_HIP_NSTEP; ++k) {
        int b[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            b[i] = (w[4 + NI*(k/2) + i] >> (4*(k % 2))) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_K) {
                // bit s of qh holds the high bit of sub-block s
                b[i] |= ((w[4 + NG*NI + i] >> mmq_few_hip_sub<type>(g, k)) & 0x01010101) << 4;
            }
        }
#pragma unroll
        for (int cg = 0; cg < ncgr; ++cg) {
            mmq_few_hip_tile_c<ncg> C;
            mmq_few_hip_mma<ncg, NI>(C, yr.qs[cg][k], b);
#pragma unroll
            for (int bb = 0; bb < mmq_few_hip_nblk<ncg>(); ++bb) {
                const int s  = mmq_few_hip_sub<type>(mmq_few_hip_sb<ncg>(bb), k);
                const int ls = ((s < 4 ? sc[0] : sc[1]) >> (8*(s % 4))) & 0xFF;
                float dy[NCB];
                mmq_few_hip_get_ds<ncg>(ds, 0, s, cg, dy);
#pragma unroll
                for (int r = 0; r < NCB; ++r) {
                    sum_d[cg][r] += dy[r] * float(__mul24(C.x[NCB*bb + r], ls));
                }
            }
        }
    }
    // the mins of the sub-blocks of the C registers
#pragma unroll
    for (int k = 0; k < MMQ_FEW_HIP_NSTEP; ++k) {
#pragma unroll
        for (int bb = 0; bb < mmq_few_hip_nblk<ncg>(); ++bb) {
            const int   s = mmq_few_hip_sub<type>(mmq_few_hip_sb<ncg>(bb), k);
            const float m = ((s < 4 ? mn[0] : mn[1]) >> (8*(s % 4))) & 0xFF;
#pragma unroll
            for (int cg = 0; cg < ncgr; ++cg) {
                float sy[NCB];
                mmq_few_hip_get_ds<ncg>(ds, 32, s, cg, sy);
#pragma unroll
                for (int r = 0; r < NCB; ++r) {
                    sum_m[cg][r] += m * sy[r];
                }
            }
        }
    }
#pragma unroll
    for (int cg = 0; cg < ncgr; ++cg) {
#pragma unroll
        for (int r = 0; r < NCB; ++r) {
            sum[NCB*cg + r] += dm.x*sum_d[cg][r] - dm.y*sum_m[cg][r];
        }
    }
}

// Q6_K has a scale per 16 values: one MMA chain per half of a sub-block.
// Sub-block s = 4n + j has the ql of pair 2n + j%2 of 32 bytes, nibble j/2, and the 2 bit field j of qh pair n.
template <int ncg>
static __device__ __forceinline__ void mmq_few_hip_vec_dot_q6_K(
        const mmq_few_hip_x<GGML_TYPE_Q6_K> & xr, const mmq_few_hip_y<ncg> & yr, const float4 * ds, float (&sum)[mmq_few_hip_nc<ncg>()]) {
    constexpr int NI   = MMQ_FEW_HIP_NI;
    constexpr int NCB  = MMQ_FEW_HIP_NCB;
    constexpr int ncgr = mmq_few_hip_ncgr<ncg>();
    constexpr int nw   = mmq_few_hip_x_nw<GGML_TYPE_Q6_K>();
    constexpr int NQL  = MMQ_FEW_HIP_NSTEP/2; // ql pairs per lane
    constexpr int NQH  = MMQ_FEW_HIP_NSTEP/4; // qh pairs per lane, 1 on CDNA
    const int g = mmq_few_hip_slot<ncg>();
    const int * w   = xr.w;
    const int   off = w[nw - 1];
    int ql[NQL][NI];
    int qh[NQH > 0 ? NQH : 1][NI];
    int sc[4];
    if constexpr (NI == 4) {
        // RDNA4: the ints [2h, 2h + 2) and [4 + 2h, 4 + 2h + 2) of the sub-block, the order of the src1 data of Q6_K
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            ql[e/2][2*(e % 2) + 0] = __builtin_amdgcn_alignbyte(w[3*e + 1], w[3*e + 0], off);
            ql[e/2][2*(e % 2) + 1] = __builtin_amdgcn_alignbyte(w[3*e + 2], w[3*e + 1], off);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            qh[e/2][2*(e % 2) + 0] = __builtin_amdgcn_alignbyte(w[24 + 3*e + 1], w[24 + 3*e + 0], off);
            qh[e/2][2*(e % 2) + 1] = __builtin_amdgcn_alignbyte(w[24 + 3*e + 2], w[24 + 3*e + 1], off);
        }
        const int ws[5] = {w[36], w[37], w[38], w[39], w[nw - 3]};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sc[i] = __builtin_amdgcn_alignbyte(ws[i + 1], ws[i], off);
        }
    } else {
        // CDNA: ql at w[0], qh at w[9], scales at w[18]. RDNA3: ql at w[0], qh at w[32], scales at w[48].
        constexpr int oh = NQL == 1 ?  9 : 32;
        constexpr int os = NQL == 1 ? 18 : 48;
#pragma unroll
        for (int j = 0; j < NQL; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ql[j][i] = __builtin_amdgcn_alignbyte(w[8*j + i + 1], w[8*j + i], off);
            }
        }
#pragma unroll
        for (int j = 0; j < (NQH > 0 ? NQH : 1); ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qh[j][i] = __builtin_amdgcn_alignbyte(w[oh + 8*j + i + 1], w[oh + 8*j + i], off);
            }
        }
        const int ws[5] = {w[os], w[os + 1], w[os + 2], w[os + 3], w[nw - 3]};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sc[i] = __builtin_amdgcn_alignbyte(ws[i + 1], ws[i], off);
        }
    }
    const float d = __half2float(__ushort_as_half((unsigned short) w[nw - 2]));

    float sum_d[ncgr][NCB] = {};
#pragma unroll
    for (int k = 0; k < MMQ_FEW_HIP_NSTEP; ++k) {
        // CDNA: the pair of the lane group, nibble k. RDNA: sub-block k.
        const int jl     = NQL == 1 ? 0 : 2*(k/4) + k % 2;
        const int jh     = NQL == 1 ? 0 : k/4;
        const int nibble = NQL == 1 ? k : (k % 4)/2;
        const int field  = mmq_few_hip_sub<GGML_TYPE_Q6_K>(g, k) % 4;
        int b[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            b[i] = __vsub4(((ql[jl][i] >> (4*nibble)) & 0x0F0F0F0F) | (((qh[jh][i] >> (2*field)) & 0x03030303) << 4), 0x20202020);
        }
#pragma unroll
        for (int cg = 0; cg < ncgr; ++cg) {
            mmq_few_hip_tile_c<ncg> C_lo;
            mmq_few_hip_tile_c<ncg> C_hi;
            mmq_few_hip_mma<ncg, NI/2>(C_lo, yr.qs[cg][k] + 0,    b + 0);
            mmq_few_hip_mma<ncg, NI/2>(C_hi, yr.qs[cg][k] + NI/2, b + NI/2);
#pragma unroll
            for (int bb = 0; bb < mmq_few_hip_nblk<ncg>(); ++bb) {
                const int s     = mmq_few_hip_sub<GGML_TYPE_Q6_K>(mmq_few_hip_sb<ncg>(bb), k);
                const int sc2   = s < 2 ? sc[0] : s < 4 ? sc[1] : s < 6 ? sc[2] : sc[3];
                const int scs   = sc2 >> (16*(s % 2)); // the scales 2s and 2s + 1
                const int sc_lo = (int8_t) (scs >> 0);
                const int sc_hi = (int8_t) (scs >> 8);
                float dy[NCB];
                mmq_few_hip_get_ds<ncg>(ds, 0, s, cg, dy);
#pragma unroll
                for (int r = 0; r < NCB; ++r) {
                    sum_d[cg][r] += dy[r] * float(__mul24(C_lo.x[NCB*bb + r], sc_lo) + __mul24(C_hi.x[NCB*bb + r], sc_hi));
                }
            }
        }
    }
#pragma unroll
    for (int cg = 0; cg < ncgr; ++cg) {
#pragma unroll
        for (int r = 0; r < NCB; ++r) {
            sum[NCB*cg + r] += d*sum_d[cg][r];
        }
    }
}

// Q8_0, IQ4_NL and MXFP4 have a block with its own d per 32 values. On CDNA with ncg == 0 the d of the other lane groups come from their lanes.
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_hip_vec_dot_q8_0_iq4_nl(
        const mmq_few_hip_x<type> & xr, const mmq_few_hip_y<ncg> & yr, const float4 * ds, float (&sum)[mmq_few_hip_nc<ncg>()]) {
    constexpr int NI   = MMQ_FEW_HIP_NI;
    constexpr int NG   = MMQ_FEW_HIP_NSTEP/2; // pairs of blocks per lane
    constexpr int NCB  = MMQ_FEW_HIP_NCB;
    constexpr int ncgr = mmq_few_hip_ncgr<ncg>();
    constexpr int nblk = mmq_few_hip_nblk<ncg>();
    // the 4 byte words of a pair of blocks, the d of the first block in the low half of word 0, the qs follow it
    constexpr int nw = type == GGML_TYPE_Q8_0 ? 17 : 9;
    constexpr int nq = nw/2; // qs words per block, the second block starts at word nq
    const int h = threadIdx.x / 16;
    const int * w = xr.w;
    // MXFP4 on CDNA: the byte offset of the blocks of the lane group in w
    [[maybe_unused]] const int o = 2*(mmq_few_hip_slot<ncg>() % 2);

    // CDNA: dx[bb] holds the d of the blocks of lane group bb. RDNA: dx[j] holds the d of pair j.
    constexpr int ndx = NG == 1 ? nblk : NG;
    float2 dx[ndx];
#pragma unroll
    for (int j = 0; j < ndx; ++j) {
        if constexpr (type == GGML_TYPE_MXFP4) {
            // the e of the 2 blocks in bytes 0 and 1, the d is e times 0.5 as kvalues_mxfp4 holds twice the values
            int ee;
            if constexpr (NG == 1) {
                ee = ((w[0] >> (8*o)) & 0xFF) | (((w[4] >> (8*o + 8)) & 0xFF) << 8);
                if constexpr (ncg == 0) {
                    ee = ggml_cuda_shfl(ee, 16*j + threadIdx.x % 16);
                }
            } else {
                const int nb0 = 34*j;
                const int nb1 = 34*j + 17;
                ee = ((w[nb0/4] >> (8*(nb0 % 4))) & 0xFF) | (((w[nb1/4] >> (8*(nb1 % 4))) & 0xFF) << 8);
            }
            dx[j] = make_float2(ggml_cuda_e8m0_to_fp32(ee & 0xFF)*0.5f, ggml_cuda_e8m0_to_fp32((ee >> 8) & 0xFF)*0.5f);
        } else {
            int dd;
            if constexpr (type == GGML_TYPE_Q8_0 && NI == 4) {
                // half 0 has the d of block 2j in the low bytes of its word 9j, half 1 the d of block 2j + 1 in the high bytes of its word 9j + 4
                const int mine  = h == 0 ? w[9*j] : w[9*j + 4];
                const int other = ggml_cuda_shfl_xor(mine, 16);
                dd = ((h == 0 ? mine : other) & 0x0000FFFF) | ((h == 0 ? other : mine) & 0xFFFF0000);
            } else {
                const int jw = NG == 1 ? 0 : j;
                dd = (w[nw*jw] & 0x0000FFFF) | (w[nw*jw + nq] & 0xFFFF0000);
                if constexpr (NG == 1 && ncg == 0) {
                    dd = ggml_cuda_shfl(dd, 16*j + threadIdx.x % 16);
                }
            }
            dx[j] = __half22float2(*(const half2 *) &dd);
        }
    }

#pragma unroll
    for (int k = 0; k < MMQ_FEW_HIP_NSTEP; ++k) {
        const int j = k/2; // pair
        const int c = k % 2; // block in pair
        int b[NI];
        if constexpr (type == GGML_TYPE_Q8_0 && NI == 4) {
            if (c == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    b[i] = __builtin_amdgcn_alignbyte(w[9*j + i + 1], w[9*j + i], 2);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    b[i] = w[9*j + 5 + i];
                }
            }
        } else {
            // the 16 qs bytes of IQ4_NL and MXFP4 hold the values [0, 16) in the low and [16, 32) in the high nibbles
            constexpr int nqi = type == GGML_TYPE_Q8_0 ? 8 : 4;
            const int8_t * table = type == GGML_TYPE_MXFP4 ? kvalues_mxfp4 : kvalues_iq4nl;
            int q[nqi];
#pragma unroll
            for (int i = 0; i < nqi; ++i) {
                if constexpr (type == GGML_TYPE_MXFP4 && NG == 1) {
                    // the qs of block c at byte 17c + 1 + o
                    q[i] = c == 0 ? __builtin_amdgcn_alignbyte(w[i + 1], w[i], o + 1) :
                           o == 0 ? __builtin_amdgcn_alignbyte(w[i + 5], w[i + 4], 2) : w[i + 5];
                } else if constexpr (type == GGML_TYPE_MXFP4) {
                    // the qs of block k at byte 17k + 1
                    const int ob = 17*k + 1;
                    q[i] = ob % 4 == 0 ? w[ob/4 + i] : __builtin_amdgcn_alignbyte(w[ob/4 + i + 1], w[ob/4 + i], ob % 4);
                } else {
                    q[i] = c == 0 ? __builtin_amdgcn_alignbyte(w[nw*j + i + 1], w[nw*j + i], 2) : w[nw*j + nq + 1 + i];
                }
            }
            if constexpr (type == GGML_TYPE_Q8_0) {
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    b[i] = q[i];
                }
            } else if constexpr (NI == 4) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    b[i] = get_int_from_table_16(q[i] >> (4*h), table).x;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int2 v = get_int_from_table_16(q[i], table);
                    b[i + 0] = v.x;
                    b[i + 4] = v.y;
                }
            }
        }
#pragma unroll
        for (int cg = 0; cg < ncgr; ++cg) {
            mmq_few_hip_tile_c<ncg> C;
            mmq_few_hip_mma<ncg, NI>(C, yr.qs[cg][k], b);
#pragma unroll
            for (int bb = 0; bb < nblk; ++bb) {
                const int    s  = mmq_few_hip_sub<type>(mmq_few_hip_sb<ncg>(bb), k);
                const float2 dp = dx[NG == 1 ? bb : j];
                const float  dxs = c == 0 ? dp.x : dp.y;
                float dy[NCB];
                mmq_few_hip_get_ds<ncg>(ds, 0, s, cg, dy);
#pragma unroll
                for (int r = 0; r < NCB; ++r) {
                    sum[NCB*cg + r] += dxs*dy[r] * float(C.x[NCB*bb + r]);
                }
            }
        }
    }
}

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_hip_vec_dot(
        const mmq_few_hip_x<type> & xr, const mmq_few_hip_y<ncg> & yr, const float4 * ds, float (&sum)[mmq_few_hip_nc<ncg>()]) {
    if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4) {
        mmq_few_hip_vec_dot_q8_0_iq4_nl<type, ncg>(xr, yr, ds, sum);
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        mmq_few_hip_vec_dot_q45_K<type, ncg>(xr, yr, ds, sum);
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        mmq_few_hip_vec_dot_q6_K<ncg>(xr, yr, ds, sum);
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
    }
}

#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

// Units in flight per warp: the loads of a unit are issued nstages - 1 units ahead of its use.
// On RDNA3 the raw data of a unit is 4 times that of CDNA, the registers of 2 units spill. More warps per block hide the latency there.
static constexpr __host__ __device__ int mmq_few_hip_nstages(const bool rdna3) {
    return rdna3 ? 1 : 2;
}

template <ggml_type type, int ncg>
__launch_bounds__(MMQ_FEW_HIP_MAX_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_q_few_hip(
        const char * x, const int4 * y_ptr, float * dst,
        const int nunits, const int nrows_x, const int ncols_dst, const int64_t stride_row_x, const int stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int stride_sample_dst) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int unit_size = mmq_few_unit_size(type);
    static_assert(mmq_few_hip_supported(type), "unsupported type");
    constexpr int nc = mmq_few_hip_nc<ncg>();
    const int nwarps = blockDim.y;

    // the 64 float4 of d and sum values of each warp, then the reduction over the warps
    extern __shared__ float4 data_mmq_few_hip[];
    float4 * ds_warp = data_mmq_few_hip + threadIdx.y*64;

    const int row0        = blockIdx.x*MMQ_FEW_NROWS;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int nchannels   = gridDim.y;

    x   += int64_t(sample_dst/sample_ratio)*stride_sample_x + int64_t(channel_dst/channel_ratio)*stride_channel_x;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    const int4 * GGML_CUDA_RESTRICT y = y_ptr + (int64_t(sample_dst)*nchannels + channel_dst)*nunits*MMQ_FEW_HIP_Q8_1_INT4;

    const char * xr = x + int64_t(min(row0 + mmq_few_hip_row<ncg>(), nrows_x - 1))*stride_row_x;

    auto load = [&](mmq_few_hip_x<type> & xu, mmq_few_hip_y<ncg> & yu, const int iu) {
        const int iuc = min(iu, nunits - 1);
        mmq_few_hip_load_x<type, ncg>(xu, xr + int64_t(iuc)*unit_size);
        mmq_few_hip_load_y<ncg>(yu, y + int64_t(iuc)*MMQ_FEW_HIP_Q8_1_INT4);
    };

    // nstages buffers used in turn. The memory latency is much longer than the decoding of one unit. Copying between the buffers would cost many moves.
    // The main loop has no branches per unit, at a branch the compiler waits for all loads in flight.
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int nstages = mmq_few_hip_nstages(true);
#else
    constexpr int nstages = mmq_few_hip_nstages(false);
#endif // defined(AMD_WMMA_256B_AVAILABLE)
    const int warp  = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int nunits_warp = (nunits - warp + nwarps - 1) / nwarps; // the units warp + i*nwarps

    mmq_few_hip_x<type> xb[nstages];
    mmq_few_hip_y<ncg>  yb[nstages];
#pragma unroll
    for (int k = 0; k < nstages - 1; ++k) {
        load(xb[k], yb[k], warp + k*nwarps);
    }

    float sum[nc] = {};
    int i = 0;
    for (; i + nstages <= nunits_warp; i += nstages) {
#pragma unroll
        for (int k = 0; k < nstages; ++k) {
            load(xb[(k + nstages - 1) % nstages], yb[(k + nstages - 1) % nstages], warp + (i + k + nstages - 1)*nwarps);
            mmq_few_hip_vec_dot<type, ncg>(xb[k], yb[k], mmq_few_hip_store_ds(yb[k], ds_warp), sum);
        }
    }
    // the last units are already loaded
#pragma unroll
    for (int k = 0; k < nstages - 1; ++k) {
        if (i + k < nunits_warp) {
            mmq_few_hip_vec_dot<type, ncg>(xb[k], yb[k], mmq_few_hip_store_ds(yb[k], ds_warp), sum);
        }
    }

    // with the 16-block MFMA the lane groups hold different sub-blocks of the same outputs
    if constexpr (ncg > 0) {
#pragma unroll
        for (int v = 0; v < nc; ++v) {
            sum[v] += ggml_cuda_shfl_xor(sum[v], 4);
            sum[v] += ggml_cuda_shfl_xor(sum[v], 8);
        }
    }

    // reduce the sums over the warps
    float * buf_sum = (float *) (data_mmq_few_hip + nwarps*64);
    if (threadIdx.y > 0) {
#pragma unroll
        for (int v = 0; v < nc; ++v) {
            buf_sum[((threadIdx.y - 1)*nc + v)*warp_size + threadIdx.x] = sum[v];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
    for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
        for (int v = 0; v < nc; ++v) {
            sum[v] += buf_sum[(w*nc + v)*warp_size + threadIdx.x];
        }
    }

#pragma unroll
    for (int v = 0; v < nc; ++v) {
        const int i = row0 + mmq_few_hip_row<ncg>();
        const int j = mmq_few_hip_col<ncg>(v);
        if (i < nrows_x && j < ncols_dst && mmq_few_hip_store_ok<ncg>()) {
            dst[int64_t(j)*stride_col_dst + i] = sum[v];
        }
    }
#else
    GGML_UNUSED_VARS(x, y_ptr, dst, nunits, nrows_x, ncols_dst, stride_row_x, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_dst);
    NO_DEVICE_CODE;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}

static bool mmq_few_is_constant(const ggml_tensor * src0) {
    const ggml_tensor * x_root = src0->view_src ? src0->view_src : src0;
    return x_root->buffer && ggml_backend_buffer_get_usage(x_root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        !(x_root->flags & GGML_TENSOR_FLAG_PARAM);
}

template <ggml_type type, int ncg, int nmt, bool has_ids = false, bool fp4 = false>
static void launch_mul_mat_q_few(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const float * y_scale, const float * x_scale, cudaStream_t stream, const int * pairs = nullptr, const int npairs_max = 0) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const int nunits = ne00 / QK_K;
    GGML_ASSERT(nunits % mmq_few_nunits_stage(type, ncg, nmt, fp4) == 0);

    const int warp_size     = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int nbytes_shared = mmq_few_nbytes_shared(type, ncg, nmt, fp4);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_few<type, ncg, nmt, has_ids, fp4>), nbytes_shared);

    const bool x_is_constant = mmq_few_is_constant(src0);

    const int  nrows_blk = (mmq_few_ksplit(has_ids, nunits) ? 1 : MMQ_FEW_NWARPS)*nmt*MMQ_FEW_NROWS;
    const dim3 block_nums((ne01 + nrows_blk - 1) / nrows_blk, has_ids ? npairs_max : ne12, ne13);
    const dim3 block_dims(warp_size, MMQ_FEW_NWARPS, 1);
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, nbytes_shared, stream);
    const size_t ts_dst = ggml_type_size(dst->type);
    ggml_cuda_kernel_launch(mul_mat_q_few<type, ncg, nmt, has_ids, fp4>, params,
        (const char *) src0->data, src1_q, y_scale, x_scale, dst->data,
        nunits, (int) ne01, (int) ne1, (int64_t) nb01, (int) (nb1/ts_dst),
        (int) (ne12/ne02), (int64_t) nb02, (int) (nb2/ts_dst),
        (int) (ne13/ne03), (int64_t) nb03, (int) (nb3/ts_dst), x_is_constant, pairs, dst->type);
}

static int mmq_few_ncg(const int64_t ncols) {
    return (ncols + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
}

// With 2 column groups, 32-row tiles halve the src1 loads per src0 byte. With 3 column groups they spill registers.
// With 4-bit src1 (fp4) there are few src1 loads per unit and the 32-row tiles are slower.
static int mmq_few_nmt(const ggml_type type, const int ncg, const int64_t nrows_x, const bool fp4) {
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    return mmq_few_tall_supported(type) && !fp4 && ncg == 2 && nrows_x >= int64_t(nsm)*2*MMQ_FEW_NROWS ? 2 : 1;
}

template <ggml_type type, bool fp4>
static void launch_mul_mat_q_few_tall(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const float * y_scale, const float * x_scale, cudaStream_t stream) {
    if constexpr (mmq_few_tall_supported(type) && !fp4) {
        if (mmq_few_nmt(type, 2, src0->ne[1], fp4) == 2) {
            launch_mul_mat_q_few<type, 2, 2, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            return;
        }
    }
    launch_mul_mat_q_few<type, 2, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
}

template <ggml_type type, bool fp4 = false>
static void launch_mul_mat_q_few_switch_ncg(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const float * y_scale, const float * x_scale, const int * pairs, const int npairs_max, const int ncg, cudaStream_t stream) {
    if (pairs) {
        if constexpr (mmq_few_id_supported(type)) {
            launch_mul_mat_q_few<type, 1, 1, true>(src0, src1, dst, src1_q, y_scale, x_scale, stream, pairs, npairs_max);
        } else {
            GGML_ABORT("fatal error"); // see ggml_cuda_mmq_few_min_ncols
        }
        return;
    }
    switch (ncg) {
        case 1:
            launch_mul_mat_q_few<type, 1, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
        case 2:
            launch_mul_mat_q_few_tall<type, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
        case 3:
            launch_mul_mat_q_few<type, 3, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Groups of 4 src1 columns for the 16-block MFMA on CDNA, 0 for all 16 columns with the 4-block MFMA and on RDNA.
// Beyond 8 columns (Q6_K: 4) the src1 data of the 16-block MFMA takes too many registers.
static int mmq_few_hip_ncg(const ggml_type type, const int64_t ncols, const int cc) {
    if (!GGML_CUDA_CC_IS_CDNA(cc)) {
        return 0;
    }
    return ncols <= (type == GGML_TYPE_Q6_K ? 4 : 8) ? (ncols + 3) / 4 : 0;
}

// the d and sum values of each warp, then the reduction over the warps: 4 sum registers per lane and column group of 64 lanes (CDNA) resp. 8 of 32 lanes (RDNA)
template <int ncg>
static constexpr size_t mmq_few_hip_nbytes_shared(const int nwarps) {
    return nwarps*64*sizeof(float4) + (nwarps - 1)*4*(ncg == 0 ? 1 : ncg)*64*sizeof(float);
}

template <ggml_type type, int ncg>
static void launch_mul_mat_q_few_hip(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const int cc, cudaStream_t stream) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const int nunits    = ne00 / QK_K;
    const int nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    const dim3    block_nums((ne01 + MMQ_FEW_NROWS - 1) / MMQ_FEW_NROWS, ne12, ne13);
    const int64_t nblocks = int64_t(block_nums.x)*block_nums.y*block_nums.z;

    // the warps of a block split K. With loads one unit ahead: about 2 waves per SIMD in total, else 4 warps per block.
    int nwarps;
    if (mmq_few_hip_nstages(GGML_CUDA_CC_IS_RDNA3(cc)) == 1) {
        nwarps = std::min(4, nunits);
    } else {
        nwarps = std::min<int64_t>((8*nsm + nblocks - 1) / nblocks, MMQ_FEW_HIP_MAX_NWARPS);
        nwarps = std::max(std::min(nwarps, nunits), std::min(2, nunits));
    }

    const dim3 block_dims(warp_size, nwarps, 1);
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, mmq_few_hip_nbytes_shared<ncg>(nwarps), stream);
    ggml_cuda_kernel_launch(mul_mat_q_few_hip<type, ncg>, params,
        (const char *) src0->data, src1_q, (float *) dst->data,
        nunits, (int) ne01, (int) ne1, (int64_t) nb01, (int) (nb1/sizeof(float)),
        (int) (ne12/ne02), (int64_t) nb02, (int) (nb2/sizeof(float)),
        (int) (ne13/ne03), (int64_t) nb03, (int) (nb3/sizeof(float)));
}

template <ggml_type type>
static void launch_mul_mat_q_few_hip_switch_ncg(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const int cc, cudaStream_t stream) {
    switch (mmq_few_hip_ncg(type, src1->ne[1], cc)) {
        case 1:
            launch_mul_mat_q_few_hip<type, 1>(src0, src1, dst, src1_q, cc, stream);
            break;
        case 2:
            if constexpr (type != GGML_TYPE_Q6_K) {
                launch_mul_mat_q_few_hip<type, 2>(src0, src1, dst, src1_q, cc, stream);
            } else {
                GGML_ABORT("unsupported column group count");
            }
            break;
        default:
            launch_mul_mat_q_few_hip<type, 0>(src0, src1, dst, src1_q, cc, stream);
            break;
    }
}

static int2 mmq_few_hip_ncols_range(const ggml_type type, const int cc) {
    if (GGML_CUDA_CC_IS_CDNA(cc)) { // Tuned on MI100 (gfx908)
        switch (type) {
            case GGML_TYPE_Q8_0:   return make_int2(4, 16);
            case GGML_TYPE_Q4_K:   return make_int2(2, 16);
            case GGML_TYPE_Q5_K:   return make_int2(3, 16);
            case GGML_TYPE_Q6_K:   return make_int2(3, 16);
            case GGML_TYPE_IQ4_NL: return make_int2(2, 16);
            case GGML_TYPE_MXFP4:  return make_int2(3, 16);
            default:               return make_int2(0,  0);
        }
    }
    // On RDNA4 Q8_0 is also faster than MMVQ with 1 column, MMVQ stays there for its fusions.
    if (GGML_CUDA_CC_IS_RDNA4(cc)) { // tuned on the Radeon Pro R9700 (gfx1201)
        switch (type) {
            case GGML_TYPE_Q8_0:   return make_int2(2, 16);
            case GGML_TYPE_Q4_K:   return make_int2(2, 16);
            case GGML_TYPE_Q5_K:   return make_int2(2, 16);
            case GGML_TYPE_Q6_K:   return make_int2(2, 16);
            case GGML_TYPE_IQ4_NL: return make_int2(2, 16);
            default:               return make_int2(0,  0);
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) { // tuned on the Radeon RX7900XTX (gfx1100)
        switch (type) {
            case GGML_TYPE_Q8_0:   return make_int2(2, 16);
            case GGML_TYPE_Q4_K:   return make_int2(3, 16);
            case GGML_TYPE_Q5_K:   return make_int2(2, 16);
            case GGML_TYPE_Q6_K:   return make_int2(4, 16);
            case GGML_TYPE_IQ4_NL: return make_int2(5, 16);
            case GGML_TYPE_MXFP4:  return make_int2(6, 16);
            default:               return make_int2(0,  0);
        }
    }
    switch (type) { // tuned on the Radeon 8060S (gfx1151)
        case GGML_TYPE_Q4_K:   return make_int2(3, 16);
        case GGML_TYPE_Q5_K:   return make_int2(3,  8);
        case GGML_TYPE_Q6_K:   return make_int2(6, 16);
        case GGML_TYPE_IQ4_NL: return make_int2(7, 16);
        default:               return make_int2(0,  0);
    }
}

static bool mmq_few_use_hip(const int cc) {
    return amd_mfma_available(cc) || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static void ggml_cuda_mul_mat_q_few_hip(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(ne11 <= MMQ_FEW_HIP_NCOLS);
    GGML_ASSERT(dst->type == GGML_TYPE_F32); // the kernel writes F32 values, supports_op allows no BF16 result on AMD GPUs

    cudaStream_t stream = ctx.stream();

    const int cc     = ggml_cuda_info().devices[ctx.device].cc;
    const int nunits = ne00 / QK_K;

    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool(), int64_t(ne12)*ne13*nunits*MMQ_FEW_HIP_Q8_1_INT4);
    const bool narrow = mmq_few_hip_ncg(src0->type, ne11, cc) > 0;
    quantize_mmq_few_hip_q8_1_cuda(src1->data, src1->type, src1_q.get(), src0->type, narrow, mmq_few_ds_layout(src0->type), ne10, nb11/nb10, nb12/nb10, nb13/nb10,
        ne11, ne12, ne13, stream);

    switch (src0->type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_q_few_hip_switch_ncg<GGML_TYPE_Q8_0>(src0, src1, dst, src1_q.get(), cc, stream);
            break;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_q_few_hip_switch_ncg<GGML_TYPE_Q4_K>(src0, src1, dst, src1_q.get(), cc, stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_q_few_hip_switch_ncg<GGML_TYPE_Q5_K>(src0, src1, dst, src1_q.get(), cc, stream);
            break;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_q_few_hip_switch_ncg<GGML_TYPE_Q6_K>(src0, src1, dst, src1_q.get(), cc, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_q_few_hip_switch_ncg<GGML_TYPE_IQ4_NL>(src0, src1, dst, src1_q.get(), cc, stream);
            break;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_q_few_hip_switch_ncg<GGML_TYPE_MXFP4>(src0, src1, dst, src1_q.get(), cc, stream);
            break;
        default:
            GGML_ABORT("unsupported type for few-row MMQ with WMMA or MFMA");
    }
}

// NVFP4: whether src1 is 4-bit (the native FP4 MMA) or 8-bit.
// 8-bit unless 4-bit is requested (GGML_CUDA_MMQ_PREC=q4 or by the graph): few-row batches are decode batches (one or more sequences,
// draft tokens), whose precision should not depend on how many tokens are in the batch. 4-bit src1 changes the results much more.
static bool mmq_few_use_fp4(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    if (type != GGML_TYPE_NVFP4) {
        return false;
    }
    return ggml_cuda_mmq_get_prec_src1(type, prec_requested == GGML_PREC_UNDEFINED ? GGML_PREC_Q8 : prec_requested, cc) == GGML_PREC_Q4;
}

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));
    GGML_ASSERT(ne00 % QK_K == 0);

    if (mmq_few_use_hip(ggml_cuda_info().devices[ctx.device].cc)) {
        GGML_ASSERT(!ids && !fusion);
        ggml_cuda_mul_mat_q_few_hip(ctx, src0, src1, dst);
        return;
    }

    // fusion: only the scale of an NVFP4 or F8_E4M3 src0
    const ggml_tensor * x_scale = fusion ? fusion->x_scale : nullptr;
    GGML_ASSERT(!fusion || (((!ids && src0->type == GGML_TYPE_NVFP4) || src0->type == GGML_TYPE_F8_E4M3) &&
        !fusion->x_bias && !fusion->gate && !fusion->gate_bias && !fusion->gate_scale && !fusion->shared_up && !fusion->shared_gate && !fusion->shared_dst));
    GGML_ASSERT(!x_scale || (x_scale->type == GGML_TYPE_F32 &&
        (ids ? ggml_nelements(x_scale) == ne02 && ggml_is_contiguous(x_scale) : ggml_nelements(x_scale) == 1)));
    const float * x_scale_d = x_scale ? (const float *) x_scale->data : nullptr;

    cudaStream_t stream = ctx.stream();

    const int nunits = ne00 / QK_K;
    const int ncg    = ids ? 1 : mmq_few_ncg(ne11);
    const int cc     = ggml_cuda_info().devices[ctx.device].cc;
    const bool fp4   = !ids && mmq_few_use_fp4(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    if (fp4) {
        GGML_ASSERT(ne11 <= MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS);
        GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

        ggml_cuda_pool_alloc<int4>  src1_q(ctx.pool(), int64_t(ne12)*ne13*nunits*ncg*MMQ_FEW_FP4_INT4);
        ggml_cuda_pool_alloc<float> y_scale(ctx.pool(), int64_t(ne12)*ne13*ncg*MMQ_FEW_NCOLS);
        quantize_mmq_few_nvfp4_cuda(src1->data, src1->type, src1_q.get(), y_scale.get(), ne10, nb11/nb10, nb12/nb10, nb13/nb10,
            ne11, ne12, ne13, stream);
        launch_mul_mat_q_few_switch_ncg<GGML_TYPE_NVFP4, true>(src0, src1, dst, src1_q.get(), y_scale.get(), x_scale_d, nullptr, 0, ncg, stream);
        return;
    }

    const bool f16_y  = src0->type == GGML_TYPE_F8_E4M3;
    const int  y_int4 = f16_y ? MMQ_FEW_F16_INT4 : MMQ_FEW_Q8_1_INT4;
    ggml_cuda_pool_alloc<int>  pairs(ctx.pool());
    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool());
    int npairs_max = 0;
    if (ids) {
        GGML_ASSERT(ids->type == GGML_TYPE_I32);
        GGML_ASSERT(ids->nb[0] == ggml_type_size(ids->type));
        GGML_ASSERT(ne1 == ids->ne[0] && ne13 == 1 && ne3 == 1);

        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_tokens      = ids->ne[1];
        const int64_t nentries      = n_tokens*n_expert_used;
        const int64_t nused         = std::min(ne02, nentries);
        // an expert with c > 0 entries has ceil(c/MMQ_FEW_NCOLS) pairs, c <= n_tokens holds only without the hash kernel (it allows repeated ids in a token)
        npairs_max = (int) (nused + (nentries - nused)/MMQ_FEW_NCOLS);
        if (!quantize_mmq_few_id_use_hash(ne02, n_expert_used, n_tokens)) {
            npairs_max = (int) std::min<int64_t>(npairs_max, ne02*((n_tokens + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS));
        }

        pairs.alloc(int64_t(npairs_max)*MMQ_FEW_PAIR_INTS);
        src1_q.alloc(int64_t(npairs_max)*nunits*y_int4);
        if (f16_y) {
            quantize_mmq_few_id_f16_cuda(src1->data, src1->type, (const int32_t *) ids->data, src1_q.get(), pairs.get(),
                ne00, nb11/nb10, nb12/nb10, ne11, ne02, n_expert_used, n_tokens, ids->nb[1]/sizeof(int32_t), npairs_max,
                dst->data, ne0, nb1/nb0, nb2/nb0, dst->type, stream);
        } else {
            quantize_mmq_few_id_q8_1_cuda(src1->data, src1->type, (const int32_t *) ids->data, src1_q.get(), pairs.get(), mmq_few_ds_layout(src0->type),
                ne00, nb11/nb10, nb12/nb10, ne11, ne02, n_expert_used, n_tokens, ids->nb[1]/sizeof(int32_t), npairs_max,
                dst->data, ne0, nb1/nb0, nb2/nb0, dst->type, stream);
        }
    } else {
        GGML_ASSERT(ne11 <= MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS);
        GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

        src1_q.alloc(int64_t(ne12)*ne13*nunits*ncg*y_int4);
        if (f16_y) {
            quantize_mmq_few_f16_cuda(src1->data, src1->type, src1_q.get(), ne10, nb11/nb10, nb12/nb10, nb13/nb10, ne11, ne12, ne13, stream);
        } else {
            quantize_mmq_few_q8_1_cuda(src1->data, src1->type, src1_q.get(), mmq_few_ds_layout(src0->type), src0->type == GGML_TYPE_NVFP4,
                ne10, nb11/nb10, nb12/nb10, nb13/nb10, ne11, ne12, ne13, stream);
        }
    }

    switch (src0->type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q8_0>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q3_K>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q4_K>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q5_K>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q6_K>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ2_XXS>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ2_XS>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ2_S>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ3_XXS>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ3_S>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ4_NL>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ4_XS>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_MXFP4>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_NVFP4:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_NVFP4>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        case GGML_TYPE_F8_E4M3:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_F8_E4M3>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);
            break;
        default:
            GGML_ABORT("unsupported type for few-row MMQ");
    }
}

// Min. number of src1 columns (MUL_MAT_ID: tokens) for the few-row MMQ, 0 if it is not used for this type, GPU and row length.
// fp4: NVFP4 with 4-bit src1 (only when requested, see mmq_few_use_fp4).
static int ggml_cuda_mmq_few_min_ncols(const ggml_type type, const int cc, const int64_t ne00, const bool has_ids, const bool fp4) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return 0;
#endif // GGML_CUDA_FORCE_CUBLAS

    if (mmq_few_use_hip(cc)) {
        return has_ids || !mmq_few_hip_supported(type) || ne00 < 8*QK_K ? 0 : mmq_few_hip_ncols_range(type, cc).x;
    }

    // NVIDIA Ampere to Blackwell
    if (!ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
        return 0;
    }
    // on DGX Spark the kernel needs its L2 prefetch, which is only in the DGX Spark device code
    if (cc == GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_GB10) {
        return 0;
    }
    // with fewer than 8 units of 256 values per row the warps idle, MMVQ and MMQ are better there (MUL_MAT_ID splits the rows instead)
    if (mmq_few_unit_size(type) == 0 || (!has_ids && ne00 < 8*QK_K)) {
        return 0;
    }
    if (has_ids && !mmq_few_id_supported(type)) {
        return 0;
    }
    // NVFP4: only on Blackwell (cc 12.x), tuned on RTX 5090 and DGX Spark
    if (type == GGML_TYPE_NVFP4) {
        if (!blackwell_mma_available(cc)) {
            return 0;
        }
        if (cc == GGML_CUDA_CC_GB10) {
            return fp4 ? 8 : 9; // 8-bit src1 only gains from 9 columns
        }
        return fp4 ? 6 : 7;
    }
    // F8_E4M3: tuned on RTX 5090 and DGX Spark (Blackwell), RTX 4090 (Ada), RTX 3090 Ti and A10 (Ampere)
    if (type == GGML_TYPE_F8_E4M3) {
        if (blackwell_mma_available(cc)) {
            return 2;
        }
        // Ada needs its own device code, as the E4M3 to FP16 conversion has a hardware instruction only from sm_89
        if (cc == GGML_CUDA_CC_ADA_LOVELACE && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ADA_LOVELACE) {
            return 4; // equal to MMVF at 2-3 columns
        }
        if (cc == GGML_CUDA_CC_AMPERE_GA10X) {
            return has_ids ? 4 : 6; // MUL_MAT_ID groups tokens by expert, beating MMVF from 4 tokens on A10
        }
        return has_ids ? MMVF_MAX_BATCH_SIZE + 1 : 0; // MUL_MAT_ID > 8 has no MMQ/MMF and otherwise syncs on host
    }
    if (cc == GGML_CUDA_CC_GB10) { // tuned on DGX Spark GB10, also for MUL_MAT_ID
        switch (type) {
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:  return has_ids ? 9 : 7;
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS: return 3;
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_MXFP4:   return 8;
            default:                return 2;
        }
    }
    if (has_ids) { // after MMVQ, which is faster up to its max. batch size
        return ggml_cuda_mmvq_get_mmid_max_batch(type, cc) + 1;
    }
    switch (type) { // all GPUs except DGX Spark, tuned on RTX 5090 / RTX PRO 5000 / RTX 5070 Ti
        case GGML_TYPE_Q3_K:    return 3;
        case GGML_TYPE_Q5_K:    return 3;
        case GGML_TYPE_MXFP4:   return 3;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_IQ4_NL:  return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ3_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 5;
        case GGML_TYPE_IQ4_XS:  return 6;
        default:                return 0;
    }
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }
    const int64_t   ncols          = ids ? ids->ne[1] : src1->ne[1];
    const ggml_prec prec_requested = ggml_prec_get_src(dst, 1);
    // NVFP4: src1 precisions that MMQ does not take (e.g. F16 without GGML_CUDA_MMQ_PREC) stay with MMVQ and MMQ, like without few-row
    if (src0->type == GGML_TYPE_NVFP4 && !ggml_cuda_mmq_prec_src1_supported(prec_requested)) {
        return false;
    }
    // F8_E4M3: few-row converts src1 to F16, F32 and BF16 requests do not allow that
    if (src0->type == GGML_TYPE_F8_E4M3 && (prec_requested == GGML_PREC_F32 || prec_requested == GGML_PREC_BF16)) {
        return false;
    }
    const bool fp4       = !ids && mmq_few_use_fp4(src0->type, prec_requested, cc);
    const int  min_ncols = ggml_cuda_mmq_few_min_ncols(src0->type, cc, src0->ne[0], ids != nullptr, fp4);
    int64_t    max_ncols = MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS;
    if (ids && src0->type == GGML_TYPE_F8_E4M3) {
        // F8_E4M3 has no MUL_MAT_ID MMQ/MMF; few-row beats the host-sync fallback up to ~1 column group per expert on average
        max_ncols = ids->ne[0] > 0 ? MMQ_FEW_NCOLS*src0->ne[2]/ids->ne[0] : 0;
        if ((cc == GGML_CUDA_CC_GB10         && src0->nb[2] >= 24*1024*1024) ||
            (cc == GGML_CUDA_CC_ADA_LOVELACE && src0->nb[2] >= 72*1024*1024)) {
            max_ncols /= 2; // the second column group of such an expert is read from memory again, not from L2
        }
    } else if (!ids && src0->type == GGML_TYPE_MXFP4 && blackwell_mma_available(cc) &&
            ggml_cuda_mmq_prec_src1_supported(prec_requested) &&
            ggml_cuda_mmq_get_prec_src1(GGML_TYPE_MXFP4, prec_requested, cc) == GGML_PREC_Q4) {
        // MXFP4: on Blackwell with 4-bit MMQ src1, native W4A4 MMQ is faster than 3 column groups (17-24 columns) of W4A8 few-row MMQ
        max_ncols = 2*MMQ_FEW_NCOLS;
    }
    if (min_ncols == 0 || ncols < min_ncols || ncols > max_ncols) {
        return false;
    }
    // MUL_MAT: the src1 quantizer launches ne12*ne13 CUDA blocks in z, the limit is 65535
    if (!ids && src1->ne[2]*src1->ne[3] > 65535) {
        return false;
    }
    // MUL_MAT_ID: without the hash kernel the pairs are built in shared memory with 2 ints per expert and a 32-bit token mask
    if (ids && !quantize_mmq_few_id_use_hash(src0->ne[2], ids->ne[0], ids->ne[1])) {
        const size_t  smpb    = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
        const int64_t max_exp = smpb >= sizeof(int) ? (int64_t) ((smpb / sizeof(int) - 1) / 2) : 0;
        if (ncols > 32 || src0->ne[2] > max_exp) {
            return false;
        }
    }
    if (mmq_few_use_hip(cc)) {
        if (src1->ne[1] > mmq_few_hip_ncols_range(src0->type, cc).y || src0->ne[0] % QK_K != 0) {
            return false;
        }
        // the decoders read whole 4 byte values from 16 byte aligned units, MXFP4 from 4 byte aligned units, Q6_K values 2 bytes at a time
        const int x_alignment = mmq_few_unaligned(src0->type, 1) ? (mmq_few_unit_size(src0->type) % 4 == 0 ? 4 : 2) : 16;
        return ggml_cuda_is_aligned(src0, x_alignment) && ggml_cuda_is_aligned(src1, 16);
    }
    // the row must hold a whole number of ring stages of the launched kernel
    const int ncg          = ids ? 1 : mmq_few_ncg(ncols);
    const int nmt          = ids ? 1 : mmq_few_nmt(src0->type, ncg, src0->ne[1], fp4);
    const int nunits_stage = mmq_few_nunits_stage(src0->type, ncg, nmt, fp4);
    if (src0->ne[0] % (nunits_stage*QK_K) != 0) {
        return false;
    }
    // unaligned data needs the alignment of the decoder loads
    const int x_alignment = mmq_few_unaligned(src0->type, nunits_stage) ? (mmq_few_unit_size(src0->type) % 4 == 0 ? 4 : 2) : 16;
    return ggml_cuda_is_aligned(src0, x_alignment) && ggml_cuda_is_aligned(src1, 16);
}

#else // !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion);
    GGML_ABORT("few-row MMQ is not supported on MUSA");
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc);
    return false;
}

#endif // !defined(GGML_USE_MUSA)
