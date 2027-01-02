#include "common-context.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "common-reduce.cuh"
#include "eq.cuh"

#include <algorithm>

// Matrix multiplication with EQ1..EQ8 weights for few src1 columns.
//
// The weights come as 14 bit windows into a bit stream (see ggml-eq.h), so nearly all of the time goes into the table lookups and the signs.
// There are two kinds of tables in shared memory:
//   EQ_LUT_BANKED: 16 interleaved copies of the codebook (64 KiB). Lane i only reads the banks i%16 and i%16 + 16, the signs are applied after.
//   EQ_LUT_SIGNED: one table over the whole window (64 KiB). No arithmetic for the signs, but the lanes have bank conflicts.
//                  25% slower on an RTX 2070 Super, GGML_CUDA_EQ_LUT=signed selects it.
// Either takes all of the shared memory of a block, so there is one block per SM and each does many rows.
//
// The rows are in groups of EQ_NROWS_WARP, a step is 4 blocks of 256 values of a group: lane i has word i%8 of block i/8, that is 32 consecutive values.
// The warps of a block divide the steps of all of its groups evenly, so they all have work for any number of rows.
// A warp can begin and end inside of a group, the sums of these parts are added at the end.

enum ggml_cuda_eq_lut {
    EQ_LUT_SIGNED = 0,
    EQ_LUT_BANKED = 1,
};

static constexpr int EQ_LUT_SIZE   = 16*1024;
#ifndef EQ_NTHREADS
#define EQ_NTHREADS 512
#endif
#ifndef EQ_NROWS_WARP
#define EQ_NROWS_WARP 4 // rows per warp, they share the loads of src1
#endif
static constexpr int EQ_MAX_NCOLS  = 4;

// src1 is quantized to int8 with one scale per 32 values, ds has the scale and scale*sum
template <typename T>
static __global__ void eq_quantize_src1(
        const T * __restrict__ x, int8_t * __restrict__ q, float2 * __restrict__ ds, const int64_t n, const int64_t ncols, const int64_t stride) {
    const int64_t i   = (int64_t) blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE; // group of 32 values
    const int     lane = threadIdx.x % WARP_SIZE;
    if (i >= ncols*(n/32)) {
        return;
    }
    const int64_t col = i / (n/32);
    const int64_t k   = (i % (n/32))*32 + lane;

    const float val  = ggml_cuda_cast<float>(x[col*stride + k]);
    const float amax = warp_reduce_max(fabsf(val));
    const float d    = amax / 127.0f;
    const int   qi   = d != 0.0f ? __float2int_rn(val * (1.0f/d)) : 0;
    q[col*n + k] = (int8_t) qi;

    const int sum = warp_reduce_sum(qi);
    if (lane == 0) {
        ds[i] = make_float2(d, d*(float) sum);
    }
}

// the words a lane needs for one bank
template <int planes>
struct eq_bank_raw {
    uint32_t header[2]; // scale byte and initial states
    uint32_t word[planes];
};

template <int planes, bool aligned>
static __device__ __forceinline__ void eq_load_bank(eq_bank_raw<planes> & raw, const uint8_t * bank, const int g) {
    constexpr int offset = 1 + GGML_EQ_INIT_SIZE(planes);
    if constexpr (aligned && offset % 4 == 0) {
        raw.header[0] = *(const uint32_t *) bank;
        raw.header[1] = 0;
#pragma unroll
        for (int k = 0; k < planes; ++k) {
            raw.word[k] = *(const uint32_t *) (bank + offset + 32*k + 4*g);
        }
    } else {
        raw.header[0] = ggml_cuda_eq_read_u32(bank);
        raw.header[1] = offset > 4 ? ggml_cuda_eq_read_u32(bank + offset - 4) >> (8*(8 - offset)) : 0;
#pragma unroll
        for (int k = 0; k < planes; ++k) {
            raw.word[k] = ggml_cuda_eq_read_u32(bank + offset + 32*k + 4*g);
        }
    }
}

// Lookups in the 16 copies of the codebook. The copies have an offset of 15 per value v, so that a xor with 31 gives 16 - v:
// a negative value needs a correction of -1, which is collected in the masks of the signs and applied once per symbol.

// 0xff for each byte with the top bit set, else 0
static __device__ __forceinline__ uint32_t eq_expand_top_bits(const uint32_t x) {
    uint32_t res;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(res) : "r"(x));
    return res;
}

// the bit stream of a plane, shifted for the symbols
struct eq_stream {
    uint32_t hi, hi_8, hi_16, hi_24; // bits [10, 42), shifted right by 0, 8, 16, 24
    uint32_t lo_r2, lo_l2;           // bits [0, 32), shifted right and left by 2
};

template <int s>
static __device__ __forceinline__ uint32_t eq_lookup_banked(const uint32_t * lut, const uint32_t lut_lane, const eq_stream & st, uint32_t & mask) {
    // The offset is 64 times the 10 bits of the state. They start at bit 6 of a word, or at bit 2 and the address is scaled by 16.
    constexpr bool     scaled = s == 0 || s == 2 || s == 4 || s == 7;
    const     uint32_t w      = s == 0 ? st.hi_16 : s <= 2 ? st.hi_8 : s <= 4 ? st.hi : s == 5 ? st.lo_r2 : st.lo_l2;
    const     uint32_t offset = ((scaled ? w << 4 : w) & 0xffc0u) | lut_lane;
    const     uint32_t points = *(const uint32_t *) ((const char *) lut + offset);

    // the 4 signs are in the high (even symbol) or low half of a byte: move them to the top bits of 4 bytes
    const uint32_t b = s < 2 ? st.hi_24 : s < 4 ? st.hi_16 : s < 6 ? st.hi_8 : st.hi;
    mask = eq_expand_top_bits(s % 2 == 0 ? (b & 0xf0u) * 0x01020408u : (b & 0x0fu) * 0x10204080u);

    return points ^ (mask & 0x1f1f1f1fu);
}

// 4 values of symbol s from 1 or 2 planes, with an offset of EQ_BANKED_OFFSET per plane weight, all bytes are below 128
static constexpr int EQ_BANKED_OFFSET = 15;

template <int planes, int s>
static __device__ __forceinline__ uint32_t eq_values_banked(const uint32_t * lut, const uint32_t lut_lane, const eq_stream * st) {
    static_assert(planes == 1 || planes == 2, "bad number of planes");
    uint32_t mask;
    uint32_t acc = eq_lookup_banked<s>(lut, lut_lane, st[0], mask);
    if constexpr (planes == 2) {
        uint32_t mask1;
        acc  = 2*acc  + eq_lookup_banked<s>(lut, lut_lane, st[1], mask1);
        mask = 2*mask + mask1;
    }
    // the masks are 255 times the number to subtract per byte, 0xfefefeff*255 = 1 (mod 2^32)
    return acc - mask*0xfefefeffu;
}

template <int planes, int ncols, int s>
static __device__ __forceinline__ void eq_dot_symbols_banked(
        const uint32_t * lut, const uint32_t lut_lane, const eq_stream * st, const uint32_t (* x)[8], int (* sum)[2]) {
    // the first planes%2 or 2 planes, and the others
    constexpr int planes_b = planes > 2 ? 2 : 0;
    constexpr int planes_a = planes - planes_b;
    const uint32_t val_a = eq_values_banked<planes_a, s>(lut, lut_lane, st);
#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        sum[c][0] = ggml_cuda_dp4a((int) val_a, (int) x[c][s], sum[c][0]);
    }
    if constexpr (planes_b > 0) {
        const uint32_t val_b = eq_values_banked<planes_b, s>(lut, lut_lane, st + planes_a);
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            sum[c][1] = ggml_cuda_dp4a((int) val_b, (int) x[c][s], sum[c][1]);
        }
    }
    if constexpr (s < 7) {
        eq_dot_symbols_banked<planes, ncols, s + 1>(lut, lut_lane, st, x, sum);
    }
}

// Lookups in the table over the whole window, 4 values of symbol s with an offset of 8.
template <int s>
static __device__ __forceinline__ uint32_t eq_lookup_signed(const uint32_t * lut, const uint32_t hi, const uint32_t lo) {
    // position of the window of 14 bits, times 4 for the offset
    constexpr int shift = (s < 5 ? 18 - 4*s : 28 - 4*s) - 2;
    const uint32_t bits   = s < 5 ? hi : lo;
    const uint32_t offset = (shift >= 0 ? bits >> (shift & 31) : bits << (-shift & 31)) & 0xfffcu;
    return *(const uint32_t *) ((const char *) lut + offset);
}

template <int planes, int ncols, int s>
static __device__ __forceinline__ void eq_dot_symbols_signed(
        const uint32_t * lut, const uint32_t * hi, const uint32_t * lo, const uint32_t (* x)[8], int * sum) {
    uint32_t acc = eq_lookup_signed<s>(lut, hi[0], lo[0]);
#pragma unroll
    for (int k = 1; k < planes; ++k) {
        acc = 2*acc + eq_lookup_signed<s>(lut, hi[k], lo[k]);
    }
    // the values have an offset of 8*(2^planes - 1), make it 128 less: int8
    acc ^= 0x80808080u;
#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        sum[c] = ggml_cuda_dp4a((int) acc, (int) x[c][s], sum[c]);
    }
    if constexpr (s < 7) {
        eq_dot_symbols_signed<planes, ncols, s + 1>(lut, hi, lo, x, sum);
    }
}

// Put the bits [10, 42) of the streams in hi. All lanes of the warp need to call this.
template <int planes>
static __device__ __forceinline__ void eq_stream_hi(const eq_bank_raw<planes> & raw, const int g, uint32_t * hi) {
#pragma unroll
    for (int k = 0; k < planes; ++k) {
        const uint32_t prev = ggml_cuda_shfl_up(raw.word[k], 1);
        const int bit = 8 + 10*k;
        const uint32_t init = bit < 32 ? __funnelshift_r(raw.header[0], raw.header[1], bit & 31) : raw.header[1] >> (bit & 31);
        hi[k] = __funnelshift_r(raw.word[k], g == 0 ? init : prev, 10);
    }
}

// dot products of the 32 values of a lane, times the scale of the bank
template <ggml_cuda_eq_lut lut_type, int planes, int ncols>
static __device__ __forceinline__ void eq_dot_bank(
        const uint32_t * lut, const eq_bank_raw<planes> & raw, const uint32_t * hi, const uint32_t (* x)[8], const float2 * ds, const float factor, float * res) {
    if constexpr (lut_type == EQ_LUT_BANKED) {
        eq_stream st[planes];
#pragma unroll
        for (int k = 0; k < planes; ++k) {
            st[k] = { hi[k], hi[k] >> 8, hi[k] >> 16, hi[k] >> 24, raw.word[k] >> 2, raw.word[k] << 2 };
        }
        int sum[ncols][2] = { { 0 } };
        eq_dot_symbols_banked<planes, ncols, 0>(lut, 4*(threadIdx.x % 16), st, x, sum);

        constexpr float offset = -EQ_BANKED_OFFSET*((1 << planes) - 1);
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            const int s = planes > 2 ? 4*sum[c][0] + sum[c][1] : sum[c][0];
            res[c] += factor*(ds[c].x*(float) s + offset*ds[c].y);
        }
    } else {
        int sum[ncols] = { 0 };
        eq_dot_symbols_signed<planes, ncols, 0>(lut, hi, raw.word, x, sum);

        constexpr float offset = 128 - 8*((1 << planes) - 1);
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            res[c] += factor*(ds[c].x*(float) sum[c] + offset*ds[c].y);
        }
    }
}

template <ggml_cuda_eq_lut lut_type>
static __device__ __forceinline__ void eq_make_lut(uint32_t * lut) {
    for (int i = threadIdx.x; i < EQ_LUT_SIZE; i += EQ_NTHREADS) {
        lut[i] = lut_type == EQ_LUT_SIGNED ?
            ggml_cuda_eq_apply_signs(ggml_cuda_eq_codebook[i & 0x3ff], i >> 10) : ggml_cuda_eq_codebook[i / 16] + 0x07070707u;
    }
    __syncthreads();
}

template <int bits, int ncols, ggml_cuda_eq_lut lut_type>
__launch_bounds__(EQ_NTHREADS, 1)
static __global__ void mul_mat_eq(
        const uint8_t * __restrict__ w, const uint32_t * __restrict__ x, const float2 * __restrict__ x_ds, const float * __restrict__ scale,
        float * __restrict__ dst, const int nblocks, const int nrows, const int64_t stride_w, const int64_t stride_dst, const int stride_scale) {
    constexpr int  planes0 = bits <= 4 ? bits : 4;
    constexpr int  planes1 = bits <= 4 ? 1    : bits - 4;
    constexpr bool dual    = bits > 4;
    constexpr int  bs      = GGML_EQ_BLOCK_SIZE(bits);
    constexpr bool aligned = bs % 4 == 0;
    constexpr int  nwarps  = EQ_NTHREADS/WARP_SIZE;

    extern __shared__ uint32_t lut_shared[]; // EQ_LUT_SIZE
    eq_make_lut<lut_type>(lut_shared);

    const int lane = threadIdx.x % WARP_SIZE;
    const int g    = lane % 8;
    const uint32_t * lut = lut_shared;

    // the groups of rows are divided evenly between the blocks, and their steps between the warps
    const int64_t ngroups_all = (nrows + EQ_NROWS_WARP - 1)/EQ_NROWS_WARP;
    const int     group_begin = ngroups_all* blockIdx.x     /gridDim.x;
    const int     group_end   = ngroups_all*(blockIdx.x + 1)/gridDim.x;
    const int     nsteps      = (nblocks + 3)/4;
    const int64_t nunits      = (int64_t) (group_end - group_begin)*nsteps;
    const int     warp        = threadIdx.x/WARP_SIZE;
    const int     unit_end    = nunits*(warp + 1)/nwarps;

    // lane r*ncols + c has the sum for row r and column c
    const auto store = [&](const int group, const float sum) {
        const int row = (group_begin + group)*EQ_NROWS_WARP + lane/ncols;
        if (lane < EQ_NROWS_WARP*ncols && row < nrows) {
            dst[(lane%ncols)*stride_dst + row] = sum*(scale ? scale[(int64_t) row*stride_scale] : 1.0f);
        }
    };

    // sums of the group that an earlier warp began, and of the group that a later warp ends
    float sum_head = 0.0f;
    float sum_tail = 0.0f;

    for (int unit = nunits*warp/nwarps; unit < unit_end; ) {
        const int group      = unit/nsteps;
        const int step_begin = unit - group*nsteps;
        const int step_end   = min(nsteps, step_begin + unit_end - unit);
        const int row0       = (group_begin + group)*EQ_NROWS_WARP;
        unit += step_end - step_begin;

        const uint8_t * w_row[EQ_NROWS_WARP];
        float res[EQ_NROWS_WARP][ncols];
#pragma unroll
        for (int r = 0; r < EQ_NROWS_WARP; ++r) {
            w_row[r] = w + min(row0 + r, nrows - 1)*stride_w;
#pragma unroll
            for (int c = 0; c < ncols; ++c) {
                res[r][c] = 0.0f;
            }
        }

        // the words of the next step are loaded before the work on this one
        eq_bank_raw<planes0> next0[EQ_NROWS_WARP];
        eq_bank_raw<planes1> next1[EQ_NROWS_WARP];
        const auto load = [&](const int b) {
            if (b < min(nblocks, 4*step_end)) {
#pragma unroll
                for (int r = 0; r < EQ_NROWS_WARP; ++r) {
                    eq_load_bank<planes0, aligned>(next0[r], w_row[r] + (int64_t) b*bs, g);
                    if constexpr (dual) {
                        eq_load_bank<planes1, false>(next1[r], w_row[r] + (int64_t) b*bs + GGML_EQ_BANK1, g);
                    }
                }
            }
        };

        int b = 4*step_begin + lane/8;
        load(b);
        for (int step = step_begin; step < step_end; ++step, b += 4) {
            eq_bank_raw<planes0> cur0[EQ_NROWS_WARP];
            eq_bank_raw<planes1> cur1[EQ_NROWS_WARP];
#pragma unroll
            for (int r = 0; r < EQ_NROWS_WARP; ++r) {
                cur0[r] = next0[r];
                if constexpr (dual) {
                    cur1[r] = next1[r];
                }
            }
            load(b + 4);

            uint32_t hi0[EQ_NROWS_WARP][planes0];
            uint32_t hi1[EQ_NROWS_WARP][planes1];
#pragma unroll
            for (int r = 0; r < EQ_NROWS_WARP; ++r) {
                eq_stream_hi<planes0>(cur0[r], g, hi0[r]);
                if constexpr (dual) {
                    eq_stream_hi<planes1>(cur1[r], g, hi1[r]);
                }
            }

            if (b < nblocks) {
                uint32_t xc[ncols][8];
                float2   dc[ncols];
#pragma unroll
                for (int c = 0; c < ncols; ++c) {
                    const int     i  = 8*b + g; // group of 32 values
                    const uint4 * xi = (const uint4 *) (x + ((int64_t) c*nblocks*8 + i)*8);
                    const uint4 x0 = xi[0];
                    const uint4 x1 = xi[1];
                    xc[c][0] = x0.x; xc[c][1] = x0.y; xc[c][2] = x0.z; xc[c][3] = x0.w;
                    xc[c][4] = x1.x; xc[c][5] = x1.y; xc[c][6] = x1.z; xc[c][7] = x1.w;
                    dc[c] = x_ds[(int64_t) c*nblocks*8 + i];
                }

#pragma unroll
                for (int r = 0; r < EQ_NROWS_WARP; ++r) {
                    const float d0 = ggml_cuda_eq_scale(cur0[r].header[0]);
                    eq_dot_bank<lut_type, planes0, ncols>(lut, cur0[r], hi0[r], xc, dc, d0, res[r]);
                    if constexpr (dual) {
                        const float d1 = d0*ggml_cuda_eq_scale(cur1[r].header[0])/(float) (64 << planes1);
                        eq_dot_bank<lut_type, planes1, ncols>(lut, cur1[r], hi1[r], xc, dc, d1, res[r]);
                    }
                }
            }
        }

        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < EQ_NROWS_WARP; ++r) {
#pragma unroll
            for (int c = 0; c < ncols; ++c) {
                const float sum_rc = warp_reduce_sum(res[r][c]);
                sum = lane == r*ncols + c ? sum_rc : sum;
            }
        }
        if (step_begin > 0) {
            sum_head = sum;
        } else if (step_end < nsteps) {
            sum_tail = sum;
        } else {
            store(group, sum);
        }
    }

    // the lookups are done: the shared memory takes the heads, the warp that began a group adds them to its tail
    __syncthreads();
    float * heads = (float *) lut_shared;
    heads[threadIdx.x] = sum_head;
    __syncthreads();

    const int unit_begin = nunits*warp/nwarps;
    const int group_last = (unit_end - 1)/nsteps;
    if (unit_begin < unit_end && unit_end % nsteps != 0 && group_last*nsteps >= unit_begin) {
        for (int i = warp + 1; i < nwarps && nunits*i/nwarps < (int64_t) (group_last + 1)*nsteps; ++i) {
            sum_tail += heads[i*WARP_SIZE + lane];
        }
        store(group_last, sum_tail);
    }
}

struct eq_args {
    const uint8_t  * w;
    const uint32_t * x;
    const float2   * x_ds;
    const float    * scale;
    float          * dst;
    int     nblocks;
    int     nrows;
    int64_t stride_w;
    int64_t stride_dst;
    int     stride_scale;
    int     grid;
};

template <int bits, int ncols>
static void eq_launch(const eq_args & a, const ggml_cuda_eq_lut lut_type, cudaStream_t stream) {
    constexpr size_t nbytes_shared = EQ_LUT_SIZE*sizeof(uint32_t);
    if (lut_type == EQ_LUT_SIGNED) {
        CUDA_CHECK(cudaFuncSetAttribute(mul_mat_eq<bits, ncols, EQ_LUT_SIGNED>, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        mul_mat_eq<bits, ncols, EQ_LUT_SIGNED><<<a.grid, EQ_NTHREADS, nbytes_shared, stream>>>(
            a.w, a.x, a.x_ds, a.scale, a.dst, a.nblocks, a.nrows, a.stride_w, a.stride_dst, a.stride_scale);
    } else {
        CUDA_CHECK(cudaFuncSetAttribute(mul_mat_eq<bits, ncols, EQ_LUT_BANKED>, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        mul_mat_eq<bits, ncols, EQ_LUT_BANKED><<<a.grid, EQ_NTHREADS, nbytes_shared, stream>>>(
            a.w, a.x, a.x_ds, a.scale, a.dst, a.nblocks, a.nrows, a.stride_w, a.stride_dst, a.stride_scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int bits>
static void eq_launch_ncols(const eq_args & a, const int ncols, const ggml_cuda_eq_lut lut_type, cudaStream_t stream) {
    switch (ncols) {
        case 1: eq_launch<bits, 1>(a, lut_type, stream); break;
        case 2: eq_launch<bits, 2>(a, lut_type, stream); break;
        case 3: eq_launch<bits, 3>(a, lut_type, stream); break;
        case 4: eq_launch<bits, 4>(a, lut_type, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

static ggml_cuda_eq_lut eq_get_lut_type() {
    static const ggml_cuda_eq_lut type = [] {
        const char * env = getenv("GGML_CUDA_EQ_LUT");
        return env != nullptr && strcmp(env, "signed") == 0 ? EQ_LUT_SIGNED : EQ_LUT_BANKED;
    }();
    return type;
}

void ggml_cuda_mul_mat_eq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_is_eq(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(src1) && ggml_is_contiguous(dst));

    cudaStream_t stream = ctx.stream();

    const int64_t n     = src0->ne[0];
    const int64_t ncols = ggml_nrows(src1);
    const int     bits  = src0->type - GGML_TYPE_EQ1 + 1;

    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(!scale || (scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale)));

    ggml_cuda_pool_alloc<uint32_t> x(ctx.pool(), ncols*n/sizeof(uint32_t));
    ggml_cuda_pool_alloc<float2>   x_ds(ctx.pool(), ncols*n/32);
    GGML_ASSERT((uintptr_t) x.get() % sizeof(uint4) == 0);

    const int64_t ngroups = ncols*n/32;
    const int     nblocks_quantize = (int) ((ngroups + 7)/8);
    if (src1->type == GGML_TYPE_F32) {
        eq_quantize_src1<float><<<nblocks_quantize, 256, 0, stream>>>(
            (const float *) src1->data, (int8_t *) x.get(), x_ds.get(), n, ncols, n);
    } else {
        eq_quantize_src1<nv_bfloat16><<<nblocks_quantize, 256, 0, stream>>>(
            (const nv_bfloat16 *) src1->data, (int8_t *) x.get(), x_ds.get(), n, ncols, n);
    }
    CUDA_CHECK(cudaGetLastError());

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    eq_args args = {};
    args.w            = (const uint8_t *) src0->data;
    args.scale        = scale ? (const float *) scale->data : nullptr;
    args.nblocks      = (int) (n/QK_EQ);
    args.nrows        = (int) src0->ne[1];
    args.stride_w     = src0->nb[1];
    args.stride_dst   = dst->ne[0];
    args.stride_scale = scale && ggml_nelements(scale) > 1 ? 1 : 0;
    args.grid         = (int) std::min<int64_t>(nsm, (src0->ne[1] + EQ_NROWS_WARP - 1)/EQ_NROWS_WARP);

    const ggml_cuda_eq_lut lut_type = eq_get_lut_type();

    for (int64_t c = 0; c < ncols; c += EQ_MAX_NCOLS) {
        const int nc = (int) std::min<int64_t>(EQ_MAX_NCOLS, ncols - c);
        args.x    = x.get()    + c*n/sizeof(uint32_t);
        args.x_ds = x_ds.get() + c*n/32;
        args.dst  = (float *) dst->data + c*dst->ne[0];
        switch (bits) {
            case 1: eq_launch_ncols<1>(args, nc, lut_type, stream); break;
            case 2: eq_launch_ncols<2>(args, nc, lut_type, stream); break;
            case 3: eq_launch_ncols<3>(args, nc, lut_type, stream); break;
            case 4: eq_launch_ncols<4>(args, nc, lut_type, stream); break;
            case 5: eq_launch_ncols<5>(args, nc, lut_type, stream); break;
            case 6: eq_launch_ncols<6>(args, nc, lut_type, stream); break;
            case 7: eq_launch_ncols<7>(args, nc, lut_type, stream); break;
            case 8: eq_launch_ncols<8>(args, nc, lut_type, stream); break;
            default: GGML_ABORT("fatal error");
        }
    }
}
