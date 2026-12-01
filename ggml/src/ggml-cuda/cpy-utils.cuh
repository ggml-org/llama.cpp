#pragma once

#include "ggml-common.h"
#include "convert.cuh"

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

// Refit the q4_0 scale on a block: quantize, fit the scale to the codes, and repeat until it settles.
// Keep the candidate with the smallest error.
static __device__ float quantize_block_f32_q4_0_ls(const float * __restrict__ x, float d, uint8_t * __restrict__ qc) {
    const float id = d != 0.0f ? 1.0f/d : 0.0f;

    float sse = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j]*id + 8.5f;
        const int   q = v > 15.0f ? 15 : (v > 0.0f ? __float2int_rz(v) : 0);

        qc[j] = (uint8_t) q;

        const float e = d*((float) q - 8.0f) - x[j];
        sse += e*e;
    }

    return sse;
}

// Error of a written block against its source values, using the fp16 scale the reader sees.
static __device__ float block_sse_f32_q4_0(const float * __restrict__ x, const block_q4_0 * __restrict__ y) {
    const float d = __half2float(y->d);

    float sse = 0.0f;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float e0 = d*((float) (y->qs[j] & 0x0F) - 8.0f) - x[j];
        const float e1 = d*((float) (y->qs[j] >>   4) - 8.0f) - x[j + QK4_0/2];
        sse += e0*e0 + e1*e1;
    }

    return sse;
}

// Same block layout as q4_0, with the scale fitted to the block.
// The fit starts at the max-value scale and repeats on its own codes until it settles.
// The stock block competes as a candidate, so the fit never loses against it.
static __device__ void quantize_f32_q4_0_ls_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float mval = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        const float a = fabsf(v);
        if (a > amax || (a == amax && v > mval)) {
            amax = a;
            mval = v;
        }
    }

    // the reader uses the fp16 scale, so fit and compare at fp16 precision
    float d = __half2float(__float2half_rn(mval / -8.0f));

    uint8_t qc[QK4_0];
    uint8_t qc_best[QK4_0];

    float d_best;
    float sse_best;

    block_q4_0 stock;
    quantize_f32_q4_0_block(x, &stock);

    d_best   = __half2float(stock.d);
    sse_best = block_sse_f32_q4_0(x, &stock);

    for (int j = 0; j < QK4_0/2; ++j) {
        qc_best[j]           = stock.qs[j] & 0x0F;
        qc_best[j + QK4_0/2] = stock.qs[j] >>   4;
    }

    for (int iter = 0; iter < 4; ++iter) {
        const float sse = quantize_block_f32_q4_0_ls(x, d, qc);
        if (sse < sse_best) {
            sse_best = sse;
            d_best   = d;
            for (int j = 0; j < QK4_0; ++j) {
                qc_best[j] = qc[j];
            }
        }

        float num = 0.0f;
        float den = 0.0f;

        for (int j = 0; j < QK4_0; ++j) {
            const float l = (float) qc[j] - 8.0f;
            num += l * x[j];
            den += l * l;
        }

        if (den <= 0.0f) {
            break;
        }

        const float d_ls = num / den;
        // d_ls == d_ls rejects NaN blocks
        if (d_ls == 0.0f || d_ls != d_ls || (d_ls < 0.0f) != (d < 0.0f)) {
            break;
        }

        const float d_next = __half2float(__float2half_rn(d_ls));
        if (d_next == d) {
            break;
        }

        d = d_next;
    }

    y->d = __float2half(d_best);

    for (int j = 0; j < QK4_0/2; ++j) {
        y->qs[j] = qc_best[j] | (qc_best[j + QK4_0/2] << 4);
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_0_ls(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_ls_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_scalar(const char * cxi, char * cdsti) {
    *(dst_t *) cdsti = ggml_cuda_cast<dst_t>(*(const src_t *) cxi);
}
