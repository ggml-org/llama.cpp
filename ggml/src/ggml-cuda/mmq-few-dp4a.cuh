#pragma once

#include "quantize.cuh"
#include "vecdotq.cuh"

namespace mmq_few_dp4a {

// One wave processes a weight row and reuses weight loads across the output columns in a tile.
constexpr int ncols_tile = 4;

static __device__ __forceinline__ float mmq_few_vec_dot_q4_K(
        const int (&v0)[QR4_K], const int (&v1)[QR4_K], const uint8_t * sc, const uint8_t * m,
        const float2 dm, const block_q8_1 * y, const int bq8_offset, const int iqs8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * yb = y + bq8_offset + i;
        const float d8 = __low2float(yb->ds);
        const int * q8 = (const int *) yb->qs + iqs8;
        const int u0 = q8[0];
        const int u1 = q8[4];
        const int dot1 = ggml_cuda_dp4a(v1[i], u1, ggml_cuda_dp4a(v0[i], u0, 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
        sumf_d += d8 * (dot1 * sc[i]);
        sumf_m += d8 * (dot2 * m[i]);
    }
    return dm.x*sumf_d - dm.y*sumf_m;
}

static __device__ __forceinline__ float mmq_few_vec_dot_q6_K(
        const int (&vl)[VDR_Q6_K_Q8_1_MMVQ], const int (&vh)[VDR_Q6_K_Q8_1_MMVQ],
        const int8_t * scales, const float d, const block_q8_1 * y, const int bq8_offset, const int iqs8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4*i];
        int sumi = 0;
        const float d8 = __low2float(y[bq8_offset + 2*i].ds);
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            const int u = get_int_b4(y[bq8_offset + 2*i].qs, iqs8 + j);
            const int vil = (vl[j] >> (4*i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4*i)) << 4) & 0x30303030;
            sumi = ggml_cuda_dp4a(vil | vih, u, sumi);
            sumi = ggml_cuda_dp4a(0xE0E0E0E0, u, sumi);
        }
        sumf += d8 * (sumi * sc);
    }
    return d*sumf;
}

static __device__ __forceinline__ float mmq_few_vec_dot_q8_0(
        const int (&v)[VDR_Q8_0_Q8_1_MMVQ], const float d, const block_q8_1 * y, const int iqs8) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        sumi = ggml_cuda_dp4a(v[i], get_int_b4(y->qs, iqs8 + i), sumi);
    }
    return d * __low2float(y->ds) * sumi;
}

static __device__ __forceinline__ float mmq_few_vec_dot_q3_K(
        const int (&vl)[VDR_Q3_K_Q8_1_MMVQ], const int (&vh)[VDR_Q3_K_Q8_1_MMVQ], const int (&scales)[3],
        const float d, const block_q8_1 * y, const int bq8_offset, const int iqs8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int sc_low  = (scales[i/2] >> (16*(i%2))) & 0x0F;
        const int sc_high = (scales[2] >> (16*(i%2) + 2*(i/2))) & 0x03;
        const int sc = (sc_low | (sc_high << 4)) - 32;
        int sumi = 0;
        const float d8 = __low2float(y[bq8_offset + i].ds);
#pragma unroll
        for (int j = 0; j < VDR_Q3_K_Q8_1_MMVQ; ++j) {
            const int u = get_int_b4(y[bq8_offset + i].qs, iqs8 + j);
            const int vil = (vl[j] >> (2*i)) & 0x03030303;
            const int vih = ((vh[j] >> i) << 2) & 0x04040404;
            sumi = ggml_cuda_dp4a(vil | vih, u, sumi);
            sumi = ggml_cuda_dp4a(0xFCFCFCFC, u, sumi);
        }
        sumf += d8 * (sumi * sc);
    }
    return d*sumf;
}

static __device__ __forceinline__ float mmq_few_vec_dot_q5_K(
        const int (&vl)[2], const int (&vh)[2], const uint8_t * sc, const uint8_t * m, const float2 dm,
        const block_q8_1 * y, const int bq8_offset, const int iqs8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const float d8 = __low2float(y[bq8_offset + i].ds);
        const int * q8 = (const int *) y[bq8_offset + i].qs + iqs8;
        const int u0 = q8[0];
        const int u1 = q8[4];
        const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int dot1 = ggml_cuda_dp4a(vl0i | vh0i, u0, ggml_cuda_dp4a(vl1i | vh1i, u1, 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u0, ggml_cuda_dp4a(0x01010101, u1, 0));
        sumf_d += d8 * (dot1 * sc[i]);
        sumf_m += d8 * (dot2 * m[i]);
    }
    return dm.x*sumf_d - dm.y*sumf_m;
}

// shared by the 4-bit lookup formats, v0/v1 hold the table-decoded weight words
template <int n>
static __device__ __forceinline__ float mmq_few_vec_dot_table(
        const int (&v0)[n], const int (&v1)[n], const int ls, const float d,
        const block_q8_1 * y, const int iqs8) {
    const int * q8 = (const int *) y->qs + iqs8;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < n; ++l) {
        sumi = ggml_cuda_dp4a(v0[l], q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v1[l], q8[l + 4], sumi);
    }
    return d * __low2float(y->ds) * (sumi * ls);
}

static __device__ __forceinline__ float mmq_few_vec_dot_iq3_s(
        const int (&grid_l)[4], const int (&grid_h)[4], const int ls, const float d, const block_q8_1 * y) {
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int u0 = get_int_b4(y->qs, l0 + 0);
        const int u1 = get_int_b4(y->qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l[l0/2], u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h[l0/2], u1, sumi);
    }
    return d * __low2float(y->ds) * (sumi * ls);
}

static __device__ __forceinline__ float mmq_few_vec_dot_q4_0(
        const int (&v)[VDR_Q4_0_Q8_1_MMVQ], const float d, const block_q8_1 * y, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
        const int u0 = get_int_b4(y->qs, iqs + i);
        const int u1 = get_int_b4(y->qs, iqs + i + QI4_0);
        sumi = ggml_cuda_dp4a((v[i] >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = ggml_cuda_dp4a((v[i] >> 4) & 0x0F0F0F0F, u1, sumi);
    }
    const float2 ds8f = __half22float2(y->ds);
    return d * (sumi * ds8f.x - (8*VDR_Q4_0_Q8_1_MMVQ/QI4_0) * ds8f.y);
}

static __device__ __forceinline__ float mmq_few_vec_dot_q4_1(
        const int (&v)[VDR_Q4_1_Q8_1_MMVQ], const float2 dm, const block_q8_1 * y, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
        const int u0 = get_int_b4(y->qs, iqs + i);
        const int u1 = get_int_b4(y->qs, iqs + i + QI4_1);
        sumi = ggml_cuda_dp4a((v[i] >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = ggml_cuda_dp4a((v[i] >> 4) & 0x0F0F0F0F, u1, sumi);
    }
    const float2 ds8f = __half22float2(y->ds);
    return sumi * (dm.x * ds8f.x) + (dm.y * ds8f.y) / (QI8_1 / (VDR_Q4_1_Q8_1_MMVQ * QR4_1));
}

static __device__ __forceinline__ float mmq_few_vec_dot_q5_0(
        const int (&vl)[VDR_Q5_0_Q8_1_MMVQ], const int (&vh)[VDR_Q5_0_Q8_1_MMVQ],
        const float d, const block_q8_1 * y, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
        const int u0 = get_int_b4(y->qs, iqs + i);
        const int u1 = get_int_b4(y->qs, iqs + i + QI5_0);
        int vi0 = (vl[i] >> 0) & 0x0F0F0F0F;
        vi0 |= (vh[i] <<  4) & 0x00000010;
        vi0 |= (vh[i] << 11) & 0x00001000;
        vi0 |= (vh[i] << 18) & 0x00100000;
        vi0 |= (vh[i] << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl[i] >> 4) & 0x0F0F0F0F;
        vi1 |= (vh[i] >> 12) & 0x00000010;
        vi1 |= (vh[i] >>  5) & 0x00001000;
        vi1 |= (vh[i] <<  2) & 0x00100000;
        vi1 |= (vh[i] <<  9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
    }
    const float2 ds8f = __half22float2(y->ds);
    return d * (sumi * ds8f.x - (16*VDR_Q5_0_Q8_1_MMVQ/QI5_0) * ds8f.y);
}

static __device__ __forceinline__ float mmq_few_vec_dot_q5_1(
        const int (&vl)[VDR_Q5_1_Q8_1_MMVQ], const int (&vh)[VDR_Q5_1_Q8_1_MMVQ],
        const float2 dm, const block_q8_1 * y, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
        const int u0 = get_int_b4(y->qs, iqs + i);
        const int u1 = get_int_b4(y->qs, iqs + i + QI5_1);
        int vi0 = (vl[i] >> 0) & 0x0F0F0F0F;
        vi0 |= (vh[i] <<  4) & 0x00000010;
        vi0 |= (vh[i] << 11) & 0x00001000;
        vi0 |= (vh[i] << 18) & 0x00100000;
        vi0 |= (vh[i] << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl[i] >> 4) & 0x0F0F0F0F;
        vi1 |= (vh[i] >> 12) & 0x00000010;
        vi1 |= (vh[i] >>  5) & 0x00001000;
        vi1 |= (vh[i] <<  2) & 0x00100000;
        vi1 |= (vh[i] <<  9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
    }
    const float2 ds8f = __half22float2(y->ds);
    return sumi * (dm.x * ds8f.x) + (dm.y * ds8f.y) / (QI8_1 / (VDR_Q5_1_Q8_1_MMVQ * QR5_1));
}

static __device__ __forceinline__ float mmq_few_vec_dot_q2_K(
        const int (&v)[VDR_Q2_K_Q8_1_MMVQ], const int (&scales)[2], const float2 dm,
        const block_q8_1 * y, const int bq8_offset, const int iqs8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int sc = scales[i/2] >> (16*(i%2));
        int sumi_d = 0;
        int sumi_m = 0;
        const float d8 = __low2float(y[bq8_offset + i].ds);
#pragma unroll
        for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j) {
            const int u = get_int_b4(y[bq8_offset + i].qs, iqs8 + j);
            const int vi = (v[j] >> (2*i)) & 0x03030303;
            sumi_d = ggml_cuda_dp4a(vi, u, sumi_d);
            sumi_m = ggml_cuda_dp4a(0x01010101, u, sumi_m);
        }
        sumf_d += d8 * (sumi_d * (sc & 0xF));
        sumf_m += d8 * (sumi_m * ((sc >> 4) & 0xF));
    }
    return dm.x*sumf_d - dm.y*sumf_m;
}

static __device__ __forceinline__ float mmq_few_vec_dot_nvfp4(
        const int2 (&v0)[VDR_NVFP4_Q8_1_MMVQ/2], const int2 (&v1)[VDR_NVFP4_Q8_1_MMVQ/2],
        const int (&sc)[VDR_NVFP4_Q8_1_MMVQ/2], const block_q8_1 * y, const int iqs) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ/2; ++i) {
        const int is = (iqs + 2*i) >> 1;
        const block_q8_1 * yb = y + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = ggml_cuda_dp4a(v0[i].x, get_int_b4(yb->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v0[i].y, get_int_b4(yb->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v1[i].x, get_int_b4(yb->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v1[i].y, get_int_b4(yb->qs, i8 + 3), sumi);
        const float d = ggml_cuda_ue4m3_to_fp32(sc[i]) * __low2float(yb->ds);
        sum += d * float(sumi);
    }
    return sum;
}

template <ggml_type type>
static __global__ void mul_mat_q_few(
        const char * x, const block_q8_1 * y, float * dst,
        const int64_t nblocks, const int64_t stride_y, const int64_t stride_dst, const int ncols) {
#if defined(GCN)
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int64_t row = blockIdx.x;
    const int col = ncols_tile*blockIdx.y;
    const int tid = threadIdx.x;
    const int iqs = vdr*(tid % (qi/vdr));
    float sum[ncols_tile] = {0.0f};

    if constexpr (type == GGML_TYPE_Q4_K) {
        const int bq8_offset = QR4_K*((iqs/2)/(QI8_1/2));
        const int iqs8 = (iqs/2)%4;
        const int scale_idx = (bq8_offset/2) & 1;
        const uint32_t hi = (uint32_t) -(int32_t) (bq8_offset/2 >= 2);
        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q4_K * bx = (const block_q4_K *) (x + row*nblocks*sizeof(block_q4_K)) + kbx;
            const int * q4 = (const int *) (bx->qs + 16*bq8_offset + 4*iqs8);
            const int q0 = q4[0];
            const int q1 = q4[4];
            int v0[QR4_K];
            int v1[QR4_K];
#pragma unroll
            for (int i = 0; i < QR4_K; ++i) {
                v0[i] = (q0 >> (4*i)) & 0x0F0F0F0F;
                v1[i] = (q1 >> (4*i)) & 0x0F0F0F0F;
            }
            const uint16_t * scales = (const uint16_t *) bx->scales;
            const uint32_t s0 = scales[scale_idx + 0];
            const uint32_t s2 = scales[scale_idx + 2];
            const uint32_t s4 = scales[scale_idx + 4];
            uint16_t aux[2];
            aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | (((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const uint8_t * sc = (const uint8_t *) aux;
            const uint8_t * m = sc + 2;
            const float2 dm = __half22float2(bx->dm);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q4_K(v0, v1, sc, m, dm,
                        y + (col + j)*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs8);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        const int bq8_offset = 2*QR6_K*(iqs/(QI6_K/2)) + (iqs % (QI6_K/2))/(QI6_K/4);
        const int scale_offset = (QI6_K/4)*(iqs/(QI6_K/2)) + (iqs % (QI6_K/2))/(QI6_K/8);
        const int vh_shift = 2*((iqs % (QI6_K/2))/(QI6_K/4));
        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q6_K * bx = (const block_q6_K *) (x + row*nblocks*sizeof(block_q6_K)) + kbx;
            int vl[VDR_Q6_K_Q8_1_MMVQ];
            int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
            for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
                vl[j] = get_int_b2(bx->ql, iqs + j);
                vh[j] = get_int_b2(bx->qh, (QI6_K/4)*(iqs/(QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
            }
            const int8_t * scales = bx->scales + scale_offset;
            const float d = __half2float(bx->d);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q6_K(vl, vh, scales, d,
                        y + (col + j)*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs % QI8_1);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q8_0) {

        const int iqs8 = iqs % QI8_1;
        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q8_0 * bx = (const block_q8_0 *) (x + row*nblocks*sizeof(block_q8_0)) + kbx;
            int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
            for (int j = 0; j < VDR_Q8_0_Q8_1_MMVQ; ++j) {
                v[j] = get_int_b2(bx->qs, iqs8 + j);
            }
            const float d = __half2float(bx->d);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q8_0(v, d,
                        y + (col + j)*stride_y + kbx*(QK8_0/QK8_1), iqs8);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const int bq8_offset = QR3_K*(iqs/(QI3_K/2));
        const int iqs8 = iqs % QI8_1;
        const int sc_shift = 8*(iqs8/(QI8_1/2)) + 4*(iqs/(QI3_K/2));
        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q3_K * bx = (const block_q3_K *) (x + row*nblocks*sizeof(block_q3_K)) + kbx;
            int vl[VDR_Q3_K_Q8_1_MMVQ];
            int vh[VDR_Q3_K_Q8_1_MMVQ];
#pragma unroll
            for (int j = 0; j < VDR_Q3_K_Q8_1_MMVQ; ++j) {
                vl[j] = get_int_b2(bx->qs, iqs + j);
                vh[j] = get_int_b2(bx->hmask, iqs8 + j) >> bq8_offset;
            }
            int scales[3];
#pragma unroll
            for (int l = 0; l < 3; ++l) {
                scales[l] = get_int_b2(bx->scales, l) >> sc_shift;
            }
            const float d = bx->d;
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q3_K(vl, vh, scales, d,
                        y + (col + j)*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs8);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        const int bq8_offset = QR5_K*((iqs/2)/(QI8_1/2));
        const int iqs8 = (iqs/2)%4;
        const int scale_idx = (bq8_offset/2) & 1;
        const uint32_t hi = (uint32_t) -(int32_t) (bq8_offset/2 >= 2);
        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q5_K * bx = (const block_q5_K *) (x + row*nblocks*sizeof(block_q5_K)) + kbx;
            const int * ql = (const int *) (bx->qs + 16*bq8_offset + 4*iqs8);
            const int * qh = (const int *) (bx->qh + 4*iqs8);
            int vl[2];
            int vh[2];
            vl[0] = ql[0];
            vl[1] = ql[4];
            vh[0] = qh[0] >> bq8_offset;
            vh[1] = qh[4] >> bq8_offset;
            const uint16_t * scales = (const uint16_t *) bx->scales;
            const uint32_t s0 = scales[scale_idx + 0];
            const uint32_t s2 = scales[scale_idx + 2];
            const uint32_t s4 = scales[scale_idx + 4];
            uint16_t aux[2];
            aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | (((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const uint8_t * sc = (const uint8_t *) aux;
            const uint8_t * m = sc + 2;
            const float2 dm = __half22float2(bx->dm);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q5_K(vl, vh, sc, m, dm,
                        y + (col + j)*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs8);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {

        const int iqs8 = iqs % QI8_1;
        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_iq4_nl * bx = (const block_iq4_nl *) (x + row*nblocks*sizeof(block_iq4_nl)) + kbx;
            int v0[VDR_IQ4_NL_Q8_1_MMVQ];
            int v1[VDR_IQ4_NL_Q8_1_MMVQ];
#pragma unroll
            for (int l = 0; l < VDR_IQ4_NL_Q8_1_MMVQ; ++l) {
                const int2 v = get_int_from_table_16(get_int_b2(bx->qs, iqs8 + l), kvalues_iq4nl);
                v0[l] = v.x;
                v1[l] = v.y;
            }
            const float d = __half2float(bx->d);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_table(v0, v1, 1, d,
                        y + (col + j)*stride_y + kbx*(QK4_NL/QK8_1), iqs8);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {

        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_iq4_xs * bx = (const block_iq4_xs *) (x + row*nblocks*sizeof(block_iq4_xs)) + kbx;
            int v0[4];
            int v1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int2 v = get_int_from_table_16(get_int_b4(bx->qs, iqs + j), kvalues_iq4nl);
                v0[j] = v.x;
                v1[j] = v.y;
            }
            const int ls = ((bx->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bx->scales_h >> (iqs/2)) & 0x03) << 4);
            const float d = __half2float(bx->d);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_table(v0, v1, ls - 32, d,
                        y + (col + j)*stride_y + kbx*(QK_K/QK8_1) + iqs/4, 0);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ3_S) {

        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_iq3_s * bx = (const block_iq3_s *) (x + row*nblocks*sizeof(block_iq3_s)) + kbx;
            const int2 qs_packed = make_int2(get_int_b2(bx->qs, iqs + 0), get_int_b2(bx->qs, iqs + 1));
            const uint8_t * qs = (const uint8_t *) &qs_packed;
            const int qh = bx->qh[iqs/2];
            const int signs_packed_32 = get_int_b2(bx->signs, iqs/2);
            const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
            int grid_l[4];
            int grid_h[4];
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                const int2 grid_pos = make_int2(
                    iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                    iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
                const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
                const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);
                grid_l[l0/2] = __vsub4(grid_pos.x ^ signs0, signs0);
                grid_h[l0/2] = __vsub4(grid_pos.y ^ signs1, signs1);
            }
            const int ls = 1 + 2*((bx->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
            const float d = __half2float(bx->d);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_iq3_s(grid_l, grid_h, ls, d,
                        y + (col + j)*stride_y + kbx*(QK_K/QK8_1) + iqs/2);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q4_0) {

        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q4_0 * bx = (const block_q4_0 *) (x + row*nblocks*sizeof(block_q4_0)) + kbx;
            int v[VDR_Q4_0_Q8_1_MMVQ];
#pragma unroll
            for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
                v[i] = get_int_b2(bx->qs, iqs + i);
            }
            const float d = __half2float(bx->d);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q4_0(v, d,
                        y + (col + j)*stride_y + kbx*(QK4_0/QK8_1), iqs);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q4_1) {

        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q4_1 * bx = (const block_q4_1 *) (x + row*nblocks*sizeof(block_q4_1)) + kbx;
            int v[VDR_Q4_1_Q8_1_MMVQ];
#pragma unroll
            for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
                v[i] = get_int_b4(bx->qs, iqs + i);
            }
            const float2 dm = __half22float2(bx->dm);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q4_1(v, dm,
                        y + (col + j)*stride_y + kbx*(QK4_1/QK8_1), iqs);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_0) {

        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q5_0 * bx = (const block_q5_0 *) (x + row*nblocks*sizeof(block_q5_0)) + kbx;
            int vl[VDR_Q5_0_Q8_1_MMVQ];
            int vh[VDR_Q5_0_Q8_1_MMVQ];
#pragma unroll
            for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
                vl[i] = get_int_b2(bx->qs, iqs + i);
                vh[i] = get_int_b2(bx->qh, 0) >> (4 * (iqs + i));
            }
            const float d = __half2float(bx->d);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q5_0(vl, vh, d,
                        y + (col + j)*stride_y + kbx*(QK5_0/QK8_1), iqs);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_1) {

        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q5_1 * bx = (const block_q5_1 *) (x + row*nblocks*sizeof(block_q5_1)) + kbx;
            int vl[VDR_Q5_1_Q8_1_MMVQ];
            int vh[VDR_Q5_1_Q8_1_MMVQ];
#pragma unroll
            for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
                vl[i] = get_int_b4(bx->qs, iqs + i);
                vh[i] = get_int_b4(bx->qh, 0) >> (4 * (iqs + i));
            }
            const float2 dm = __half22float2(bx->dm);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q5_1(vl, vh, dm,
                        y + (col + j)*stride_y + kbx*(QK5_1/QK8_1), iqs);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q2_K) {

        const int bq8_offset = QR2_K*(iqs/QI8_1);
        const int iqs8 = iqs % QI8_1;
        const int sc_shift = 8*(iqs8/(QI8_1/2));
        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_q2_K * bx = (const block_q2_K *) (x + row*nblocks*sizeof(block_q2_K)) + kbx;
            int v[VDR_Q2_K_Q8_1_MMVQ];
#pragma unroll
            for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j) {
                v[j] = get_int_b4(bx->qs, iqs + j);
            }
            int scales[2];
            scales[0] = get_int_b4(bx->scales, 2*(iqs/QI8_1) + 0) >> sc_shift;
            scales[1] = get_int_b4(bx->scales, 2*(iqs/QI8_1) + 1) >> sc_shift;
            const float2 dm = __half22float2(bx->dm);
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_q2_K(v, scales, dm,
                        y + (col + j)*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs8);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_MXFP4) {

        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_mxfp4 * bx = (const block_mxfp4 *) (x + row*nblocks*sizeof(block_mxfp4)) + kbx;
            int v0[VDR_MXFP4_Q8_1_MMVQ];
            int v1[VDR_MXFP4_Q8_1_MMVQ];
#pragma unroll
            for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
                const int2 v = get_int_from_table_16(get_int_b1(bx->qs, iqs + l), kvalues_mxfp4);
                v0[l] = v.x;
                v1[l] = v.y;
            }
            const float d = ggml_cuda_e8m0_to_fp32(bx->e) * 0.5f;
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_table(v0, v1, 1, d,
                        y + (col + j)*stride_y + kbx*(QK_MXFP4/QK8_1), iqs);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_NVFP4) {
        // NVFP4 blocks cover QK_NVFP4 values with a UE4M3 scale per 16-value sub-block
        for (int64_t kbx = tid/(qi/vdr); kbx < nblocks; kbx += vdr*warp_size/qi) {
            const block_nvfp4 * bx = (const block_nvfp4 *) (x + row*nblocks*sizeof(block_nvfp4)) + kbx;
            int2 v0[VDR_NVFP4_Q8_1_MMVQ/2];
            int2 v1[VDR_NVFP4_Q8_1_MMVQ/2];
            int sc[VDR_NVFP4_Q8_1_MMVQ/2];
#pragma unroll
            for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ/2; ++i) {
                const int iqs0 = iqs + 2*i;
                v0[i] = get_int_from_table_16(get_int_b4(bx->qs, iqs0 + 0), kvalues_mxfp4);
                v1[i] = get_int_from_table_16(get_int_b4(bx->qs, iqs0 + 1), kvalues_mxfp4);
                sc[i] = bx->d[iqs0 >> 1];
            }
#pragma unroll
            for (int j = 0; j < ncols_tile; ++j) {
                if (col + j < ncols) {
                    sum[j] += mmq_few_vec_dot_nvfp4(v0, v1, sc,
                        y + (col + j)*stride_y + kbx*(QK_NVFP4/QK8_1), iqs);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_tile; ++j) {
        sum[j] = warp_reduce_sum<warp_size>(sum[j]);
        if (tid == 0 && col + j < ncols) {
            dst[(col + j)*stride_dst + row] = sum[j];
        }
    }
#else
    GGML_UNUSED_VARS(x, y, dst, nblocks, stride_y, stride_dst, ncols);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

template <ggml_type type>
static void launch_mul_mat_q_few(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const block_q8_1 * y, const int64_t k_padded, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const dim3 blocks(src0->ne[1], (src1->ne[1] + ncols_tile - 1)/ncols_tile);
    const dim3 threads(warp_size);
    const ggml_cuda_kernel_launch_params params(blocks, threads, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_q_few<type>, params, (const char *) src0->data, y, (float *) dst->data,
        src0->ne[0]/ggml_cuda_type_traits<type>::qk, k_padded/QK8_1, dst->nb[1]/sizeof(float), (int) src1->ne[1]);
}

static void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(ids == nullptr && src1->type == GGML_TYPE_F32);
    cudaStream_t stream = ctx.stream();
    const int64_t k_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<block_q8_1> y(ctx.pool(), src1->ne[1]*k_padded/QK8_1);
    quantize_row_q8_1_cuda(src1->data, src1->type, y.get(), src1->ne[0], src1->nb[1]/sizeof(float),
        src1->nb[2]/sizeof(float), src1->nb[3]/sizeof(float), k_padded, src1->ne[1], 1, 1, stream);

    switch (src0->type) {
        case GGML_TYPE_Q4_K:
            launch_mul_mat_q_few<GGML_TYPE_Q4_K>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_q_few<GGML_TYPE_Q6_K>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q8_0:
            launch_mul_mat_q_few<GGML_TYPE_Q8_0>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_q_few<GGML_TYPE_Q3_K>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_q_few<GGML_TYPE_Q5_K>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_q_few<GGML_TYPE_IQ4_NL>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_q_few<GGML_TYPE_IQ4_XS>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_q_few<GGML_TYPE_IQ3_S>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q4_0:
            launch_mul_mat_q_few<GGML_TYPE_Q4_0>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q4_1:
            launch_mul_mat_q_few<GGML_TYPE_Q4_1>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q5_0:
            launch_mul_mat_q_few<GGML_TYPE_Q5_0>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q5_1:
            launch_mul_mat_q_few<GGML_TYPE_Q5_1>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_q_few<GGML_TYPE_Q2_K>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_q_few<GGML_TYPE_MXFP4>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        case GGML_TYPE_NVFP4:
            launch_mul_mat_q_few<GGML_TYPE_NVFP4>(src0, src1, dst, y.get(), k_padded, stream);
            break;
        default:
            GGML_ABORT("unsupported type for few-row MMQ");
    }
}

static bool mmq_few_supported(const ggml_type type, const int64_t nrows, const int64_t ncols, const int64_t k) {
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q6_K:
            // Tiled MMQ wins on larger shapes on gfx906; the small-row K limit depends on the type.
            return (nrows <= 128 && k <= (type == GGML_TYPE_Q2_K ? 8192 : 4096)) ||
                   (nrows <= 256 && ncols <= 16 && k <= 4096) ||
                   (nrows <= 256 && ncols <= 9 && k <= 8192) ||
                   (nrows <= 512 && ncols <= 12 && k <= 4096) ||
                   (nrows <= 1024 && ncols <= 9 && k <= 2048);
        case GGML_TYPE_Q8_0:
            // On gfx906, tiled MMQ wins on aligned rows at large N; the unaligned tile uses a slower fallback.
            if (ncols >= 20) return nrows % 128 != 0;
            if (ncols >= 13) return nrows <= 128 && k <= 4096;
            if (ncols >= 10) return nrows <= 512;
            return k <= 3072 || nrows < 1024;
        case GGML_TYPE_Q5_K:
            // Standard MMQ wins on larger row counts and long reductions on gfx906.
            return (nrows <= 256 && k <= 8192) ||
                   (nrows <= 512 && ncols <= 16 && k <= 4096) ||
                   (nrows <= 512 && ncols <= 9 && k <= 8192) ||
                   (nrows <= 128 && ncols <= 9);
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            // Tiled MMQ wins as the row count or K increases on gfx906.
            return (nrows <= 128 && k <= 8192) ||
                   (nrows <= 256 && k <= 4096) ||
                   (nrows <= 256 && ncols <= 16 && k <= 8192) ||
                   (nrows <= 512 && ncols <= 12 && k <= 4096) ||
                   (nrows <= 512 && ncols <= 16 && k <= 2048) ||
                   (nrows <= 1024 && ncols <= 9 && k <= 2048);
        case GGML_TYPE_Q4_K:
            // Tiled MMQ is faster on larger aligned matrices at high N.
            return (nrows <= 128 && k <= 14336) ||
                   (nrows <= 512 && ncols <= 23 && k <= 4096) ||
                   (nrows <= 512 && ncols <= 9 && k <= 8192) ||
                   (nrows % 128 != 0 && ncols >= 20 && k <= 4096);
        case GGML_TYPE_Q5_0:
            return (nrows <= 128 && k <= 14336) ||
                   (nrows <= 512 && ncols <= 23 && k <= 4096) ||
                   (nrows <= 768 && ncols <= 9 && k <= 8192) ||
                   (nrows <= 256 && ncols <= 16 && k <= 8192);
        case GGML_TYPE_Q5_1:
            return (nrows <= 128 && k <= 14336) ||
                   (nrows <= 512 && ncols <= 23 && k <= 4096) ||
                   (nrows < 512 && ncols >= 20 && k <= 4096) ||
                   (nrows <= 256 && ncols <= 16 && k <= 8192);
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
            return (nrows <= 128 && k <= 14336) ||
                   (nrows <= 512 && ncols <= 23 && k <= 4096) ||
                   (nrows <= 512 && ncols <= 12 && k <= 6144) ||
                   (nrows <= 256 && ncols <= 16 && k <= 8192) ||
                   (type == GGML_TYPE_IQ4_NL && nrows <= 767 && ncols <= 9 && k <= 8192);
        case GGML_TYPE_MXFP4:
            return (k <= 4096 && (nrows <= 512 || ncols >= 17)) ||
                   (nrows <= 256 && k <= 14336) ||
                   (nrows <= 512 && ncols <= 12 && k <= 6144);
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_NVFP4:
            return true;
        default:
            return false;
    }
}

static bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    GGML_UNUSED_VARS(src0, src1, ids);
    return false;
#else
    const int64_t nrows = src0->ne[1];
    const int64_t ncols = src1->ne[1];
    const int64_t k = src0->ne[0];
    return ids == nullptr && mmq_few_supported(src0->type, nrows, ncols, k) && src1->type == GGML_TYPE_F32 &&
        ncols >= 9 && ncols <= 24 && ggml_is_matrix(src0) && ggml_is_matrix(src1) &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
        ggml_cuda_is_aligned(src0, 4) && ggml_cuda_is_aligned(src1, 4) &&
        k % ggml_blck_size(src0->type) == 0 && k >= 2048 && k <= INT_MAX && nrows <= 1024;
#endif // GGML_CUDA_FORCE_CUBLAS
}

} // namespace mmq_few_dp4a
