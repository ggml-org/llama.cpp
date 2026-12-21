#pragma once

#include "common-math.cuh"

#include "mmq-config.cuh"
#include "mma.cuh"

using namespace ggml_cuda_mma;

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, typename acc_t>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_f(
        const int * __restrict__ x, const int * __restrict__ y, acc_t * __restrict__ sum, const int k00) {
    GGML_UNUSED(k00);
    using pack_t = std::conditional_t<type == GGML_TYPE_F32, float,
                   std::conditional_t<type == GGML_TYPE_F16, half2, nv_bfloat162>>;
    constexpr int sram_padding = ggml_cuda_mmq_get_sram_padding(type, J, fallback, prec_src1);
    constexpr int sram_stride  = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);

    const pack_t * xf = (const pack_t *) x;
    const pack_t * yf = (const pack_t *) y;

    if constexpr (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).use_mma()) {
        static_assert(sram_padding == 0 || sram_stride % 4 == 0, "MMA float MMQ requires 16-byte aligned padded rows");
        constexpr bool is_f32_acc = ggml_cuda_mmq_get_prec_acc(type, J, fallback, prec_src1) == GGML_PREC_F32;
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)
        constexpr data_layout input_layout = get_input_data_layout();
        typedef tile<16,  8, pack_t, input_layout>        tile_A;
        typedef tile<16,  8, pack_t, input_layout>        tile_B;
        typedef tile<16, 16, float,  DATA_LAYOUT_J_MAJOR> tile_C;
#elif defined(AMD_WMMA_128B_AVAILABLE)
        typedef tile<16,  8, pack_t, DATA_LAYOUT_I_MAJOR> tile_A;
        typedef tile<16,  8, pack_t, DATA_LAYOUT_I_MAJOR> tile_B;
        using tile_C = std::conditional_t<is_f32_acc,
            tile<16, 16, float,  DATA_LAYOUT_J_MAJOR>,
            tile<16,  8, pack_t, DATA_LAYOUT_J_MAJOR>>;
#elif defined(VOLTA_MMA_AVAILABLE)
        typedef tile<16,  4, pack_t, DATA_LAYOUT_I_MAJOR_MIRRORED_B> tile_A;
        typedef tile<16,  4, pack_t, DATA_LAYOUT_I_MAJOR_MIRRORED>   tile_B;
        using tile_C = std::conditional_t<is_f32_acc,
            tile<16, 16, float,  DATA_LAYOUT_J_MAJOR>,
            tile<16,  8, pack_t, DATA_LAYOUT_J_MAJOR>>;
#else
        typedef tile<16, 8, pack_t> tile_A;
        typedef tile< 8, 8, pack_t> tile_B;
        using tile_C = std::conditional_t<is_f32_acc,
            tile<16, 8, float>,
            tile<16, 4, pack_t>>;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)

        constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
        constexpr int ntx           = rows_per_warp / tile_A::I; // Number of x minitiles per warp.

        const int i0     = (threadIdx.y / ntx) * rows_per_warp;
        const int j_warp = (threadIdx.y % ntx) * tile_B::I;

        tile_A A[ntx][MMQ_TILE_NE_K / tile_A::J];

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int k0 = 0; k0 < MMQ_TILE_NE_K; k0 += tile_A::J) {
                if constexpr (sram_padding == 0) {
                    load_ldmatrix_swizzled<sram_stride>(A[n][k0 / tile_A::J], xf, (i0 + n*tile_A::I)*sram_stride + k0);
                } else {
                    load_ldmatrix(A[n][k0 / tile_A::J], xf + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
                }
            }
        }

        static_assert(sizeof(tile_C) == tile_C::ne * sizeof(acc_t), "tile_C must have no padding");
        tile_C * C = (tile_C *) sum;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_B::I) {
#pragma unroll
            for (int k0 = 0; k0 < MMQ_TILE_NE_K; k0 += tile_B::J) {
                tile_B B;
                if constexpr (sram_padding == 0) {
                    load_ldmatrix_swizzled<sram_stride>(B, yf, (j0 + j_warp)*sram_stride + k0);
                } else {
                    load_ldmatrix(B, yf + (j0 + j_warp)*sram_stride + k0, sram_stride);
                }

#pragma unroll
                for (int n = 0; n < ntx; ++n) {
                    mma(C[j0/tile_B::I + n], A[n][k0 / tile_A::J], B);
                }
            }
        }
    } else {
        static_assert(std::is_same_v<acc_t, float>, "non-MMA float MMQ only supports FP32 accumulation");
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
        constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
        constexpr int cpy_bytes = sram_padding % 4 == 0 ? 16 : 4;
        constexpr int cpy_ne    = cpy_bytes / sizeof(pack_t);

#pragma unroll
        for (int k0 = 0; k0 < MMQ_TILE_NE_K; k0 += cpy_ne) {
            alignas(cpy_bytes) pack_t x_val[I / warp_size][cpy_ne];
#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const uint32_t offset = i * sram_stride + k0;
                if constexpr (sram_padding == 0) {
                    ggml_cuda_memcpy_1<cpy_bytes>(x_val[i0 / warp_size], xf + ggml_cuda_mma::swizzle<sram_stride, pack_t>(offset, i));
                } else {
                    ggml_cuda_memcpy_1<cpy_bytes>(x_val[i0 / warp_size], xf + offset);
                }
            }

#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps) {
                const int j = j0 + threadIdx.y;
                alignas(cpy_bytes) pack_t y_val[cpy_ne];
                const uint32_t offset = j * sram_stride + k0;
                if constexpr (sram_padding == 0) {
                    ggml_cuda_memcpy_1<cpy_bytes>(y_val, yf + ggml_cuda_mma::swizzle<sram_stride, pack_t>(offset, j));
                } else {
                    ggml_cuda_memcpy_1<cpy_bytes>(y_val, yf + offset);
                }

#pragma unroll
                for (int i0 = 0; i0 < I; i0 += warp_size) {
                    float * acc = &sum[(j0 / nwarps) * (I / warp_size) + i0 / warp_size];
#pragma unroll
                    for (int l = 0; l < cpy_ne; ++l) {
                        ggml_cuda_mad(*acc, x_val[i0 / warp_size][l], y_val[l]);
                    }
                }
            }
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q4_0_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int max_cpy     = ggml_cuda_get_max_cpy_bytes();
    constexpr int mcpy_int    = max_cpy / sizeof(int);
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int kyqs = QI8_1 * ((k01/2) / (QI8_1/2)) + (k01/2) % (QI8_1/2);

                int tmp0[4], tmp1[4];
#pragma unroll
                for (int l0 = 0; l0 < 4 / mcpy_int; ++l0) {
                    ggml_cuda_memcpy_1<max_cpy>(tmp0 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + l0 * mcpy_int]);
                    ggml_cuda_memcpy_1<max_cpy>(tmp1 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + QI4_0 + l0 * mcpy_int]);
                }

                int v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    v[l] = x_qs[i*sram_stride + k0/QR4_0 + l];
                }

                const float d4  = x_df[i*sram_stride + k0/(QR4_0*QI4_0)];
                const half2 ds8 = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];

                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int vi0 = (v[l] >> 0) & 0x0F0F0F0F;
                    const int vi1 = (v[l] >> 4) & 0x0F0F0F0F;
                    sumi = ggml_cuda_dp4a(vi0, tmp0[l], sumi);
                    sumi = ggml_cuda_dp4a(vi1, tmp1[l], sumi);
                }

                const float2 ds8f = __half22float2(ds8);
                sum[j0/nwarps*I/warp_size + i0/warp_size] += d4 * (sumi * ds8f.x - 8.0f * ds8f.y);
            }
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q4_1_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int max_cpy     = ggml_cuda_get_max_cpy_bytes();
    constexpr int mcpy_int    = max_cpy / sizeof(int);
    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int kyqs = QI8_1 * ((k01/2) / (QI8_1/2)) + (k01/2) % (QI8_1/2);

                int tmp0[4], tmp1[4];
#pragma unroll
                for (int l0 = 0; l0 < 4 / mcpy_int; ++l0) {
                    ggml_cuda_memcpy_1<max_cpy>(tmp0 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + l0 * mcpy_int]);
                    ggml_cuda_memcpy_1<max_cpy>(tmp1 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + QI4_1 + l0 * mcpy_int]);
                }

                int v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    v[l] = x_qs[i*sram_stride + k0/QR4_1 + l];
                }

                const half2 dm4 = x_dm[i*sram_stride + k0/(QR4_1*QI4_1)];
                const half2 ds8 = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];

                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int vi0 = (v[l] >> 0) & 0x0F0F0F0F;
                    const int vi1 = (v[l] >> 4) & 0x0F0F0F0F;
                    sumi = ggml_cuda_dp4a(vi0, tmp0[l], sumi);
                    sumi = ggml_cuda_dp4a(vi1, tmp1[l], sumi);
                }

#ifdef FAST_FP16_AVAILABLE
                const float2 tmp = __half22float2(__hmul2(dm4, ds8));
                const float d4d8 = tmp.x;
                const float m4s8 = tmp.y;
#else
                const float2 dm4f = __half22float2(dm4);
                const float2 ds8f = __half22float2(ds8);
                const float d4d8 = dm4f.x * ds8f.x;
                const float m4s8 = dm4f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi * d4d8 + m4s8;
            }
        }
    }
}

template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#if defined(RDNA3)
    // On RDNA3 a fully unrolled k01 loop at J == 32 needs 256 VGPRs and spills to scratch: keep it rolled for J >= 32.
    constexpr int k01_unroll = J < 32 ? MMQ_TILE_NE_K/QI8_0 : 1;
#pragma unroll k01_unroll
#endif // defined(RDNA3)
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            float dB;
            const int j = j0 + tile_C::get_j(0);
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            } else {
                dB = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_A::I + tile_C::get_i(l);
                    const float dA = x_df[i*sram_stride + k0/QI8_0];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA*dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    tile_A A[ntx][MMQ_TILE_NE_K/QI8_0];
    float dA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_0];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_0], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;

                dA[n][l][k01/QI8_0] = x_df[i*sram_stride + k0/QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    dB[l] =             y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                } else {
                    dB[l] = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
                }
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_0], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA[n][l/2][k01/QI8_0]*dB[l%2];
                }
            }
        }
    }
#else
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_Q8);
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                if constexpr (padding == 1) {
                    int sumi = 0;
#pragma unroll
                    for (int k2 = 0; k2 < QI8_0; ++k2) {
                        sumi = ggml_cuda_dp4a(
                            x_qs[i*sram_stride  +  k00 + k01 + k2],
                            y_qs[j*MMQ_TILE_Y_K + (k00 + k01 + k2) % MMQ_TILE_NE_K],
                            sumi);
                    }

                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi
                        * x_df[i*sram_stride  +  (k00 + k01)/QI8_0]
                        * y_df[j*MMQ_TILE_Y_K + ((k00 + k01)/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                } else {
                    int sumi = 0;
#pragma unroll
                    for (int k02 = 0; k02 < QI8_0; k02 += 4) {
                        const int k0 = k00 + k01 + k02;

                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                    const int k0 = k00 + k01;
                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi * x_df[i*sram_stride + k0/QI8_0] * y_df[j*MMQ_TILE_Y_K + (k0/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                }
            }
        }
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}


template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_1_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float2 dsB = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_A::I + tile_C::get_i(l);
                    float2 dmA = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA.x*dsB.x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA.y*dsB.y;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)
    typedef tile<16,  8, int> tile_A;
    typedef tile< 8,  8, int> tile_B;
    typedef tile<16,  8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    tile_A   A[ntx][MMQ_TILE_NE_K/QI8_1];
    float2 dmA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_1];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_1], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
                const int k0 = k00 + k01;

                dmA[n][l][k01/QI8_1] = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B   B;
            float2 dsB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dsB[l] = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_1], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].x*dsB[l%2].x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].y*dsB[l%2].y;
                }
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_Q8);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                int sumi = 0;
                if constexpr (padding == 1) {
#pragma unroll
                    for (int k2 = 0; k2 < QI8_1; ++k2) {
                        sumi = ggml_cuda_dp4a(
                            x_qs[i*sram_stride  +  k00 + k01 + k2],
                            y_qs[j*MMQ_TILE_Y_K + (k00 + k01 + k2) % MMQ_TILE_NE_K],
                            sumi);
                    }
                } else {
#pragma unroll
                    for (int k02 = 0; k02 < QI8_1; k02 += 4) {
                        const int k0 = k00 + k01 + k02;

                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                }

                const int k0 = k00 + k01;
                const half2 dm = x_dm[i*sram_stride  + k0/QI8_1];
                const half2 ds = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];
#ifdef FAST_FP16_AVAILABLE
                const float2 tmp = __half22float2(__hmul2(dm, ds));
                const float d8d8 = tmp.x;
                const float m8s8 = tmp.y;
#else
                const float2 dmf = __half22float2(dm);
                const float2 dsf = __half22float2(ds);
                const float d8d8 = dmf.x * dsf.x;
                const float m8s8 = dmf.y * dsf.y;
#endif // FAST_FP16_AVAILABLE
                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi*d8d8 + m8s8;
            }
        }
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}

// Used for Q3_K, IQ2_S, and IQ2_XS:
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  4, int, input_layout>        tile_A;
    typedef tile<16,  4, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_C::I + tile_C::get_i(l);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l] * x_df[i*sram_stride + k0/4] * dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)

    typedef tile<16, 4, int> tile_A;
    typedef tile<16, 8, int> tile_A_8;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A  A[ntx][8];
    float  dA[ntx][tile_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(((tile_A_8 *) A[n])[k01/8], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
                const int k0 = k00 + k01;

                dA[n][l][k01/4] = x_df[i*sram_stride + k0/4];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dB[l%2]*(C[0].x[l]*dA[n][l/2][k01/4 + 0] + C[1].x[l]*dA[n][l/2][k01/4 + 1]);
                }
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_Q8);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                float sumf = 0.0f;
#pragma unroll
                for (int k02 = 0; k02 < QI8_0; k02 += QI8_0/2) {
                    int sumi = 0;
                    if constexpr (padding == 1) {
#pragma unroll
                        for (int l = 0; l < QI8_0/2; ++l) {
                            sumi = ggml_cuda_dp4a(
                                x_qs[i*sram_stride  + k0  + k02 + l],
                                y_qs[j*MMQ_TILE_Y_K + k01 + k02 + l],
                                sumi);
                        }
                    } else {
                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0  + k02);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k01 + k02);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                    sumf += sumi * x_df[i*sram_stride + (k0 + k02)/(QI8_0/2)];
                }
                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumf * y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }
        }
    }
#endif // AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q6_K_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  4, int, input_layout>        tile_A;
    typedef tile<16,  4, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * x_sc = (const int   *) x_df + MMQ_TILE_NE_K/QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_C::I + tile_C::get_i(l);
                    const int8_t * sc = (const int8_t *) (x_sc + i*sram_stride + k00/16);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l] * sc[k01/4] * x_df[i*sram_stride] * dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)

    typedef tile<16, 4, int> tile_A;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * x_sc = (const int   *) x_df + MMQ_TILE_NE_K/QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A   A[ntx][8];
    int    scA[ntx][tile_C::ne/2][8];
    float   dA[ntx][tile_C::ne/2];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/4 + 0], x_qs + (i0 + n*tile_A::I)*sram_stride + (k0 + 0),         sram_stride);
            load_ldmatrix(A[n][k01/4 + 1], x_qs + (i0 + n*tile_A::I)*sram_stride + (k0 + tile_A::J), sram_stride);
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 16) {
            const int k0 = k00 + k01;

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

                const int      sc_packed = x_sc[i*sram_stride + k0/16];
                const int8_t * sc        = (const int8_t *) &sc_packed;

#pragma unroll
                for (int ksc = 0; ksc < sizeof(int); ++ksc) {
                    scA[n][l][k01/4 + ksc] = sc[ksc];
                }
            }
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

            dA[n][l] = x_df[i*sram_stride];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
        float tmp[ntx][tile_C::ne] = {{0.0f}};

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + 0         + k01, MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + tile_B::J + k01, MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    tmp[n][l] += (C[0].x[l]*scA[n][l/2][k01/4 + 0] + C[1].x[l]*scA[n][l/2][k01/4 + 1])*dB[l%2];
                }
            }
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                sum[(j0/tile_C::J + n)*tile_C::ne + l] += tmp[n][l]*dA[n][l/2];
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(type, J, fallback, GGML_PREC_Q8);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) (x_qs + 2*MMQ_TILE_NE_K) + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * x_sc = (const int   *) (x_qs + 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K) + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 2*QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                const int sc_packed = x_sc[i*sram_stride + k0/16];
                const int8_t * sc_reg = (const int8_t *) &sc_packed;

                float sumf_d = 0.0f;
#pragma unroll
                for (int k02 = 0; k02 < 2*QI8_1; k02 += 8) {
                    int sumi_d[2] = {0, 0};
                    if constexpr (padding == 1) {
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi_d[s] = ggml_cuda_dp4a(
                                    x_qs[i*sram_stride  + k0  + k02 + 4*s + l],
                                    y_qs[j*MMQ_TILE_Y_K + k01 + k02 + 4*s + l],
                                    sumi_d[s]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            int u[4];
                            int v[4];
                            ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0  + k02 + 4*s);
                            ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k01 + k02 + 4*s);
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi_d[s] = ggml_cuda_dp4a(u[l], v[l], sumi_d[s]);
                            }
                        }
                    }
                    sumf_d += y_df[j*MMQ_TILE_Y_K + (k01 + k02)/QI8_1] * (sc_reg[k02/4 + 0]*sumi_d[0] + sc_reg[k02/4 + 1]*sumi_d[1]);
                }
                sum[j0/nwarps*I/warp_size + i0/warp_size] += x_df[i*sram_stride] * sumf_d;
            }
        }
    }
#endif // AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE
}

// ---------------------------------------------------------------------------------------------

// Shared MMA kernel for MXFP4 and NVFP4 on Blackwell.
// Both quantizations encode values as e2m1 (FP4) and produce one uint32 scale per
// m16n8k64 MMA call; only the PTX kind (scale_vec::2X ue8m0 vs scale_vec::4X ue4m3)
// and the per-type stride constant differ.
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_fp4_fp4(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 8, int>   tile_A;
    typedef tile<8,  8, int>   tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q4);
    constexpr int ntx           = rows_per_warp / tile_C::I;
    constexpr int nfrags        = MMQ_TILE_NE_K / tile_A::J;

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int *      x_qs = (const int *) x;
    const uint32_t * x_sc = (const uint32_t *) (x_qs + 2 * MMQ_TILE_NE_K);
    const int *      y_qs = (const int *) y + 4;
    const uint32_t * y_sc = (const uint32_t *) y;

    // 2 threads per quad supply the packed scale register to the block_scale MMA,
    // see https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-block-scaling
    const int tidx_A = threadIdx.x / 4 + (threadIdx.x % 2) * 8;
    const int tidx_B = threadIdx.x / 4;
    const int i0     = (threadIdx.y / ntx) * rows_per_warp;

    tile_A   A[ntx][nfrags];
    uint32_t scaleA[ntx][nfrags];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = k00 + frag * tile_A::J;
            load_ldmatrix(A[n][frag], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
            scaleA[n][frag] = x_sc[(i0 + n * tile_A::I + tidx_A) * sram_stride + k0 / tile_A::J];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        tile_B   B[nfrags];
        uint32_t scaleB[nfrags];

#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = frag * tile_B::J;
            load_generic(B[frag], y_qs + j0 * MMQ_TILE_Y_K + k0, MMQ_TILE_Y_K);
            scaleB[frag] = y_sc[(j0 + tidx_B) * MMQ_TILE_Y_K + frag];
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            // accumulate in place into the output sum array
            tile_C & C = *reinterpret_cast<tile_C *>(sum + (j0 / tile_C::J + n) * tile_C::ne);
#pragma unroll
            for (int frag = 0; frag < nfrags; ++frag) {
                mma_block_scaled_fp4<type>(C, A[n][frag], B[frag], scaleA[n][frag], scaleB[frag]);
            }
        }
    }
}

