#pragma once

// Computes C[M x N] += A[M x K] * B[K x N]

#include "simd-mappings.h"

// TODO: add support for sizeless vector types
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v)

// TODO: untested on avx512
// These are in units of GGML_F32_EPR
#if defined(__AVX512F__) || defined(__ARM_NEON)
    static constexpr int GEMM_RM = 4;
    static constexpr int GEMM_RN = 4; // 16+4+1 = 25/32
#elif defined(__AVX2__) || defined(__AVX__)
    static constexpr int GEMM_RM = 6;
    static constexpr int GEMM_RN = 2; // 12+2+1 = 15/16
#else
    static constexpr int GEMM_RM = 2;
    static constexpr int GEMM_RN = 2;
#endif

template <int RM, int RN>
static inline void simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N)
{
    static constexpr int KN = GGML_F32_EPR;

    GGML_F32_VEC acc[RM][RN];
    for (int64_t i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            acc[i][r] = GGML_F32_VEC_LOAD(C + i * N + r * KN);
        }
    }

    for (int64_t kk = 0; kk < K; kk++) {
        GGML_F32_VEC Bv[RN];
        for (int r = 0; r < RN; r++) {
            Bv[r] = GGML_F32_VEC_LOAD(B + kk * N + r * KN);
        }
        for (int64_t i = 0; i < RM; i++) {
            GGML_F32_VEC p = GGML_F32_VEC_SET1(A[i * K + kk]);
            for (int r = 0; r < RN; r++) {
                acc[i][r] = GGML_F32_VEC_FMA(acc[i][r], Bv[r], p);
            }
        }
    }

    for (int64_t i = 0; i < RM; i++) {
        for (int r = 0; r < RN; r++) {
            GGML_F32_VEC_STORE(C + i * N + r * KN, acc[i][r]);
        }
    }
}

template <int RM>
static inline void simd_gemm_ukernel_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int cols)
{
#if defined(__AVX512F__)
    const __mmask16 mask = (1u << cols) - 1;
    __m512 acc[RM];
    for (int64_t i = 0; i < RM; i++) {
        acc[i] = _mm512_maskz_loadu_ps(mask, C + i * N);
    }
    for (int64_t kk = 0; kk < K; kk++) {
        const __m512 b = _mm512_maskz_loadu_ps(mask, B + kk * N);
        for (int64_t i = 0; i < RM; i++) {
            acc[i] = _mm512_mask3_fmadd_ps(_mm512_set1_ps(A[i * K + kk]), b, acc[i], mask);
        }
    }
    for (int64_t i = 0; i < RM; i++) {
        _mm512_mask_storeu_ps(C + i * N, mask, acc[i]);
    }
#elif defined(__AVX2__)
    const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(cols), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256 acc[RM];
    for (int64_t i = 0; i < RM; i++) {
        acc[i] = _mm256_maskload_ps(C + i * N, mask);
    }
    for (int64_t kk = 0; kk < K; kk++) {
        const __m256 b = _mm256_maskload_ps(B + kk * N, mask);
        for (int64_t i = 0; i < RM; i++) {
            acc[i] = GGML_F32_VEC_FMA(acc[i], b, _mm256_set1_ps(A[i * K + kk]));
        }
    }
    for (int64_t i = 0; i < RM; i++) {
        _mm256_maskstore_ps(C + i * N, mask, acc[i]);
    }
#else
    for (int64_t j = 0; j < cols; j++) {
        for (int64_t i = 0; i < RM; i++) {
            float a = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                a += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = a;
        }
    }
#endif
}

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    static constexpr int KN = GGML_F32_EPR;

    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
            simd_gemm_ukernel<GEMM_RM, GEMM_RN>(C + jj, A, B + jj, K, N);
        }
        for (; jj + KN <= N; jj += KN) {
            simd_gemm_ukernel<GEMM_RM, 1>(C + jj, A, B + jj, K, N);
        }
        if (jj < N) {
            simd_gemm_ukernel_tail<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }

        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    // Tail rows: one at a time
    for (; ii < M; ii++) {
        int64_t jj = 0;
        for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
            simd_gemm_ukernel<1, GEMM_RN>(C + jj, A, B + jj, K, N);
        }
        for (; jj + KN <= N; jj += KN) {
            simd_gemm_ukernel<1, 1>(C + jj, A, B + jj, K, N);
        }
        if (jj < N) {
            simd_gemm_ukernel_tail<1>(C + jj, A, B + jj, K, N, N - jj);
        }

        A += K;
        C += N;
    }
}
#elif defined(GGML_SIMD) && defined(__riscv_v)
// RM accumulators + 1 B vector = RM + 1 <= 8  =>  RM <= 7
// Microkernel: C[RM x vl] += A[RM x K] * B[K x N]
template <int RM>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{
    static_assert(RM >= 1 && RM <= 7, "RM must be 1..7 for LMUL=4");

    vfloat32m4_t acc_0 = __riscv_vle32_v_f32m4(C + 0 * N, vl);
    vfloat32m4_t acc_1, acc_2, acc_3, acc_4, acc_5, acc_6;
    if constexpr (RM > 1) acc_1 = __riscv_vle32_v_f32m4(C + 1 * N, vl);
    if constexpr (RM > 2) acc_2 = __riscv_vle32_v_f32m4(C + 2 * N, vl);
    if constexpr (RM > 3) acc_3 = __riscv_vle32_v_f32m4(C + 3 * N, vl);
    if constexpr (RM > 4) acc_4 = __riscv_vle32_v_f32m4(C + 4 * N, vl);
    if constexpr (RM > 5) acc_5 = __riscv_vle32_v_f32m4(C + 5 * N, vl);
    if constexpr (RM > 6) acc_6 = __riscv_vle32_v_f32m4(C + 6 * N, vl);

    for (int kk = 0; kk < K; kk++) {
        vfloat32m4_t b_0 = __riscv_vle32_v_f32m4(B + kk * N, vl);

                              acc_0 = __riscv_vfmacc_vf_f32m4(acc_0, A[0 * K + kk], b_0, vl);
        if constexpr (RM > 1) acc_1 = __riscv_vfmacc_vf_f32m4(acc_1, A[1 * K + kk], b_0, vl);
        if constexpr (RM > 2) acc_2 = __riscv_vfmacc_vf_f32m4(acc_2, A[2 * K + kk], b_0, vl);
        if constexpr (RM > 3) acc_3 = __riscv_vfmacc_vf_f32m4(acc_3, A[3 * K + kk], b_0, vl);
        if constexpr (RM > 4) acc_4 = __riscv_vfmacc_vf_f32m4(acc_4, A[4 * K + kk], b_0, vl);
        if constexpr (RM > 5) acc_5 = __riscv_vfmacc_vf_f32m4(acc_5, A[5 * K + kk], b_0, vl);
        if constexpr (RM > 6) acc_6 = __riscv_vfmacc_vf_f32m4(acc_6, A[6 * K + kk], b_0, vl);
    }

                          __riscv_vse32_v_f32m4(C + 0 * N, acc_0, vl);
    if constexpr (RM > 1) __riscv_vse32_v_f32m4(C + 1 * N, acc_1, vl);
    if constexpr (RM > 2) __riscv_vse32_v_f32m4(C + 2 * N, acc_2, vl);
    if constexpr (RM > 3) __riscv_vse32_v_f32m4(C + 3 * N, acc_3, vl);
    if constexpr (RM > 4) __riscv_vse32_v_f32m4(C + 4 * N, acc_4, vl);
    if constexpr (RM > 5) __riscv_vse32_v_f32m4(C + 5 * N, acc_5, vl);
    if constexpr (RM > 6) __riscv_vse32_v_f32m4(C + 6 * N, acc_6, vl);
}

template <int RM>
static inline void rvv_simd_gemm_dispatch_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int KN, int remaining_rows)
{
    if constexpr (RM > 0) {
        if (remaining_rows == RM) {
            int64_t jj = 0;
            for (; jj + KN <= N; jj += KN) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<RM - 1>(C, A, B, K, N, KN, remaining_rows);
        }
    }
}

static constexpr int GEMM_RM = 7;

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }
        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<GEMM_RM - 1>(C, A, B, K, N, KN, remaining_rows);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#elif defined(GGML_SIMD) && defined(__ARM_FEATURE_SVE)

// SVE sizeless-vector GEMM microkernels: C[M x N] += A[M x K] * B[K x N]
// Uses explicit register variables (sizeless svfloat32_t cannot be placed in C arrays)
// and works across any SVE vector length (128/256/512-bit).
static inline void sve_simd_gemm_ukernel_4x4(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int64_t vl)
{
    const svbool_t pg = svptrue_b32();
    svfloat32_t c00 = svld1_f32(pg, C + 0 * N + 0 * vl);
    svfloat32_t c01 = svld1_f32(pg, C + 0 * N + 1 * vl);
    svfloat32_t c02 = svld1_f32(pg, C + 0 * N + 2 * vl);
    svfloat32_t c03 = svld1_f32(pg, C + 0 * N + 3 * vl);

    svfloat32_t c10 = svld1_f32(pg, C + 1 * N + 0 * vl);
    svfloat32_t c11 = svld1_f32(pg, C + 1 * N + 1 * vl);
    svfloat32_t c12 = svld1_f32(pg, C + 1 * N + 2 * vl);
    svfloat32_t c13 = svld1_f32(pg, C + 1 * N + 3 * vl);

    svfloat32_t c20 = svld1_f32(pg, C + 2 * N + 0 * vl);
    svfloat32_t c21 = svld1_f32(pg, C + 2 * N + 1 * vl);
    svfloat32_t c22 = svld1_f32(pg, C + 2 * N + 2 * vl);
    svfloat32_t c23 = svld1_f32(pg, C + 2 * N + 3 * vl);

    svfloat32_t c30 = svld1_f32(pg, C + 3 * N + 0 * vl);
    svfloat32_t c31 = svld1_f32(pg, C + 3 * N + 1 * vl);
    svfloat32_t c32 = svld1_f32(pg, C + 3 * N + 2 * vl);
    svfloat32_t c33 = svld1_f32(pg, C + 3 * N + 3 * vl);

    for (int64_t kk = 0; kk < K; kk++) {
        const float * bk = B + kk * N;
        const svfloat32_t b0 = svld1_f32(pg, bk + 0 * vl);
        const svfloat32_t b1 = svld1_f32(pg, bk + 1 * vl);
        const svfloat32_t b2 = svld1_f32(pg, bk + 2 * vl);
        const svfloat32_t b3 = svld1_f32(pg, bk + 3 * vl);

        const svfloat32_t a0 = svdup_n_f32(A[0 * K + kk]);
        c00 = svmla_f32_x(pg, c00, b0, a0);
        c01 = svmla_f32_x(pg, c01, b1, a0);
        c02 = svmla_f32_x(pg, c02, b2, a0);
        c03 = svmla_f32_x(pg, c03, b3, a0);

        const svfloat32_t a1 = svdup_n_f32(A[1 * K + kk]);
        c10 = svmla_f32_x(pg, c10, b0, a1);
        c11 = svmla_f32_x(pg, c11, b1, a1);
        c12 = svmla_f32_x(pg, c12, b2, a1);
        c13 = svmla_f32_x(pg, c13, b3, a1);

        const svfloat32_t a2 = svdup_n_f32(A[2 * K + kk]);
        c20 = svmla_f32_x(pg, c20, b0, a2);
        c21 = svmla_f32_x(pg, c21, b1, a2);
        c22 = svmla_f32_x(pg, c22, b2, a2);
        c23 = svmla_f32_x(pg, c23, b3, a2);

        const svfloat32_t a3 = svdup_n_f32(A[3 * K + kk]);
        c30 = svmla_f32_x(pg, c30, b0, a3);
        c31 = svmla_f32_x(pg, c31, b1, a3);
        c32 = svmla_f32_x(pg, c32, b2, a3);
        c33 = svmla_f32_x(pg, c33, b3, a3);
    }

    svst1_f32(pg, C + 0 * N + 0 * vl, c00);
    svst1_f32(pg, C + 0 * N + 1 * vl, c01);
    svst1_f32(pg, C + 0 * N + 2 * vl, c02);
    svst1_f32(pg, C + 0 * N + 3 * vl, c03);

    svst1_f32(pg, C + 1 * N + 0 * vl, c10);
    svst1_f32(pg, C + 1 * N + 1 * vl, c11);
    svst1_f32(pg, C + 1 * N + 2 * vl, c12);
    svst1_f32(pg, C + 1 * N + 3 * vl, c13);

    svst1_f32(pg, C + 2 * N + 0 * vl, c20);
    svst1_f32(pg, C + 2 * N + 1 * vl, c21);
    svst1_f32(pg, C + 2 * N + 2 * vl, c22);
    svst1_f32(pg, C + 2 * N + 3 * vl, c23);

    svst1_f32(pg, C + 3 * N + 0 * vl, c30);
    svst1_f32(pg, C + 3 * N + 1 * vl, c31);
    svst1_f32(pg, C + 3 * N + 2 * vl, c32);
    svst1_f32(pg, C + 3 * N + 3 * vl, c33);
}

static inline void sve_simd_gemm_ukernel_4x1(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, svbool_t pg)
{
    svfloat32_t c0 = svld1_f32(pg, C + 0 * N);
    svfloat32_t c1 = svld1_f32(pg, C + 1 * N);
    svfloat32_t c2 = svld1_f32(pg, C + 2 * N);
    svfloat32_t c3 = svld1_f32(pg, C + 3 * N);

    for (int64_t kk = 0; kk < K; kk++) {
        const svfloat32_t b0 = svld1_f32(pg, B + kk * N);
        c0 = svmla_f32_x(pg, c0, b0, svdup_n_f32(A[0 * K + kk]));
        c1 = svmla_f32_x(pg, c1, b0, svdup_n_f32(A[1 * K + kk]));
        c2 = svmla_f32_x(pg, c2, b0, svdup_n_f32(A[2 * K + kk]));
        c3 = svmla_f32_x(pg, c3, b0, svdup_n_f32(A[3 * K + kk]));
    }

    svst1_f32(pg, C + 0 * N, c0);
    svst1_f32(pg, C + 1 * N, c1);
    svst1_f32(pg, C + 2 * N, c2);
    svst1_f32(pg, C + 3 * N, c3);
}

static inline void sve_simd_gemm_ukernel_1x4(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int64_t vl)
{
    const svbool_t pg = svptrue_b32();
    svfloat32_t c0 = svld1_f32(pg, C + 0 * vl);
    svfloat32_t c1 = svld1_f32(pg, C + 1 * vl);
    svfloat32_t c2 = svld1_f32(pg, C + 2 * vl);
    svfloat32_t c3 = svld1_f32(pg, C + 3 * vl);

    for (int64_t kk = 0; kk < K; kk++) {
        const float * bk = B + kk * N;
        const svfloat32_t a0 = svdup_n_f32(A[kk]);
        c0 = svmla_f32_x(pg, c0, svld1_f32(pg, bk + 0 * vl), a0);
        c1 = svmla_f32_x(pg, c1, svld1_f32(pg, bk + 1 * vl), a0);
        c2 = svmla_f32_x(pg, c2, svld1_f32(pg, bk + 2 * vl), a0);
        c3 = svmla_f32_x(pg, c3, svld1_f32(pg, bk + 3 * vl), a0);
    }

    svst1_f32(pg, C + 0 * vl, c0);
    svst1_f32(pg, C + 1 * vl, c1);
    svst1_f32(pg, C + 2 * vl, c2);
    svst1_f32(pg, C + 3 * vl, c3);
}

static inline void sve_simd_gemm_ukernel_1x1(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, svbool_t pg)
{
    svfloat32_t c0 = svld1_f32(pg, C);
    for (int64_t kk = 0; kk < K; kk++) {
        const svfloat32_t b0 = svld1_f32(pg, B + kk * N);
        c0 = svmla_f32_x(pg, c0, b0, svdup_n_f32(A[kk]));
    }
    svst1_f32(pg, C, c0);
}

static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int64_t vl = (int64_t)svcntw();
    int64_t ii = 0;
    for (; ii + 4 <= M; ii += 4) {
        int64_t jj = 0;
        for (; jj + 4 * vl <= N; jj += 4 * vl) {
            sve_simd_gemm_ukernel_4x4(C + jj, A, B + jj, K, N, vl);
        }
        for (; jj < N; jj += vl) {
            sve_simd_gemm_ukernel_4x1(C + jj, A, B + jj, K, N, svwhilelt_b32(jj, (int64_t)N));
        }
        A += 4 * K;
        C += 4 * N;
    }
    for (; ii < M; ii++) {
        int64_t jj = 0;
        for (; jj + 4 * vl <= N; jj += 4 * vl) {
            sve_simd_gemm_ukernel_1x4(C + jj, A, B + jj, K, N, vl);
        }
        for (; jj < N; jj += vl) {
            sve_simd_gemm_ukernel_1x1(C + jj, A, B + jj, K, N, svwhilelt_b32(jj, (int64_t)N));
        }
        A += K;
        C += N;
    }
}

#else // scalar path

static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            float sum = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                sum += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

#endif // GGML_SIMD
