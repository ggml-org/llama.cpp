// Formatted with: indent -npcs -nlp -i4 -l300
/* Formatted by using emacs, with (M-x set-variable RET c-basic-offset RET 4 RET) executed. */
/* Formatted by using emacs, with (M-x set-variable RET indent-tabs-mode RET nil RET) executed. */

#pragma once

#include "ggml.h"

#ifdef  __cplusplus
extern "C"
{
#endif

    /* A forward declaration, to keep GCC happy. */
    void ggml_vec_dot_q5_K_q8_K(int n, float * __restrict s, size_t bs, const void * __restrict vx, size_t bx, const void * __restrict vy, size_t by, int nrc);
    void ggml_vec_dot_q5_K_q8_K_2x2(int n, float * __restrict s, size_t bs, const void * __restrict vx, size_t bx, const void * __restrict vy, size_t by);
    void ggml_vec_dot_q5_K_q8_K_2x4(int n, float * __restrict s, size_t bs, const void * __restrict vx, size_t bx, const void * __restrict vy, size_t by);


    // Define our vector types, with a default alignment.
    typedef float float32x16_t __attribute__((vector_size (64), aligned(64)));
    typedef int8_t int8x16_t __attribute__((vector_size (16), aligned(16)));
    typedef uint8_t uint8x16_t __attribute__((vector_size (16), aligned(16)));
    typedef int32_t int32x16_t __attribute__((vector_size (64), aligned(64)));

    // Zero out a vector of 16 Floats.
    void GGML_F32x16_VEC_ZERO(float32x16_t *target);
    // Convert a set of FP16 values to FP32(Float).
    void GGML_PHI_FP16_TO_FP32_ROW(const ggml_fp16_t * x, float * y, int n);
    // Convert an FP32(Float) value to FP16.
    ggml_fp16_t GGML_PHI_FP32_TO_FP16(float src);
    // Convert an FP32(Float) value to FP16.
    void GGML_PHI_FP32_TO_FP16_ROW(const float * x, ggml_fp16_t * y, int n);

#ifdef  __cplusplus
}
#endif
