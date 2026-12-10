#include "xdna-glu.h"

#include "xdna-bfp16.h"

#include <algorithm>
#include <cmath>

#if defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace {

float xdna_glu_silu_scalar(float value) {
    return value / (1.0f + expf(-value));
}

float xdna_glu_sigmoid_scalar(float value) {
    return 1.0f / (1.0f + expf(-value));
}

#if defined(__x86_64__)

enum xdna_vector { XDNA_VECTOR_NONE, XDNA_VECTOR_AVX2, XDNA_VECTOR_AVX512 };

xdna_vector xdna_glu_vector() {
    static const xdna_vector kind = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") ?
                                        XDNA_VECTOR_AVX512 :
                                    __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? XDNA_VECTOR_AVX2 :
                                                                                                      XDNA_VECTOR_NONE;
    return kind;
}

// ggml_v_expf of ggml-cpu/vec.h for AVX-512 (the maximum error is 1.45358 plus 0.5 ulps)
__attribute__((target("avx512f,avx512dq"))) __m512 xdna_glu_exp16(__m512 x) {
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b =
        _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __mmask16 d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
    const __m512    u = _mm512_mul_ps(b, b);
    const __m512    j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                           _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
        u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
    const __m512 res = _mm512_scalef_ps(j, n);
    if (_mm512_kortestz(d, d)) {
        return res;
    }
    const __m512 zero = _mm512_setzero_ps();
    const __m512 alt  = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ), _mm512_set1_ps(INFINITY), zero);
    return _mm512_mask_blend_ps(d, res, alt);
}

// up to 16 elements, the others of the vector zeros
__attribute__((target("avx512f,avx512dq"))) void xdna_glu_swiglu16(const float * gate,
                                                                   const float * up,
                                                                   float *       out,
                                                                   uint32_t      count) {
    const __mmask16 mask = __mmask16((1u << count) - 1u);
    const __m512    x    = _mm512_maskz_loadu_ps(mask, gate);
    const __m512    g    = _mm512_maskz_loadu_ps(mask, up);
    // ggml_v_silu: x / (1 + exp(0 - x))
    const __m512    silu =
        _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1), xdna_glu_exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
    _mm512_mask_storeu_ps(out, mask, _mm512_mul_ps(silu, g));
}

__attribute__((target("avx512f,avx512dq"))) void xdna_glu_sigmoid_mul16(const float * gate,
                                                                        const float * up,
                                                                        float *       out,
                                                                        uint32_t      count) {
    const __mmask16 mask = __mmask16((1u << count) - 1u);
    const __m512    x    = _mm512_maskz_loadu_ps(mask, gate);
    const __m512    g    = _mm512_maskz_loadu_ps(mask, up);
    const __m512    one  = _mm512_set1_ps(1.0f);
    const __m512    sig = _mm512_div_ps(one, _mm512_add_ps(one, xdna_glu_exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
    _mm512_mask_storeu_ps(out, mask, _mm512_mul_ps(sig, g));
}

// 16 bfloat16 as floats: every one the upper half of a float
__attribute__((target("avx512f,avx512dq"))) __m512 xdna_glu_bf16x16(const uint16_t * from) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(from))), 16));
}

// an 8 x 8 of bfloat16, two rows of 8 at a time, each half of a vector of 16 to its row
__attribute__((target("avx512f,avx512dq"))) void xdna_glu_swiglu_block16(const uint16_t * gate,
                                                                         const uint16_t * up,
                                                                         float *          out,
                                                                         uint64_t         stride) {
    for (uint32_t pair = 0; pair < 4; pair++) {
        const __m512 x = xdna_glu_bf16x16(gate + 16 * pair);
        const __m512 g = xdna_glu_bf16x16(up + 16 * pair);
        const __m512 silu =
            _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1), xdna_glu_exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
        const __m512 result = _mm512_mul_ps(silu, g);
        _mm256_storeu_ps(out + (2 * pair) * stride, _mm512_castps512_ps256(result));
        _mm256_storeu_ps(out + (2 * pair + 1) * stride, _mm512_extractf32x8_ps(result, 1));
    }
}

// ggml_v_expf of ggml-cpu/vec.h for AVX2 with FMA
__attribute__((target("avx2,fma"))) __m256 xdna_glu_exp8(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b =
        _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256  k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c =
        _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) {
        return _mm256_fmadd_ps(j, k, k);
    }
    const __m256i g  = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
                                        _mm256_set1_epi32(0x82000000u));
    const __m256  s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
    const __m256  s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d =
        _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(
            _mm256_castsi256_ps(d),
            _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                         _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}

// up to 8 elements, the others of the vector zeros
__attribute__((target("avx2,fma"))) void xdna_glu_swiglu8(const float * in_gate,
                                                          const float * in_up,
                                                          float *       in_out,
                                                          uint32_t      count) {
    alignas(32) float gate[8] = {};
    alignas(32) float up[8]   = {};
    alignas(32) float out[8];
    for (uint32_t i = 0; i < count; i++) {
        gate[i] = in_gate[i];
        up[i]   = in_up[i];
    }
    const __m256 x = _mm256_load_ps(gate);
    const __m256 silu =
        _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1), xdna_glu_exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
    _mm256_store_ps(out, _mm256_mul_ps(silu, _mm256_load_ps(up)));
    for (uint32_t i = 0; i < count; i++) {
        in_out[i] = out[i];
    }
}

__attribute__((target("avx2,fma"))) void xdna_glu_sigmoid_mul8(const float * in_gate,
                                                               const float * in_up,
                                                               float *       in_out,
                                                               uint32_t      count) {
    alignas(32) float gate[8] = {};
    alignas(32) float up[8]   = {};
    alignas(32) float out[8];
    for (uint32_t i = 0; i < count; i++) {
        gate[i] = in_gate[i];
        up[i]   = in_up[i];
    }
    const __m256 x   = _mm256_load_ps(gate);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, xdna_glu_exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
    _mm256_store_ps(out, _mm256_mul_ps(sig, _mm256_load_ps(up)));
    for (uint32_t i = 0; i < count; i++) {
        in_out[i] = out[i];
    }
}

// an 8 x 8 of bfloat16, a row of 8 at a time
__attribute__((target("avx2,fma"))) void xdna_glu_swiglu_block8(const uint16_t * gate,
                                                                const uint16_t * up,
                                                                float *          out,
                                                                uint64_t         stride) {
    for (uint32_t line = 0; line < 8; line++) {
        const __m256 x = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(gate + 8 * line))), 16));
        const __m256 g = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(up + 8 * line))), 16));
        const __m256 silu =
            _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1), xdna_glu_exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
        _mm256_storeu_ps(out + line * stride, _mm256_mul_ps(silu, g));
    }
}

// ggml_v_silu of ggml-cpu/vec.h, x / (1 + exp(0 - x)), for AVX-512 and for AVX2
__attribute__((target("avx512f,avx512dq"))) __m512 xdna_glu_silu_of16(__m512 x) {
    return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1), xdna_glu_exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

__attribute__((target("avx2,fma"))) __m256 xdna_glu_silu_of8(__m256 x) {
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1), xdna_glu_exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

// a token of the short convolution (xdna_conv_token) by vectors of 16, the last one masked: every value
// goes through the lane of a vector as on the CPU backend, so the same float whichever values share its vector
__attribute__((target("avx512f,avx512dq"))) void xdna_glu_conv_token16(const float * const taps[4],
                                                                       const float *       weights,
                                                                       uint64_t            weight_stride,
                                                                       float *             out,
                                                                       uint32_t            count,
                                                                       bool                silu) {
    for (uint32_t i = 0; i < count; i += 16) {
        const __mmask16 mask = count - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (count - i)) - 1u);
        __m512          acc  = _mm512_setzero_ps();
        acc                  = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, taps[0] + i),
                                               _mm512_maskz_loadu_ps(mask, weights + 0 * weight_stride + i), acc);
        acc                  = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, taps[1] + i),
                                               _mm512_maskz_loadu_ps(mask, weights + 1 * weight_stride + i), acc);
        acc                  = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, taps[2] + i),
                                               _mm512_maskz_loadu_ps(mask, weights + 2 * weight_stride + i), acc);
        acc                  = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, taps[3] + i),
                                               _mm512_maskz_loadu_ps(mask, weights + 3 * weight_stride + i), acc);
        _mm512_mask_storeu_ps(out + i, mask, silu ? xdna_glu_silu_of16(acc) : acc);
    }
}

// the same with the 4 taps as bfloat16 (rows of the C of the overlay of the prompts), converted in the
// registers, count a multiple of 16; with stream the results go past the cache (out aligned to 64 bytes), as C is
// written when it is read
__attribute__((target("avx512f,avx512dq"))) void xdna_glu_conv_token_bf16x16(const uint16_t * const rows[4],
                                                                             const float *          weights,
                                                                             uint64_t               weight_stride,
                                                                             float *                out,
                                                                             uint32_t               count,
                                                                             bool                   stream) {
    for (uint32_t i = 0; i < count; i += 16) {
        __m512 acc = _mm512_setzero_ps();
        acc        = _mm512_fmadd_ps(xdna_glu_bf16x16(rows[0] + i), _mm512_loadu_ps(weights + i), acc);
        acc        = _mm512_fmadd_ps(xdna_glu_bf16x16(rows[1] + i), _mm512_loadu_ps(weights + weight_stride + i), acc);
        acc = _mm512_fmadd_ps(xdna_glu_bf16x16(rows[2] + i), _mm512_loadu_ps(weights + 2 * weight_stride + i), acc);
        acc = _mm512_fmadd_ps(xdna_glu_bf16x16(rows[3] + i), _mm512_loadu_ps(weights + 3 * weight_stride + i), acc);
        if (stream) {
            _mm512_stream_ps(out + i, xdna_glu_silu_of16(acc));
        } else {
            _mm512_storeu_ps(out + i, xdna_glu_silu_of16(acc));
        }
    }
}

// xdna_glu_conv_token_bf16x16 for the rows first_row to end_row (3 or more) of a strip of C, width bfloat16 a
// row, the outputs of row t at out + t * out_stride
__attribute__((target("avx512f,avx512dq"))) void xdna_glu_conv_rows_bf16x16(const uint16_t * strip,
                                                                            uint64_t         width,
                                                                            uint64_t         first_row,
                                                                            uint64_t         end_row,
                                                                            const float *    weights,
                                                                            uint64_t         weight_stride,
                                                                            float *          out,
                                                                            uint64_t         out_stride,
                                                                            uint32_t         count,
                                                                            bool             stream) {
    for (uint64_t row = first_row; row < end_row; row++) {
        const uint16_t * rows[4] = { strip + (row - 3) * width, strip + (row - 2) * width, strip + (row - 1) * width,
                                     strip + row * width };
        xdna_glu_conv_token_bf16x16(rows, weights, weight_stride, out + row * out_stride, count, stream);
    }
}

__attribute__((target("avx512f,avx512dq"))) void xdna_glu_conv_chunk_bf16x16(const uint16_t * strip,
                                                                             uint64_t         width,
                                                                             uint64_t         first_row,
                                                                             uint64_t         end_row,
                                                                             const float *    weights,
                                                                             uint64_t         weight_stride,
                                                                             float *          out,
                                                                             uint64_t         out_stride,
                                                                             uint32_t         count) {
    for (uint64_t row = first_row; row < end_row; row++) {
        const uint16_t * rows[4] = { strip + (row - 3) * width, strip + (row - 2) * width, strip + (row - 1) * width,
                                     strip + row * width };
        xdna_glu_conv_token_bf16x16(rows, weights, weight_stride, out + (row - first_row) * out_stride, count, false);
    }
}

__attribute__((target("avx512f,avx512dq"))) void xdna_glu_silu16(const float * in, float * out, uint32_t count) {
    for (uint32_t i = 0; i < count; i += 16) {
        const __mmask16 mask = count - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (count - i)) - 1u);
        _mm512_mask_storeu_ps(out + i, mask, xdna_glu_silu_of16(_mm512_maskz_loadu_ps(mask, in + i)));
    }
}

// the same by vectors of 8 for AVX2, the rest through a vector of its own with zeros in the other lanes
__attribute__((target("avx2,fma"))) __m256 xdna_glu_conv_vector8(const float * const taps[4],
                                                                 const float *       weights,
                                                                 uint64_t            weight_stride,
                                                                 uint32_t            at,
                                                                 bool                silu) {
    __m256 acc = _mm256_setzero_ps();
    acc        = _mm256_fmadd_ps(_mm256_loadu_ps(taps[0] + at), _mm256_loadu_ps(weights + 0 * weight_stride + at), acc);
    acc        = _mm256_fmadd_ps(_mm256_loadu_ps(taps[1] + at), _mm256_loadu_ps(weights + 1 * weight_stride + at), acc);
    acc        = _mm256_fmadd_ps(_mm256_loadu_ps(taps[2] + at), _mm256_loadu_ps(weights + 2 * weight_stride + at), acc);
    acc        = _mm256_fmadd_ps(_mm256_loadu_ps(taps[3] + at), _mm256_loadu_ps(weights + 3 * weight_stride + at), acc);
    return silu ? xdna_glu_silu_of8(acc) : acc;
}

__attribute__((target("avx2,fma"))) void xdna_glu_conv_token8(const float * const taps[4],
                                                              const float *       in_weights,
                                                              uint64_t            weight_stride,
                                                              float *             in_out,
                                                              uint32_t            count,
                                                              bool                silu) {
    uint32_t i = 0;
    for (; i + 8 <= count; i += 8) {
        _mm256_storeu_ps(in_out + i, xdna_glu_conv_vector8(taps, in_weights, weight_stride, i, silu));
    }
    if (i < count) {
        alignas(32) float rest[4][8]    = {};
        alignas(32) float weights[4][8] = {};
        alignas(32) float out[8];
        for (uint32_t k = 0; k < 4; k++) {
            for (uint32_t j = 0; i + j < count; j++) {
                rest[k][j]    = taps[k][i + j];
                weights[k][j] = in_weights[k * weight_stride + i + j];
            }
        }
        const float * rest_taps[4] = { rest[0], rest[1], rest[2], rest[3] };
        _mm256_store_ps(out, xdna_glu_conv_vector8(rest_taps, &weights[0][0], 8, 0, silu));
        for (uint32_t j = 0; i + j < count; j++) {
            in_out[i + j] = out[j];
        }
    }
}

// xdna_glu_conv_token_bf16x16 by vectors of 8 for AVX2 (out aligned to 32 bytes with stream)
__attribute__((target("avx2,fma"))) __m256 xdna_glu_bf16x8(const uint16_t * from) {
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(from))), 16));
}

__attribute__((target("avx2,fma"))) void xdna_glu_conv_token_bf16x8(const uint16_t * const rows[4],
                                                                    const float *          weights,
                                                                    uint64_t               weight_stride,
                                                                    float *                out,
                                                                    uint32_t               count,
                                                                    bool                   stream) {
    for (uint32_t i = 0; i < count; i += 8) {
        __m256 acc = _mm256_setzero_ps();
        acc        = _mm256_fmadd_ps(xdna_glu_bf16x8(rows[0] + i), _mm256_loadu_ps(weights + i), acc);
        acc        = _mm256_fmadd_ps(xdna_glu_bf16x8(rows[1] + i), _mm256_loadu_ps(weights + weight_stride + i), acc);
        acc = _mm256_fmadd_ps(xdna_glu_bf16x8(rows[2] + i), _mm256_loadu_ps(weights + 2 * weight_stride + i), acc);
        acc = _mm256_fmadd_ps(xdna_glu_bf16x8(rows[3] + i), _mm256_loadu_ps(weights + 3 * weight_stride + i), acc);
        if (stream) {
            _mm256_stream_ps(out + i, xdna_glu_silu_of8(acc));
        } else {
            _mm256_storeu_ps(out + i, xdna_glu_silu_of8(acc));
        }
    }
}

__attribute__((target("avx2,fma"))) void xdna_glu_conv_rows_bf16x8(const uint16_t * strip,
                                                                   uint64_t         width,
                                                                   uint64_t         first_row,
                                                                   uint64_t         end_row,
                                                                   const float *    weights,
                                                                   uint64_t         weight_stride,
                                                                   float *          out,
                                                                   uint64_t         out_stride,
                                                                   uint32_t         count,
                                                                   bool             stream) {
    for (uint64_t row = first_row; row < end_row; row++) {
        const uint16_t * rows[4] = { strip + (row - 3) * width, strip + (row - 2) * width, strip + (row - 1) * width,
                                     strip + row * width };
        xdna_glu_conv_token_bf16x8(rows, weights, weight_stride, out + row * out_stride, count, stream);
    }
}

__attribute__((target("avx2,fma"))) void xdna_glu_conv_chunk_bf16x8(const uint16_t * strip,
                                                                    uint64_t         width,
                                                                    uint64_t         first_row,
                                                                    uint64_t         end_row,
                                                                    const float *    weights,
                                                                    uint64_t         weight_stride,
                                                                    float *          out,
                                                                    uint64_t         out_stride,
                                                                    uint32_t         count) {
    for (uint64_t row = first_row; row < end_row; row++) {
        const uint16_t * rows[4] = { strip + (row - 3) * width, strip + (row - 2) * width, strip + (row - 1) * width,
                                     strip + row * width };
        xdna_glu_conv_token_bf16x8(rows, weights, weight_stride, out + (row - first_row) * out_stride, count, false);
    }
}

__attribute__((target("avx2,fma"))) void xdna_glu_silu8(const float * in, float * in_out, uint32_t count) {
    uint32_t i = 0;
    for (; i + 8 <= count; i += 8) {
        _mm256_storeu_ps(in_out + i, xdna_glu_silu_of8(_mm256_loadu_ps(in + i)));
    }
    if (i < count) {
        alignas(32) float rest[8] = {};
        alignas(32) float out[8];
        for (uint32_t j = 0; i + j < count; j++) {
            rest[j] = in[i + j];
        }
        _mm256_store_ps(out, xdna_glu_silu_of8(_mm256_load_ps(rest)));
        for (uint32_t j = 0; i + j < count; j++) {
            in_out[i + j] = out[j];
        }
    }
}

#endif

float xdna_glu_bf16_to_float(uint16_t in_value) {
    const uint32_t bits  = uint32_t(in_value) << 16;
    float          value = 0;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

// the scalar arithmetic of the attention of a batch, for what no vector takes: a score plus its mask
float xdna_glu_score_scalar(const uint16_t * scores, const uint16_t * mask, uint32_t index) {
    const float score = xdna_glu_bf16_to_float(scores[index]);
    return mask != nullptr ? score + xdna_half_to_float(mask[index]) : score;
}

#if defined(__x86_64__)

bool xdna_glu_has_f16c() {
    static const bool has = __builtin_cpu_supports("f16c");
    return has;
}

// 16 scores as floats, plus their mask when there is one
__attribute__((target("avx512f,avx512dq"))) __m512 xdna_glu_scores16(const uint16_t * in_scores,
                                                                     const uint16_t * mask) {
    const __m512 scores = xdna_glu_bf16x16(in_scores);
    if (mask == nullptr) {
        return scores;
    }
    return _mm512_add_ps(scores, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mask))));
}

__attribute__((target("avx512f,avx512dq"))) float xdna_glu_scores_max16(const uint16_t * scores,
                                                                        const uint16_t * mask,
                                                                        uint32_t         count,
                                                                        uint32_t &       done) {
    __m512   max = _mm512_set1_ps(-INFINITY);
    uint32_t i   = 0;
    for (; i + 16 <= count; i += 16) {
        max = _mm512_max_ps(max, xdna_glu_scores16(scores + i, mask != nullptr ? mask + i : nullptr));
    }
    done = i;
    return _mm512_reduce_max_ps(max);
}

__attribute__((target("avx512f,avx512dq"))) float xdna_glu_scores_exp16(const uint16_t * scores,
                                                                        const uint16_t * mask,
                                                                        float            in_shift,
                                                                        float *          out,
                                                                        uint32_t         count,
                                                                        uint32_t &       done) {
    const __m512 shift = _mm512_set1_ps(in_shift);
    __m512       sum   = _mm512_setzero_ps();
    uint32_t     i     = 0;
    for (; i + 16 <= count; i += 16) {
        // minus infinity, a masked key, gives 0 (see xdna_glu_exp16)
        const __m512 exp =
            xdna_glu_exp16(_mm512_sub_ps(xdna_glu_scores16(scores + i, mask != nullptr ? mask + i : nullptr), shift));
        _mm512_storeu_ps(out + i, exp);
        sum = _mm512_add_ps(sum, exp);
    }
    done = i;
    return _mm512_reduce_add_ps(sum);
}

__attribute__((target("avx2,fma,f16c"))) __m256 xdna_glu_scores8(const uint16_t * in_scores, const uint16_t * mask) {
    const __m256 scores = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(in_scores))), 16));
    if (mask == nullptr) {
        return scores;
    }
    return _mm256_add_ps(scores, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(mask))));
}

__attribute__((target("avx2,fma,f16c"))) float xdna_glu_scores_max8(const uint16_t * scores,
                                                                    const uint16_t * mask,
                                                                    uint32_t         count,
                                                                    uint32_t &       done) {
    __m256   max = _mm256_set1_ps(-INFINITY);
    uint32_t i   = 0;
    for (; i + 8 <= count; i += 8) {
        max = _mm256_max_ps(max, xdna_glu_scores8(scores + i, mask != nullptr ? mask + i : nullptr));
    }
    done = i;
    alignas(32) float max_arr[8];
    _mm256_store_ps(max_arr, max);
    float result = max_arr[0];
    for (uint32_t j = 1; j < 8; j++) {
        result = max_arr[j] > result ? max_arr[j] : result;
    }
    return result;
}

__attribute__((target("avx2,fma,f16c"))) float xdna_glu_scores_exp8(const uint16_t * scores,
                                                                    const uint16_t * mask,
                                                                    float            in_shift,
                                                                    float *          out,
                                                                    uint32_t         count,
                                                                    uint32_t &       done) {
    const __m256 shift = _mm256_set1_ps(in_shift);
    __m256       sum   = _mm256_setzero_ps();
    uint32_t     i     = 0;
    for (; i + 8 <= count; i += 8) {
        // minus infinity, a masked key, gives 0 (see xdna_glu_exp8)
        const __m256 exp =
            xdna_glu_exp8(_mm256_sub_ps(xdna_glu_scores8(scores + i, mask != nullptr ? mask + i : nullptr), shift));
        _mm256_storeu_ps(out + i, exp);
        sum = _mm256_add_ps(sum, exp);
    }
    done = i;
    alignas(32) float sum_arr[8];
    _mm256_store_ps(sum_arr, sum);
    float result = 0;
    for (uint32_t j = 0; j < 8; j++) {
        result += sum_arr[j];
    }
    return result;
}

__attribute__((target("avx2,f16c"))) void xdna_glu_halves8(const uint16_t * halves,
                                                           float *          floats,
                                                           uint32_t         count,
                                                           uint32_t &       done) {
    uint32_t i = 0;
    for (; i + 8 <= count; i += 8) {
        _mm256_storeu_ps(floats + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(halves + i))));
    }
    done = i;
}

#endif

// the sum of the squares of a row, as the scalar loop of RMS_NORM of the CPU backend adds them
double xdna_glu_squares_scalar(const float * row, uint64_t length) {
    double sum = 0.0;
    for (uint64_t i = 0; i < length; i++) {
        sum += double(row[i] * row[i]);
    }
    return sum;
}

#if defined(__x86_64__)
// the same for 8 rows at a time, one in every lane, each in the same order (ggml_rms_norm_sums_8 of ggml-cpu/ops.cpp)
__attribute__((target("avx"))) void xdna_glu_squares8(const float * const rows[8], uint64_t length, double sums[8]) {
    __m256d  sums03 = _mm256_setzero_pd();
    __m256d  sums47 = _mm256_setzero_pd();
    uint64_t i      = 0;
    for (; i + 8 <= length; i += 8) {
        __m256 squares[8];
        for (int r = 0; r < 8; r++) {
            const __m256 values = _mm256_loadu_ps(rows[r] + i);
            squares[r]          = _mm256_mul_ps(values, values);
        }
        // u[j], j < 4: rows 0 to 3 of the column i + j (low half) and of the column i + j + 4 (high half); u[4 + j],
        // rows 4 to 7
        const __m256 t0   = _mm256_unpacklo_ps(squares[0], squares[1]);
        const __m256 t1   = _mm256_unpackhi_ps(squares[0], squares[1]);
        const __m256 t2   = _mm256_unpacklo_ps(squares[2], squares[3]);
        const __m256 t3   = _mm256_unpackhi_ps(squares[2], squares[3]);
        const __m256 t4   = _mm256_unpacklo_ps(squares[4], squares[5]);
        const __m256 t5   = _mm256_unpackhi_ps(squares[4], squares[5]);
        const __m256 t6   = _mm256_unpacklo_ps(squares[6], squares[7]);
        const __m256 t7   = _mm256_unpackhi_ps(squares[6], squares[7]);
        const __m256 u[8] = {
            _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)), _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2)),
            _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0)), _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2)),
            _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0)), _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2)),
            _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0)), _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2)),
        };
        for (int j = 0; j < 4; j++) {
            sums03 = _mm256_add_pd(sums03, _mm256_cvtps_pd(_mm256_castps256_ps128(u[j])));
            sums47 = _mm256_add_pd(sums47, _mm256_cvtps_pd(_mm256_castps256_ps128(u[4 + j])));
        }
        for (int j = 0; j < 4; j++) {
            sums03 = _mm256_add_pd(sums03, _mm256_cvtps_pd(_mm256_extractf128_ps(u[j], 1)));
            sums47 = _mm256_add_pd(sums47, _mm256_cvtps_pd(_mm256_extractf128_ps(u[4 + j], 1)));
        }
    }
    _mm256_storeu_pd(sums + 0, sums03);
    _mm256_storeu_pd(sums + 4, sums47);
    for (; i < length; i++) {
        for (int r = 0; r < 8; r++) {
            sums[r] += double(rows[r][i] * rows[r][i]);
        }
    }
}
#endif

float xdna_glu_rms_scale_of(double sum, uint64_t length, float eps) {
    const float mean = float(sum / double(length));
    return 1.0f / sqrtf(mean + eps);
}

}  // namespace

void xdna_rms_scales(const float * in_rows,
                     uint64_t      count,
                     uint64_t      length,
                     uint64_t      stride,
                     float         eps,
                     float *       scales) {
    uint64_t row = 0;
#if defined(__x86_64__)
    if (length >= 8 && __builtin_cpu_supports("avx")) {
        for (; row + 8 <= count; row += 8) {
            const float * rows[8];
            for (int r = 0; r < 8; r++) {
                rows[r] = in_rows + (row + uint64_t(r)) * stride;
            }
            double sums[8];
            xdna_glu_squares8(rows, length, sums);
            for (int r = 0; r < 8; r++) {
                scales[row + uint64_t(r)] = xdna_glu_rms_scale_of(sums[r], length, eps);
            }
        }
    }
#endif
    for (; row < count; row++) {
        scales[row] = xdna_glu_rms_scale_of(xdna_glu_squares_scalar(in_rows + row * stride, length), length, eps);
    }
}

bool xdna_swiglu_block_fits(uint64_t first, uint64_t row_length) {
#if defined(__x86_64__)
    const xdna_vector kind  = xdna_glu_vector();
    const uint64_t    width = kind == XDNA_VECTOR_AVX512 ? 16 : kind == XDNA_VECTOR_AVX2 ? 8 : 0;
    return width > 0 && first + 8 <= row_length - row_length % width;
#else
    (void) first;
    (void) row_length;
    return false;
#endif
}

void xdna_swiglu_block(const uint16_t * in_gate, const uint16_t * up, float * out, uint64_t stride) {
#if defined(__x86_64__)
    const xdna_vector kind = xdna_glu_vector();
    if (kind == XDNA_VECTOR_AVX512) {
        xdna_glu_swiglu_block16(in_gate, up, out, stride);
        return;
    }
    if (kind == XDNA_VECTOR_AVX2) {
        xdna_glu_swiglu_block8(in_gate, up, out, stride);
        return;
    }
#endif
    // never reached through xdna_swiglu_block_fits: element by element
    for (uint32_t line = 0; line < 8; line++) {
        for (uint32_t i = 0; i < 8; i++) {
            const float gate       = xdna_glu_bf16_to_float(in_gate[8 * line + i]);
            out[line * stride + i] = xdna_glu_silu_scalar(gate) * xdna_glu_bf16_to_float(up[8 * line + i]);
        }
    }
}

void xdna_swiglu(const float * gate,
                 const float * up,
                 float *       out,
                 uint32_t      in_count,
                 uint64_t      first,
                 uint64_t      row_length) {
    uint32_t done = 0;
#if defined(__x86_64__)
    // the elements before the last vector of the row that the CPU backend takes whole go by vectors, as there
    const xdna_vector kind  = xdna_glu_vector();
    const uint64_t    width = kind == XDNA_VECTOR_AVX512 ? 16 : kind == XDNA_VECTOR_AVX2 ? 8 : 0;
    if (width > 0) {
        const uint64_t vector_end = row_length - row_length % width;
        while (done < in_count && first + done < vector_end) {
            const uint32_t count =
                uint32_t(std::min<uint64_t>({ uint64_t(in_count - done), width, vector_end - first - done }));
            if (kind == XDNA_VECTOR_AVX512) {
                xdna_glu_swiglu16(gate + done, up + done, out + done, count);
            } else {
                xdna_glu_swiglu8(gate + done, up + done, out + done, count);
            }
            done += count;
        }
    }
#endif
    for (; done < in_count; done++) {
        out[done] = xdna_glu_silu_scalar(gate[done]) * up[done];
    }
}

void xdna_sigmoid_mul(const float * gate,
                      const float * up,
                      float *       out,
                      uint32_t      in_count,
                      uint64_t      first,
                      uint64_t      row_length) {
    uint32_t done = 0;
#if defined(__x86_64__)
    const xdna_vector kind  = xdna_glu_vector();
    const uint64_t    width = kind == XDNA_VECTOR_AVX512 ? 16 : kind == XDNA_VECTOR_AVX2 ? 8 : 0;
    if (width > 0) {
        const uint64_t vector_end = row_length - row_length % width;
        while (done < in_count && first + done < vector_end) {
            const uint32_t count =
                uint32_t(std::min<uint64_t>({ uint64_t(in_count - done), width, vector_end - first - done }));
            if (kind == XDNA_VECTOR_AVX512) {
                xdna_glu_sigmoid_mul16(gate + done, up + done, out + done, count);
            } else {
                xdna_glu_sigmoid_mul8(gate + done, up + done, out + done, count);
            }
            done += count;
        }
    }
#endif
    for (; done < in_count; done++) {
        out[done] = xdna_glu_sigmoid_scalar(gate[done]) * up[done];
    }
}

float xdna_scores_max(const uint16_t * scores, const uint16_t * mask, uint32_t count) {
    float    max  = -INFINITY;
    uint32_t done = 0;
#if defined(__x86_64__)
    const xdna_vector kind = xdna_glu_vector();
    if (kind == XDNA_VECTOR_AVX512) {
        max = xdna_glu_scores_max16(scores, mask, count, done);
    } else if (kind == XDNA_VECTOR_AVX2 && xdna_glu_has_f16c()) {
        max = xdna_glu_scores_max8(scores, mask, count, done);
    }
#endif
    for (; done < count; done++) {
        const float value = xdna_glu_score_scalar(scores, mask, done);
        max               = value > max ? value : max;
    }
    return max;
}

float xdna_scores_exp(const uint16_t * scores, const uint16_t * mask, float shift, float * out, uint32_t count) {
    float    sum  = 0;
    uint32_t done = 0;
#if defined(__x86_64__)
    const xdna_vector kind = xdna_glu_vector();
    if (kind == XDNA_VECTOR_AVX512) {
        sum = xdna_glu_scores_exp16(scores, mask, shift, out, count, done);
    } else if (kind == XDNA_VECTOR_AVX2 && xdna_glu_has_f16c()) {
        sum = xdna_glu_scores_exp8(scores, mask, shift, out, count, done);
    }
#endif
    for (; done < count; done++) {
        out[done] = expf(xdna_glu_score_scalar(scores, mask, done) - shift);
        sum += out[done];
    }
    return sum;
}

void xdna_halves_to_floats(const uint16_t * halves, float * floats, uint32_t count) {
    uint32_t done = 0;
#if defined(__x86_64__)
    if (xdna_glu_has_f16c() && __builtin_cpu_supports("avx2")) {
        xdna_glu_halves8(halves, floats, count, done);
    }
#endif
    for (; done < count; done++) {
        floats[done] = xdna_half_to_float(halves[done]);
    }
}

void xdna_conv_token(const float * const taps[4],
                     const float *       weights,
                     uint64_t            weight_stride,
                     float *             out,
                     uint32_t            count,
                     bool                silu) {
#if defined(__x86_64__)
    const xdna_vector kind = xdna_glu_vector();
    if (kind == XDNA_VECTOR_AVX512) {
        xdna_glu_conv_token16(taps, weights, weight_stride, out, count, silu);
        return;
    }
    if (kind == XDNA_VECTOR_AVX2) {
        xdna_glu_conv_token8(taps, weights, weight_stride, out, count, silu);
        return;
    }
#endif
    for (uint32_t i = 0; i < count; i++) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < 4; k++) {
            acc = std::fma(taps[k][i], weights[k * weight_stride + i], acc);
        }
        out[i] = silu ? xdna_glu_silu_scalar(acc) : acc;
    }
}

void xdna_silu(const float * in, float * out, uint32_t count) {
#if defined(__x86_64__)
    const xdna_vector kind = xdna_glu_vector();
    if (kind == XDNA_VECTOR_AVX512) {
        xdna_glu_silu16(in, out, count);
        return;
    }
    if (kind == XDNA_VECTOR_AVX2) {
        xdna_glu_silu8(in, out, count);
        return;
    }
#endif
    for (uint32_t i = 0; i < count; i++) {
        out[i] = xdna_glu_silu_scalar(in[i]);
    }
}

bool xdna_conv_rows_bf16(const uint16_t * strip,
                         uint64_t         width,
                         uint64_t         first_row,
                         uint64_t         end_row,
                         const float *    weights,
                         uint64_t         weight_stride,
                         float *          in_out,
                         uint64_t         out_stride,
                         uint32_t         count,
                         bool             stream) {
    if (first_row < 3) {
        return false;
    }
#if defined(__x86_64__)
    const xdna_vector kind   = xdna_glu_vector();
    const uintptr_t   out    = reinterpret_cast<uintptr_t>(in_out + first_row * out_stride);
    const uint64_t    stride = out_stride * sizeof(float);
    if (kind == XDNA_VECTOR_AVX512 && count % 16 == 0) {
        xdna_glu_conv_rows_bf16x16(strip, width, first_row, end_row, weights, weight_stride, in_out, out_stride, count,
                                   stream && out % 64 == 0 && stride % 64 == 0);
        return true;
    }
    if (kind == XDNA_VECTOR_AVX2 && count % 8 == 0) {
        xdna_glu_conv_rows_bf16x8(strip, width, first_row, end_row, weights, weight_stride, in_out, out_stride, count,
                                  stream && out % 32 == 0 && stride % 32 == 0);
        return true;
    }
#else
    (void) strip;
    (void) width;
    (void) end_row;
    (void) weights;
    (void) weight_stride;
    (void) in_out;
    (void) out_stride;
    (void) count;
    (void) stream;
#endif
    return false;
}

bool xdna_conv_chunk_bf16(const uint16_t * strip,
                          uint64_t         width,
                          uint64_t         first_row,
                          uint64_t         end_row,
                          const float *    weights,
                          uint64_t         weight_stride,
                          float *          out,
                          uint64_t         out_stride,
                          uint32_t         count) {
    if (first_row < 3) {
        return false;
    }
#if defined(__x86_64__)
    const xdna_vector kind = xdna_glu_vector();
    if (kind == XDNA_VECTOR_AVX512 && count % 16 == 0) {
        xdna_glu_conv_chunk_bf16x16(strip, width, first_row, end_row, weights, weight_stride, out, out_stride, count);
        return true;
    }
    if (kind == XDNA_VECTOR_AVX2 && count % 8 == 0) {
        xdna_glu_conv_chunk_bf16x8(strip, width, first_row, end_row, weights, weight_stride, out, out_stride, count);
        return true;
    }
#else
    (void) strip;
    (void) width;
    (void) end_row;
    (void) weights;
    (void) weight_stride;
    (void) out;
    (void) out_stride;
    (void) count;
#endif
    return false;
}
