#pragma once

// Host SIMD helpers matching ggml-cpu float rounding/vector reductions for SwiGLU, gated norm, attention softmax, RMS norm, and short 1D convolution.

#include <cstdint>

// out[i] = silu(gate[i]) * up[i] for count consecutive elements of a row of row_length, the first of them at
// the column first of the row.
void xdna_swiglu(const float * gate,
                 const float * up,
                 float *       out,
                 uint32_t      count,
                 uint64_t      first,
                 uint64_t      row_length);

// out[i] = sigmoid(gate[i]) * up[i] for count consecutive elements starting at column first of row_length.
void xdna_sigmoid_mul(const float * gate,
                      const float * up,
                      float *       out,
                      uint32_t      count,
                      uint64_t      first,
                      uint64_t      row_length);

// The same for 8 rows by 8 columns given as bfloat16, 8 rows of 8 (an 8 x 8 of the C of the overlay of the prompts),
// row r into out + r * stride: the columns have to be among those a vector of the CPU backend takes (below the
// last row_length % width of a row), and are then computed by vectors of the width of the CPU backend.
void xdna_swiglu_block(const uint16_t * gate, const uint16_t * up, float * out, uint64_t stride);

// whether every column from first to first + 8 of a row of row_length goes by vectors (xdna_swiglu_block)
bool xdna_swiglu_block_fits(uint64_t first, uint64_t row_length);

// for the attention of a batch on the overlay of the prompts (xdna_gemm_pack_attn_p, xdna-gemm.h). A run
// of count scores of a row of S as the NPU gives them (bfloat16), each plus the value of the mask for its key when
// mask is given (halves of IEEE, as the KQ mask of llama.cpp: 0 or minus infinity), by vectors of AVX-512 or AVX2 when
// the machine has them:
// - xdna_scores_max: the largest of them (minus infinity when all are masked)
float xdna_scores_max(const uint16_t * scores, const uint16_t * mask, uint32_t count);
// - xdna_scores_exp: out[i] = exp(score + mask - shift), with the vector exp of ggml (expf for what no vector takes),
//   0 for a masked one, and their sum
float xdna_scores_exp(const uint16_t * scores, const uint16_t * mask, float shift, float * out, uint32_t count);
// count halves of IEEE (the F16 cache of ggml) as floats, with F16C when the machine has it
void  xdna_halves_to_floats(const uint16_t * halves, float * floats, uint32_t count);

// the scales of RMS_NORM for count rows of length floats, stride floats apart, as the CPU backend
// computes them (ggml_compute_forward_rms_norm_f32): the squares in float added up in double, in order, and then
// 1 / sqrt(sum / length + eps) in float, so that they are the same floats. With AVX, 8 rows at a time, one in every
// lane of two vectors of doubles; every row still adds its squares in order.
void xdna_rms_scales(const float * rows, uint64_t count, uint64_t length, uint64_t stride, float eps, float * scales);

// a token of the short convolution of Qwen3.5 by tokens, as the CPU backend computes SSM_CONV by
// tokens (ggml_compute_forward_ssm_conv_f32_by_tokens, ops.cpp): for every one of the count channels i, the 4 taps
// taps[k][i] (the oldest first, the token last) by their weights weights[k * weight_stride + i] in 4 fused
// multiply-adds from 0, in that order, and with silu its SiLU as ggml_vec_silu_f32, into out[i]. Every value goes
// through the lane of a vector, as on the CPU backend when its channels are a multiple of its vectors (16 floats with
// AVX-512, 8 with AVX2), so that both give the same floats.
void xdna_conv_token(const float * const taps[4],
                     const float *       weights,
                     uint64_t            weight_stride,
                     float *             out,
                     uint32_t            count,
                     bool                silu);
// The same with its SiLU for the rows first_row to end_row (3 or more) of a strip of C of the overlay of the prompts,
// width bfloat16 a row (the 4 taps of row t are its rows t - 3 to t, converted in the registers), the outputs of row t
// at out + t * out_stride, and with stream past the cache; one call for every strip, not for every row. False, with
// nothing written, when count is not a multiple of the vectors of the machine (16 floats with AVX-512, 8 with AVX2),
// it has neither, or first_row is less than 3
bool xdna_conv_rows_bf16(const uint16_t * strip,
                         uint64_t         width,
                         uint64_t         first_row,
                         uint64_t         end_row,
                         const float *    weights,
                         uint64_t         weight_stride,
                         float *          out,
                         uint64_t         out_stride,
                         uint32_t         count,
                         bool             stream);
// The same writing row first_row at out + 0 (instead of out + first_row * out_stride), into cache
bool xdna_conv_chunk_bf16(const uint16_t * strip,
                          uint64_t         width,
                          uint64_t         first_row,
                          uint64_t         end_row,
                          const float *    weights,
                          uint64_t         weight_stride,
                          float *          out,
                          uint64_t         out_stride,
                          uint32_t         count);

// the SiLU of count floats as ggml_vec_silu_f32, every value through the lane of a vector (the same
// floats as the CPU backend for rows that are a multiple of its vectors)
void xdna_silu(const float * in, float * out, uint32_t count);
