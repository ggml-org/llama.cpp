/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// Parameters of the chunked gated delta net kernel (Ascend 910B only), implemented by kernels/gdn/gdn_chunk_kernel_910b.cpp. All strides are in float elements.
//
// The block travels as GDN_CHUNK_PARAM_WORDS uint64_t scalars, like gdn_kernel_params, because the AscendC launch stub passes scalar arguments with the standard ABI.

#ifndef GGML_CANN_GDN_CHUNK_KERNEL_910B_H
#define GGML_CANN_GDN_CHUNK_KERNEL_910B_H

#include <stdint.h>

struct gdn_chunk_params {
    // number of v heads, q/k heads, sequences and 64-token chunks
    uint32_t n_heads;
    uint32_t n_k_heads;
    uint32_t n_seqs;
    uint32_t n_chunks;

    // q/k/v: [S=128, heads, n_tokens, n_seqs] views; strides of dims 1..3
    uint32_t q_s1, q_s2, q_s3;
    uint32_t k_s1, k_s2, k_s3;
    uint32_t v_s1, v_s2, v_s3;

    // g/beta: [1, n_heads, n_tokens, n_seqs]; strides of dims 1..3
    uint32_t g_s1, g_s2, g_s3;
    uint32_t b_s1, b_s2, b_s3;

    // state input: [S, S, n_heads, n_seqs] contiguous; stride of dim 3
    uint32_t s_s3;

    // distance in elements between two attention-score rows of the gdn output (n_heads * S)
    uint32_t out_tok_stride;

    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
};

#define GDN_CHUNK_PARAM_WORDS 12

// Fixed chunk shape and per-block budgets shared with the host.
#define GDN_CHUNK_C 64u
#define GDN_CHUNK_D 128u
// Per-block GM workspace bytes. The kernel's layout static_asserts against this value.
#define GDN_CHUNK_WS_END 770048u
// Host tiling slots: one TCubeTiling per Matmul object.
#define GDN_CHUNK_TILING_SLOT 1024u

#if defined(__cplusplus)
static_assert(sizeof(gdn_chunk_params) == GDN_CHUNK_PARAM_WORDS * sizeof(uint64_t),
              "gdn_chunk_params must be a multiple of 8 bytes");
#endif

#endif // GGML_CANN_GDN_CHUNK_KERNEL_910B_H
