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

// Parameters of the chunked GDN prefill kernel. The two SOC branches carry their own parameter block and tiling budget; CANN_ARCH_* in cann_arch.h selects one.

#ifndef GGML_CANN_GDN_CHUNK_KERNEL_H
#define GGML_CANN_GDN_CHUNK_KERNEL_H

#include <stdint.h>

#include "../../cann_arch.h"

// Fixed chunk shape shared by both branches.
#define GDN_CHUNK_C 64u
#define GDN_CHUNK_D 128u

#if CANN_ARCH_910B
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

// Per-block GM workspace bytes. The kernel's layout static_asserts against this value.
#define GDN_CHUNK_WS_END 770048u
// Host tiling slots: one TCubeTiling per Matmul object.
#define GDN_CHUNK_TILING_SLOT 1024u
#elif CANN_ARCH_310P
struct gdn_chunk_params {
    uint32_t s;         // head size (S_v), must be 128
    uint32_t h;         // value heads (v->ne[1])
    uint32_t hk;        // k/q heads (q->ne[1]); head maps to k head head % hk
    uint32_t n_tokens;  // prefill tokens per sequence, a multiple of 64
    uint32_t n_seqs;    // sequences (v->ne[3])
    uint32_t n_chunks;  // n_tokens / 64
    uint32_t pairs;     // h * n_seqs == grid size, one block per pair
    uint32_t reserved0;
    float    scale;     // 1/sqrt(s)
    uint32_t reserved1[3];
};

#define GDN_CHUNK_PARAM_WORDS 6

#define GDN_CHUNK_TILING_SLOT 256u
// GM byte size the kernel needs per (sequence, head) pair. The kernel's layout static_asserts against this value.
#define GDN_CHUNK_WS_HEAD_BYTES 442368u
// GM bytes in front of the per-pair workspace that hold the three TCubeTilings.
#define GDN_CHUNK_TILING_BYTES (4u * GDN_CHUNK_TILING_SLOT)
#endif

#if (CANN_ARCH_910B || CANN_ARCH_310P) && defined(__cplusplus)
static_assert(sizeof(gdn_chunk_params) == GDN_CHUNK_PARAM_WORDS * sizeof(uint64_t),
              "gdn_chunk_params must be a multiple of 8 bytes");
#endif

#endif // GGML_CANN_GDN_CHUNK_KERNEL_H
