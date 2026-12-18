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

// Parameters of the chunked GDN prefill kernel. The two SOC branches carry their own parameter block
// and tiling budget; CANN_ARCH_* in cann_arch.h selects one.

#ifndef GGML_CANN_GDN_CHUNK_KERNEL_H
#define GGML_CANN_GDN_CHUNK_KERNEL_H

#include <stdint.h>

#include "../../cann_arch.h"

#if CANN_ARCH_910B
#define GDN_CHUNK_C 64u

// Largest padded head size (dp) the 910B branch carries: one Cube tile in M and N, see gdn_chunk_plan_make.
#define GDN_CHUNK_MAX_DP 128u

struct gdn_chunk_params {
    // number of v heads, q/k heads, sequences and 64-token chunks
    uint32_t n_heads;
    uint32_t n_k_heads;
    uint32_t n_seqs;
    uint32_t n_chunks;

    // q/k/v: [S, heads, n_tokens, n_seqs] views; strides of dims 1..3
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

    // 1/sqrt(S), the q pre-scale of the projections
    float    scale;

    uint32_t reserved0;
    uint32_t reserved1;
};

#define GDN_CHUNK_PARAM_WORDS 12

// Per-block GM workspace byte offsets, computed by the host (gdn.cpp) and passed in gdn_chunk_rt.
struct gdn_chunk_ws {
    uint32_t gkk, gqk, pk, pq, u2, q, k, kb, ks, m;
    uint32_t gqkih, gqkil, dih, dil, ds, dall, lf, c1, qs;
    uint32_t end;
};

// What the device needs to know about one launch. Lives in the tiling block, one 1024-byte slot
// behind the four TCubeTilings, and is copied to the scalar unit before any pipe is initialised.
struct gdn_chunk_rt {
    uint32_t dp;          // padded head size, multiple of 32
    uint32_t s;           // real head size (value and key dim)
    uint32_t n_tokens;    // real tokens per sequence
    uint32_t valid_last;  // valid rows in the last chunk, 1..c
    uint32_t ws_bytes;    // per-block GM workspace bytes
    uint32_t ub_m, ub_a, ub_b, ub_t, ub_g, ub_q, ub_hi, ub_lo, ub_s, ub_acc;
    gdn_chunk_ws ws;      // workspace offsets of this launch
};

// Upper bound of the per-block GM workspace, checked by the host planner.
#define GDN_CHUNK_WS_END 696320u
// Host tiling slots: one TCubeTiling per Matmul object.
#define GDN_CHUNK_TILING_SLOT 1024u

#elif CANN_ARCH_310P

#define GDN_CHUNK_C 16u
#define GDN_CHUNK_D_SMALL 64u
#define GDN_CHUNK_D_LARGE 128u
#define GDN_CHUNK_PARAM_WORDS 11u

// Only the chunk launch uses this layout. The vector launch has its own tiling parameters.
struct gdn_chunk_params {
    uint32_t s, h, hk, n_tokens, n_seqs;
    float scale;
    uint32_t q_s1, q_s2, q_s3;
    uint32_t k_s1, k_s2, k_s3;
    uint32_t v_s1, v_s2, v_s3;
    uint32_t g_s1, g_s2, g_s3;
    uint32_t b_s1, b_s2, b_s3;
    uint32_t s_s3;
};

#endif

#if CANN_ARCH_910B && defined(__cplusplus)
static_assert(sizeof(gdn_chunk_params) == GDN_CHUNK_PARAM_WORDS * sizeof(uint64_t),
              "gdn_chunk_params must be a multiple of 8 bytes");
#elif CANN_ARCH_310P && defined(__cplusplus)
static_assert(sizeof(gdn_chunk_params) == GDN_CHUNK_PARAM_WORDS * sizeof(uint64_t),
              "gdn_chunk_params must match the chunk launch");
#endif

#endif // GGML_CANN_GDN_CHUNK_KERNEL_H
