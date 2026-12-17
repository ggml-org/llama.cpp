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

// Parameters of the 310P chunked GDN prefill kernel (kernels/gdn/gdn_chunk_kernel_310p.cpp).
// Only the scalar-gate (kda=0) path with S_v == 128 is implemented. The block travels as GDN_CHUNK_PARAM_WORDS uint64_t scalars, for the same ABI reason as gdn_kernel_params.

#ifndef GGML_CANN_GDN_CHUNK_KERNEL_310P_H
#define GGML_CANN_GDN_CHUNK_KERNEL_310P_H

#include <stdint.h>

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

// Fixed chunk shape and host tiling slots shared with the host.
#define GDN_CHUNK_C 64u
#define GDN_CHUNK_D 128u
#define GDN_CHUNK_TILING_SLOT 256u

#if defined(__cplusplus)
static_assert(sizeof(gdn_chunk_params) == GDN_CHUNK_PARAM_WORDS * sizeof(uint64_t),
              "gdn_chunk_params must be a multiple of 8 bytes");
#endif

// GM byte size the kernel needs per (sequence, head) pair.
#define GDN_CHUNK_WS_HEAD_BYTES 442368u
// GM bytes in front of the per-pair workspace that hold the three TCubeTilings.
#define GDN_CHUNK_TILING_BYTES (4u * GDN_CHUNK_TILING_SLOT)

#endif // GGML_CANN_GDN_CHUNK_KERNEL_310P_H
