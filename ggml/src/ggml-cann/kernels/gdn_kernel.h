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

#ifndef GGML_CANN_GDN_KERNEL_H
#define GGML_CANN_GDN_KERNEL_H

#include <stdint.h>

// Parameters of the GDN kernel. All strides are in elements of 4 bytes. The block travels as GDN_KERNEL_PARAM_WORDS uint64_t scalars, because the AscendC launch stub passes aggregates on the stack with a compiler specific ABI while scalar arguments use the standard ABI.
struct gdn_kernel_params {
    uint32_t s;
    uint32_t h;
    uint32_t hk;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t n_pend;
    uint32_t keep;
    uint32_t k_snap;
    uint32_t g0;
    // number of blocks that split the S rows of one (head, sequence) pair
    uint32_t row_split;

    uint32_t q_s1, q_s2, q_s3;
    uint32_t k_s1, k_s2, k_s3;
    uint32_t v_s1, v_s2, v_s3;
    uint32_t g_s1, g_s2, g_s3;
    uint32_t b_s1, b_s2, b_s3;
    uint32_t s_s3;

    uint32_t pk_s1, pk_s2, pk_s3;
    uint32_t pv_s1, pv_s2, pv_s3;
    uint32_t gb_s1, gb_s2, gb_s3;

    float scale;
    // distance between two state snapshot slots of the recurrent-state cache; only used when the kernel writes the cache directly
    uint32_t dst_slot_stride;
    uint32_t reserved;
};

#define GDN_KERNEL_PARAM_WORDS 19

#if defined(__cplusplus)
static_assert(sizeof(gdn_kernel_params) == GDN_KERNEL_PARAM_WORDS * sizeof(uint64_t),
              "gdn_kernel_params must be a multiple of 8 bytes");
#endif

#endif // GGML_CANN_GDN_KERNEL_H
