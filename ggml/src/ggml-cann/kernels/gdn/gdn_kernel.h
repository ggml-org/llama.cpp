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

// Both kernels receive the host tiling as scalar arguments to avoid a separate device copy.
#ifndef GGML_CANN_GDN_KERNEL_H
#define GGML_CANN_GDN_KERNEL_H

#include <stdint.h>

#include "../../cann_arch.h"

struct gdn_kernel_params {
    uint32_t s;
    uint32_t s_pad;  // UB row width in floats, rounded up to a multiple of 8
    uint32_t h;
    uint32_t hk;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t n_pend;
    uint32_t keep;
    uint32_t k_snap;
    uint32_t g0;
    // number of blocks that split the S rows of one (head, sequence) pair, the rows each of them owns, and the row tile of one vector pass
    uint32_t row_split;
    uint32_t rows_per;
    uint32_t chunk_rows;

    uint32_t q_s1, q_s2, q_s3;
    uint32_t k_s1, k_s2, k_s3;
    uint32_t v_s1, v_s2, v_s3;
    uint32_t g_s1, g_s2, g_s3;
    uint32_t b_s1, b_s2, b_s3;
    uint32_t s_s3;

    uint32_t pk_s1, pk_s2, pk_s3;
    uint32_t pv_s1, pv_s2, pv_s3;
    uint32_t gb_s1, gb_s2, gb_s3;

#if CANN_ARCH_910B
    // buffers the host queues ahead of the vector pass (1 when the UB cannot hold two)
    uint32_t queue_depth;

    // UB byte sizes of the tile buffers
    uint32_t ub_state;
    uint32_t ub_prod;
    uint32_t ub_expg;
    uint32_t ub_sums;
    uint32_t ub_part;
    uint32_t ub_delta8;
    uint32_t ub_reduce;
    // UB byte sizes of one queue buffer of k, v, g, q and the output row
    uint32_t ub_qk;
    uint32_t ub_qv;
    uint32_t ub_qg;
    uint32_t ub_qq;
    uint32_t ub_qout;

    float scale;
    uint32_t reserved[2];
#elif CANN_ARCH_310P
    // output addressing
    uint32_t attn_rows;        // h * n_tokens * n_seqs
    uint32_t state_slot_rows;  // h * n_seqs * s

    // UB buffer bytes, computed by the host
    uint32_t bytes_state;
    uint32_t bytes_prod;
    uint32_t bytes_expg;
    uint32_t bytes_g8;
    uint32_t bytes_expg8;
    uint32_t bytes_sums;
    uint32_t bytes_delta8;
    uint32_t bytes_que_k;
    uint32_t bytes_que_v;
    uint32_t bytes_que_g;
    uint32_t bytes_que_q;
    uint32_t bytes_que_out;

    float scale;
    uint32_t multi_pair;   // 1: the launch runs several pairs per block, so the pair drain is needed
#endif
};

#define GDN_KERNEL_PARAM_WORDS 27

#if (CANN_ARCH_910B || CANN_ARCH_310P) && defined(__cplusplus)
static_assert(sizeof(gdn_kernel_params) == GDN_KERNEL_PARAM_WORDS * sizeof(uint64_t),
              "gdn_kernel_params must match the scalar launch argument count");
#endif

#endif // GGML_CANN_GDN_KERNEL_H
