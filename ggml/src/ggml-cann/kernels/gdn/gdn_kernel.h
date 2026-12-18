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

// Parameters of the sequential GDN kernel, one block per SOC.
// The host computes every tiling decision and every UB buffer size from the real tensor shapes; the kernel only executes the plan.
// CANN_ARCH_* in cann_arch.h selects the struct and the launch ABI of the SOC.
//
// On 310P the block travels as GDN_KERNEL_PARAM_WORDS scalar launch arguments: a per-launch H2D copy of the block costs ~150 us of host time (and drains the stream), and reading it from GM costs ~5 us of scalar time per decode launch.
// The 910B branch also passes scalars, and keeps the snapshot cache stride in the block for the fused stores.

#ifndef GGML_CANN_GDN_KERNEL_H
#define GGML_CANN_GDN_KERNEL_H

#include <stdint.h>

#include "../../cann_arch.h"

#if CANN_ARCH_910B
struct gdn_kernel_params {
    uint32_t s;
    // s rounded up to a multiple of 8 floats: the width of every UB row. The padding lanes are zero on load and stay zero through the recurrence.
    uint32_t s_pad;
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
    // buffers the host queues ahead of the vector pass (1 when the UB cannot hold two)
    uint32_t queue_depth;

    uint32_t q_s1, q_s2, q_s3;
    uint32_t k_s1, k_s2, k_s3;
    uint32_t v_s1, v_s2, v_s3;
    uint32_t g_s1, g_s2, g_s3;
    uint32_t b_s1, b_s2, b_s3;
    uint32_t s_s3;

    uint32_t pk_s1, pk_s2, pk_s3;
    uint32_t pv_s1, pv_s2, pv_s3;
    uint32_t gb_s1, gb_s2, gb_s3;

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
    // distance between two state snapshot slots of the recurrent-state cache; only used when the kernel writes the cache directly
    uint32_t dst_slot_stride;
    uint32_t reserved;
};

#define GDN_KERNEL_PARAM_WORDS 27
#elif CANN_ARCH_310P
struct gdn_kernel_params {
    uint32_t s;
    uint32_t s_pad;         // align_up(s, 8): UB row stride of the f32 tiles
    uint32_t h;
    uint32_t hk;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t n_pend;
    uint32_t keep;
    uint32_t k_snap;
    uint32_t g0;

    // tiling, computed by the host
    uint32_t row_split;     // blocks that split the s state rows of one (head, sequence) pair
    uint32_t rows_per;      // state rows per split; the last split may be shorter
    uint32_t chunk_rows;    // rows per vector pass
    uint32_t chunk_pad;     // align_up(chunk_rows, 8)

    // output addressing
    uint32_t out_row_stride;   // s (direct) or s_pad (padded workspace)
    uint32_t attn_rows;        // h * n_tokens * n_seqs
    uint32_t state_slot_rows;  // h * n_seqs * s
    uint32_t state_base;       // element offset of the state region in the output buffer
    uint32_t state_slot_elems; // element distance between snapshot slots (direct mode)
    uint32_t state_padded;     // 1: the state goes to the padded workspace (row addressing)

    // UB buffer bytes, computed by the host
    uint32_t bytes_state;
    uint32_t bytes_prod;
    uint32_t bytes_expg;
    uint32_t bytes_g8;
    uint32_t bytes_expg8;
    uint32_t bytes_sums;
    uint32_t bytes_part;
    uint32_t bytes_delta8;
    uint32_t bytes_reduce_tmp;
    uint32_t bytes_que_k;
    uint32_t bytes_que_v;
    uint32_t bytes_que_g;
    uint32_t bytes_que_q;
    uint32_t bytes_que_out;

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
    uint32_t multi_pair;   // 1: the launch runs several pairs per block, so the pair drain is needed
    uint32_t reserved2;
};

#define GDN_KERNEL_PARAM_WORDS 31u
#endif

// Word layout of the fused-stores block: the four pending-row pointers, then the packed
// (the host passes nullptr until a dedicated fusion implementation fills it)
// (token stride | seq stride << 32) of each.
#define GDN_FUSED_IN_WORDS 8

#if (CANN_ARCH_910B || CANN_ARCH_310P) && defined(__cplusplus)
static_assert(sizeof(gdn_kernel_params) == GDN_KERNEL_PARAM_WORDS * sizeof(uint64_t),
              "gdn_kernel_params must match the scalar launch argument count");
#endif

#endif // GGML_CANN_GDN_KERNEL_H
