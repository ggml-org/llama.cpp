//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_MMVQ_HPP
#define GGML_SYCL_MMVQ_HPP

#include "common.hpp"

// q5_K multi-column MMVQ shares weights across columns, pairs rows and fuses gate/up in the reorder
// layout: faster on Xe2 (BMG), so untested archs keep the per-column kernel
inline bool ggml_sycl_q5_k_mmvq_reuse(int device) {
    const gpu_arch arch = ggml_sycl_info().devices[device].hw_info.arch;
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31;
}

// widest batch (columns of src1) the quantized mat-vec kernels take for this weight type
int ggml_sycl_mmvq_max_cols(enum ggml_type type);

void ggml_sycl_op_mul_mat_vec_q(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const dpct::queue_ptr &stream);

// Requires standard (non-reorder) block layout for src0.
// Returns false if src0_type isn't handled; caller should fall back.
bool ggml_sycl_moe_tiles_supported(enum ggml_type type);
bool ggml_sycl_mul_mat_q4k_reorder_moe_tiles(int R, const void * vx, const void * vy, const int32_t * tiles, int n_tiles,
                                             float * dst, int ncols, int nrows, size_t expert_stride,
                                             size_t y_row_stride, size_t dst_row_stride, dpct::queue_ptr stream);
// tiled MoE GEMM over expert-sorted rows (see mmvq.cpp); tiles: [expert, first row, n rows] per tile, n <= R
bool ggml_sycl_mul_mat_q_moe_tiles(enum ggml_type type, int R, const void * vx, const void * vy, const int32_t * tiles,
                                   int n_tiles, float * dst, int ncols, int nrows, size_t expert_stride,
                                   size_t row_stride, size_t y_row_stride, size_t dst_row_stride,
                                   dpct::queue_ptr stream);

// one-token MUL_MAT_ID with the tiled-kernel decoders; ids on the device, vy q8_1 rows (y_row_stride 0 = shared)
bool ggml_sycl_mul_mat_vec_moe_gemv(enum ggml_type type, const void * vx, const void * vy, const int32_t * ids,
                                    int n_used, float * dst, int ncols, int nrows, size_t expert_stride,
                                    size_t row_stride, size_t y_row_stride, size_t dst_row_stride,
                                    dpct::queue_ptr stream);

// 17 Nov 2026: all tokens of a few-token MUL_MAT_ID batch in one launch (GGML_SYCL_MMID_TOKENS_ONE); per-token strides:
// ids in int32 elements, y and dst in bytes
bool ggml_sycl_mul_mat_vec_moe_gemv_tokens(enum ggml_type type, const void * vx, const void * vy, const int32_t * ids,
                                           int n_used, int ntok, float * dst, int ncols, int nrows, size_t expert_stride,
                                           size_t row_stride, size_t y_row_stride, size_t dst_row_stride,
                                           int ids_tok_stride, size_t y_tok_stride, size_t dst_tok_stride,
                                           dpct::queue_ptr stream);
// GGML_SYCL_MMID_DEDUP: as the _tokens functions, but an expert chosen by several tokens is read once (2..16 tokens;
// reordered = Q4_K reorder layout, else the MoE GEMV decoders Q8_0 (with GGML_SYCL_MOE_GEMV_Q8) / Q4_K / Q5_K / Q5_1)
bool ggml_sycl_mul_mat_vec_moe_dedup(enum ggml_type type, bool reordered, const void * vx, const void * vy,
                                     const int32_t * ids, int n_used, int ntok, float * dst, int ncols, int nrows,
                                     size_t expert_stride, size_t row_stride, size_t y_row_stride, size_t dst_row_stride,
                                     int ids_tok_stride, size_t y_tok_stride, size_t dst_tok_stride, dpct::queue_ptr stream);
bool ggml_sycl_mul_mat_vec_q_id_reorder_tokens(
    enum ggml_type src0_type, const void * vx_base, const void * vy, const int32_t * ids_dev, float * dst_base,
    int ncols, int nrows, int n_experts_used, int ntok, size_t expert_weight_stride, size_t dst_row_stride,
    size_t src1_row_stride, int ids_tok_stride, size_t y_tok_stride, size_t dst_tok_stride, dpct::queue_ptr stream);

bool ggml_sycl_mul_mat_vec_q_id(
    enum ggml_type     src0_type,
    const void *       vx_base,             // start of stacked expert weights
    const void *       vy,                  // pre-quantized src1 (Q8_1)
    const int32_t *    ids_dev,             // device-side int32, length n_experts_used
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    size_t             expert_weight_stride, // bytes between experts in vx_base
    size_t             dst_row_stride,       // bytes between dst rows
    size_t             src1_row_stride,      // 0 = shared src1, else per-expert stride in bytes
    dpct::queue_ptr    stream);

// Reorder (SoA) variant of the fused MoE expert GEMV.
// vx_base: each expert slice (stride expert_weight_stride == src0->nb[2]) is a self-contained reorder/SoA layout.
// vy: src1 quantized with quantize_and_reorder_q8_1_soa (per-row SoA). Returns false if src0_type isn't handled.
bool ggml_sycl_mul_mat_vec_q_id_reorder(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             src1_row_stride,
    dpct::queue_ptr    stream);

// 17 Nov 2026: 9..16 activation columns (ncols_dst) of a reordered Q8_0 / Q4_K matrix in one launch; vy quantized with
// quantize_and_reorder_q8_1_soa. Returns false if the type or column count is not handled.
bool ggml_sycl_mmvq_reorder_wide(enum ggml_type type, const void * vx, const void * vy, float * dst, int ncols,
                                 int nrows, int ncols_dst, int stride_col_y_bytes, int stride_col_dst,
                                 dpct::queue_ptr stream);

// Fused dense-FFN GEMV: writes glu(gate . y, up . y) instead of the two mat-vec results.
// vx / vgate must share shape, stride and reorder layout. Returns false if unhandled.
bool ggml_sycl_mul_mat_vec_q_glu_reorder(
    enum ggml_type     src0_type,
    enum ggml_glu_op   glu_op,
    const void *       vx,
    const void *       vgate,
    const void *       vy,
    float *            dst,
    int                ncols,                // K, shared by both weights
    int                nrows,                // output rows, i.e. weight ne[1]
    int                ncols_dst,            // activation columns, 1..MMVQ_MAX_BATCH_SIZE
    int                stride_col_y_bytes,   // bytes between activation columns in vy
    int                stride_col_dst,       // floats between output columns in dst
    dpct::queue_ptr    stream);


// Fused dense-FFN GEMV on the XMX engines for reordered weights of one type, up * act(gate) for up to
// GGML_SYCL_XMX_GLU_MAX_COLS (at most) activation columns. Returns false if it does not apply, the caller falls back.
// vy: src1 quantized with quantize_and_reorder_q8_1_soa.
bool ggml_sycl_mul_mat_vec_q_glu_xmx(
    int                device,
    enum ggml_type     src0_type,
    enum ggml_glu_op   glu_op,
    const void *       vx,                   // up weights
    const void *       vgate,                // gate weights
    const void *       vy,
    float *            dst,
    int                ncols,                // K, shared by both weights
    int                nrows,                // output rows, i.e. weight ne[1]
    int                ncols_dst,            // activation columns
    int                stride_col_y_bytes,   // bytes between activation columns in vy
    int                stride_col_dst,       // floats between output columns in dst
    dpct::queue_ptr    stream);

// Fused dense-FFN GEMV + GLU over the standard (non-reorder) layout; the gate and up
// weights may carry different block types (q5_K / iq4_xs, mixed included).
// vy: src1 quantized with plain quantize_q8_1 (padded rows). stride_col_y is in
// block_q8_1 units. Returns false if the pair or batch is unhandled; caller falls back.
bool ggml_sycl_mul_mat_vec_q_glu_plain(
    enum ggml_type     gate_type,
    enum ggml_type     up_type,
    enum ggml_glu_op   glu_op,
    const void *       vgate,
    const void *       vup,
    const void *       vy,
    float *            dst,
    int                ncols,                // K, shared by both weights
    int                nrows,                // output rows, i.e. weight ne[1]
    int                ncols_dst,            // activation columns, 1..MMVQ_MAX_BATCH_SIZE
    int                stride_col_y,         // block_q8_1 units between activation columns
    int                stride_col_dst,       // floats between output columns in dst
    dpct::queue_ptr    stream);

bool ggml_sycl_mul_mat_vec_q_id_supports_type(enum ggml_type src0_type);
bool ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(enum ggml_type src0_type);

#endif // GGML_SYCL_MMVQ_HPP
