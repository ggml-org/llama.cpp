#pragma once

#include "common.cuh"
#include "quantize-types.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

// x holds the src1 values, type_src1 is GGML_TYPE_F32 or GGML_TYPE_BF16

void quantize_row_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// Quantize the squared ReLU of contiguous F32 routed expert activations.
void quantize_row_q8_1_relu_sqr_cuda(const float * x, void * vy, int64_t ncols, int64_t ncols_padded,
                                     int64_t n_expert_used, int64_t n_tokens, cudaStream_t stream);

// For this routed shape, quantize the activations and order token/rank pairs by their 10-bit expert ID.
static constexpr uint32_t PRQ_ROUTE_TOKENS = 8;
static constexpr uint32_t PRQ_ROUTE_RANKS  = 22;
static constexpr uint32_t PRQ_ROUTE_SKIP   = 1023;
void quantize_row_q8_1_prq_ordered_cuda(const float * x, void * q8, const int32_t * ids, uint32_t ids_stride,
                                       int32_t * order, uint32_t k, uint32_t padded_k, bool relu_sqr, cudaStream_t stream);

void quantize_mmq_q8_1_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ in the layout of the MMA fragments. Per channel, 256 values and group of MMQ_FEW_NCOLS columns:
//   qs: int4[4][32], [j][lane] holds the B fragments of sub-blocks 2j and 2j+1 of lane (g, t): the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of column g.
//   ds: int4[4][4], [t][j] holds d (D4, float) or (d, sum) (DS4, half2) of the columns 2t and 2t+1 for sub-block 2j, then 2j+1.
// The column groups of a unit are adjacent, columns beyond ne1 are zero.
static constexpr int MMQ_FEW_NCOLS     = 8; // src1 columns per column group
static constexpr int MMQ_FEW_Q8_1_INT4 = 4*WARP_SIZE + 4*4; // int4 per 256 values and column group

// nvfp4_order: the value order of block_nvfp4 within 16 values, see quantize_mmq_few_q8_1.
void quantize_mmq_few_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy, mmq_q8_1_ds_layout ds_layout, bool nvfp4_order, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ for NVFP4 src0 with 4-bit src1 (Blackwell), quantized like quantize_mmq_nvfp4: a float scale per column, E2M1 values with a UE4M3 scale per 16 values.
// A 64 value block has the block_nvfp4 layout: 8 ints of packed values and an int of 4 scales. The values of int i are k = 8i .. 8i + 7 of the m16n8k64 MMA.
// Per channel, 256 values and column group:
//   qs: int4[2][32], [h][lane] holds the B fragments of the blocks 2h and 2h+1 of lane (g, t): ints t and t + 4 of column g.
//   sc: int4[8], [g] holds the scales of the 4 blocks of column g.
// The column scales are a float array per channel, ne1 padded to a multiple of MMQ_FEW_NCOLS.
static constexpr int MMQ_FEW_FP4_INT4 = 2*WARP_SIZE + MMQ_FEW_NCOLS; // int4 per 256 values and column group

void quantize_mmq_few_nvfp4_cuda(
        const void * x, ggml_type type_src1, void * vy, float * y_scale, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ for F8_E4M3 src0 (FP16 m16n8k16 MMA): FP16 values with a power of 2 scale per 256 values and column.
// In a block of 64 values lane (g, t) takes the values [16t, 16t + 16), so that the src0 bytes of a lane are contiguous.
// Value 16t + 4j + i is k = 2t + i (i < 2) or k = 2t + 8 + i - 2 (i >= 2) of MMA j of the block.
// Per channel, 256 values and column group:
//   h: int4[8][32], [2b + q][lane] holds the values 16t + 8q + [0, 8) of block b of column g, divided by the scale.
//   d: int4[2], the scales of the 8 columns as float.
static constexpr int MMQ_FEW_F16_INT4 = 8*WARP_SIZE + 2; // int4 per 256 values and column group

void quantize_mmq_few_f16_cuda(
        const void * x, ggml_type type_src1, void * vy, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// MUL_MAT_ID: a pair is an expert and one column group of up to MMQ_FEW_NCOLS of its (token, slot) entries. The src1 of pair p is channel p above, its columns past the entries are not written.
// A pair is MMQ_FEW_PAIR_INTS ints: expert, number of entries (0 for an unused pair), then the entries token*n_expert_used + slot.
static constexpr int MMQ_FEW_PAIR_INTS = 2 + MMQ_FEW_NCOLS;

// Up to MMQ_FEW_ID_HASH_MAX_ENTRIES entries the quantize kernel counts the entries per expert in a hash table, a slot holds (expert + 1) << MMQ_FEW_ID_KEY_SHIFT | count.
static constexpr int          MMQ_FEW_ID_HASH_MAX_ENTRIES = 1024;
static constexpr int          MMQ_FEW_ID_KEY_SHIFT        = 12;
static constexpr unsigned int MMQ_FEW_ID_COUNT_MASK       = (1u << MMQ_FEW_ID_KEY_SHIFT) - 1u;
static_assert(MMQ_FEW_ID_HASH_MAX_ENTRIES <= (int) MMQ_FEW_ID_COUNT_MASK, "the entries of an expert must fit in MMQ_FEW_ID_KEY_SHIFT bits");

static inline bool quantize_mmq_few_id_use_hash(const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens) {
    return n_tokens > 0 && n_expert_used <= MMQ_FEW_ID_HASH_MAX_ENTRIES / n_tokens &&
        n_experts < (int64_t(1) << (32 - MMQ_FEW_ID_KEY_SHIFT));
}

// The dst rows of the skipped slots (id -1) are zeroed here: dst has the type type_dst, its strides are in units of its values.
void quantize_mmq_few_id_q8_1_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s11, int64_t s12,
        int64_t ne11, int64_t n_experts, int64_t n_expert_used, int64_t n_tokens, int64_t si1, int64_t npairs_max,
        void * dst, int64_t nrows_dst, int64_t stride_channel_dst, int64_t stride_col_dst, ggml_type type_dst, cudaStream_t stream);

void quantize_mmq_few_id_f16_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, int64_t ne00, int64_t s11, int64_t s12,
        int64_t ne11, int64_t n_experts, int64_t n_expert_used, int64_t n_tokens, int64_t si1, int64_t npairs_max,
        void * dst, int64_t nrows_dst, int64_t stride_channel_dst, int64_t stride_col_dst, ggml_type type_dst, cudaStream_t stream);

// src1 of the few-row MMQ for AMD GPUs, in the layout of the MFMA and WMMA fragments. Per channel, 256 values and group of MMQ_FEW_HIP_NCOLS columns.
// d and sum, the same on all GPUs, with the column m in the place p:
//   d:   float[8][16], [s][p] holds d of sub-block s of column m.
//   sum: float[8][16], [s][p] holds d times the sum of the quantized values of sub-block s of column m.
//   CDNA and RDNA4: p = m. RDNA3, where C.x[v] of half h holds the column 2v + h: p = 8*(m % 2) + m/2.
// CDNA, where lane group g = l / 16 decodes 2 sub-blocks of src0 as chains 0 and 1 of 8 MFMAs:
//   qs, 4-block MFMA: int4[4][64], [k][l] holds the ints 4k .. 4k + 3 of lane l: int 8c + i holds the values [4i, 4i + 4) of column l % 16 of the sub-block of chain c.
//       The sub-block of chain c is 2g + c, for Q6_K 4*(g/2) + 2c + g%2.
//   qs, narrow for the 16-block MFMA with up to 8 columns in groups of 4: int4[4][2][2][4][4], [cg][c][h][g][r] holds the ints 4h .. 4h + 3 of chain c of lane group g of the column 4cg + r.
// RDNA, where a lane decodes all 8 sub-blocks of its src0 row:
//   qs: int4[8][16][2], [s][m][h] holds 4 ints of sub-block s of column m. RDNA3: the ints 4h .. 4h + 3. RDNA4: the ints of half h of the WMMA fragments,
//       4h .. 4h + 3, for Q6_K 2h, 2h + 1, 4 + 2h, 4 + 2h + 1 as the scales of the values [0, 16) and [16, 32) differ.
static constexpr int MMQ_FEW_HIP_NCOLS     = 16;
static constexpr int MMQ_FEW_HIP_Q8_1_INT4 = 8*16*2 + 8*16*2/4;

static constexpr int MMQ_FEW_HIP_ORDER_Q6_K   = 1;
static constexpr int MMQ_FEW_HIP_ORDER_NARROW = 2;

void quantize_mmq_few_hip_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy, ggml_type type_src0, bool narrow, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_fp4_cuda(const void *    x,
                             ggml_type       type_src1,
                             const int32_t * ids,
                             void *          vy,
                             float *         scale,
                             ggml_type       type_src0,
                             bool            use_aligned_float8,
                             int64_t         ne00,
                             int64_t         s01,
                             int64_t         s02,
                             int64_t         s03,
                             int64_t         ne0,
                             int64_t         ne1,
                             int64_t         ne2,
                             int64_t         ne3,
                             cudaStream_t    stream);

// quantize each token once and scatter the block to its compact rows (via the inverse map)
void quantize_scatter_mmq_fp4_cuda(const void *    x,
                                   ggml_type       type_src1,
                                   const int32_t * ids_src1_inv,
                                   void *          vy,
                                   float *         scale,
                                   ggml_type       type_src0,
                                   bool            use_aligned_float8,
                                   int64_t         ne00,
                                   int64_t         stride_token,
                                   int64_t         ne0,
                                   int64_t         n_tokens,
                                   int64_t         nrows_dst,
                                   int             n_expert_used,
                                   cudaStream_t    stream);

void quantize_scatter_mmq_q8_1_cuda(const void *    x,
                                    ggml_type       type_src1,
                                    const int32_t * ids_src1_inv,
                                    void *          vy,
                                    ggml_type       type_src0,
                                    int64_t         ne00,
                                    int64_t         stride_token,
                                    int64_t         ne0,
                                    int64_t         n_tokens,
                                    int64_t         nrows_dst,
                                    int             n_expert_used,
                                    cudaStream_t    stream);
