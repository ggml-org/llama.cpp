#pragma once

// Prompt overlay GEMM, chunked Gated Delta Net, and Flash Attention instruction planning and host tile packing/unpacking.

#include "xdna-bfp16.h"
#include "xdna-overlay.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

class xdna_workers;
struct xdna_gdn_prepack;

// format of the weights in B on the prompt overlay (bfp16 on all overlays; q6_k 4-tiles-in-3-objects
// and q8_0 1-tile-in-1-object when the manifest says "comp 1")
enum xdna_prompt_format : uint8_t {
    XDNA_PROMPT_FORMAT_BFP16 = 0,
    XDNA_PROMPT_FORMAT_Q6_K  = 1,
    XDNA_PROMPT_FORMAT_Q8_0  = 2,
};

// what one multiplication needs: three buffers, in this order in the command, and an instruction stream
struct xdna_gemm_plan {
    uint64_t              bytes_a = 0;
    uint64_t              bytes_b = 0;
    uint64_t              bytes_c = 0;
    std::vector<uint32_t> instructions_arr;
};

// Tiles of K every tile of C takes outside of the loop of a core: K has to have that many tiles at least.
uint32_t xdna_gemm_tiles_k_outside(const xdna_overlay & overlay);

// Plans the multiplication of m x k by k x n on overlay. False, with the reason in error, when the overlay
// cannot do it: the sizes have to be multiples of what the overlay takes at a time.
bool xdna_gemm_plan_fn(const xdna_overlay & overlay,
                       uint32_t             m,
                       uint32_t             k,
                       uint32_t             n,
                       xdna_gemm_plan &     plan,
                       std::string &        error,
                       xdna_prompt_format   format = XDNA_PROMPT_FORMAT_BFP16);

// Chunked Gated Delta Net recurrence plan over rounds of 2 key heads and groups of 8 chunks of 16 tokens (128 tokens per group).
const uint32_t XDNA_GDN_TILE       = 9216;  // bytes of an object of A or of B
const uint32_t XDNA_GDN_BAND       = 6;     // objects of the band of a round
const uint32_t XDNA_GDN_CHUNK      = 16;    // tokens of a chunk
const uint32_t XDNA_GDN_CHUNKS_OUT = 8;     // chunks of a group: an object of C of every core
const uint32_t XDNA_GDN_OBJECT_C   = 8192;  // bytes of an object of C of a core
const uint32_t XDNA_GDN_DIM        = 128;   // values of a head

bool xdna_gdn_plan(const xdna_overlay & overlay,
                   uint32_t             rounds,
                   uint32_t             groups,
                   xdna_gemm_plan &     plan,
                   std::string &        error);

// The largest K and the largest N one multiplication can have on overlay, as the array runs them (multiples of
// what the overlay takes at a time). A matrix with more inputs or more outputs has to be multiplied in pieces.
// False, with the reason in error, when the overlay does not serve any size: it is built for one K and one N.
bool xdna_gemm_limits(const xdna_overlay & overlay, uint32_t & max_k, uint32_t & max_n, std::string & error);

// The sizes of a multiplication and the ones the array runs it with: each rounded up to the next multiple of what
// the overlay takes at a time, and K to the tiles xdna_gemm_tiles_k_outside asks for. What is added is zeros in A
// and in B, which add nothing to C.
struct xdna_gemm_shape {
    uint32_t m        = 0;
    uint32_t k        = 0;
    uint32_t n        = 0;
    uint32_t padded_m = 0;
    uint32_t padded_k = 0;
    uint32_t padded_n = 0;
};

// False when a size is 0 or its multiple does not fit in 32 bits.
bool     xdna_gemm_shape_fn(const xdna_overlay & overlay,
                            uint32_t             m,
                            uint32_t             k,
                            uint32_t             n,
                            xdna_gemm_shape &    shape,
                            std::string &        error,
                            xdna_prompt_format   format = XDNA_PROMPT_FORMAT_BFP16);
uint64_t xdna_gemm_bytes_b(const xdna_overlay &    overlay,
                           const xdna_gemm_shape & shape,
                           xdna_prompt_format      format = XDNA_PROMPT_FORMAT_BFP16);

// The three that follow share their work between the threads of workers when it is given and the matrix is
// large enough for that to pay; what they write does not depend on it.

// an RMS norm and the multiplication by its weights, applied to the rows of A as they are written:
// every value becomes (value * scales[row]) * weights[column], the float the CPU backend gives with RMS_NORM and
// MUL, so that the normalised rows need not be written first
struct xdna_row_norm {
    const float * scales  = nullptr;  // one for every row of A
    const float * weights = nullptr;  // one for every column of A
};

// Writes A, m rows of k floats, into the buffer of A of the plan of the padded sizes: block floating point, in
// the order the array consumes it. The rows are stride floats apart (k when it is 0): a range of the columns of
// a wider matrix can be written without copying it first. With norm, the rows normalised as it says. False when a
// value is not finite.
bool xdna_gemm_pack_a(const xdna_overlay &    overlay,
                      const xdna_gemm_shape & shape,
                      const float *           a,
                      uint8_t *               buffer,
                      xdna_rounding           rounding,
                      xdna_workers *          workers = nullptr,
                      uint64_t                stride  = 0,
                      const xdna_row_norm *   norm    = nullptr);

// The same for B, given transposed: n rows of k floats, one row for every column of B (every output), or decoded on
// demand strip by strip in cache via read_row(row, dst).
using xdna_gemm_row_reader     = std::function<void(uint32_t row, float * dst)>;
using xdna_gemm_row_ptr_reader = std::function<const uint8_t *(uint32_t row)>;

bool xdna_gemm_pack_b(const xdna_overlay &    overlay,
                      const xdna_gemm_shape & shape,
                      const float *           transposed_b,
                      uint8_t *               buffer,
                      xdna_rounding           rounding,
                      xdna_workers *          workers = nullptr);
bool xdna_gemm_pack_b_rows(const xdna_overlay &         overlay,
                           const xdna_gemm_shape &      shape,
                           const xdna_gemm_row_reader & read_row,
                           uint8_t *                    buffer,
                           xdna_rounding                rounding,
                           xdna_workers *               workers = nullptr);
bool xdna_gemm_pack_bq6_k(const xdna_overlay &             overlay,
                          const xdna_gemm_shape &          shape,
                          const xdna_gemm_row_ptr_reader & row_ptr,
                          uint8_t *                        buffer,
                          xdna_workers *                   workers = nullptr);
bool xdna_gemm_pack_bq8_0(const xdna_overlay &             overlay,
                          const xdna_gemm_shape &          shape,
                          const xdna_gemm_row_ptr_reader & row_ptr,
                          uint8_t *                        buffer,
                          xdna_workers *                   workers = nullptr);

// Reads C, m rows of n floats, from the buffer of C of the plan of the padded sizes, in the format of the overlay.
void xdna_gemm_unpack_c(const xdna_overlay &    overlay,
                        const xdna_gemm_shape & shape,
                        const void *            buffer,
                        float *                 c,
                        xdna_workers *          workers = nullptr);

// Where a range of the outputs of a multiplication (columns of C) goes: a matrix of its own, row after row. The
// outputs of one multiplication can go to several, one after the other: those of the matrices of weights that
// multiply the same rows in one command.
struct xdna_gemm_target {
    float *                  data         = nullptr;  // where the first of its outputs goes, in the first row
    uint64_t                 stride       = 0;        // floats from a row to the next
    uint32_t                 first        = 0;        // the first output it takes
    uint32_t                 count        = 0;        // and how many
    // a residual sum read with C (the ADD after a multiplication). With also, every output becomes
    // (base + sum) + also[...], base being, with add, the sums of the pieces before along the inputs (in base, or
    // in data when base is null) and, without it, nothing: the same float as the multiplication and then the ADD of
    // the CPU backend. base and also are laid out as data (the same place for an output, stride floats a row).
    const float *            base         = nullptr;
    const float *            also         = nullptr;
    // Optional fused short 1D convolution + SiLU applied while reading strip-layout C, saving the last 3 rows into conv_tail.
    const float *            conv_weights = nullptr;
    const float *            conv_head    = nullptr;
    float *                  conv_tail    = nullptr;
    uint64_t                 conv_stride  = 0;
    // When set with conv_weights, pack K, Q (with L2 norms), and V^T directly into gdn_b by 16-token chunks.
    const xdna_gdn_prepack * gdn_prepack  = nullptr;
};

// The same, with the outputs into in_targets targets, sorted by their first output and not overlapping. An output
// that no target takes is not read. With add the sums are added to what the targets hold: the pieces of a matrix
// along its inputs after the first.
void xdna_gemm_unpack_c(const xdna_overlay &     overlay,
                        const xdna_gemm_shape &  shape,
                        const void *             buffer,
                        const xdna_gemm_target * targets,
                        uint32_t                 in_targets,
                        xdna_workers *           workers = nullptr,
                        bool                     add     = false);

// Reads the C of two multiplications of shape, the gate and the up of a feed-forward layer (two pieces of weights by
// the same rows), and writes silu(gate) * up of every value into target, as the CPU backend of ggml computes
// SwiGLU (xdna-glu.h): the SwiGLU of a model without writing its two operands as floats first. False when the
// overlay gives C in a format this does not read (block floating point). When the two are a part of the rows of the
// SwiGLU (pieces of its weights along the outputs), row_first is the column of their first output in a row of
// row_length (0: the outputs of shape), so that every column takes the vectors it takes in the CPU backend.
bool xdna_gemm_unpack_swiglu(const xdna_overlay &     overlay,
                             const xdna_gemm_shape &  shape,
                             const void *             gate,
                             const void *             up,
                             const xdna_gemm_target & target,
                             xdna_workers *           workers    = nullptr,
                             uint64_t                 row_first  = 0,
                             uint64_t                 row_length = 0);

// a piece along the inputs of the multiplication whose rows are a SwiGLU (ffn_down of a feed-forward
// layer): its inputs first to first + count, columns of the SwiGLU, converted into buffer as xdna_gemm_pack_a
// converts the rows of the SwiGLU of those columns (see xdna_gemm_pack_swiglu)
struct xdna_swiglu_piece {
    uint64_t  first  = 0;
    uint32_t  count  = 0;
    uint8_t * buffer = nullptr;
};

// the SwiGLU of the C of the gate and the up as xdna_gemm_unpack_swiglu computes it (C as strips,
// xdna_overlay::rows_c, its columns row_first to row_first + shape.n of rows of row_length values), written straight
// as the rows of the multiplication that reads it, into its pieces along the inputs (pieces): every tile of A of a
// piece whose columns are among these is computed into a tile of floats and converted from there with rounding as
// xdna_gemm_pack_a converts it (the same floats into the same encoder: the same bytes), and the SwiGLU is not written as
// floats. A piece has to be whole tiles of K (count, its padded K and first multiples of a tile of K), and each of
// its tiles inside these columns or outside them (xdna_gemm_swiglu_fits); false when it is not, when C is not as
// strips or when a value is not finite.
bool xdna_gemm_pack_swiglu(const xdna_overlay &      overlay,
                           const xdna_gemm_shape &   shape,
                           const void *              gate,
                           const void *              up,
                           uint64_t                  row_first,
                           uint64_t                  row_length,
                           const xdna_swiglu_piece * pieces,
                           uint32_t                  in_pieces,
                           xdna_rounding             rounding,
                           xdna_workers *            workers = nullptr);

// the gated norm of a layer of linear attention of Qwen3.5 (build_norm_gated in
// src/models/qwen35.cpp) for shape.m rows, converted straight into the rows of the multiplication that reads it
// (ssm_out) as xdna_gemm_pack_a converts them into buffer: for every head of head values of a row, its RMS norm from
// the outputs o of the recurrence times the weights w (x * scale * w[i], the scale as the CPU backend computes it,
// xdna_rms_scales), times silu(z) of z (xdna_swiglu with the vectors of the CPU backend for rows of head), the
// floats of RMS_NORM, MUL, SILU and MUL of the CPU backend, into the same encoder. The rows of o and z are stride_o
// and stride_z floats apart; the columns are first to first + shape.k of a row, whole heads and whole tiles of K
// (and no padding along K); false when they are not or a value is not finite.
bool xdna_gemm_pack_gated_norm(const xdna_overlay &    overlay,
                               const xdna_gemm_shape & shape,
                               const float *           o,
                               uint64_t                stride_o,
                               const float *           z,
                               uint64_t                stride_z,
                               const float *           w,
                               uint32_t                head,
                               float                   eps,
                               uint64_t                first,
                               uint8_t *               buffer,
                               xdna_rounding           rounding,
                               xdna_workers *          workers = nullptr,
                               bool                    sigmoid = false);

// the attention of a batch (FLASH_ATTN_EXT of ggml) on the overlay of the prompts, as two
// multiplications for every head of keys and values: S = Q*K^T, with the queries of the heads that share that head
// (GQA) as its rows, and O = P*V, with P = exp(S + mask - the largest of its row) converted straight into the rows of
// the second one (as xdna_gemm_pack_swiglu does with a SwiGLU), and O divided by the sum of every row of P when it is
// read. The rows go by tokens: row r is the token r / heads of the head r % heads of the group.
struct xdna_attn_rows {
    const float * q            = nullptr;  // the query of the first token for the first head of the group
    uint64_t      token_stride = 0;        // floats from a token to the next
    uint64_t      head_stride  = 0;        // floats from a head to the next
    uint32_t      tokens       = 0;
    uint32_t      heads        = 0;        // of the group
    float         scale        = 1.0f;     // every value of Q times this before it is converted
    // Q in two parts of bfp16 (xdna_attn_split): a row of dim values is then 3 dim inputs, [high, high, low], and the
    // keys [high, low, high] (xdna_gemm_pack_b_halves with split_dim), so that S = Qh*Kh^T + Qh*Kl^T + Ql*Kh^T, some 14 bits
    // for the small values of a block next to a large one; without it, dim inputs
    bool          split        = false;
    uint32_t      dim          = 0;
};

// The two parts of bfp16 of count values (a multiple of 8): high what a block keeps of them, rounded to the nearest,
// and low what is left, values - high.
void xdna_attn_split(const float * values, uint32_t count, float * high, float * low);

// Writes the rows of Q, shape.m = tokens * heads rows of shape.k values, into the buffer of A of the plan.
bool xdna_gemm_pack_attn_q(const xdna_overlay &    overlay,
                           const xdna_gemm_shape & shape,
                           const xdna_attn_rows &  rows,
                           uint8_t *               buffer,
                           xdna_rounding           rounding,
                           xdna_workers *          workers = nullptr);

// Writes B from halves of IEEE (the F16 cache of ggml): the value of the output n and the input k is at
// data + n * stride_n + k * stride_k halves, for the shape.n outputs and the first valid_k of the shape.k inputs
// (the others are zeros). The keys for S = Q*K^T are a row each (stride_k 1); for O = P*V, a dimension of V is an
// output (stride_n 1). False when the overlay splits B or a value is not finite.
// With split_dim, the keys in two parts (see xdna_attn_rows): the inputs of an output are [high, low, high] of its first
// split_dim values (stride_k 1, shape.k and valid_k 3 split_dim).
bool xdna_gemm_pack_b_halves(const xdna_overlay &    overlay,
                             const xdna_gemm_shape & shape,
                             const uint16_t *        data,
                             uint64_t                stride_n,
                             uint64_t                stride_k,
                             uint32_t                valid_k,
                             uint8_t *               buffer,
                             xdna_rounding           rounding,
                             xdna_workers *          workers   = nullptr,
                             uint32_t                split_dim = 0);

// What the KQ mask of a batch holds in every strip of a token, the width of a tile of N (xdna_overlay::tile_n): every key
// masked (minus infinity), every one 0, or anything else. kinds gets tokens rows of (keys + width - 1) / width.
const uint8_t XDNA_ATTN_MASKED = 0;
const uint8_t XDNA_ATTN_OPEN   = 1;
const uint8_t XDNA_ATTN_MIXED  = 2;
void          xdna_attn_mask_kinds(const xdna_overlay & overlay,
                                   const uint16_t *     mask,
                                   uint64_t             mask_stride,
                                   uint32_t             tokens,
                                   uint32_t             keys,
                                   uint8_t *            kinds,
                                   xdna_workers *       workers = nullptr);

// The scores the first multiplication left (its C as strips of bfloat16), the mask of their tokens, and the attention
// sinks of the heads of the group (heads floats, one per head, or none)
struct xdna_attn_scores {
    const void *     s            = nullptr;
    const uint16_t * mask         = nullptr;  // [token][key], halves of IEEE, from the first token of the rows
    uint64_t         mask_stride  = 0;        // halves from a token to the next
    const uint8_t *  kinds        = nullptr;  // xdna_attn_mask_kinds of that mask, from the same token
    uint32_t         kinds_stride = 0;        // strips of a token in kinds
    const float *    sinks        = nullptr;  // [head], floats, from the first head of the group
    uint32_t         heads        = 0;        // rows of a token
};

// P of the scores of shape (its rows, and shape.n keys) into the pieces along the inputs of the second
// multiplication (as for a SwiGLU: piece i takes the keys first to first + count, whole tiles of K and at least the
// tiles a core takes outside of its loop, and keys past shape.n are zeros), and the sum of every row of P, before it
// is rounded (plus exp(sink - max) for the head of the row when scores.sinks is given), into sums (shape.m
// floats). A row whose keys are all masked is zeros, with a sum of 0. False when C is not as strips of bfloat16, a
// piece is not whole tiles or a value is not finite (minus infinity is allowed as a sink).
bool xdna_gemm_pack_attn_p(const xdna_overlay &      overlay,
                           const xdna_gemm_shape &   shape,
                           const xdna_attn_scores &  scores,
                           const xdna_swiglu_piece * pieces,
                           uint32_t                  in_pieces,
                           float *                   sums,
                           xdna_rounding             rounding,
                           xdna_workers *            workers = nullptr);

// whether xdna_gemm_pack_swiglu takes the SwiGLU of m rows whose C has the columns row_first to
// row_first + outputs into those pieces (their buffers aside)
bool xdna_gemm_swiglu_fits(const xdna_overlay &      overlay,
                           uint32_t                  m,
                           uint64_t                  row_first,
                           uint64_t                  outputs,
                           const xdna_swiglu_piece * pieces,
                           uint32_t                  in_pieces);

// Writes a tile of tile_rows rows by tile_k values of K (multiples of 8) of a matrix of rows rows of columns
// floats, whose first row is row and whose first column is column, as groups of 8 rows by 8 values of K: group of
// rows after group of rows and, inside each, along K; every group as its 8 rows, a block each. What falls outside
// the matrix is zeros. It returns where the next tile goes, or nullptr when a value is not finite. It is an object
// of weights of the overlay for generating tokens (xdna-gemv.h).
uint8_t * xdna_pack_tile_rows(const float * matrix,
                              uint32_t      rows,
                              uint32_t      columns,
                              uint64_t      row,
                              uint64_t      column,
                              uint32_t      tile_rows,
                              uint32_t      tile_k,
                              uint8_t *     at,
                              xdna_rounding rounding);

// Whether overlay uses the 3-step tile order of xdna2_mm_bfp16_s3 (k_rows for A, sets for B), and packs one tile of A
// of tile_m by tile_k values from contiguous [rows][tile_k] floats in that order or in 2 x 2 pairs.
bool      xdna_gemm_steps3(const xdna_overlay & overlay);
uint8_t * xdna_pack_tile_a(const float * tile,
                           uint32_t      rows,
                           uint32_t      tile_m,
                           uint32_t      tile_k,
                           uint8_t *     at,
                           xdna_rounding rounding,
                           bool          steps3);
