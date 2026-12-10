#pragma once

// Mixture-of-experts overlay (xdna2-moe 1) for GGML_OP_MUL_MAT_ID and fused routed/shared expert SwiGLU (see overlays/designs/moe_experts.py and kernels/xdna2-moe.cc).

#include "xdna-gemm.h"
#include "xdna-gemv.h"
#include "xdna-overlay.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class xdna_workers;

constexpr uint32_t XDNA_MOE_SEGMENTS_MAX = 2;

struct xdna_moe_overlay {
    uint32_t                         columns     = 0;
    uint32_t                         rows        = 0;
    uint32_t                         memory_rows = 0;
    std::string                      kernel;
    uint32_t                         object_bytes = 0;  // 9216 bytes per stream object
    uint32_t                         core_bytes   = 0;  // 4608 bytes per core half-object
    uint32_t                         kept_x       = 0;  // 32256 bytes in each core
    uint32_t                         room_x       = 0;  // 27648 bytes for the rows of X of a chunk
    uint32_t                         rows_max     = 0;  // 24 rows per chunk at most
    uint32_t                         chunks_max   = 0;  // 1136 chunks per command at most
    uint32_t                         n_segments   = 0;  // up to 2 segments per expert (gate and up)
    uint32_t                         chain_floats = 0;  // floats of gate kept in core 0 for SwiGLU
    uint32_t                         formats      = 0;  // bit 1 << xdna_gemv_format
    std::vector<xdna_overlay_stream> streams_w;
    std::vector<xdna_overlay_stream> streams_y;

    bool load(const std::string & path, std::string & error);

    uint32_t n_streams() const { return uint32_t(streams_w.size()); }

    bool takes(xdna_gemv_format format) const { return (formats & (1u << uint32_t(format))) != 0; }
};

struct xdna_moe_segment {
    xdna_gemv_format format        = XDNA_GEMV_FORMAT_BFP16;
    uint32_t         outputs       = 0;
    uint32_t         padded        = 0;
    uint32_t         blocks        = 0;  // blocks of up to 32 outputs per stream
    uint32_t         tail_groups   = 4;  // groups of 8 outputs in the last block (1 to 4)
    uint64_t         core_block    = 0;  // bytes of the pieces of one full block on one core
    uint32_t         objects       = 0;  // stream objects of this segment for one expert
    uint64_t         offset_expert = 0;  // byte offset inside the slice of one expert on a stream
};

// All experts of a tensor (or a {gate, up} pair when swiglu is true), laid out as [stream][expert][segments][objects]
// so that stream s reads one contiguous slice of expert_bytes for any chosen expert.
struct xdna_moe_matrix {
    uint32_t         experts     = 0;
    uint32_t         k           = 0;
    uint32_t         padded_k    = 0;
    uint32_t         tiles_core  = 0;  // tiles of up to 256 values of K per core
    uint32_t         tail_subs   = 8;  // 32-value sub-blocks in the last tile of K per core (2, 4, 6 or 8)
    uint32_t         outputs     = 0;  // emitted outputs per row (those of segment 0; both segments match with SwiGLU)
    uint32_t         padded_out  = 0;
    uint32_t         blocks_emit = 0;  // blocks of 32 outputs emitted per stream and row
    uint32_t         tail_groups_emit = 4;  // groups of 8 valid outputs in the last emitted block (1 to 4)
    uint32_t         n_segments       = 0;
    bool             swiglu           = false;
    xdna_moe_segment segments[XDNA_MOE_SEGMENTS_MAX];
    uint64_t         expert_bytes = 0;  // bytes of one expert on one stream
    uint64_t         part_w       = 0;  // bytes of all experts on one stream
    uint64_t         bytes_w      = 0;  // bytes of the whole buffer across all streams
};

bool xdna_moe_matrix_shape(const xdna_moe_overlay & overlay,
                           uint32_t                 experts,
                           uint32_t                 k,
                           const xdna_gemv_part *   parts,
                           uint32_t                 in_parts,
                           bool                     swiglu,
                           xdna_moe_matrix &        matrix,
                           std::string &            error);

// Maximum rows a chunk of matrix can hold on overlay (1 to 24).
uint32_t xdna_moe_max_rows(const xdna_moe_overlay & overlay, const xdna_moe_matrix & matrix);

// Packs segment segment of expert expert (matrix.segments[segment].outputs rows, row_bytes apart) into buffer.
// Safe to call in parallel for distinct expert values.
bool xdna_moe_pack_expert_segment(const xdna_moe_overlay & overlay,
                                  const xdna_moe_matrix &  matrix,
                                  uint32_t                 expert,
                                  uint32_t                 segment,
                                  const void *             rows,
                                  uint64_t                 row_bytes,
                                  uint8_t *                buffer);

struct xdna_moe_chunk {
    uint32_t expert = 0;
    uint32_t rows   = 0;
};

struct xdna_moe_chunk_place {
    uint32_t row_groups  = 0;
    uint32_t objects_x   = 0;
    uint32_t first_row_y = 0;
    uint64_t offset_x    = 0;
};

struct xdna_moe_command {
    xdna_moe_matrix                   matrix;
    uint32_t                          n_chunks = 0;
    std::vector<xdna_moe_chunk>       chunks;
    std::vector<xdna_moe_chunk_place> places;
    uint32_t                          total_rows     = 0;
    uint64_t                          bytes_in       = 0;  // [0, bytes_in) written by the host
    uint64_t                          offset_y       = 0;  // page-aligned start of Y, after a guard page
    uint64_t                          stream_bytes_y = 0;  // bytes emitted by one stream across all chunks
    uint64_t                          bytes_y        = 0;  // bytes emitted across all streams
    uint64_t                          bytes_io       = 0;  // total bytes of buffer 0
};

bool xdna_moe_command_shape(const xdna_moe_overlay & overlay,
                            const xdna_moe_matrix &  matrix,
                            const xdna_moe_chunk *   chunks,
                            uint32_t                 in_chunks,
                            xdna_moe_command &       command,
                            std::string &            error);

// Builds the instruction stream for command (buffer 0: host I/O, buffer 1: expert weights), keeping two chunks queued
// per input channel in a 3-slot ring of shim DMA descriptors while draining Y with one linear transfer per stream.
bool xdna_moe_plan(const xdna_moe_overlay & overlay,
                   const xdna_moe_command & command,
                   std::vector<uint32_t> &  instructions,
                   std::string &            error);

// Writes object 0 (the 16 int32 parameters and the table of chunks) into both core halves at the start of buffer.
void xdna_moe_write_parameters(const xdna_moe_overlay & overlay, const xdna_moe_command & command, uint8_t * buffer);

// Pre-encodes one row of matrix.k floats (padded with zeros to padded_k) into xdna_moe_row_encoded_bytes(matrix) bytes
// of bfp16ebs8, so a row shared by several routed experts is encoded only once; with norm_weights, normalises every
// value k as (row[k] * norm_scale) * norm_weights[k] on the way.
uint64_t xdna_moe_row_encoded_bytes(const xdna_moe_matrix & matrix);
bool     xdna_moe_encode_row_bfp16(const xdna_moe_matrix & matrix,
                                   const float *           row,
                                   uint8_t *               encoded,
                                   const float *           norm_weights = nullptr,
                                   float                   norm_scale   = 1.0f);

// Writes the X objects of chunk chunk from pre-encoded bfp16 rows or directly from float rows.
void xdna_moe_write_chunk_encoded_x(const xdna_moe_overlay & overlay,
                                    const xdna_moe_command & command,
                                    uint32_t                 chunk,
                                    const uint8_t * const *  encoded_rows,
                                    uint8_t *                buffer);
bool xdna_moe_write_chunk_x(const xdna_moe_overlay & overlay,
                            const xdna_moe_command & command,
                            uint32_t                 chunk,
                            const float * const *    rows,
                            uint8_t *                buffer);

// Encodes the Y emitted by prev_command (e.g. gate + up + SwiGLU) directly into the X objects of next_command (e.g.
// down_exps) for the same chunks, optionally scaling every row r of total_rows by row_scales[r] (nullptr: scale 1).
bool xdna_moe_transcode_y_to_x(const xdna_moe_overlay & overlay,
                               const xdna_moe_command & prev_command,
                               const uint8_t *          prev_buffer,
                               const xdna_moe_command & next_command,
                               uint8_t *                next_buffer,
                               const float *            row_scales = nullptr,
                               xdna_workers *           workers    = nullptr);

struct xdna_moe_row_out {
    float * dst        = nullptr;  // matrix.outputs floats; nullptr skips the row
    float   scale      = 1.0f;
    bool    accumulate = false;    // false: dst[i] = scale * y[i]; true: dst[i] += scale * y[i]
};

// Reads Y of all chunks of command into rows_out (command.total_rows entries, in chunk order). Parallelized across
// the 16 output streams, which own disjoint column ranges of dst and therefore never race even when rows accumulate
// into the same token buffer. With init_src and init_dst, copies init_rows rows of matrix.outputs floats from
// init_src into init_dst inside each stream's column slice before accumulating the chunks.
void xdna_moe_read_y(const xdna_moe_overlay & overlay,
                     const xdna_moe_command & command,
                     const uint8_t *          buffer,
                     const xdna_moe_row_out * rows_out,
                     xdna_workers *           workers     = nullptr,
                     const float *            init_src    = nullptr,
                     float *                  init_dst    = nullptr,
                     uint32_t                 init_rows   = 0,
                     uint64_t                 init_stride = 0);

// Read Y of a single-chunk command into sorted non-overlapping targets, adding target.also when set.
void xdna_moe_read_y_targets(const xdna_moe_overlay & overlay,
                             const xdna_moe_command & command,
                             const uint8_t *          buffer,
                             const xdna_gemm_target * targets,
                             uint32_t                 in_targets,
                             xdna_workers *           workers = nullptr);
