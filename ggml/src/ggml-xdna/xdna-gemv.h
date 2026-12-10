#pragma once

// Token-generation GEMV overlay (xdna2-gemv 4) and shared weight piece encoders (bfp16, Q4_K, Q5_K, Q6_K, Q8_0, Q5_1) used by chained GEMV and MoE overlays.

#include "xdna-bfp16.h"
#include "xdna-gemm.h"
#include "xdna-overlay.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class xdna_workers;

constexpr uint32_t XDNA_GEMV_ROWS_MAX     = 8;  // rows of X a command takes, and rows of every object of sums
constexpr uint32_t XDNA_GEMV_SEGMENTS_MAX = 4;  // segments a shape can have

// what the weights of a segment are; the number is what the cores get
enum xdna_gemv_format : uint32_t {
    XDNA_GEMV_FORMAT_BFP16 = 0,  // bfp16ebs8, converted from floats by the host
    XDNA_GEMV_FORMAT_Q4_K  = 1,  // the blocks of ggml, laid out for the cores (see the kernel)
    XDNA_GEMV_FORMAT_Q5_K  = 2,
    XDNA_GEMV_FORMAT_Q6_K  = 3,
    XDNA_GEMV_FORMAT_Q8_0  = 4,
    XDNA_GEMV_FORMAT_Q5_1  = 5,
};

constexpr uint32_t XDNA_GEMV_FORMATS = 6;

// bytes of a block of ggml (256 values) of the formats the cores decode, and 0 for bfp16
uint32_t xdna_gemv_block_bytes(xdna_gemv_format format);

// bytes of a piece (8 outputs by 256 values of K) of every format, or of subs 32-value sub-blocks (2, 4, 6 or 8) in
// Q8_0 and Q5_1
uint32_t xdna_gemv_piece_bytes(xdna_gemv_format format);
uint32_t xdna_gemv_sub_piece_bytes(xdna_gemv_format format, uint32_t subs);

// the name of a format in a manifest and in the tools: bfp16, q4k, q5k, q6k, q8_0; false when name is none of them
const char * xdna_gemv_format_name(xdna_gemv_format format);
bool         xdna_gemv_format_from_name(const std::string & name, xdna_gemv_format & format);

struct xdna_gemv_overlay {
    uint32_t                         columns     = 0;  // of the array
    uint32_t                         rows        = 0;
    uint32_t                         memory_rows = 0;
    std::string                      kernel;
    uint32_t                         object_bytes = 0;  // of an object of weights of a stream
    uint32_t                         outputs      = 0;  // outputs of a block of a stream
    uint32_t                         tile_k       = 0;  // values of K of a tile
    uint32_t                         objects_x    = 0;  // objects of X a core can keep, each object_bytes / split
    uint32_t                         split        = 1;  // cores every stream feeds
    uint32_t                         n_segments   = 0;  // segments a command can have
    uint32_t                         formats      = 0;  // the formats it takes: bit 1 << xdna_gemv_format
    std::vector<xdna_overlay_core>   cores;             // per core: split per stream
    std::vector<xdna_overlay_stream> streams_w;         // host to cores, per stream
    std::vector<xdna_overlay_stream> streams_y;         // cores to host, per stream

    // Reads a manifest. False, with the reason in error, when it cannot be read or is not complete.
    bool load(const std::string & path, std::string & error);

    uint32_t n_streams() const { return uint32_t(streams_w.size()); }

    bool takes(xdna_gemv_format format) const { return (formats & (1u << uint32_t(format))) != 0; }
};

// what a segment of a multiplication is asked to be: its format and outputs
struct xdna_gemv_part {
    xdna_gemv_format format  = XDNA_GEMV_FORMAT_BFP16;
    uint32_t         outputs = 0;
};

// a segment as the array runs it: its outputs rounded up to the streams times the outputs of a block (zeros in W,
// which add nothing to Y)
struct xdna_gemv_segment {
    xdna_gemv_format format      = XDNA_GEMV_FORMAT_BFP16;
    uint32_t         outputs     = 0;  // as given
    uint32_t         padded      = 0;
    uint32_t         first       = 0;  // its first output, counting the given outputs of the segments before it
    uint32_t         blocks      = 0;  // blocks of every stream
    uint32_t         objects     = 0;  // objects of a stream for a block
    uint32_t         first_block = 0;  // blocks of every stream of the segments before it: where its sums start
    uint64_t         offset_w    = 0;  // where its weights start in the part of W of a stream, in bytes
};

// the sizes of one multiplication, as the array runs it: K rounded up to a tile (zeros in X and W)
struct xdna_gemv_shape {
    uint32_t          rows       = 0;  // of X
    uint32_t          k          = 0;  // as given
    uint32_t          n          = 0;  // the given outputs of all the segments
    uint32_t          padded_k   = 0;
    uint32_t          tiles_k    = 0;  // tiles of K
    uint32_t          group_x    = 0;  // bytes of a group of 8 values of K of X: its rows, padded to a multiple of 4
    uint32_t          objects_x  = 0;  // objects of X of a core, at the start of every stream (each split times)
    uint32_t          n_segments = 0;
    xdna_gemv_segment segments[XDNA_GEMV_SEGMENTS_MAX];
    uint32_t          blocks_y = 0;  // blocks of sums of every stream
    uint64_t          part_w   = 0;  // bytes of W of every stream
    uint64_t          bytes_x  = 0;  // of the three buffers of the command
    uint64_t          bytes_w  = 0;
    uint64_t          bytes_y  = 0;
};

// False, with the reason in error, when the overlay cannot do it: 1 to 8 rows, X has to fit in a core, 1 to the
// segments of the overlay, and the overlay has to take their formats. With the formats of ggml, K is a multiple of
// 256 (their blocks).
bool xdna_gemv_shape_fn(const xdna_gemv_overlay & overlay,
                        uint32_t                  rows,
                        uint32_t                  k,
                        const xdna_gemv_part *    parts,
                        uint32_t                  in_parts,
                        xdna_gemv_shape &         shape,
                        std::string &             error);

// The same with one segment.
bool xdna_gemv_shape_fn(const xdna_gemv_overlay & overlay,
                        uint32_t                  rows,
                        uint32_t                  k,
                        uint32_t                  n,
                        xdna_gemv_format          format,
                        xdna_gemv_shape &         shape,
                        std::string &             error);

// The instruction stream of the multiplication of shape.
bool xdna_gemv_plan(const xdna_gemv_overlay & overlay,
                    const xdna_gemv_shape &   shape,
                    std::vector<uint32_t> &   instructions,
                    std::string &             error);

// the outputs every stream makes of the segment segment of shape
inline uint32_t xdna_gemv_outputs_per_stream(const xdna_gemv_overlay & overlay,
                                             const xdna_gemv_shape &   shape,
                                             uint32_t                  segment) {
    return overlay.n_streams() == 0 ? 0 : shape.segments[segment].padded / overlay.n_streams();
}

// bytes of a row of shape.k values in format as the host gives it: floats for bfp16, blocks of ggml otherwise
uint64_t xdna_gemv_row_bytes(const xdna_gemv_shape & shape, xdna_gemv_format format);

// Writes one piece (xdna_gemv_piece_bytes(format) bytes, see the kernel): the 8 outputs from row on by the tile
// tile of K (256 values) of given rows of k values in format, row_bytes apart (floats for bfp16, rounded to the
// nearest, the blocks of ggml otherwise, k a multiple of 256). Rows from given on, and values from k on, are zeros.
// False when a float is not finite. The chained overlay (xdna-chain.h) takes the same pieces.
bool xdna_gemv_piece(xdna_gemv_format format,
                     const void *     rows,
                     uint32_t         given,
                     uint32_t         k,
                     uint64_t         row_bytes,
                     uint32_t         row,
                     uint32_t         tile,
                     uint8_t *        piece);
bool xdna_gemv_sub_piece(xdna_gemv_format format,
                         const void *     rows,
                         uint32_t         given,
                         uint32_t         k,
                         uint64_t         row_bytes,
                         uint32_t         row,
                         uint32_t         first_k,
                         uint32_t         subs,
                         uint8_t *        piece);

// Writes the weights of the stream stream for the segment segment into its part of the buffer of W: its outputs
// are stream * xdna_gemv_outputs_per_stream on, of which rows holds the first given (the rest, past the last output
// of the segment, are zeros), one after another, xdna_gemv_row_bytes each: floats for bfp16, rounded to the nearest,
// the blocks of ggml for the others. False when a float is not finite. It shares the work between the threads of
// workers when it is given.
bool xdna_gemv_pack_stream(const xdna_gemv_overlay & overlay,
                           const xdna_gemv_shape &   shape,
                           uint32_t                  segment,
                           uint32_t                  stream,
                           const void *              rows,
                           uint32_t                  given,
                           uint8_t *                 buffer,
                           xdna_workers *            workers = nullptr);

// Writes the whole W of a shape of one segment, its shape.n rows one after another in its format.
bool xdna_gemv_pack_w(const xdna_gemv_overlay & overlay,
                      const xdna_gemv_shape &   shape,
                      const void *              rows,
                      uint8_t *                 buffer,
                      xdna_workers *            workers = nullptr);

// Writes X, shape.rows rows of shape.k floats, stride floats apart, into the buffer of X, every object of a core
// as many times as a stream feeds cores. False when a value is not finite.
bool xdna_gemv_pack_x(const xdna_gemv_overlay & overlay,
                      const xdna_gemv_shape &   shape,
                      const float *             x,
                      size_t                    stride,
                      uint8_t *                 buffer);

// Reads Y, shape.rows rows of the given outputs of all the segments (the first output of a segment is its first),
// from the buffer of Y into in_targets targets (see xdna_gemm_target), sorted by their first output and not overlapping.
// An output that no target takes is not read.
void xdna_gemv_unpack_y(const xdna_gemv_overlay & overlay,
                        const xdna_gemv_shape &   shape,
                        const float *             buffer,
                        const xdna_gemm_target *  targets,
                        uint32_t                  in_targets,
                        xdna_workers *            workers = nullptr);
