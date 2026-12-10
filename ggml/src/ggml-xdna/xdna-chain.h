#pragma once

// Chained token-generation and linear-attention overlay (xdna2-gemv 9, see overlays/designs/gemv_chain.py and kernels/xdna2-gemv-chain.cc).

#include "xdna-gemm.h"
#include "xdna-gemv.h"
#include "xdna-overlay.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class xdna_workers;

constexpr uint32_t XDNA_CHAIN_PHASES_MAX   = 4;  // phases of a command
constexpr uint32_t XDNA_CHAIN_MATRICES_MAX = 4;  // matrices of weights of a command
constexpr uint32_t XDNA_CHAIN_SEGMENTS_MAX = 2;  // segments of a phase

struct xdna_chain_overlay {
    uint32_t                         columns     = 0;  // of the array
    uint32_t                         rows        = 0;
    uint32_t                         memory_rows = 0;
    std::string                      kernel;
    uint32_t                         object_bytes = 0;  // of an object of a stream
    uint32_t                         core_bytes   = 0;  // of the half of it that a core gets
    uint32_t                         kept_x       = 0;  // bytes of X a core keeps
    uint32_t                         n_segments   = 0;  // segments of a phase
    uint32_t                         n_phases     = 0;  // phases of a command
    uint32_t                         formats      = 0;  // the formats it takes: bit 1 << xdna_gemv_format
    std::vector<xdna_overlay_stream> streams_w;         // host to cores, per stream
    std::vector<xdna_overlay_stream> streams_y;         // cores to host, per stream

    // Reads a manifest. False, with the reason in error, when it cannot be read or is not complete.
    bool load(const std::string & path, std::string & error);

    uint32_t n_streams() const { return uint32_t(streams_w.size()); }

    bool takes(xdna_gemv_format format) const { return (formats & (1u << uint32_t(format))) != 0; }
};

// the version a manifest of an overlay for generating tokens says it is (4: xdna-gemv.h, 5 and 6: this one, of which
// the host takes 6), 0 if none
uint32_t xdna_gemv_manifest_version(const std::string & path);

// a segment of a matrix of weights: its outputs rounded up to the streams times the 32 outputs of a block (zeros in
// W, which add nothing to Y)
struct xdna_chain_segment {
    xdna_gemv_format format     = XDNA_GEMV_FORMAT_BFP16;
    uint32_t         outputs    = 0;  // as given
    uint32_t         padded     = 0;
    uint32_t         first      = 0;  // its first output, counting the given outputs of the segments before it
    uint32_t         blocks     = 0;  // blocks of every stream
    uint64_t         core_block = 0;  // bytes of the pieces of a block for a core
    uint32_t         objects    = 0;  // objects of a stream for the whole segment (half of each for every core)
    uint64_t         offset_w   = 0;  // where its weights start in the part of a stream, in bytes
};

// A matrix of weights as the chained overlay reads it, up to 4 segments of outputs, each in a format: [stream][segment]
// [objects], where the halves of the objects of a core hold the pieces of the blocks of 32 outputs of the segment one
// after the other (version 6; with version 5 every block took whole objects), and only the last object of a segment
// has padding. K is rounded up to a multiple of 512 (zeros), so that every core gets whole tiles: the first half of the
// tiles goes to core 0 and the second to core 1. Stream s makes the outputs s * n / 16 to (s + 1) * n / 16 - 1 of a
// segment of n padded outputs.
struct xdna_chain_matrix {
    uint32_t           k          = 0;  // as given
    uint32_t           padded_k   = 0;
    uint32_t           tiles_core = 0;  // tiles of 256 values of K of a core
    uint32_t           n          = 0;  // the given outputs of all the segments
    uint32_t           n_segments = 0;
    xdna_chain_segment segments[XDNA_GEMV_SEGMENTS_MAX];
    uint64_t           part_w  = 0;  // bytes of W of every stream
    uint64_t           bytes_w = 0;
};

// False, with the reason in error, when the overlay cannot take it: 1 to 4 segments in formats the overlay takes,
// K a multiple of 256 when a segment is in a format of ggml.
bool xdna_chain_matrix_shape(const xdna_chain_overlay & overlay,
                             uint32_t                   k,
                             const xdna_gemv_part *     parts,
                             uint32_t                   in_parts,
                             xdna_chain_matrix &        matrix,
                             std::string &              error);

// Writes the weights of the stream stream for the segment segment into its part of the buffer of the matrix: its
// outputs are stream * (padded outputs / streams) on, of which rows holds the first given (the rest are zeros),
// one after another, xdna_gemv_row_bytes each (floats for bfp16, rounded to the nearest, the blocks of ggml for the
// others). False when a float is not finite. It shares the work between the threads of workers when it is given.
bool xdna_chain_pack_stream(const xdna_chain_overlay & overlay,
                            const xdna_chain_matrix &  matrix,
                            uint32_t                   segment,
                            uint32_t                   stream,
                            const void *               rows,
                            uint32_t                   given,
                            uint8_t *                  buffer,
                            xdna_workers *             workers = nullptr);

// how a phase gets its X
enum xdna_chain_prologue : uint32_t {
    XDNA_CHAIN_PROLOGUE_BFP16 = 0,  // from the host, in bfp16, 1 to 8 rows
    XDNA_CHAIN_PROLOGUE_FLOATS =
        1,  // in 32-bit floats, 1 row: from the host or the Y of a phase before; the cores round it to bfp16
    XDNA_CHAIN_PROLOGUE_NORM =
        2,  // the RMS norm of h (1 row, from the host or the Y of a phase before) by its weights (from the host)
};

// what a phase does with its sums (core 0, row 0) before they go to Y
enum xdna_chain_epilogue : uint32_t {
    XDNA_CHAIN_EPILOGUE_NONE     = 0,
    XDNA_CHAIN_EPILOGUE_RESIDUAL = 1,  // Y + r, r a residual from the host; the result is kept as h
    XDNA_CHAIN_EPILOGUE_ADD_H =
        2,  // Y + h, h kept by a phase before with k_residual (its outputs are those of this phase)
    XDNA_CHAIN_EPILOGUE_SWIGLU =
        3,  // two segments of the same outputs: the first (the gate) stays, the second becomes silu(gate) * up
};

// Single-token Gated Delta Net recurrence dimension (128 values per head, state streamed in 15 9-row objects per head).
const uint32_t XDNA_CHAIN_RECURRENCE_DIM = 128;

// Full single-token linear-attention phase constants (16 key heads, 32 value heads, 8192 4-tap convolution channels).
const uint32_t XDNA_CHAIN_LINEAR_HEADS    = 32;
const uint32_t XDNA_CHAIN_LINEAR_KEYS     = 16;
const uint32_t XDNA_CHAIN_LINEAR_CHANNELS = 8192;
const uint32_t XDNA_CHAIN_LINEAR_TAPS     = 4;

struct xdna_chain_recurrence {
    uint32_t heads        = 0;  // 0: the phase runs a matrix; otherwise a multiple of the cores (32)
    uint32_t state        = 0;  // the buffer of the states among those of the command after its matrices
    uint64_t state_offset = 0;  // where head 0 starts in it (bytes, a multiple of 4)
    uint32_t linear       = 0;  // version 9: 1 for a whole layer of linear attention (heads 32, see above)
};

// one phase of a command, as it is asked for
struct xdna_chain_phase {
    xdna_chain_prologue   prologue     = XDNA_CHAIN_PROLOGUE_FLOATS;
    uint32_t              rows         = 1;   // 1 to 8 with bfp16, 1 otherwise
    int32_t               from_phase   = -1;  // k_floats and k_norm: X (h for k_norm) is row 0 of the Y of the segment
    uint32_t              from_segment = 0;   // from_segment of that phase before; -1: from the host
    int32_t               same_x_as = -1;  // from the host: the X of that phase before again (same prologue, K, rows)
    xdna_chain_epilogue   epilogue  = XDNA_CHAIN_EPILOGUE_NONE;
    float                 eps       = 0;   // k_norm
    uint32_t              matrix    = 0;   // the matrix of the command it runs (buffer 1 + matrix)
    uint32_t              first_segment = 0;  // and its segments: 1 or 2 (those of the overlay), one after the other
    uint32_t              n_segments    = 1;
    xdna_chain_recurrence recurrence;         // version 8: the recurrence instead of a matrix (heads not 0); X from the
        // host, and the prologue, the epilogue, the matrix and its segments unused
};

// where a phase puts things, in the buffer of the host (bytes from its start)
struct xdna_chain_place {
    uint32_t k         = 0;  // the K of its matrix, as given and padded
    uint32_t padded_k  = 0;
    uint32_t objects_x = 0;  // objects of its X (or of h) in its prologue
    uint32_t objects_prologue =
        0;                   // all the objects of its prologue: the residual, X (or h) and the weights of the norm
    uint64_t offset_x                          = 0;   // its X from the host (that of same_x_as with it)
    uint64_t offset_residual                   = 0;   // its residuals: one object per stream
    uint64_t offset_norm                       = 0;   // the weights of its norm
    uint32_t blocks[XDNA_CHAIN_SEGMENTS_MAX]   = {};  // blocks of every stream of its segments
    uint64_t offset_y[XDNA_CHAIN_SEGMENTS_MAX] = {};  // where the Y of its segments start: [stream][block][row][32
                                                      // outputs] each (with one row, the outputs in their order)
    uint64_t bytes_y                           = 0;
};

// A command of the chained overlay: its phases, the matrices they run and the layout of the buffer of the host, which
// is the parameters (an object), then for every phase its residuals, its X from the host and the weights of its
// norm, and from offset_y (on a page of its own) the Y of the phases one after the other, with room after them for
// what a phase that reads a Y may read past its end.
struct xdna_chain_command {
    uint32_t          n_phases = 0;
    xdna_chain_phase  phases[XDNA_CHAIN_PHASES_MAX];
    xdna_chain_place  places[XDNA_CHAIN_PHASES_MAX];
    uint32_t          n_matrices = 0;
    xdna_chain_matrix matrices[XDNA_CHAIN_MATRICES_MAX];
    uint32_t          states   = 0;  // buffers of states (version 8), after the matrices: buffers 1 + n_matrices on
    uint64_t          bytes_in = 0;  // what the host writes: [0, bytes_in)
    uint64_t          offset_y = 0;
    uint64_t          bytes_io = 0;  // the whole buffer
};

// Checks the phases against the overlay, the matrices and the buffers of states and lays the buffer of the host out.
// False, with the reason in error, when the overlay cannot run them. The buffers of a command are 5 at most: the one of
// the host, the matrices and the buffers of states.
bool xdna_chain_command_shape(const xdna_chain_overlay & overlay,
                              const xdna_chain_phase *   phases,
                              uint32_t                   in_phases,
                              const xdna_chain_matrix *  matrices,
                              uint32_t                   in_matrices,
                              xdna_chain_command &       command,
                              std::string &              error,
                              uint32_t                   states = 0);

// a key that tells two commands with the same instruction stream apart from the rest
std::vector<uint32_t> xdna_chain_key(const xdna_chain_command & command);

// The instruction stream of a command. With early, a phase that waits for the Y of the phases before it has the
// buffer descriptors of its transfers written before the wait, while the array works, when the shim tiles have them
// free (16 per tile, which two consecutive phases of a feed-forward block share); without it, every descriptor is
// written right before it is queued, as mlir-aie does. With fills_first the transfers that feed the cores of a phase
// are queued before those that drain its Y; without it the drains go first, as before.
bool xdna_chain_plan(const xdna_chain_overlay & overlay,
                     const xdna_chain_command & command,
                     std::vector<uint32_t> &    instructions,
                     std::string &              error,
                     bool                       early       = true,
                     bool                       fills_first = true);

// Writes the parameters of the command at the start of the buffer of the host.
void xdna_chain_write_parameters(const xdna_chain_overlay & overlay,
                                 const xdna_chain_command & command,
                                 uint8_t *                  buffer);

// Writes the X from the host of the phase phase: its rows of K floats (as given), stride floats apart, rounded to
// bfp16 to the nearest with bfp16 or as floats with k_floats. False when a value is not finite.
bool xdna_chain_write_x(const xdna_chain_overlay & overlay,
                        const xdna_chain_command & command,
                        uint32_t                   phase,
                        const float *              x,
                        size_t                     stride,
                        uint8_t *                  buffer);

// Writes the residual of the phase phase (k_residual): one value per output of its first segment, as given.
void xdna_chain_write_residual(const xdna_chain_overlay & overlay,
                               const xdna_chain_command & command,
                               uint32_t                   phase,
                               const float *              residual,
                               uint8_t *                  buffer);

// Writes the weights of the norm of the phase phase (k_norm): K values, as given.
void xdna_chain_write_norm(const xdna_chain_overlay & overlay,
                           const xdna_chain_command & command,
                           uint32_t                   phase,
                           const float *              weights,
                           uint8_t *                  buffer);

// The inputs of a phase of the recurrence, in the floats of ggml: q and k of heads_qk heads (head j of the values takes
// those of head j % heads_qk, as ggml_gated_delta_net does), v of every head, and for every head the decay of its gate
// (e^g, which the host computes: the cores have no scalar floating point) and its beta. The strides are in floats,
// from one head to the next.
struct xdna_chain_recurrence_io {
    const float * q        = nullptr;
    size_t        stride_q = XDNA_CHAIN_RECURRENCE_DIM;
    const float * k        = nullptr;
    size_t        stride_k = XDNA_CHAIN_RECURRENCE_DIM;
    uint32_t      heads_qk = 0;
    const float * v        = nullptr;
    size_t        stride_v = XDNA_CHAIN_RECURRENCE_DIM;
    const float * decay    = nullptr;
    const float * beta     = nullptr;
};

// Writes the inputs of the phase of the recurrence phase. False when a value is not finite.
bool xdna_chain_write_recurrence(const xdna_chain_overlay &       overlay,
                                 const xdna_chain_command &       command,
                                 uint32_t                         phase,
                                 const xdna_chain_recurrence_io & io,
                                 uint8_t *                        buffer);

// Host inputs for a single-token full linear-attention phase (4 rows of 8192 convolution taps, per-head z/decay/beta, L2 and gated-norm epsilons).
struct xdna_chain_linear_io {
    const float * input     = nullptr;
    size_t        stride    = 0;
    const float * z         = nullptr;
    const float * decay     = nullptr;
    const float * beta      = nullptr;
    float         eps_l2    = 0;
    float         eps_gated = 0;
};

// Writes what the phase phase of a layer of linear attention takes from the host. False when a value is not finite.
bool xdna_chain_write_linear(const xdna_chain_overlay &   overlay,
                             const xdna_chain_command &   command,
                             uint32_t                     phase,
                             const xdna_chain_linear_io & io,
                             uint8_t *                    buffer);

// The matrix of the fixed object of a layer of linear attention: one object per stream.
void xdna_chain_linear_matrix(const xdna_chain_overlay & overlay, xdna_chain_matrix & matrix);

// Writes it: the weights of the convolution ([channel][4] floats, as ggml keeps ssm_conv1d) and of the gated norm (128
// floats, ssm_norm), in bf16 as the cores take them, into buffer (bytes_w of xdna_chain_linear_matrix). False when a
// value is not finite.
bool xdna_chain_pack_linear(const xdna_chain_overlay & overlay,
                            const float *              conv,
                            const float *              norm,
                            uint8_t *                  buffer);

// Reads the outputs of the phase of the recurrence phase into outputs, [head][128], each times scale (ggml takes
// 1 / sqrt(128)).
void xdna_chain_read_recurrence(const xdna_chain_command & command,
                                uint32_t                   phase,
                                const uint8_t *            buffer,
                                float *                    outputs,
                                float                      scale);

// Reads the rows of the Y of the phase phase (as many as it has) into in_targets targets (see xdna_gemm_target,
// sorted by their first output and not overlapping), the outputs counted as in its matrix: the first output of a
// segment is its first. An output that no target takes is not read.
void xdna_chain_read_y(const xdna_chain_overlay & overlay,
                       const xdna_chain_command & command,
                       uint32_t                   phase,
                       const uint8_t *            buffer,
                       const xdna_gemm_target *   targets,
                       uint32_t                   in_targets);

// What xdna_chain_read_y may read of the Y of a segment: records records of bytes, stride bytes apart, from offset
// in the buffer of the host (with version 7, one piece: the blocks up to the last given output, all their rows; with
// version 6 it was 32 bytes of every 256 with one row). Those are the lines that have to leave the cache of the
// processor before it reads them.
struct xdna_chain_read {
    uint64_t offset  = 0;
    uint64_t records = 0;
    uint64_t stride  = 0;
    uint64_t bytes   = 0;
};

// The reads of the phase phase, one per segment, into reads (XDNA_CHAIN_SEGMENTS_MAX of them at most). Returns how
// many.
uint32_t xdna_chain_reads(const xdna_chain_command & command, uint32_t phase, xdna_chain_read * reads);
