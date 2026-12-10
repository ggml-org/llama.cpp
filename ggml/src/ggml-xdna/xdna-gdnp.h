#pragma once

// Host packing and unpacking for chunked Gated Delta Net recurrence on the prompt overlay (16-token chunks in groups of 128 tokens).

#include "xdna-bfp16.h"

#include <cstddef>
#include <cstdint>
#include <functional>

class xdna_workers;

// Parameters for packing K, Q (with L2 norms), and V^T directly into gdn_b while reading strip-layout C.
struct xdna_gdn_prepack {
    uint8_t * b            = nullptr;
    uint64_t  part_bytes_b = 0;
    uint32_t  parts        = 0;
    uint32_t  tokens       = 0;
    uint32_t  key_heads    = 0;
    uint32_t  value_heads  = 0;
    float     scale        = 1.0f;
    bool      has_l2       = false;
    float     l2_eps       = 0.0f;
    float     norm_scale   = 1.0f;
};

// Input slice of ssm_out receiving the gated norm of recurrence outputs directly inside xdna_gdn_unpack.
struct xdna_gdn_gated_piece {
    uint32_t  first_head = 0;
    uint32_t  heads      = 0;
    uint32_t  padded_m   = 0;
    uint8_t * buffer_a   = nullptr;
};

struct xdna_gdn_gated {
    const float *                z        = nullptr;
    size_t                       stride_z = 0;
    const float *                weights  = nullptr;
    float                        eps      = 0.0f;
    bool                         sigmoid  = false;
    bool                         steps3   = true;
    xdna_rounding                rounding = XDNA_ROUNDING_NEAREST;
    const xdna_gdn_gated_piece * pieces   = nullptr;
    uint32_t                     n_pieces = 0;
};

struct xdna_gdn_io {
    const float * q              = nullptr;
    size_t        q_head         = 0;  // floats from one head of keys to the next, and from one token to the next
    size_t        q_token        = 0;
    const float * k              = nullptr;
    size_t        k_head         = 0;
    size_t        k_token        = 0;
    const float * v              = nullptr;
    size_t        v_head         = 0;
    size_t        v_token        = 0;
    const float * g              = nullptr;  // contiguous: [tokens][value heads]
    const float * beta           = nullptr;
    const float * state_in       = nullptr;  // contiguous
    float *       state_out      = nullptr;  // contiguous; it may be state_in
    float *       out            = nullptr;  // contiguous
    uint32_t      tokens         = 0;        // any number; the command takes them in groups of 128
    uint32_t      key_heads      = 0;        // even
    uint32_t      value_heads    = 0;        // 1 to 4 times the heads of keys
    float         scale          = 1.0f;
    // Optional precomputed L2 RMS norm scales [key_head][token] and scale factor applied to q and k during packing.
    const float * q_norms        = nullptr;
    const float * k_norms        = nullptr;
    float         norm_scale     = 1.0f;
    bool          l2_in_pack     = false;  // compute L2 RMS scales per 16-token chunk while packing
    float         l2_eps         = 0.0f;
    bool          prepacked_kqv  = false;  // K, Q, and V^T already packed into B by xdna_gdn_pack_conv_head_chunk
    const xdna_gdn_gated * gated = nullptr;
};

// rounds of 2 heads of keys and groups of 8 chunks of all the commands for io; false when the overlay cannot take it
bool xdna_gdn_shape(const xdna_gdn_io & io, uint32_t & rounds, uint32_t & groups);

// flush(first, bytes) takes a range of a buffer of the driver out of the cache of the processor (xdna_flush_cache):
// every task of the threads flushes what it wrote, or what it is about to read, so that no call to the driver flushes
// the buffers whole on one thread.
using xdna_gdn_flush = std::function<void(const void *, uint64_t)>;

// Pack one 16-token chunk of channel_head from contiguous [real_tokens][128] float rows into prepack.b, zeroing trailing empty chunks when zero_tail is true.
void xdna_gdn_pack_conv_head_chunk(const xdna_gdn_prepack & prepack,
                                   uint32_t                 channel_head,
                                   uint32_t                 chunk,
                                   const float *            rows,
                                   bool                     zero_tail);

// writes the bands (buffer A, the states of every round) and the chunks (buffer B) of the command for the rounds
// first_round to first_round + rounds - 1, and flushes them; the objects of work of the bands are left as they are
void xdna_gdn_pack(const xdna_gdn_io &    io,
                   uint32_t               first_round,
                   uint32_t               rounds,
                   uint8_t *              a,
                   uint8_t *              b,
                   xdna_workers *         workers,
                   const xdna_gdn_flush & flush = nullptr);

// writes the outputs (or packs their gated norm into io.gated) and the final states of those rounds from the buffer C
// of their command, flushing every piece before reading it; false only when io.gated has a non-finite value
bool xdna_gdn_unpack(const xdna_gdn_io &    io,
                     uint32_t               first_round,
                     uint32_t               rounds,
                     const uint8_t *        c,
                     xdna_workers *         workers,
                     const xdna_gdn_flush & flush = nullptr);
