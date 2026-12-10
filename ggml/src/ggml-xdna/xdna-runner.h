#pragma once

// Execution runner coordinating amdxdna hardware contexts, shared buffers, cached transaction plans, and host workers across the prompt, chained GEMV, and MoE overlays.

#include "xdna-chain.h"
#include "xdna-device.h"
#include "xdna-gdnp.h"
#include "xdna-gemm.h"
#include "xdna-gemv.h"
#include "xdna-moe.h"
#include "xdna-overlay.h"
#include "xdna-workers.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <tuple>

// a matrix of weights as the NPU reads it, kept in a buffer of the NPU
struct xdna_weights {
    xdna_buffer        buffer;
    uint32_t           outputs        = 0;  // rows of the matrix it came from: the N of a multiplication
    uint32_t           inputs         = 0;  // its columns: the K
    uint32_t           padded_outputs = 0;  // the sizes it has in the buffer
    uint32_t           padded_inputs  = 0;
    xdna_prompt_format format         = XDNA_PROMPT_FORMAT_BFP16;
};

// a matrix of weights as the overlay for generating tokens reads it (xdna-gemv.h), kept in a buffer of the NPU: up
// to the segments of the overlay, each in a format
struct xdna_gemv_weights {
    xdna_buffer    buffer;
    uint32_t       outputs    = 0;                     // rows of the matrices it came from: the N of a multiplication
    uint32_t       inputs     = 0;                     // their columns: the K
    uint32_t       n_segments = 0;
    xdna_gemv_part parts_arr[XDNA_GEMV_SEGMENTS_MAX];  // the format and the outputs of every segment
};

struct xdna_gemv_member {
    xdna_gemv_format                                format  = XDNA_GEMV_FORMAT_BFP16;
    uint32_t                                        outputs = 0;
    std::function<bool(uint32_t, uint32_t, void *)> rows_fn;
};

// a matrix of weights as the chained overlay for generating tokens reads it (xdna-chain.h), kept in a buffer of the
// NPU
struct xdna_chain_weights {
    xdna_buffer       buffer;
    xdna_chain_matrix matrix;
};

// all experts of a tensor (or a {gate, up} pair for SwiGLU) as the mixture-of-experts overlay reads
// them (xdna-moe.h), kept in one shared buffer of the NPU
struct xdna_moe_weights {
    xdna_buffer     buffer;
    xdna_moe_matrix matrix;
};

struct xdna_moe_segment_source {
    xdna_gemv_format                                 format        = XDNA_GEMV_FORMAT_BFP16;
    uint32_t                                         outputs       = 0;
    uint64_t                                         row_bytes     = 0;
    bool                                             needs_scratch = true;
    std::function<const void *(uint32_t, uint8_t *)> expert_rows_fn;
};

// what the host gives a phase of a command of the chained overlay and takes from it (see xdna_chain_phase)
struct xdna_chain_io {
    const float *            x      = nullptr;  // X from the host: rows of K floats, stride apart (not with same_x_as)
    size_t                   stride = 0;
    const float *            residual  = nullptr;  // k_residual: a value per output of its segment
    const float *            norm      = nullptr;  // k_norm: the weights of the norm, K values
    const xdna_gemm_target * targets   = nullptr;  // where its Y goes (see xdna_chain_read_y); none: it is not read
    uint32_t                 n_targets = 0;
    // a phase of the recurrence (version 8): its inputs, and where its outputs go ([head][128], times scale; none: they
    // are not read)
    const xdna_chain_recurrence_io * recurrence = nullptr;
    float *                          outputs    = nullptr;
    float                            scale      = 1.0f;
    // version 9: a phase of a whole layer of linear attention: its inputs (its outputs as those of the recurrence, with a
    // scale of 1)
    const xdna_chain_linear_io *     linear     = nullptr;
};

// where the time of one multiplication went, in milliseconds
struct xdna_gemm_times {
    double plan_ms   = 0;  // writing the instruction stream
    double pack_ms   = 0;  // converting A
    double npu_ms    = 0;  // from the submission of the command to its end
    double unpack_ms = 0;  // reading C back
    double flush_ms  = 0;  // of it, taking C out of the cache of the processor before reading it
};

// buffers of C of a runner (and of commands sent without waiting, one per buffer of C)
const uint32_t XDNA_RUNNER_SLOTS_C       = 4;
// buffers of A: 2 for the rows a multiplication converts piece by piece along the inputs, and from
// XDNA_RUNNER_FIRST_READY_A on, 3 for the rows converted ahead by unpack_swiglu_rows (the pieces of ffn_down)
const uint32_t XDNA_RUNNER_SLOTS_A       = 5;
const uint32_t XDNA_RUNNER_FIRST_READY_A = 2;

class xdna_runner {
  public:
    xdna_runner() = default;
    ~xdna_runner();
    xdna_runner(const xdna_runner &)             = delete;
    xdna_runner & operator=(const xdna_runner &) = delete;

    // Opens the NPU and creates a context with the overlay (the main.pdi of its build), described by its manifest.
    // With gemv_overlay_path and gemv_manifest_path, the overlay for generating tokens gets a context of its own sharing
    // the device and heap (avoiding cross-unit timeouts after K-quant commands); with moe_overlay_path and
    // moe_manifest_path, the mixture-of-experts overlay gets a third context sharing the device and heap.
    // The overlay for generating tokens is the one of xdna-gemv.h or the chained one of xdna-chain.h, as its manifest
    // says (versions 4 and 5).
    bool open_dev(const std::string & device_path,
                  const std::string & overlay_path,
                  const std::string & manifest_path,
                  std::string &       error,
                  const std::string & gemv_overlay_path  = std::string(),
                  const std::string & gemv_manifest_path = std::string(),
                  const std::string & moe_overlay_path   = std::string(),
                  const std::string & moe_manifest_path  = std::string());
    void close_dev();

    const xdna_overlay & get_overlay() const { return overlay; }

    // whether the overlay for generating tokens is there, and its description
    bool has_gemv() const { return gemv_ready; }

    const xdna_gemv_overlay & get_gemv_overlay() const { return gemv_overlay; }

    // the same for the chained one
    bool has_chain() const { return chain_ready; }

    const xdna_chain_overlay & get_chain_overlay() const { return chain_overlay; }

    // and for the mixture-of-experts overlay
    bool has_moe() const { return moe_ready; }

    const xdna_moe_overlay & get_moe_overlay() const { return moe_overlay; }

    // Threads that share the conversions of the host, counting the one that calls; 1 if it is never set. They are
    // there for whoever uses the runner too, between its calls.
    void set_threads(uint32_t threads) { workers.set_threads(threads); }

    xdna_workers & get_workers() { return workers; }

    // For finding faults. With on, every multiplication first fills the buffer of C with bytes 0xff, which no sum of
    // finite values gives, so the words that still hold them afterwards are the ones the NPU did not write. It costs
    // a pass over C. With flush false the bytes stay in the cache of the processor, modified, as the zeros of a new
    // buffer did: the words that come back as 0xff are then also the ones the cache wrote over the results.
    void set_fill_c(bool on, bool flush = true) {
        fill_c       = on;
        flush_fill_c = flush;
    }

    // Disable initial cache flush on newly allocated buffers.
    void set_flush_new_buffers(bool on) { flush_new = on; }

    // For comparing: with on false, the other threads of OpenMP are not put to sleep while the NPU works (see
    // xdna_workers::while_parked).
    void set_park(bool on) { park = on; }

    // For comparing: with on false, the commands of the chained overlay write every buffer descriptor right before it is
    // queued, not before the wait for the phase before (see xdna_chain_plan). Before the first command.
    void set_early_descriptors(bool on) { early = on; }

    // For comparing: with on false, a command of the chained overlay flushes the cache with the SYNC_BO of the driver,
    // what the host wrote before it and the whole Y it reads after it, not with xdna_flush_cache on the lines the host
    // wrote and those it reads (see run_chain).
    void set_user_flush(bool on) { user_flush = on; }

    // For comparing: with on false, a phase of the chained overlay queues the drains of its Y before the transfers that
    // feed its cores, as before (see xdna_chain_plan). Before the first command.
    void set_fills_first(bool on) { fills_first = on; }

    // A buffer of the driver of at least bytes (whole pages) that the host and the NPU share, for data that lives as
    // long as its user wants: the recurrent states of a model. It leaves the cache of the processor before it is given
    // (see ensure). It is freed with free_shared, before the runner is closed.
    bool create_shared(uint64_t bytes, xdna_buffer & buffer, std::string & error);
    void free_shared(xdna_buffer & buffer);

    // how many times a command ran on the other overlay than the command before it since the NPU was
    // opened: every change makes the firmware load the overlay again, some 2.5 ms
    uint64_t get_overlay_switches() const { return switches; }

    // The buffer of C as the NPU left it in the last multiplication, in the order the array writes it, and its size.
    const uint8_t * raw_c(uint64_t & bytes) const;

    // The addresses the NPU used for A and for C in the last multiplication.
    uint64_t dev_addr_a() const { return buffer_a_arr[0].dev_addr; }

    uint64_t dev_addr_c() const { return buffer_c[0].dev_addr; }

    // Converts a matrix of weights, outputs rows of inputs floats (one row for every output), and keeps it in a
    // buffer of the NPU (or reuses loaded.buffer when reuse_buffer is true).
    bool load_weights(const float *  weights,
                      uint32_t       outputs,
                      uint32_t       inputs,
                      xdna_rounding  rounding,
                      xdna_weights & loaded,
                      std::string &  error,
                      bool           reuse_buffer = false);
    bool load_weights_rows(const xdna_gemm_row_reader & read_row,
                           uint32_t                     outputs,
                           uint32_t                     inputs,
                           xdna_rounding                rounding,
                           xdna_weights &               loaded,
                           std::string &                error,
                           bool                         reuse_buffer = false);
    bool load_weights_compressed(xdna_prompt_format               format,
                                 const xdna_gemm_row_ptr_reader & row_ptr,
                                 uint32_t                         outputs,
                                 uint32_t                         inputs,
                                 xdna_weights &                   loaded,
                                 std::string &                    error,
                                 bool                             reuse_buffer = false);
    void free_weights(xdna_weights & loaded);

    // c[m][n] = sum over k of a[m][k] * weights[n][k]: a is m rows of as many floats as the weights have
    // inputs, and c gets m rows of as many floats as they have outputs.
    //
    // A command that does not end is not sent again, and neither is any other: the NPU may be unusable after it.
    bool multiply(const float *        a,
                  uint32_t             m,
                  const xdna_weights & weights,
                  xdna_rounding        rounding,
                  float *              c,
                  xdna_gemm_times &    times,
                  std::string &        error);

    // The same, with the outputs into in_targets targets (see xdna_gemm_target), counted from the first output of the
    // weights.
    bool multiply(const float *            a,
                  uint32_t                 m,
                  const xdna_weights &     weights,
                  xdna_rounding            rounding,
                  const xdna_gemm_target * targets,
                  uint32_t                 in_targets,
                  xdna_gemm_times &        times,
                  std::string &            error);

    // The same in two steps, so that rows multiplied by several pieces of weights are converted once. pack_rows
    // converts m rows of k floats, stride floats apart (a range of the columns of a wider matrix when stride is
    // larger than k), into the buffer of A slot_a (XDNA_RUNNER_SLOTS_A); multiply_packed multiplies the rows of a slot by
    // weights, of k inputs, into the targets, adding to what they hold with add (the pieces of a matrix along its
    // inputs after the first). Both add their times to times. With norm, the rows are normalised as they are
    // converted (see xdna_row_norm: its scales for the m rows, its weights for the k columns).
    bool pack_rows(const float *         a,
                   uint32_t              m,
                   uint32_t              k,
                   size_t                stride,
                   xdna_rounding         rounding,
                   xdna_gemm_times &     times,
                   std::string &         error,
                   uint32_t              slot_a = 0,
                   const xdna_row_norm * norm   = nullptr);
    // slot_c says which of the buffers of C the NPU writes (XDNA_RUNNER_SLOTS_C); with unpack false, C stays there for
    // unpack_swiglu and the targets are not written.
    bool multiply_packed(const xdna_weights &     weights,
                         const xdna_gemm_target * targets,
                         uint32_t                 in_targets,
                         bool                     add,
                         xdna_gemm_times &        times,
                         std::string &            error,
                         uint32_t                 slot_c = 0,
                         bool                     unpack = true,
                         uint32_t                 slot_a = 0);

    // The same without waiting, so that the host converts and reads while the NPU works: submit_packed sends the
    // multiplication of the rows of the slot slot_a by weights, which writes the buffer of C slot_c, and returns at
    // once; finish_packed waits for it and reads its C into the targets (adding with add), or keeps it in its slot for
    // unpack_swiglu with unpack false. One at a time per buffer of C, finished in the order they were sent (the driver
    // keeps 4 per context); the slots of A and C of one cannot be used for anything else until it is finished.
    struct xdna_pending {
        bool            valid   = false;
        uint64_t        seq     = 0;
        uint32_t        slot_c  = 0;
        uint64_t        bytes_c = 0;
        xdna_gemm_shape shape;
    };

    bool      submit_packed(const xdna_weights & weights,
                            uint32_t             slot_a,
                            uint32_t             slot_c,
                            xdna_pending &       pending,
                            xdna_gemm_times &    times,
                            std::string &        error);
    bool      finish_packed(xdna_pending &           pending,
                            const xdna_gemm_target * targets,
                            uint32_t                 in_targets,
                            bool                     add,
                            xdna_gemm_times &        times,
                            std::string &            error,
                            bool                     unpack = true);
    // Reads the C left in the slots gate and up by two multiplications of the same shape (the gate and the up of a
    // feed-forward layer) and writes silu(gate) * up into target, as the SwiGLU of ggml (see xdna_gemm_unpack_swiglu,
    // with row_first and row_length for a part of the rows of the SwiGLU).
    bool      unpack_swiglu(uint32_t                 gate,
                            uint32_t                 up,
                            const xdna_gemm_target & target,
                            xdna_gemm_times &        times,
                            std::string &            error,
                            uint64_t                 row_first  = 0,
                            uint64_t                 row_length = 0);
    // the rows of a multiplication converted ahead into the buffer of A slot_a: prepare_rows_a makes it
    // ready for m rows of k inputs (nothing in it is usable then), unpack_swiglu_rows writes its parts, and ready_rows_a
    // makes it usable by submit_packed (out of the cache of the processor)
    bool      prepare_rows_a(uint32_t slot_a, uint32_t m, uint32_t k, std::string & error);
    bool      ready_rows_a(uint32_t slot_a, xdna_gemm_times & times, std::string & error);
    // when the worker tasks already flushed every written tile of a prepared slot of A, flushes only the trailing page
    // and marks the slot usable
    bool      mark_flushed_rows_a(uint32_t slot_a, xdna_gemm_times & times, std::string & error);
    uint8_t * prepared_buffer_a(uint32_t slot_a, uint32_t & padded_m);
    // unpack_swiglu with the SwiGLU converted straight into the rows of the multiplication that reads it
    // (xdna_gemm_pack_swiglu) instead of written as floats: its pieces along the inputs, piece i from column firsts[i] of
    // the SwiGLU into the buffer of A slots_a[i], made ready by prepare_rows_a; swiglu_rows_fit says whether a C of
    // outputs columns from row_first can go so into pieces of counts inputs
    bool      unpack_swiglu_rows(uint32_t          gate,
                                 uint32_t          up,
                                 const uint32_t *  slots_a,
                                 const uint64_t *  firsts,
                                 uint32_t          pieces,
                                 xdna_rounding     rounding,
                                 xdna_gemm_times & times,
                                 std::string &     error,
                                 uint64_t          row_first,
                                 uint64_t          row_length);
    bool      swiglu_rows_fit(uint32_t         m,
                              uint64_t         row_first,
                              uint64_t         outputs,
                              const uint64_t * firsts,
                              const uint32_t * counts,
                              uint32_t         pieces) const;
    // the gated norm of Qwen3.5 converted ahead into the buffer of A slot_a as the rows of the
    // multiplication that reads it (xdna_gemm_pack_gated_norm): m rows of the columns first to first + k, from the
    // outputs o of the recurrence, z (z), the weights w of head values and eps; made usable by submit_packed
    bool      pack_gated_norm_rows(uint32_t          slot_a,
                                   uint32_t          m,
                                   uint32_t          k,
                                   uint64_t          first,
                                   const float *     o,
                                   uint64_t          stride_o,
                                   const float *     z,
                                   uint64_t          stride_z,
                                   const float *     w,
                                   uint32_t          head,
                                   float             eps,
                                   xdna_rounding     rounding,
                                   xdna_gemm_times & times,
                                   std::string &     error,
                                   bool              sigmoid = false);

    // the attention of a batch on the overlay of the prompts (see xdna_attn_rows in xdna-gemm.h).
    // pack_attn_q converts the rows of Q of a group, dim values each, into the buffer of A slot_a and makes it usable by
    // submit_packed. load_attn_b converts halves into the weights weights, outputs by inputs, the first valid_inputs
    // of them from data (see xdna_gemm_pack_b_halves), keeping their buffer when it is large enough: no command that reads
    // them can be in flight. pack_attn_p converts P from the scores kept in the buffer of C slot_s (finish_packed with
    // unpack false) into the buffers of A slots_a, made ready by prepare_rows_a for the rows of the scores and the keys of
    // every piece (from firsts[i]), writes the sums of the rows of P into sums and makes those buffers usable.
    bool pack_attn_q(uint32_t               slot_a,
                     const xdna_attn_rows & rows,
                     uint32_t               dim,
                     xdna_rounding          rounding,
                     xdna_gemm_times &      times,
                     std::string &          error);
    bool load_attn_b(const uint16_t *  data,
                     uint64_t          stride_n,
                     uint64_t          stride_k,
                     uint32_t          outputs,
                     uint32_t          inputs,
                     uint32_t          valid_inputs,
                     xdna_rounding     rounding,
                     xdna_weights &    weights,
                     xdna_gemm_times & times,
                     std::string &     error,
                     uint32_t          split_dim = 0);
    bool pack_attn_p(uint32_t                 slot_s,
                     const xdna_attn_scores & scores,
                     const uint32_t *         slots_a,
                     const uint64_t *         firsts,
                     uint32_t                 pieces,
                     float *                  sums,
                     xdna_rounding            rounding,
                     xdna_gemm_times &        times,
                     std::string &            error);

    // The same for the overlay for generating tokens: the weights in its own layout, and 1 to 8 rows of X, stride
    // floats apart, rounded to the nearest. Its instruction streams are kept by size, since generating repeats them.
    bool load_gemv_weights(const float *       weights,
                           uint32_t            outputs,
                           uint32_t            inputs,
                           xdna_gemv_weights & loaded,
                           std::string &       error);
    // The same for the members members, one after another, with inputs columns each (a multiple of 256 when a
    // member is in a format of ggml, whose blocks the cores decode themselves): converted one segment and stream at a
    // time, so that only the rows of one stream are read at once (the output matrix of Qwen3.5 4B would be 2.5 GB of
    // floats whole). False when there are more segments than the overlay takes.
    bool load_gemv_matrix(const std::vector<xdna_gemv_member> & members,
                          uint32_t                              inputs,
                          xdna_gemv_weights &                   loaded,
                          std::string &                         error);
    void free_gemv_weights(xdna_gemv_weights & loaded);
    bool multiply_rows(const float *             x,
                       uint32_t                  rows,
                       size_t                    stride,
                       const xdna_gemv_weights & weights,
                       const xdna_gemm_target *  targets,
                       uint32_t                  in_targets,
                       xdna_gemm_times &         times,
                       std::string &             error);

    // The same for the chained overlay. With apart every member is a segment of its own (4 at most), as a SwiGLU
    // needs its gate and its up; without it, consecutive members of one format are one segment.
    bool load_chain_matrix(const std::vector<xdna_gemv_member> & members,
                           uint32_t                              inputs,
                           bool                                  apart,
                           xdna_chain_weights &                  loaded,
                           std::string &                         error);
    void free_chain_weights(xdna_chain_weights & loaded);
    // version 9: the fixed objects of a phase of a whole layer of linear attention, from the weights of its convolution
    // ([8192][4] floats) and of its gated norm (128 floats), as the matrix of the phase
    bool load_chain_linear(const float * conv, const float * norm, xdna_chain_weights & loaded, std::string & error);
    // 1 to 8 rows of X, stride floats apart, by a matrix: one command, of a phase for every two segments, with X in
    // floats for one row (the cores round it) and in bfp16 rounded to the nearest by the host for more
    bool chain_multiply_rows(const float *              x,
                             uint32_t                   rows,
                             size_t                     stride,
                             const xdna_chain_weights & weights,
                             const xdna_gemm_target *   targets,
                             uint32_t                   in_targets,
                             xdna_gemm_times &          times,
                             std::string &              error);
    // A command of in_phases phases (phases, with what the host gives each and takes from each in io) that run the
    // matrices weights (matrices of them, buffers 1 to 4 of the command) and, version 8, the recurrence on the states
    // of the buffers states (in_states of them, buffers of the driver after the matrices). Its instruction stream is kept
    // by its key. The states are not flushed from the cache of the processor: the caller makes sure that no line of them
    // is modified in it before the command, and that none is in it before the processor reads them after it.
    bool run_chain(const xdna_chain_phase *           phases,
                   const xdna_chain_io *              io,
                   uint32_t                           in_phases,
                   const xdna_chain_weights * const * weights,
                   uint32_t                           matrices,
                   xdna_gemm_times &                  times,
                   std::string &                      error,
                   const xdna_buffer * const *        states    = nullptr,
                   uint32_t                           in_states = 0);

    // the recurrence of a gated delta net over a batch of tokens on the overlay of the prompts, when
    // its manifest says "gdn 1" (see xdna-gdnp.h), which reads the states and writes the outputs and the final states.
    // Its rounds go in up to set_gdn_parts commands (as many as divide them), all in flight at once: the host packs a
    // part while the NPU works on the ones before, and reads a part while the NPU works on the ones after. Every
    // command has the same instruction stream, kept by rounds and groups, and its part of the same three buffers.
    bool can_run_gdn() const { return dev_open && overlay.gdn == 1; }

    bool prepare_gdn_b(uint32_t          tokens,
                       uint32_t          key_heads,
                       uint32_t          value_heads,
                       uint8_t *&        b,
                       uint64_t &        part_bytes_b,
                       uint32_t &        parts,
                       xdna_gemm_times & times,
                       std::string &     error);
    bool run_gdn(const xdna_gdn_io & io, xdna_gemm_times & times, std::string & error);

    // 1 to XDNA_RUNNER_SLOTS_C; 4 when it is never set
    void set_gdn_parts(uint32_t parts) { gdn_parts = parts; }

    // the mixture-of-experts overlay (xdna-moe.h). load_moe_matrix packs all experts once in parallel;
    // run_moe runs in_chunks chunks of 1 to 24 rows (either indexing shared_row_count shared rows via row_indices so each
    // shared row is encoded once, or reading distinct row pointers row_ptrs), either reading Y into rows_out or keeping Y
    // in slot 0 of its I/O buffers when rows_out is nullptr (writing kept_command); run_moe_from_kept encodes that kept Y
    // directly into the X of weights in slot 1 and runs the follow-up expert projection (down_exps).
    bool load_moe_matrix(uint32_t                        experts,
                         uint32_t                        inputs,
                         const xdna_moe_segment_source * sources,
                         uint32_t                        in_sources,
                         bool                            swiglu,
                         xdna_moe_weights &              loaded,
                         std::string &                   error);
    void free_moe_weights(xdna_moe_weights & loaded);
    bool run_moe(const xdna_moe_weights & weights,
                 const xdna_moe_chunk *   chunks,
                 uint32_t                 in_chunks,
                 const float *            shared_rows,
                 size_t                   shared_row_stride,
                 uint32_t                 shared_row_count,
                 const uint32_t *         row_indices,
                 const float * const *    row_ptrs,
                 const xdna_moe_row_out * rows_out,
                 xdna_gemm_times &        times,
                 std::string &            error,
                 xdna_moe_command *       kept_command = nullptr,
                 const xdna_row_norm *    shared_norm  = nullptr,
                 const xdna_gemm_target * targets      = nullptr,
                 uint32_t                 in_targets   = 0,
                 const float *            init_src     = nullptr,
                 float *                  init_dst     = nullptr,
                 uint32_t                 init_rows    = 0,
                 uint64_t                 init_stride  = 0);
    bool run_moe_from_kept(const xdna_moe_command & prev_command,
                           const xdna_moe_weights & weights,
                           const float *            row_scales,
                           const xdna_moe_row_out * rows_out,
                           xdna_gemm_times &        times,
                           std::string &            error,
                           const xdna_gemm_target * targets     = nullptr,
                           uint32_t                 in_targets  = 0,
                           const float *            init_src    = nullptr,
                           float *                  init_dst    = nullptr,
                           uint32_t                 init_rows   = 0,
                           uint64_t                 init_stride = 0);

  private:
    bool submit_moe_command(const xdna_moe_command & in_command,
                            xdna_buffer &            io_buffer,
                            const xdna_moe_weights & weights,
                            xdna_gemm_times &        times,
                            std::string &            error);
    bool flush_moe_y(const xdna_moe_command & in_command,
                     xdna_buffer &            io_buffer,
                     xdna_gemm_times &        times,
                     std::string &            error);
    // counts a change of overlay when in_command runs on other compute units than the command before
    void note_unit(const xdna_buffer & in_command);
    // makes a buffer at least bytes long, keeping it when it already is
    bool ensure(xdna_buffer & buffer, xdna_buffer_type type, uint64_t bytes, std::string & error);
    // flushes bytes of a shared buffer across the worker threads (xdna_flush_cache) when user_flush is true
    bool flush_shared(const xdna_buffer & buffer, uint64_t bytes, bool after_host_write, std::string & error);
    // submits the command in command and waits for it; false when it could not be submitted
    bool submit_and_wait(const std::vector<uint32_t> & handles, xdna_wait_result & waited, std::string & error);
    // submits the command in gemv_command on gemv_context and waits for it
    bool submit_gemv_and_wait(const std::vector<uint32_t> & handles, xdna_wait_result & waited, std::string & error);
    // the checks, the instruction stream, the buffer of C and the command in in_command of a multiplication of the rows
    // of the slot slot_a by weights into the buffer of C slot_c, with the buffers it uses in handles
    bool prepare(const xdna_weights &    weights,
                 uint32_t                slot_a,
                 uint32_t                slot_c,
                 xdna_buffer &           in_command,
                 xdna_gemm_shape &       shape,
                 uint64_t &              in_bytes_c,
                 std::vector<uint32_t> & handles,
                 xdna_gemm_times &       times,
                 std::string &           error);
    // after waiting for the command in in_command: whether it completed (if not, nothing else is sent: broken)
    bool completed(const xdna_buffer & in_command, xdna_wait_result waited, std::string & error);
    // flushes the buffer of C slot_c and reads it into the targets, or keeps it with unpack false
    bool read_c(uint32_t                 slot_c,
                const xdna_gemm_shape &  shape,
                uint64_t                 in_bytes_c,
                const xdna_gemm_target * targets,
                uint32_t                 in_targets,
                bool                     add,
                bool                     unpack,
                xdna_gemm_times &        times,
                std::string &            error);

    xdna_workers workers;
    xdna_device  device;
    xdna_overlay overlay;
    xdna_context context;
    xdna_buffer  heap;  // the device memory of the process
    xdna_buffer  pdi;   // the overlay, in it
    xdna_buffer  command;
    xdna_buffer
        command_async[XDNA_RUNNER_SLOTS_C];  // of the multiplications sent with submit_packed, one per buffer of C
    xdna_buffer     buffer_a_arr[XDNA_RUNNER_SLOTS_A];
    xdna_buffer     buffer_c[XDNA_RUNNER_SLOTS_C];
    uint64_t        bytes_c = 0;  // of the last multiplication
    // what each buffer of C holds when a multiplication left it there for a later reading (unpack_swiglu)
    xdna_gemm_shape shape_c[XDNA_RUNNER_SLOTS_C];
    bool            kept_c[XDNA_RUNNER_SLOTS_C] = {};

    // what is in each buffer of A: the rows and the inputs it was converted for, as given and as padded
    struct xdna_packed_a {
        uint32_t m        = 0;
        uint32_t k        = 0;
        uint32_t padded_m = 0;
        uint32_t padded_k = 0;
        uint64_t bytes    = 0;
    };

    xdna_packed_a packed_a[XDNA_RUNNER_SLOTS_A];
    xdna_packed_a prepared_a[XDNA_RUNNER_SLOTS_A];  // what prepare_rows_a made a buffer ready for

    // the instruction streams of the overlay of the prompts, by padded M, K and N, each in a buffer of the heap, with
    // its number of words and the bytes of its buffer of C
    struct xdna_gemm_cached {
        xdna_buffer buffer;
        uint32_t    words   = 0;
        uint64_t    bytes_c = 0;
    };

    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint8_t>, xdna_gemm_cached> gemm_plans;

    // those of the recurrence, by rounds and groups, with the bytes of its three buffers, and those buffers
    struct xdna_gdn_cached {
        xdna_buffer buffer;
        uint32_t    words   = 0;
        uint64_t    bytes_a = 0;
        uint64_t    bytes_b = 0;
        uint64_t    bytes_c = 0;
    };

    std::map<std::pair<uint32_t, uint32_t>, xdna_gdn_cached> gdn_plans;
    xdna_buffer                                              gdn_a;
    xdna_buffer                                              gdn_b;
    xdna_buffer                                              gdn_c;

    // the overlay for generating tokens: a context of its own sharing the device and heap
    xdna_gemv_overlay                                                 gemv_overlay;
    bool                                                              gemv_ready = false;
    xdna_context                                                      gemv_context;
    xdna_buffer                                                       gemv_command;
    xdna_buffer                                                       pdi_gemv;
    xdna_buffer                                                       buffer_x;
    xdna_buffer                                                       buffer_y;
    // its instruction streams, by rows, K and the format and outputs of every segment, each in a buffer of the heap,
    // with its number of words
    std::map<std::vector<uint32_t>, std::pair<xdna_buffer, uint32_t>> gemv_plans;

    // or the chained overlay, in its place
    xdna_chain_overlay chain_overlay;
    bool               chain_ready = false;
    xdna_buffer        buffer_io;        // the input and output of the host of its commands of one phase
    xdna_buffer        buffer_io_chain;  // and of those of more phases
    // its instruction streams, by the key of their command (xdna_chain_key), as those of the other one
    std::map<std::vector<uint32_t>, std::pair<xdna_buffer, uint32_t>> chain_plans;

    // the mixture-of-experts overlay: a context of its own sharing the device and heap, one reusable instruction buffer
    // in the heap and two shared I/O buffers (so gate+up+SwiGLU in slot 0 can transcode directly into down_exps in slot 1)
    xdna_moe_overlay                                                  moe_overlay;
    bool                                                              moe_ready     = false;
    uint32_t                                                          moe_unit_mask = 0;
    xdna_context                                                      moe_context;
    xdna_buffer                                                       moe_command;
    xdna_buffer                                                       pdi_moe;
    xdna_buffer                                                       moe_insts;
    std::map<std::vector<uint32_t>, std::pair<xdna_buffer, uint32_t>> moe_dense_plans;
    std::vector<uint32_t>                                             moe_inst_scratch;
    std::vector<uint8_t>                                              moe_encoded_scratch;
    xdna_buffer                                                       moe_io[2];
    bool                                                              moe_kept = false;

    bool     dev_open     = false;
    bool     broken       = false;  // a command did not end
    bool     fill_c       = false;
    bool     flush_fill_c = true;
    bool     flush_new    = true;
    bool     park         = true;
    bool     early        = true;
    bool     user_flush   = true;
    bool     fills_first  = true;
    uint32_t gdn_parts    = XDNA_RUNNER_SLOTS_C;
    uint32_t last_units   = 0;  // the compute units of the last command sent
    uint64_t switches     = 0;  // and the changes of overlay (get_overlay_switches)
};
