// AMD Ryzen AI XDNA NPU backend for ggml.
// Supports prompt GEMM + chunked Gated Delta Net + Flash Attention (xdna2-gemm-bfp16), chained token generation (xdna2-gemv-chain), Mixture-of-Experts (xdna2-moe), and CPU bfp16 emulation (GGML_XDNA_EMULATE=1).

#include "ggml-xdna.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "xdna-glu.h"
#include "xdna-runner.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#    include <immintrin.h>
#endif

namespace {

const char * const XDNA_NAME                = "XDNA";
const char * const XDNA_DEFAULT_DEVICE      = "/dev/accel/accel0";
const char * const XDNA_OVERLAY_FILE        = "xdna2-gemm-bfp16.pdi";
const char * const XDNA_MANIFEST_FILE       = "xdna2-gemm-bfp16.manifest";
const char * const XDNA_GEMV_OVERLAY_FILE   = "xdna2-gemv-bfp16.pdi";  // the overlay for generating tokens
const char * const XDNA_GEMV_MANIFEST_FILE  = "xdna2-gemv-bfp16.manifest";
const char * const XDNA_CHAIN_OVERLAY_FILE  = "xdna2-gemv-chain.pdi";  // or the chained one, which goes first
const char * const XDNA_CHAIN_MANIFEST_FILE = "xdna2-gemv-chain.manifest";
const char * const XDNA_MOE_OVERLAY_FILE    = "xdna2-moe.pdi";         // the mixture-of-experts overlay (MUL_MAT_ID)
const char * const XDNA_MOE_MANIFEST_FILE   = "xdna2-moe.manifest";

const xdna_rounding XDNA_ROUNDING         = XDNA_ROUNDING_NEAREST;  // of the weights and of the rows
const uint32_t      XDNA_ROWS_PER_COMMAND = 4096;                   // rows one command multiplies at most
const int64_t       XDNA_LARGEST_SIDE     = 1 << 24;                // inputs, outputs or rows of a multiplication
const uint64_t      XDNA_THREADED_WORK    = 1ull << 24;             // products from which the emulation uses threads
const uint32_t      XDNA_ROWS_PER_TASK    = 64;                     // rows of weights a thread converts at a time
// Minimum batch size routed to the prompt GEMM/attention NPU path when GGML_XDNA_MIN_BATCH is unset (1..8 rows use the token-generation overlay).
const uint64_t      XDNA_DEFAULT_MIN_ROWS = 40;
const uint64_t      XDNA_ATTN_SPLIT_MIN_KEYS =
    1024;  // the keys an attention with Q and K in two parts needs (ggml_xdna_attn_taken)
const int XDNA_DEFAULT_THREADS = 4;

double ggml_xdna_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// whether an environment variable is set to something that is not 0
bool ggml_xdna_flag(const char * name) {
    const char * value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

std::string ggml_xdna_text(const char * name, const std::string & default_val) {
    const char * value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? std::string(value) : default_val;
}

std::string ggml_xdna_program_folder() {
    std::vector<char> path_arr(4096);
    const ssize_t     length = readlink("/proc/self/exe", path_arr.data(), path_arr.size() - 1);
    if (length <= 0) {
        return std::string();
    }
    const std::string path(path_arr.data(), size_t(length));
    const size_t      slash = path.find_last_of('/');
    return slash == std::string::npos || slash == 0 ? std::string() : path.substr(0, slash);
}

std::string ggml_xdna_default_overlay_dir() {
    const std::string prog_dir = ggml_xdna_program_folder();
#ifdef GGML_XDNA_DEFAULT_OVERLAY_DIR
    if (prog_dir.empty() || access((prog_dir + "/" + XDNA_MANIFEST_FILE).c_str(), R_OK) != 0) {
        if (access((std::string(GGML_XDNA_DEFAULT_OVERLAY_DIR) + "/" + XDNA_MANIFEST_FILE).c_str(), R_OK) == 0) {
            return GGML_XDNA_DEFAULT_OVERLAY_DIR;
        }
    }
#endif
    return prog_dir;
}

// total in ranges of largest at most: where each one starts and how long it is
std::vector<std::pair<uint32_t, uint32_t>> ggml_xdna_ranges(uint32_t total, uint32_t largest) {
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (uint32_t first = 0; first < total; first += largest) {
        ranges.emplace_back(first, std::min(largest, total - first));
    }
    return ranges;
}

// The outputs of the members of a matrix (outputs_arr, one after another) in ranges of largest at most: whole members
// together where that takes no more ranges than cutting the total, so that no range ends inside a member (the gate
// and the up of a feed-forward layer then go in a command each, which ggml_xdna_mul_mat_glu reads together); otherwise the
// total, cut.
std::vector<std::pair<uint32_t, uint32_t>> ggml_xdna_ranges_of_members(const std::vector<uint32_t> & outputs_arr,
                                                                       uint32_t                      largest) {
    uint32_t total = 0;
    for (uint32_t outputs : outputs_arr) {
        total += outputs;
    }
    const auto                                 cut = ggml_xdna_ranges(total, largest);
    std::vector<std::pair<uint32_t, uint32_t>> whole;
    uint32_t                                   first = 0;
    uint32_t                                   count = 0;
    for (uint32_t outputs : outputs_arr) {
        if (outputs > largest) {
            return cut;
        }
        if (count + outputs > largest) {
            whole.emplace_back(first, count);
            first += count;
            count = 0;
        }
        count += outputs;
    }
    if (count > 0) {
        whole.emplace_back(first, count);
    }
    return whole.size() <= cut.size() ? whole : cut;
}

// Split multi-member projections so the host unpacks the first command's C while the NPU executes the second.
const uint32_t XDNA_OVERLAP_FIRST = 4096;
const uint32_t XDNA_OVERLAP_REST  = 1024;

std::vector<std::pair<uint32_t, uint32_t>> ggml_xdna_ranges_for_overlap(
    const std::vector<uint32_t> &              outputs,
    std::vector<std::pair<uint32_t, uint32_t>> ranges,
    uint32_t                                   largest) {
    // Split equal-sized gate/up pairs into 256-aligned halves so ggml_xdna_mul_mat_glu can fuse SwiGLU directly into ffn_down A tiles while overlapping halves.
    if (outputs.size() == 2 && outputs[0] == outputs[1] && outputs[0] >= XDNA_OVERLAP_REST) {
        const uint32_t member = outputs[0];
        const uint32_t half   = member / 2 / 256 * 256;
        if (half >= XDNA_OVERLAP_REST && half <= largest && member - half <= largest) {
            return {
                { 0,             half          },
                { half,          member - half },
                { member,        half          },
                { member + half, member - half }
            };
        }
        if (member <= largest) {
            return {
                { 0,      member },
                { member, member }
            };
        }
    }
    if (ranges.size() != 1 || outputs.size() < 2 || outputs[0] < XDNA_OVERLAP_FIRST ||
        ranges[0].second - outputs[0] < XDNA_OVERLAP_REST) {
        return ranges;
    }
    const uint32_t total = ranges[0].second;
    return {
        { 0,          outputs[0]         },
        { outputs[0], total - outputs[0] }
    };
}

//
// What the NPU does, on the processor
//

// blocks of 8 values a row of columns values takes
uint32_t ggml_xdna_blocks_of(uint32_t columns) {
    return (columns + XDNA_BFP16_VALUES - 1) / XDNA_BFP16_VALUES;
}

// Encodes rows rows of columns floats as the NPU reads them: blocks of 8 values along every row, the last one
// filled with zeros. False when a value is not finite.
bool ggml_xdna_encode_rows(const float * in_values, uint64_t rows, uint32_t columns, uint8_t * blocks) {
    const uint32_t whole = XDNA_ROUNDING == XDNA_ROUNDING_NEAREST ? columns / XDNA_BFP16_VALUES : 0;
    for (uint64_t row = 0; row < rows; row++) {
        const float * from = in_values + row * columns;
        // the blocks that are whole inside the row, one after the other, and then what is left
        if (!xdna_bfp16_encode_nearest(from, XDNA_BFP16_VALUES, whole, blocks)) {
            return false;
        }
        blocks += size_t(whole) * XDNA_BFP16_BYTES;
        for (uint32_t column = whole * XDNA_BFP16_VALUES; column < columns; column += XDNA_BFP16_VALUES) {
            float          values[XDNA_BFP16_VALUES] = {};
            const uint32_t count                     = std::min(XDNA_BFP16_VALUES, columns - column);
            std::memcpy(values, from + column, count * sizeof(float));
            if (!xdna_bfp16_encode(values, blocks, XDNA_ROUNDING)) {
                return false;
            }
            blocks += XDNA_BFP16_BYTES;
        }
    }
    return true;
}

// the values of blocks blocks, 8 floats for each
void ggml_xdna_decode_blocks(const uint8_t * encoded, uint32_t blocks, float * values) {
    for (uint32_t block = 0; block < blocks; block++) {
        xdna_bfp16_decode(encoded + size_t(block) * XDNA_BFP16_BYTES, values + size_t(block) * XDNA_BFP16_VALUES);
    }
}

// the clones of a function are picked when the program starts by an indirect function (ifunc) of
// glibc, which musl (Alpine) does not have: there the build failed with "the call requires 'ifunc'"
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && defined(__GLIBC__)
#    define XDNA_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#    define XDNA_CLONES
#endif

// Partial sums of the emulated dot product (must divide 16).
#ifndef XDNA_EMULATION_LANES
#    define XDNA_EMULATION_LANES 16
#endif
static_assert(16 % XDNA_EMULATION_LANES == 0, "the partial sums of the emulation have to divide 16");

// the sum of the products of two rows of count values, a multiple of 16, in 32-bit floats as the cores add up
XDNA_CLONES float ggml_xdna_dot(const float * a, const float * b, uint32_t count) {
    float sums[XDNA_EMULATION_LANES] = {};
    for (uint32_t i = 0; i < count; i += XDNA_EMULATION_LANES) {
        for (uint32_t j = 0; j < XDNA_EMULATION_LANES; j++) {
            sums[j] += a[i + j] * b[i + j];
        }
    }
    float sum = 0;
    for (uint32_t j = 0; j < XDNA_EMULATION_LANES; j++) {
        sum += sums[j];
    }
    return sum;
}

XDNA_CLONES float ggml_xdna_dot_row(const float * a, const float * b, uint32_t count) {
    const uint32_t aligned = count & ~15u;
    float          sum     = aligned > 0 ? ggml_xdna_dot(a, b, aligned) : 0.0f;
    for (uint32_t i = aligned; i < count; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

//
// What the backends of a process share
//

struct xdna_settings {
    bool        emulate = false;
    std::string device_path;
    std::string overlay_path;
    std::string manifest_path;
    std::string gemv_overlay_path;      // the overlay for generating tokens; empty when there is none
    std::string gemv_manifest_path;
    std::string moe_overlay_path;       // the mixture-of-experts overlay; empty when there is none
    std::string moe_manifest_path;
    uint64_t    min_rows      = 1;      // rows a multiplication needs for the backend to take it
    bool        no_glu        = false;  // GGML_XDNA_NO_GLU: the SwiGLUs stay with the CPU backend
    bool        no_overlap    = false;  // GGML_XDNA_NO_OVERLAP: every command is waited for before going on
    bool        no_fuse       = false;  // GGML_XDNA_NO_FUSE: the ADDs, CONCATs, RMS_NORMs and MULs stay with the CPU
    bool        no_chain      = false;  // GGML_XDNA_NO_CHAIN_FFN: with the chained overlay, the feed-forward blocks go
                                        // as separate multiplications
    bool        no_chain_next = false;  // GGML_XDNA_NO_CHAIN_NEXT: and without the norm and the multiplications of the
                                        // next layer
    bool     no_state_buffers = false;  // GGML_XDNA_NO_STATE_BUFFERS: the recurrent states stay in buffers of the CPU
    bool     no_gdn           = false;  // GGML_XDNA_NO_GDN: the recurrences of a batch stay with the CPU
    uint32_t gdn_parts        = 4;      // GGML_XDNA_GDN_PARTS: the commands of a recurrence of a batch (1 to 4)
    bool     no_pack_glu      = false;  // GGML_XDNA_NO_PACK_GLU: the SwiGLU of a batch written as floats,
                                        // and the rows of ffn_down converted from them (ggml_xdna_mul_mat_glu)
    bool     no_gated         = false;  // GGML_XDNA_NO_GATED: the gated norm of a batch with the CPU
                                        // backend (ggml_xdna_gated_taken)
    bool     no_l2            = false;  // GGML_XDNA_NO_L2: the L2 norms of q and k of a batch with the CPU
                                        // backend (ggml_xdna_l2_taken)
    bool     linear           = false;  // GGML_XDNA_LINEAR: the layers of linear attention on the NPU
                                        // while a token is generated (ggml_xdna_linear_taken)
    bool     no_attn          = false;  // GGML_XDNA_NO_ATTN: the attention of a batch with the CPU backend
                                        // (ggml_xdna_attn_taken)
    bool     no_attn_overlap =
        false;             // GGML_XDNA_NO_ATTN_OVERLAP: its items one after the other (ggml_xdna_flash_attention)
    bool no_conv = false;  // GGML_XDNA_NO_CONV: the short convolution of a batch, its SiLU and
                           // the copy of its states with the CPU backend (ggml_xdna_conv_taken)
    bool no_conv_fold =
        false;             // GGML_XDNA_NO_CONV_FOLD: and those on the host, not while C is read (ggml_xdna_conv_fold)
    bool no_gdn_fold = false;  // GGML_XDNA_NO_GDN_FOLD: disable direct GDN prepack, overlapped L2 and gated-norm unpack
    uint64_t weights_limit     = 0;  // GGML_XDNA_WEIGHTS_GB: the bytes the copies of the weights for the
                                     // NPU may take (ggml_xdna_place_weights); 0 for no limit
    uint64_t moe_weights_limit = 0;  // total NPU weight budget when MADV_DONTNEED drops mapped expert pages
    uint64_t dense_total_limit = 0;  // total NPU weight budget for dense models when MADV_DONTNEED drops mapped pages
    uint64_t dense_chain_limit = 0;  // chain weight budget for two-tier full-NPU dense models (e.g. 27B)
    bool     weights_limit_explicit = false;
    bool     copy_weights           = false;
    bool     moe_gemv               = false;  // GGML_XDNA_MOE_GEMV: with a mixture of experts, the multiplications of
                                              // a few rows on the NPU too (ggml_xdna_saw_experts)
    int      attn_split     = -1;  // GGML_XDNA_ATTN_SPLIT: 1 Q and K always in two parts of bfp16, 0 never, and by
                                   // default when the queries do not come from an RMS norm (ggml_xdna_normed_queries)
    bool     no_moe         = false;  // GGML_XDNA_NO_MOE: MUL_MAT_ID stays with the CPU backend
    uint64_t moe_min_tokens = 1;      // GGML_XDNA_MOE_MIN_TOKENS: minimum tokens for MUL_MAT_ID on the NPU
    bool     no_moe_dense   = false;  // GGML_XDNA_NO_MOE_DENSE: dense and shared-expert generation stays with the CPU
    bool     moe_attn_out   = false;  // GGML_XDNA_MOE_ATTN_OUT: also run ssm_out and attn_output of MoE layers on NPU
    int      prompt_format  = -1;     // GGML_XDNA_PROMPT_FORMAT: -1 auto, 0 bfp16, 1 q6k, 2 q8_0
    int      full           = 0;      // GGML_XDNA_FULL: 1 single XDNA subgraph (0 splits), 2 also 1-token attn on GEMM
};

// A matrix of weights converted for the overlay for generating tokens. Like xdna_matrix, it can hold the matrices
// of several tensors that multiply the same rows; it is never cut in pieces.
struct xdna_gemv_matrix {
    uint32_t                    inputs  = 0;
    uint32_t                    outputs = 0;
    xdna_gemv_weights           weights;
    xdna_chain_weights          chain_weights;  // in their place with the chained overlay
    std::vector<enum ggml_type> types;          // of every tensor it came from
    std::vector<uint32_t>       outputs_arr;    // and the outputs of each
};

// One piece of a matrix of weights: some of its inputs and some of its outputs, as the NPU reads them.
struct xdna_piece {
    uint32_t             first_input  = 0;
    uint32_t             inputs       = 0;
    uint32_t             first_output = 0;
    uint32_t             outputs      = 0;
    xdna_weights         weights;     // in a buffer of the NPU
    std::vector<uint8_t> blocks_arr;  // or, emulating, here: outputs rows of blocks of 8 values along the inputs
};

// A matrix of weights, converted. The pieces are not freed with it: ggml_xdna_free_matrix does it. It can hold the matrices
// of several tensors of weights that multiply the same rows, one after the other along the outputs (see
// ggml_xdna_graph_compute).
struct xdna_matrix {
    uint32_t                    inputs   = 0;
    uint32_t                    outputs  = 0;
    uint32_t                    ranges_k = 0;  // pieces along the inputs and along the outputs
    uint32_t                    ranges_n = 0;
    std::vector<xdna_piece>     pieces;        // [range of inputs * ranges_n + range of outputs]
    std::vector<enum ggml_type> types;         // of every tensor it came from
    std::vector<uint32_t>       outputs_arr;   // and the outputs of each
};

// what a backend did, to report it when it is freed
struct xdna_totals {
    uint64_t n_operations  = 0;  // multiplications of a graph
    uint64_t commands      = 0;  // multiplications of the NPU they took
    uint64_t rows          = 0;
    double   plan_ms       = 0;  // writing instruction streams
    double   pack_ms       = 0;  // converting rows
    double   npu_ms        = 0;  // from the submission of a command to its end
    double   unpack_ms     = 0;  // reading results back
    double   flush_ms      = 0;  // of it, taking them out of the cache of the processor
    double   total_ms      = 0;  // inside the backend: the above, the conversion of weights and what is around them
    uint64_t n_matrices    = 0;  // matrices of weights it converted
    uint64_t weights       = 0;
    double   weights_ms    = 0;
    uint64_t commands_rows = 0;  // of the commands, those of the overlay for generating tokens
    double   npu_rows_ms   = 0;  // and their time in the NPU
    uint64_t glus_fused = 0;  // SwiGLUs computed while the C of their multiplications was read (ggml_xdna_mul_mat_glu)
    uint64_t glus_host  = 0;  // and on the host from their results (ggml_xdna_glu_on_host)
    double   glu_ms     = 0;  // the time of the latter
    uint64_t adds_fused = 0;  // residual ADDs computed while C was read
    uint64_t adds_host  = 0;  // and on the host (ggml_xdna_add_on_host)
    double   add_ms     = 0;  // the time of the latter
    uint64_t concats_fused = 0;  // CONCATs whose multiplication wrote its result straight into them
    uint64_t concats_host  = 0;  // and on the host (ggml_xdna_concat_on_host)
    uint64_t norms_fused   = 0;  // RMS_NORMs with their MUL applied to the rows as they were converted
    uint64_t norms_host    = 0;  // and RMS_NORMs or MULs on the host
    uint64_t chains_ffn    = 0;  // feed-forward blocks in one command of the chained overlay (ggml_xdna_feed_forward)
    double   chains_ffn_ms = 0;  // and their time in the NPU
    uint64_t chains_next   = 0;  // of them, those with the norm and the multiplications of the next layer
    uint64_t chains_logits = 0;  // and of those, the ones whose next layer is the output norm and the logits
    uint64_t rows_host     = 0;  // GET_ROWS of the only row of a result copied on the host (ggml_xdna_rows_on_host)
    uint64_t split_rows  = 0;  // commands after the first for rows that did not fit in one (ggml_xdna_rows_per_command)
    uint64_t gdns        = 0;  // recurrences of a batch of tokens on the NPU (ggml_xdna_gated_delta_net)
    double   gdn_npu_ms  = 0;
    double   gdn_pack_ms = 0;  // writing their inputs
    double   gdn_unpack_ms    = 0;  // reading their results
    double   down_pack_ms     = 0;  // of the above, the multiplications of many rows whose rows are a
    double   down_npu_ms      = 0;  // SwiGLU (ffn_down of a feed-forward layer): converting their rows, the NPU and
    double   down_unpack_ms   = 0;  // reading their results (with the sums of their pieces along the inputs)
    uint64_t downs            = 0;
    double   swiglu_unpack_ms = 0;  // reading the C of the gate and the up with their SwiGLU (ggml_xdna_mul_mat_glu)
    uint64_t glus_packed      = 0;  // of those SwiGLUs, the ones converted straight into the rows of ffn_down
    uint64_t gated_packed =
        0;  // gated norms of a batch converted straight into the rows of ssm_out (ggml_xdna_gated_norm)
    double   gated_ms       = 0;  // and their time in the backend: converting, and flushing the cache
    double   gated_pack_ms  = 0;
    double   gated_flush_ms = 0;
    uint64_t gated_host     = 0;  // operations of gated norms on the host (ggml_xdna_gated_on_host)
    uint64_t l2_folded      = 0;  // recurrences of a batch that took the L2 norms of their q and k (ggml_xdna_l2_fold)
    uint64_t l2_host        = 0;  // parts of L2 norms on the host (ggml_xdna_l2_on_host)
    uint64_t gate_host   = 0;  // operations of the gates of recurrences of a batch on the host (ggml_xdna_gate_on_host)
    // the short convolutions of a batch computed while the C of their projection was read (ggml_xdna_conv_fold),
    // the ones on the host (ggml_xdna_conv_on_host) with the time they took, the SiLUs of those alone, and the copies of their states
    uint64_t convs_fused = 0;
    uint64_t convs_host  = 0;
    double   conv_host_ms     = 0;
    uint64_t conv_silus       = 0;
    uint64_t conv_copies      = 0;
    uint64_t linears          = 0;  // layers of linear attention in one phase of the chained overlay
    double   linear_npu_ms    = 0;  // (ggml_xdna_linear_attention), their time in the NPU
    double   linear_ms        = 0;  // and in the backend
    uint64_t linear_host      = 0;  // operations of such layers on the host (ggml_xdna_linear_on_host)
    uint64_t attns            = 0;  // attentions of a batch on the NPU (ggml_xdna_flash_attention), and their
    uint64_t attn_commands    = 0;  // commands; their time in the NPU, converting Q, K and V, converting P from S,
    double   attn_npu_ms      = 0;  // reading O and in the backend
    double   attn_pack_ms     = 0;
    double   attn_p_ms        = 0;
    double   attn_unpack_ms   = 0;
    double   attn_flush_ms    = 0;  // of all of it, flushing the cache
    double   attn_ms          = 0;
    uint64_t moe_ops          = 0;  // MUL_MAT_ID operations of routed experts on the NPU
    uint64_t moe_commands     = 0;
    uint64_t moe_fused_glu    = 0;  // gate + up + SwiGLU fused in one MoE command
    uint64_t moe_tail_fused   = 0;  // weighted expert reduction fused into reading Y of down_exps
    uint64_t moe_fused_shexp  = 0;  // shared experts folded as virtual experts into MUL_MAT_ID commands
    uint64_t moe_tail_host    = 0;
    uint64_t moe_matrices     = 0;
    double   moe_weights_ms   = 0;
    double   moe_npu_ms       = 0;
    double   moe_pack_ms      = 0;
    double   moe_unpack_ms    = 0;
    double   moe_plan_ms      = 0;
    double   moe_ms           = 0;
    uint64_t moe_dense_cmds   = 0;  // dense projections of 1 to 8 rows run on xdna2-moe without overlay switches
    double   moe_dense_npu_ms = 0;
    uint64_t chains_shexp     = 0;  // shared-expert blocks chained with next-layer norm and projections
    double   chains_shexp_ms  = 0;
    uint64_t full_ops_host    = 0;  // GGML_XDNA_FULL glue operations executed inside the XDNA subgraph
    double   full_ops_ms      = 0;
};

struct xdna_shared {
    // what was found when the backend was registered; it does not change afterwards
    bool               usable = false;
    xdna_settings      settings;
    std::string        device_name = "XDNA0";
    std::string        device_id;
    std::string        description;
    xdna_overlay       overlay;
    uint32_t           max_inputs  = 0;      // of one multiplication of the overlay
    uint32_t           max_outputs = 0;
    bool               gemv_ready  = false;  // the overlay for generating tokens is there (either of the two)
    xdna_gemv_overlay  gemv_overlay;
    bool               chain_ready = false;  // and it is the chained one
    xdna_chain_overlay chain_overlay;
    bool               moe_ready = false;    // the mixture-of-experts overlay is there
    xdna_moe_overlay   moe_overlay;

    // the NPU and what is kept in it: one thread at a time
    std::mutex                                                          mutex;
    xdna_runner                                                         runner;
    bool                                                                dev_open = false;
    uint32_t                                                            backends = 0;
    // by where the weights of the model are: one place for a matrix, or the places of the tensors held together
    std::map<std::vector<const void *>, xdna_matrix>                    matrices_map;
    // the same for the overlay for generating tokens
    std::map<std::vector<const void *>, xdna_gemv_matrix>               gemv_matrices;
    // expert matrices (or {gate, up} pairs) converted for the mixture-of-experts overlay
    std::map<std::vector<const void *>, xdna_moe_weights>               moe_matrices_map;
    // foreign host mappings (ggml_xdna_device_buffer_from_host_ptr) -> (size, is PROT_READ | MAP_SHARED file mapping)
    std::map<const void *, std::pair<size_t, bool>>                     foreign_mappings;
    // buffers of the driver that hold recurrent states of a model (ggml_xdna_state_buffer_type), by where the host sees them
    std::map<const void *, xdna_buffer>                                 state_buffers;
    // the fixed objects of every layer of linear attention (ggml_xdna_linear_attention), by where the weights of
    // its convolution and of its gated norm are; freed with the buffers of weights of this backend
    std::map<std::pair<const void *, const void *>, xdna_chain_weights> linear_map;
    // the keys and the pieces of the values of the attention of a batch as the NPU reads them
    // (ggml_xdna_flash_attention), converted again for every head; kept while the NPU is open
    xdna_weights                                                        attn_k;
    xdna_weights              attn_v[2][XDNA_RUNNER_SLOTS_C];  // two sets: the head being multiplied and the next one
    // cached prompt bytes, per-tensor mapped-page release tracking, and two reusable stream matrices for
    // dense models whose full bfp16 + chain copies exceed host memory (e.g. Qwen3.8 27B)
    uint64_t                  cached_prompt_bytes = 0;
    uint64_t                  cached_chain_bytes  = 0;
    int64_t                   live_buffers        = 0;
    std::atomic<bool>         moe_seen{ false };
    xdna_matrix               stream_matrices[2];
    std::vector<const void *> stream_keys[2];
    std::unordered_set<const void *> prompt_cached;
    std::unordered_set<const void *> gemv_cached;
    std::unordered_set<const void *> clean_states;
};

std::string ggml_xdna_device_name_from_path(const std::string & path) {
    size_t pos = path.size();
    while (pos > 0 && path[pos - 1] >= '0' && path[pos - 1] <= '9') {
        pos--;
    }
    if (pos < path.size()) {
        return std::string(GGML_XDNA_NAME) + path.substr(pos);
    }
    return std::string(GGML_XDNA_NAME) + "0";
}

std::string ggml_xdna_pci_id_from_path(const std::string & path) {
    const size_t      slash = path.find_last_of('/');
    const std::string node  = slash == std::string::npos ? path : path.substr(slash + 1);
    if (node.empty()) {
        return "";
    }
    const std::string sys_link    = "/sys/class/accel/" + node + "/device";
    char              target[256] = {};
    const ssize_t     len         = ::readlink(sys_link.c_str(), target, sizeof(target) - 1);
    if (len <= 0) {
        return "";
    }
    const std::string resolved(target, static_cast<size_t>(len));
    const size_t      last_slash = resolved.find_last_of('/');
    return last_slash == std::string::npos ? resolved : resolved.substr(last_slash + 1);
}

// Looks for the overlay and for the NPU, to know whether the backend has a device to offer. It only queries.
void ggml_xdna_probe(xdna_shared & shared) {
    if (ggml_xdna_flag("GGML_XDNA_DISABLE")) {
        GGML_LOG_DEBUG("%s: disabled by GGML_XDNA_DISABLE\n", XDNA_NAME);
        return;
    }
    xdna_settings & settings  = shared.settings;
    settings.emulate          = ggml_xdna_flag("GGML_XDNA_EMULATE");
    settings.no_glu           = ggml_xdna_flag("GGML_XDNA_NO_GLU");
    settings.no_overlap       = ggml_xdna_flag("GGML_XDNA_NO_OVERLAP");
    settings.no_fuse          = ggml_xdna_flag("GGML_XDNA_NO_FUSE");
    settings.no_chain         = ggml_xdna_flag("GGML_XDNA_NO_CHAIN_FFN");
    settings.no_chain_next    = ggml_xdna_flag("GGML_XDNA_NO_CHAIN_NEXT");
    settings.no_state_buffers = ggml_xdna_flag("GGML_XDNA_NO_STATE_BUFFERS");
    settings.no_gdn           = ggml_xdna_flag("GGML_XDNA_NO_GDN");
    settings.linear           = ggml_xdna_flag("GGML_XDNA_LINEAR");
    settings.no_pack_glu      = ggml_xdna_flag("GGML_XDNA_NO_PACK_GLU");
    settings.no_gated         = ggml_xdna_flag("GGML_XDNA_NO_GATED");
    settings.no_l2            = ggml_xdna_flag("GGML_XDNA_NO_L2");
    settings.no_conv          = ggml_xdna_flag("GGML_XDNA_NO_CONV");
    settings.no_conv_fold     = ggml_xdna_flag("GGML_XDNA_NO_CONV_FOLD");
    settings.no_gdn_fold      = ggml_xdna_flag("GGML_XDNA_NO_GDN_FOLD");
    settings.moe_gemv         = ggml_xdna_flag("GGML_XDNA_MOE_GEMV");
    settings.no_moe           = ggml_xdna_flag("GGML_XDNA_NO_MOE");
    settings.no_moe_dense     = ggml_xdna_flag("GGML_XDNA_NO_MOE_DENSE");
    settings.moe_attn_out     = ggml_xdna_flag("GGML_XDNA_MOE_ATTN_OUT");
    settings.copy_weights     = ggml_xdna_flag("GGML_XDNA_COPY_WEIGHTS");
    settings.moe_min_tokens   = std::max<unsigned long long>(
        1, std::strtoull(ggml_xdna_text("GGML_XDNA_MOE_MIN_TOKENS", "1").c_str(), nullptr, 10));
    // 40 % of the memory of the machine by default for copies that live beside the mapped file; when
    // MADV_DONTNEED releases the mapped file pages of every taken 3D expert tensor as soon as its single xdna2-moe copy
    // is built (moe_min_tokens <= 1 and !copy_weights), each expert copy replaces its file pages instead of adding on top
    // of them, so up to 76 % of host memory may hold total NPU weight buffers while leaving room for the system, the
    // caches and the remaining mapped pages (ggml_xdna_place_weights, ggml_xdna_place_moe_weights)
    {
        const std::string limit = ggml_xdna_text("GGML_XDNA_WEIGHTS_GB", "");
        if (!limit.empty()) {
            const double gigabytes          = std::strtod(limit.c_str(), nullptr);
            settings.weights_limit          = gigabytes > 0 ? uint64_t(gigabytes * 1e9) : 0;
            settings.moe_weights_limit      = settings.weights_limit;
            settings.weights_limit_explicit = true;
        } else {
            const long   pages     = sysconf(_SC_PHYS_PAGES);
            const long   page_size = sysconf(_SC_PAGE_SIZE);
            const double ram_bytes = pages > 0 && page_size > 0 ? double(pages) * double(page_size) : 0.0;
            settings.weights_limit = ram_bytes > 0.0 ? uint64_t(ram_bytes * 0.4) : 0;
            const double moe_ratio = ram_bytes >= 58.0e9 ? 0.78 : 0.76;
            settings.moe_weights_limit =
                !settings.emulate && !settings.copy_weights && settings.moe_min_tokens <= 1 && ram_bytes > 0.0 ?
                    uint64_t(ram_bytes * moe_ratio) :
                    settings.weights_limit;
            if (!settings.emulate && !settings.copy_weights && ram_bytes > 0.0) {
                settings.dense_total_limit = uint64_t(ram_bytes * 0.72);
                settings.dense_chain_limit = uint64_t(ram_bytes * 0.48);
            }
        }
    }
    {
        const std::string prompt_fmt = ggml_xdna_text("GGML_XDNA_PROMPT_FORMAT", "auto");
        settings.prompt_format = prompt_fmt == "bfp16" ? 0 : prompt_fmt == "q6k" ? 1 : prompt_fmt == "q8_0" ? 2 : -1;
    }
    {
        const std::string full_str = ggml_xdna_text("GGML_XDNA_FULL", "");
        settings.full              = full_str == "2" ? 2 : (ggml_xdna_flag("GGML_XDNA_FULL") ? 1 : 0);
        if (settings.full >= 1 && !settings.emulate && !settings.no_moe_dense) {
            settings.moe_attn_out = true;
        }
    }
    settings.no_attn         = ggml_xdna_flag("GGML_XDNA_NO_ATTN");
    settings.no_attn_overlap = ggml_xdna_flag("GGML_XDNA_NO_ATTN_OVERLAP");
    {
        const std::string split = ggml_xdna_text("GGML_XDNA_ATTN_SPLIT", "");
        settings.attn_split     = split == "1" ? 1 : split == "0" ? 0 : -1;
    }
    settings.gdn_parts   = uint32_t(std::min<unsigned long long>(
        4, std::max<unsigned long long>(
               1, std::strtoull(ggml_xdna_text("GGML_XDNA_GDN_PARTS", "4").c_str(), nullptr, 10))));
    settings.device_path = ggml_xdna_text("GGML_XDNA_DEVICE", XDNA_DEFAULT_DEVICE);
    shared.device_name   = ggml_xdna_device_name_from_path(settings.device_path);
    if (!settings.emulate) {
        shared.device_id = ggml_xdna_pci_id_from_path(settings.device_path);
    }
    const std::string folder = ggml_xdna_text("GGML_XDNA_OVERLAY_DIR", ggml_xdna_default_overlay_dir());
    if (!folder.empty()) {
        settings.overlay_path  = folder + "/" + XDNA_OVERLAY_FILE;
        settings.manifest_path = folder + "/" + XDNA_MANIFEST_FILE;
    }
    const std::string default_min_rows = settings.emulate ? "1" : std::to_string(XDNA_DEFAULT_MIN_ROWS);
    const std::string min_rows         = ggml_xdna_text("GGML_XDNA_MIN_BATCH", default_min_rows.c_str());
    settings.min_rows                  = std::max<unsigned long long>(1, std::strtoull(min_rows.c_str(), nullptr, 10));

    std::string error;
    bool        manifest_loaded = !folder.empty() && shared.overlay.load(settings.manifest_path, error);
    if (!manifest_loaded && settings.emulate) {
        error.clear();
        manifest_loaded = shared.overlay.init_emulated_npu2(error);
    }
    if (!manifest_loaded) {
        if (folder.empty()) {
            error = "overlay directory unknown; set GGML_XDNA_OVERLAY_DIR";
        }
    } else if (xdna_gemm_limits(shared.overlay, shared.max_inputs, shared.max_outputs, error)) {
        if (settings.emulate) {
            shared.description = "AMD Ryzen AI NPU (XDNA2), emulated";
            shared.usable      = true;
        } else if (access(settings.overlay_path.c_str(), R_OK) != 0) {
            error = "cannot read the overlay " + settings.overlay_path;
        } else {
            xdna_device device;
            xdna_info   info;
            if (device.open_dev(settings.device_path, error) && device.query_info(info, error)) {
                if (info.columns != shared.overlay.columns) {
                    error = "the overlay is for an array of " + std::to_string(shared.overlay.columns) +
                            " columns and the NPU has " + std::to_string(info.columns);
                } else {
                    shared.description =
                        "AMD Ryzen AI NPU (XDNA2), " + std::to_string(info.columns) + " x " +
                        std::to_string(info.rows) + " tiles, firmware " + std::to_string(info.firmware_major) + "." +
                        std::to_string(info.firmware_minor) + "." + std::to_string(info.firmware_patch) + "." +
                        std::to_string(info.firmware_build);
                    shared.usable = true;
                }
            }
        }
    }
    if (!shared.usable) {
        GGML_LOG_DEBUG("%s: device not available: %s\n", XDNA_NAME, error.c_str());
        return;
    }
    if (!settings.emulate && !settings.no_moe) {
        const std::string moe_overlay  = folder + "/" + XDNA_MOE_OVERLAY_FILE;
        const std::string moe_manifest = folder + "/" + XDNA_MOE_MANIFEST_FILE;
        if (access(moe_overlay.c_str(), R_OK) == 0) {
            std::string moe_error;
            if (shared.moe_overlay.load(moe_manifest, moe_error) &&
                shared.moe_overlay.columns == shared.overlay.columns) {
                settings.moe_overlay_path  = moe_overlay;
                settings.moe_manifest_path = moe_manifest;
                shared.moe_ready           = true;
            } else {
                GGML_LOG_INFO("%s: the mixture-of-experts overlay is not used: %s\n", XDNA_NAME,
                              moe_error.empty() ? "it is for an array of another width" : moe_error.c_str());
            }
        }
    }
    // The overlay for generating tokens, next to the other one: the chained one if it is there (and GGML_XDNA_NO_CHAIN
    // does not say otherwise), the other one if not. Emulating, the processor does the multiplications of few rows as
    // before.
    if (settings.emulate) {
        return;
    }
    if (ggml_xdna_flag("GGML_XDNA_NO_GEMV")) {
        GGML_LOG_DEBUG("%s: no overlay for generating tokens\n", XDNA_NAME);
        return;
    }
    const std::string chain_overlay  = folder + "/" + XDNA_CHAIN_OVERLAY_FILE;
    const std::string chain_manifest = folder + "/" + XDNA_CHAIN_MANIFEST_FILE;
    if (!ggml_xdna_flag("GGML_XDNA_NO_CHAIN") && access(chain_overlay.c_str(), R_OK) == 0) {
        std::string chain_error;
        if (shared.chain_overlay.load(chain_manifest, chain_error) &&
            shared.chain_overlay.columns == shared.overlay.columns) {
            settings.gemv_overlay_path  = chain_overlay;
            settings.gemv_manifest_path = chain_manifest;
            shared.gemv_ready           = true;
            shared.chain_ready          = true;
            return;
        }
        GGML_LOG_INFO("%s: the chained overlay for generating tokens is not used: %s\n", XDNA_NAME,
                      chain_error.empty() ? "it is for an array of another width" : chain_error.c_str());
    }
    const std::string gemv_overlay  = folder + "/" + XDNA_GEMV_OVERLAY_FILE;
    const std::string gemv_manifest = folder + "/" + XDNA_GEMV_MANIFEST_FILE;
    if (access(gemv_overlay.c_str(), R_OK) != 0) {
        GGML_LOG_DEBUG("%s: no overlay for generating tokens\n", XDNA_NAME);
        return;
    }
    std::string gemv_error;
    if (!shared.gemv_overlay.load(gemv_manifest, gemv_error) || shared.gemv_overlay.columns != shared.overlay.columns) {
        GGML_LOG_INFO("%s: the overlay for generating tokens is not used: %s\n", XDNA_NAME,
                      gemv_error.empty() ? "it is for an array of another width" : gemv_error.c_str());
        return;
    }
    settings.gemv_overlay_path  = gemv_overlay;
    settings.gemv_manifest_path = gemv_manifest;
    shared.gemv_ready           = true;
}

// It is never destroyed: buffers and backends may be freed while the process ends, after the static objects.
xdna_shared & ggml_xdna_shared() {
    static xdna_shared * shared = [] {
        xdna_shared * new_obj = new xdna_shared;
        ggml_xdna_probe(*new_obj);
        return new_obj;
    }();
    return *shared;
}

void ggml_xdna_free_matrix(xdna_shared & shared, xdna_matrix & matrix) {
    for (xdna_piece & piece : matrix.pieces) {
        if (piece.weights.buffer.map != nullptr) {
            shared.runner.free_weights(piece.weights);
        }
    }
    matrix = xdna_matrix();
}

void ggml_xdna_free_gemv_matrix(xdna_shared & shared, xdna_gemv_matrix & matrix) {
    if (matrix.weights.buffer.map != nullptr) {
        shared.runner.free_gemv_weights(matrix.weights);
    }
    if (matrix.chain_weights.buffer.map != nullptr) {
        shared.runner.free_chain_weights(matrix.chain_weights);
    }
    matrix = xdna_gemv_matrix();
}

// Whether one command of the overlay for generating tokens takes rows rows of inputs values: 1 to 8 rows, which fit
// in its cores.
bool ggml_xdna_rows_fit(const xdna_shared & shared, uint64_t rows, uint32_t inputs) {
    if (!shared.gemv_ready || rows == 0 || rows > XDNA_GEMV_ROWS_MAX) {
        return false;
    }
    std::string error;
    if (shared.chain_ready) {
        // as the runner sends it (chain_multiply_rows): X in floats for one row, in bfp16 for more
        const xdna_gemv_part part = { XDNA_GEMV_FORMAT_BFP16, 1 };
        xdna_chain_matrix    matrix;
        xdna_chain_phase     phase;
        xdna_chain_command   command;
        phase.prologue = rows == 1 ? XDNA_CHAIN_PROLOGUE_FLOATS : XDNA_CHAIN_PROLOGUE_BFP16;
        phase.rows     = uint32_t(rows);
        return xdna_chain_matrix_shape(shared.chain_overlay, inputs, &part, 1, matrix, error) &&
               xdna_chain_command_shape(shared.chain_overlay, &phase, 1, &matrix, 1, command, error);
    }
    xdna_gemv_shape shape;
    return xdna_gemv_shape_fn(shared.gemv_overlay, uint32_t(rows), inputs, 1, XDNA_GEMV_FORMAT_BFP16, shape, error);
}

// The rows of every command when the chained overlay multiplies rows rows (1 to 8) of inputs values: all of them in
// one when they fit, otherwise as few commands as fit, with the rows shared out evenly (8 rows of K = 9216 do not fit
// in the 32256 bytes of X of a core: two commands of 4, each reading all the weights, take less than the processor
// with the 8). 0 when not even one row fits, or with the overlay before the chained one, which takes what fits.
uint64_t ggml_xdna_rows_per_command(const xdna_shared & shared, uint64_t rows, uint32_t inputs) {
    if (ggml_xdna_rows_fit(shared, rows, inputs)) {
        return rows;
    }
    if (!shared.chain_ready || rows == 0 || rows > XDNA_GEMV_ROWS_MAX) {
        return 0;
    }
    for (uint64_t each = rows - 1; each >= 1; each--) {
        if (ggml_xdna_rows_fit(shared, each, inputs)) {
            const uint64_t commands = (rows + each - 1) / each;
            return (rows + commands - 1) / commands;
        }
    }
    return 0;
}

// Whether a multiplication of rows rows of inputs values goes to the overlay for generating tokens: in one command,
// or with the chained overlay in a few (ggml_xdna_rows_per_command).
bool ggml_xdna_by_rows(const xdna_shared & shared, uint64_t rows, uint32_t inputs) {
    return ggml_xdna_rows_per_command(shared, rows, inputs) > 0;
}

// The NPU is held while a backend, the weights of a model or its recurrent states need it: the buffers of the driver
// serve the NPU only while its file stays open.
void ggml_xdna_close_if_idle(xdna_shared & shared) {
    if (shared.dev_open && shared.backends == 0 && shared.matrices_map.empty() && shared.gemv_matrices.empty() &&
        shared.moe_matrices_map.empty() && shared.state_buffers.empty()) {
        // the fixed objects of the layers of linear attention of a model that is gone
        for (auto & entry : shared.linear_map) {
            shared.runner.free_chain_weights(entry.second);
        }
        shared.linear_map.clear();
        // and those of the attention of a batch
        shared.runner.free_weights(shared.attn_k);
        for (auto & set : shared.attn_v) {
            for (xdna_weights & piece : set) {
                shared.runner.free_weights(piece);
            }
        }
        shared.runner.close_dev();
        shared.dev_open = false;
    }
}

// Opens the NPU, with the overlay for generating tokens if it is there, unless it is open already. With the mutex of
// shared held, and not emulating.
bool ggml_xdna_open_runner(xdna_shared & shared, std::string & error) {
    if (shared.dev_open) {
        return true;
    }
    // with the overlay for generating tokens, if it is there, as the second compute unit of the context
    if (!shared.runner.open_dev(shared.settings.device_path, shared.settings.overlay_path,
                                shared.settings.manifest_path, error, shared.settings.gemv_overlay_path,
                                shared.settings.gemv_manifest_path, shared.settings.moe_overlay_path,
                                shared.settings.moe_manifest_path)) {
        return false;
    }
    // GGML_XDNA_NO_PARK leaves the threads of OpenMP spinning while the NPU works, for comparing
    shared.runner.set_park(!ggml_xdna_flag("GGML_XDNA_NO_PARK"));
    shared.runner.set_gdn_parts(shared.settings.gdn_parts);
    // GGML_XDNA_NO_EARLY_DESCRIPTORS writes the descriptors of a phase after the wait for the phase before
    shared.runner.set_early_descriptors(!ggml_xdna_flag("GGML_XDNA_NO_EARLY_DESCRIPTORS"));
    // GGML_XDNA_NO_USER_FLUSH flushes the cache around a chained command with the SYNC_BO of the driver
    shared.runner.set_user_flush(!ggml_xdna_flag("GGML_XDNA_NO_USER_FLUSH"));
    // GGML_XDNA_NO_FILLS_FIRST queues the drains of a phase before its fills, as before
    shared.runner.set_fills_first(!ggml_xdna_flag("GGML_XDNA_NO_FILLS_FIRST"));
    shared.dev_open = true;
    return true;
}

//
// Backend (stream)
//

// the operations of a layer of linear attention of Qwen3.5 while a token is generated, as
// build_layer_attn_linear makes them (src/models/qwen35.cpp), from the short convolution to the gated norm, and what
// they read: one phase of the chained overlay of version 9 (ggml_xdna_match_linear, ggml_xdna_linear_attention)
struct xdna_linear_block {
    const ggml_tensor * conv      = nullptr;  // SSM_CONV of the CONCAT of the convolution by tokens
    const ggml_tensor * silu      = nullptr;  // its SiLU, whose views are q, k and v
    const ggml_tensor * norm_q    = nullptr;  // the L2 norms of q and k: an RMS_NORM and a SCALE each
    const ggml_tensor * scale_q   = nullptr;
    const ggml_tensor * norm_k    = nullptr;
    const ggml_tensor * scale_k   = nullptr;
    const ggml_tensor * biased    = nullptr;  // alpha + ssm_dt
    const ggml_tensor * softplus  = nullptr;  // and its softplus
    const ggml_tensor * gate      = nullptr;  // g = softplus(alpha + ssm_dt) * ssm_a
    const ggml_tensor * beta      = nullptr;  // the sigmoid of the projection of beta
    const ggml_tensor * gdn       = nullptr;  // the recurrence, in the cell of the cache
    const ggml_tensor * norm_o    = nullptr;  // the gated norm: the RMS_NORM of its outputs, by ssm_norm, by silu(z)
    const ggml_tensor * weighted  = nullptr;
    const ggml_tensor * silu_z    = nullptr;
    const ggml_tensor * out       = nullptr;  // the last of them: the layer runs when the graph gets to it
    const float *       input     = nullptr;  // the CONCAT: [4][8192], the 3 old states and the token
    const float *       z         = nullptr;  // [32][128]
    const float *       alpha     = nullptr;  // the projections of alpha and of beta, 32 each
    const float *       beta_in   = nullptr;
    const float *       dt        = nullptr;  // ssm_dt and ssm_a, 32 each
    const float *       a         = nullptr;
    const ggml_tensor * kernel    = nullptr;  // the weights of the convolution, [8192][4], and ssm_norm, 128
    const ggml_tensor * norm      = nullptr;
    float               eps_l2    = 0;        // x / sqrt(the sum of the squares + eps_l2): the L2 norms of q and k
    float               eps_gated = 0;        // that of the RMS_NORM of the gated norm
};

// the short convolution by tokens of a batch and its SiLU computed while the multiplication of its
// projection reads C (ggml_xdna_conv_fold): the nodes, and the CONCAT whose first 3 rows are the old states and whose last 3
// go to the cache
struct xdna_conv_fold {
    const ggml_tensor * conv     = nullptr;  // SSM_CONV
    const ggml_tensor * silu     = nullptr;  // its SILU, where the result goes
    const ggml_tensor * concat   = nullptr;
    int64_t             tokens   = 0;
    int64_t             channels = 0;
};

struct xdna_backend {
    int                threads = XDNA_DEFAULT_THREADS;  // that share what the host does: llama.cpp says how many
    xdna_totals        totals;
    // room that is kept between multiplications
    std::vector<float> floats;              // weights, as floats
    std::vector<float> part_b;              // the inputs of a piece of them
    std::vector<float> rows_a;              // rows gathered from a tensor that does not hold them one after the other
    std::vector<float> rows_c_arr;          // and their results
    std::vector<float> part_a;              // the inputs of a piece, of the rows of a command
    std::vector<float> part_c;              // the outputs of a piece, of the rows of a command
    std::vector<float> rounded;             // emulating: the rows as the NPU would read them
    std::vector<xdna_gemm_target> targets;  // where the outputs of a multiplication go
    std::vector<xdna_gemm_target> piece_targets;  // and those of a piece of its matrix, for the rows of a command
    std::vector<ggml_tensor *>    group;          // multiplications of a graph that go together

    // a residual ADD read with the C of a multiplication of one result (ggml_xdna_multiply): its result, the result of the
    // multiplication (where the pieces along the inputs before the last add up) and the other operand, laid out alike
    struct xdna_residual {
        bool          active  = false;
        float *       dst     = nullptr;
        const float * product = nullptr;
        const float * also    = nullptr;
    } residual;

    // a result of the multiplications of a group that goes straight into a CONCAT (ggml_xdna_mul_mat): which one, and where
    struct xdna_redirect {
        bool                active  = false;
        const ggml_tensor * member  = nullptr;
        float *             data    = nullptr;
        // and with conv_on its short convolution and SiLU into the SILU instead, and the last 3 rows of
        // C into the CONCAT (ggml_xdna_conv_fold)
        bool                conv_on = false;
        xdna_conv_fold      conv;
        bool                gdn_prepack_on = false;
        xdna_gdn_prepack    gdn_prepack;
    } redirect;

    const ggml_tensor *                     prepacked_gdn = nullptr;
    // for a short convolution, its weights by tap [4][channels] and the old states [3][channels]
    // (ggml_xdna_conv_prepare); and the nodes of the convolutions of the part of a graph being computed that went with their
    // projection, which are then not computed
    std::vector<float>                      conv_weights_arr;
    std::vector<float>                      conv_head_arr;
    std::unordered_set<const ggml_tensor *> conv_done;

    // an RMS_NORM and its MUL whose result (rows) the next multiplications read from the rows the norm reads, scaled
    // as they are converted (ggml_xdna_mul_mat, ggml_xdna_mul_mat_glu)
    struct xdna_normed {
        bool                active  = false;
        const ggml_tensor * rows    = nullptr;  // the result of the MUL, which is not written
        const float *       x       = nullptr;  // the rows the RMS_NORM reads, one after the other
        const float *       weights = nullptr;  // the weights of the MUL, one per column
    } normed;

    std::vector<float> scales_arr;  // the scales of its rows

    // the rows of the multiplication right after a SwiGLU (rows, its result, which is not written),
    // converted ahead by ggml_xdna_mul_mat_glu into the buffers of A XDNA_RUNNER_FIRST_READY_A on, one per piece along its inputs
    struct xdna_packed {
        bool                      active = false;
        const ggml_tensor *       rows   = nullptr;
        xdna_runner::xdna_pending early_sent;
        uint32_t                  early_weight_handle = 0;
    } packed;

    // the recurrences of a batch of the part of a graph being computed that take the L2 norms of their
    // q and k (ggml_xdna_l2_fold): the inputs of the norms, their eps and the factor of their SCALE; the nodes of those norms,
    // which are then not computed; and the scales of the norms of a recurrence, [head of keys][token]
    struct xdna_l2_fold {
        const ggml_tensor * q      = nullptr;
        const ggml_tensor * k      = nullptr;
        float               eps    = 0;
        float               factor = 1.0f;
    };

    std::unordered_map<const ggml_tensor *, xdna_l2_fold> l2_folds;
    std::unordered_set<const ggml_tensor *>               l2_folded_set;
    std::vector<float>                                    q_norms_arr;
    std::vector<float>                                    k_norms_arr;
    // the layers of linear attention of the part of a graph being computed that go to the NPU whole
    // (ggml_xdna_graph_compute), and the layer of every operation of them
    std::vector<xdna_linear_block>                        linear_arr;
    std::unordered_map<const ggml_tensor *, int>          linear_of;
    // the attention of a batch (ggml_xdna_flash_attention): O of a block of rows, the sums of the rows of P, and
    // what the mask holds in every strip of every token
    std::vector<float>                                    attn_o;
    std::vector<float>                                    attn_sums;
    std::vector<uint8_t>                                  attn_kinds;
};

ggml_backend_buffer_type_t ggml_xdna_buffer_type();

constexpr uintptr_t XDNA_WEIGHT_VIEW_KEY_TAG = uintptr_t(1) << 62;

void ggml_xdna_push_weight_key(std::vector<const void *> & key, const ggml_tensor * weights) {
    key.push_back(weights->data);
    if (weights->view_src != nullptr) {
        key.push_back(reinterpret_cast<const void *>(uintptr_t(weights->ne[1]) | XDNA_WEIGHT_VIEW_KEY_TAG));
    }
}

bool ggml_xdna_gives_logits_base(const ggml_tensor * weights) {
    if (weights == nullptr) {
        return false;
    }
    const char * name = weights->name;
    return std::strcmp(name, "output.weight") == 0 || std::strcmp(name, "token_embd.weight") == 0 ||
           (std::strncmp(name, "blk.", 4) == 0 && std::strstr(name, ".nextn.shared_head_head.weight") != nullptr);
}

// Whether a matrix of weights turns the hidden states of a model into the logits of its vocabulary, by the names
// llama.cpp gives it: the output matrix, the embeddings when the model uses them for it too, and the head of a
// layer of multi-token prediction (or a zero-offset row prefix view of one, for --mtp-vocab).
bool ggml_xdna_gives_logits(const ggml_tensor * weights) {
    if (weights != nullptr && weights->op == GGML_OP_VIEW && weights->view_src != nullptr && weights->view_offs == 0) {
        return ggml_xdna_gives_logits_base(weights->view_src);
    }
    return ggml_xdna_gives_logits_base(weights);
}

const ggml_tensor * ggml_xdna_weight_tensor_base(const ggml_tensor * weights) {
    if (weights == nullptr) {
        return nullptr;
    }
    if (weights->op == GGML_OP_NONE && weights->view_src == nullptr) {
        return weights;
    }
    const ggml_tensor * base = weights->view_src;
    if (weights->op == GGML_OP_VIEW && base != nullptr && weights->view_offs == 0 && base->op == GGML_OP_NONE &&
        base->view_src == nullptr && ggml_xdna_gives_logits_base(base) && weights->type == base->type &&
        weights->ne[0] == base->ne[0] && weights->ne[1] <= base->ne[1] && weights->nb[0] == base->nb[0] &&
        weights->nb[1] == base->nb[1]) {
        return base;
    }
    return nullptr;
}

// the scalar gate of a shared expert (qwen35moe: blk.<il>.ffn_gate_inp_shexp.weight, 1 output row),
// distinct from the discrete router of the routed experts (blk.<il>.ffn_gate_inp.weight)
bool ggml_xdna_is_shared_gate(const ggml_tensor * weights) {
    return weights != nullptr && std::strncmp(weights->name, "blk.", 4) == 0 &&
           std::strstr(weights->name, ".ffn_gate_inp_shexp") != nullptr;
}

bool ggml_xdna_is_shared_expert_weight(const ggml_tensor * weights) {
    return weights != nullptr && std::strncmp(weights->name, "blk.", 4) == 0 &&
           std::strstr(weights->name, "_shexp.") != nullptr;
}

bool ggml_xdna_is_attn_out_weight(const ggml_tensor * weights) {
    return weights != nullptr && std::strncmp(weights->name, "blk.", 4) == 0 &&
           (std::strstr(weights->name, ".ssm_out.") != nullptr ||
            std::strstr(weights->name, ".attn_output.") != nullptr);
}

// whether a matrix of weights is the discrete router of a mixture of experts: it stays with the
// processor, since in block floating point the router could choose other experts, and its few outputs cost little
bool ggml_xdna_is_router(const ggml_tensor * weights) {
    return weights != nullptr && std::strncmp(weights->name, "blk.", 4) == 0 &&
           std::strstr(weights->name, ".ffn_gate_inp") != nullptr && !ggml_xdna_is_shared_gate(weights);
}

bool ggml_xdna_moe_active_for_rows(const xdna_shared & shared, uint64_t rows) {
    return !shared.settings.emulate && shared.moe_ready && !shared.settings.no_moe && shared.moe_seen.load() &&
           rows >= shared.settings.moe_min_tokens;
}

// whether a result comes from the experts of a mixture of experts (MUL_MAT_ID, maybe scaled or seen
// through a reshape), which stay with the processor
bool ggml_xdna_from_experts(const ggml_tensor * tensor) {
    for (int i = 0; i < 4 && tensor != nullptr; i++) {
        if (tensor->op == GGML_OP_MUL_MAT_ID) {
            return true;
        }
        if (tensor->op != GGML_OP_MUL && tensor->op != GGML_OP_RESHAPE && tensor->op != GGML_OP_VIEW) {
            return false;
        }
        tensor = tensor->src[0];
    }
    return false;
}

bool ggml_xdna_moe_taken(const xdna_shared & shared, const ggml_tensor * node);

// Whether node is a SwiGLU the backend takes: silu(gate) * up of two results of the same shape (ggml_swiglu_split),
// 32-bit floats one row after another. The scheduler gives it the one that follows the multiplications of a
// feed-forward layer, and the backend computes it while it reads their C (ggml_xdna_mul_mat_glu), in the cores of xdna2-moe for
// routed experts, or else on the host from the two results (ggml_xdna_glu_on_host), as the CPU backend does.
bool ggml_xdna_glu_taken(const ggml_tensor * node) {
    if (node->op != GGML_OP_GLU || ggml_get_glu_op(node) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(node, 1) != 0) {
        return false;
    }
    const ggml_tensor * gate = node->src[0];
    const ggml_tensor * up   = node->src[1];
    if (gate == nullptr || up == nullptr || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        node->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, node) ||
        !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(node)) {
        return false;
    }
    if (gate->op == GGML_OP_MUL_MAT_ID && up->op == GGML_OP_MUL_MAT_ID) {
        return !ggml_xdna_shared().settings.no_fuse && ggml_xdna_moe_taken(ggml_xdna_shared(), gate) &&
               ggml_xdna_moe_taken(ggml_xdna_shared(), up);
    }
    return !ggml_xdna_from_experts(gate) && !ggml_xdna_from_experts(up);
}

// Whether a node has nothing to compute: it only looks at the memory of another one in another way.
bool ggml_xdna_does_nothing(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

// the tensor whose memory tensor shows, through reshapes and contiguous zero-offset views
const ggml_tensor * ggml_xdna_through_reshapes(const ggml_tensor * tensor) {
    for (int step = 0; step < 64 && tensor != nullptr; step++) {
        if ((tensor->op == GGML_OP_RESHAPE ||
             (tensor->op == GGML_OP_VIEW && tensor->view_offs == 0 && ggml_is_contiguous(tensor))) &&
            tensor->view_src != nullptr) {
            tensor = tensor->src[0];
            continue;
        }
        break;
    }
    return tensor;
}

// Single-row GET_ROWS selecting row 0 of a computed f32 result (such as final-layer output row selection during token generation).
bool ggml_xdna_rows_taken(const ggml_tensor * node) {
    if (node->op != GGML_OP_GET_ROWS || node->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * rows = node->src[0];
    const ggml_tensor * ids  = node->src[1];
    return rows != nullptr && ids != nullptr && !ggml_xdna_does_nothing(rows) && rows->type == GGML_TYPE_F32 &&
           ids->type == GGML_TYPE_I32 && ggml_nelements(ids) == 1 && rows->ne[1] == 1 && rows->ne[2] == 1 &&
           rows->ne[3] == 1 && ggml_are_same_shape(rows, node) && ggml_is_contiguous(rows) && ggml_is_contiguous(node);
}

// the tensor whose values tensor has, through reshapes and GET_ROWS the backend takes
const ggml_tensor * ggml_xdna_through_identities(const ggml_tensor * tensor) {
    for (int step = 0; step < 64 && tensor != nullptr; step++) {
        if ((tensor->op == GGML_OP_RESHAPE && tensor->view_src != nullptr) || ggml_xdna_rows_taken(tensor)) {
            tensor = tensor->src[0];
            continue;
        }
        break;
    }
    return tensor;
}

// whether tensor is a static model weight (or a view of one)
bool ggml_xdna_is_weight(const ggml_tensor * tensor) {
    const ggml_tensor * base = tensor;
    for (int step = 0; step < 64 && base != nullptr && base->view_src != nullptr; step++) {
        base = base->view_src;
    }
    return base != nullptr && base->view_src == nullptr && base->op == GGML_OP_NONE &&
           (base->flags & GGML_TENSOR_FLAG_INPUT) == 0;
}

bool               ggml_xdna_mul_mat_taken(const xdna_shared & shared, const ggml_tensor * node);
bool               ggml_xdna_shared_gate_op_taken(const xdna_shared & shared, const ggml_tensor * node, int depth = 0);
bool               ggml_xdna_moe_amax_taken(const xdna_shared & shared, const ggml_tensor * node);
xdna_gemv_format   ggml_xdna_moe_format_of(const xdna_shared & shared, const ggml_tensor * weights);
xdna_moe_weights * ggml_xdna_ensure_moe_weights(xdna_shared &                            shared,
                                                xdna_backend &                           backend,
                                                const std::vector<const ggml_tensor *> & tensors,
                                                bool                                     swiglu,
                                                std::string &                            error);
xdna_moe_weights * ggml_xdna_ensure_moe_dense_group(xdna_shared &                            shared,
                                                    xdna_backend &                           backend,
                                                    const std::vector<const ggml_tensor *> & weights,
                                                    std::string &                            error);

bool ggml_xdna_moe_dense_fits(const xdna_shared & shared,
                              const ggml_tensor * weights,
                              uint32_t            rows,
                              bool                swiglu_pair = false) {
    if (!shared.moe_ready || rows == 0) {
        return false;
    }
    const xdna_gemv_format format   = ggml_xdna_moe_format_of(shared, weights);
    const uint32_t         out      = uint32_t(weights->ne[1]);
    const xdna_gemv_part   parts[2] = {
        { format, out },
        { format, out }
    };
    xdna_moe_matrix matrix;
    std::string     error;
    return xdna_moe_matrix_shape(shared.moe_overlay, 1, uint32_t(weights->ne[0]), parts, swiglu_pair ? 2 : 1,
                                 swiglu_pair, matrix, error) &&
           rows <= xdna_moe_max_rows(shared.moe_overlay, matrix);
}

bool ggml_xdna_moe_dense_group_fits(const xdna_shared &                      shared,
                                    const std::vector<const ggml_tensor *> & weights,
                                    uint64_t                                 rows) {
    if (!shared.moe_ready || weights.empty() || rows == 0 || rows > UINT32_MAX) {
        return false;
    }
    xdna_gemv_format format       = ggml_xdna_moe_format_of(shared, weights[0]);
    uint32_t         total_output = 0;
    for (const ggml_tensor * tensor : weights) {
        if (ggml_xdna_moe_format_of(shared, tensor) != format) {
            format = XDNA_GEMV_FORMAT_BFP16;
        }
        total_output += uint32_t(tensor->ne[1]);
    }
    const xdna_gemv_part part = { format, total_output };
    xdna_moe_matrix      matrix;
    std::string          error;
    return xdna_moe_matrix_shape(shared.moe_overlay, 1, uint32_t(weights[0]->ne[0]), &part, 1, false, matrix, error) &&
           rows <= xdna_moe_max_rows(shared.moe_overlay, matrix);
}

bool ggml_xdna_is_shared_expert_sum(const xdna_shared & shared, const ggml_tensor * node, int depth = 0) {
    if (depth > 16 || node == nullptr || node->op != GGML_OP_ADD || node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(node)) {
        return false;
    }
    for (int side = 0; side < 2; side++) {
        const ggml_tensor * part = node->src[side];
        if (part == nullptr) {
            continue;
        }
        if (part->op == GGML_OP_MUL && ggml_xdna_shared_gate_op_taken(shared, part, depth + 1) &&
            !ggml_xdna_is_weight(node->src[1 - side])) {
            return true;
        }
        if (part->op == GGML_OP_MUL_MAT && part->src[0] != nullptr && ggml_xdna_is_shared_expert_weight(part->src[0]) &&
            ggml_xdna_mul_mat_taken(shared, part) && !ggml_xdna_is_weight(node->src[1 - side])) {
            return true;
        }
    }
    return false;
}

// whether node is the SIGMOID or scaling MUL of the scalar gate of a shared expert (qwen35moe)
bool ggml_xdna_shared_gate_op_taken(const xdna_shared & shared, const ggml_tensor * node, int depth) {
    if (depth > 16 || shared.settings.no_fuse || shared.settings.no_moe_dense || shared.settings.emulate ||
        node == nullptr || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
        return false;
    }
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        const ggml_tensor * gate_mm = node->src[0];
        return gate_mm != nullptr && gate_mm->op == GGML_OP_MUL_MAT && ggml_xdna_is_shared_gate(gate_mm->src[0]) &&
               ggml_are_same_shape(gate_mm, node) && ggml_xdna_mul_mat_taken(shared, gate_mm);
    }
    if (node->op == GGML_OP_MUL) {
        for (int side = 0; side < 2; side++) {
            const ggml_tensor * down     = node->src[side];
            const ggml_tensor * gate_sig = node->src[1 - side];
            if (down != nullptr && gate_sig != nullptr && down->op == GGML_OP_MUL_MAT && down->src[0] != nullptr &&
                ggml_xdna_is_shared_expert_weight(down->src[0]) && ggml_are_same_shape(down, node) &&
                ggml_xdna_mul_mat_taken(shared, down) && gate_sig->op == GGML_OP_UNARY && gate_sig->ne[0] == 1 &&
                gate_sig->ne[1] == node->ne[1] && gate_sig->ne[2] == 1 && gate_sig->ne[3] == 1 &&
                ggml_xdna_shared_gate_op_taken(shared, gate_sig, depth + 1)) {
                return true;
            }
        }
    }
    return false;
}

// Residual ADD where one operand comes from a taken multiplication and the other is not a static weight bias.
bool ggml_xdna_add_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (node->op != GGML_OP_ADD || node->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (a == nullptr || b == nullptr || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, node) || !ggml_are_same_shape(b, node) || !ggml_is_contiguous(a) ||
        !ggml_is_contiguous(b) || !ggml_is_contiguous(node)) {
        return false;
    }
    for (int side = 0; side < 2; side++) {
        const ggml_tensor * product = ggml_xdna_through_identities(node->src[side]);
        if (product != nullptr && product->op == GGML_OP_MUL_MAT && !ggml_xdna_is_shared_gate(product->src[0]) &&
            ggml_xdna_mul_mat_taken(shared, product) && !ggml_xdna_is_weight(node->src[1 - side])) {
            return true;
        }
        if (!shared.settings.no_moe_dense && !ggml_xdna_is_weight(node->src[1 - side]) &&
            (ggml_xdna_shared_gate_op_taken(shared, node->src[side]) ||
             ggml_xdna_is_shared_expert_sum(shared, node->src[side]))) {
            return true;
        }
    }
    return false;
}

// whether node is a CONCAT the backend takes: along dimension 1 (rows) of one sequence, 32-bit
// floats, the result one row after the other, the second operand (or a reshape of it) the result of a multiplication
// the backend takes, one row after the other, and the first one of the same rows, laid out in any way (the states of
// the short convolution of Qwen3.5, transposed, see build_conv_state)
bool ggml_xdna_concat_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (node->op != GGML_OP_CONCAT || ggml_get_op_params_i32(node, 0) != 1 || node->type != GGML_TYPE_F32 ||
        node->ne[2] != 1 || node->ne[3] != 1 || !ggml_is_contiguous(node)) {
        return false;
    }
    const ggml_tensor * head = node->src[0];
    const ggml_tensor * rest = node->src[1];
    if (head == nullptr || rest == nullptr || head->type != GGML_TYPE_F32 || rest->type != GGML_TYPE_F32 ||
        head->ne[0] != node->ne[0] || rest->ne[0] != node->ne[0] || head->ne[1] + rest->ne[1] != node->ne[1] ||
        head->ne[2] != 1 || head->ne[3] != 1 || !ggml_is_contiguous(rest)) {
        return false;
    }
    const ggml_tensor * product = ggml_xdna_through_reshapes(rest);
    return product != nullptr && product->op == GGML_OP_MUL_MAT && ggml_xdna_mul_mat_taken(shared, product);
}

// the rows of the first operand of such a CONCAT, into its first rows (the rest is the result of the
// multiplication), value by value from where they are
void ggml_xdna_concat_head(const ggml_tensor * node) {
    const ggml_tensor * head  = node->src[0];
    const int64_t       width = node->ne[0];
    float *             to    = static_cast<float *>(node->data);
    for (int64_t row = 0; row < head->ne[1]; row++) {
        for (int64_t column = 0; column < width; column++) {
            to[row * width + column] = *reinterpret_cast<const float *>(static_cast<const char *>(head->data) +
                                                                        column * head->nb[0] + row * head->nb[1]);
        }
    }
}

// whether node is an RMS_NORM the backend takes: of the residual stream (its rows come from an ADD
// or from the embeddings), 32-bit floats one row after the other; it feeds the multiplications of a layer
bool ggml_xdna_rms_norm_taken(const ggml_tensor * node) {
    const ggml_tensor * x = node->src[0];
    float               eps;
    memcpy(&eps, node->op_params, sizeof(float));
    if (node->op != GGML_OP_RMS_NORM || node->type != GGML_TYPE_F32 || x == nullptr || x->type != GGML_TYPE_F32 ||
        (x->op != GGML_OP_ADD && x->op != GGML_OP_GET_ROWS) || !ggml_are_same_shape(x, node) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(node) || eps < 0.0f) {
        return false;
    }
    const xdna_shared & shared = ggml_xdna_shared();
    const uint64_t      rows   = uint64_t(ggml_nrows(node));
    if (rows < shared.settings.min_rows && !shared.gemv_ready && !shared.moe_ready && shared.settings.full <= 0) {
        return false;
    }
    return true;
}

// the weights of node if it is the MUL of such an RMS_NORM by one weight per column (32-bit
// floats), or null
const ggml_tensor * ggml_xdna_norm_weights_of(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
        return nullptr;
    }
    for (int side = 0; side < 2; side++) {
        const ggml_tensor * norm    = node->src[side];
        const ggml_tensor * weights = node->src[1 - side];
        if (norm != nullptr && weights != nullptr && norm->op == GGML_OP_RMS_NORM && ggml_xdna_rms_norm_taken(norm) &&
            ggml_are_same_shape(norm, node) && weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights) &&
            weights->ne[0] == node->ne[0] && ggml_nelements(weights) == weights->ne[0]) {
            return weights;
        }
    }
    return nullptr;
}

// the uses of tensor in the graph graph is a part of (the counts of the whole graph)
int ggml_xdna_use_count(const struct ggml_cgraph * graph, const ggml_tensor * tensor) {
    const size_t position = ggml_hash_find(&graph->visited_hash_set, tensor);
    if (position == GGML_HASHSET_FULL || !ggml_bitset_get(graph->visited_hash_set.used, position)) {
        return 0;
    }
    return graph->use_counts[position];
}

// Whether node is a multiplication the backend takes: rows of 32-bit floats by a whole matrix of weights that
// lives in one of its buffers. Everything the conversion and the multiplication rely on is checked here.
bool ggml_xdna_mul_mat_taken(const xdna_shared & shared, const ggml_tensor * node) {
    const ggml_tensor * weights = node->src[0];
    const ggml_tensor * rows    = node->src[1];
    if (weights == nullptr || rows == nullptr) {
        return false;
    }
    if (ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(node, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (ggml_xdna_is_router(weights) && shared.settings.full <= 0) {
        return false;
    }
    if (ggml_xdna_is_shared_gate(weights) &&
        (shared.settings.no_moe_dense || shared.settings.no_fuse || shared.settings.emulate)) {
        return false;
    }
    const enum ggml_prec precision = ggml_prec_get_src(node, 1);
    if (precision != GGML_PREC_UNDEFINED && precision != GGML_PREC_Q8 && precision != GGML_PREC_Q4) {
        return false;
    }

    const ggml_tensor * weight_base = ggml_xdna_weight_tensor_base(weights);
    if (weight_base == nullptr) {
        return false;
    }
    const int64_t inputs  = weights->ne[0];
    const int64_t outputs = weights->ne[1];
    if (weights->ne[2] != 1 || weights->ne[3] != 1 || inputs < 1 || inputs > XDNA_LARGEST_SIDE || outputs < 1 ||
        outputs > XDNA_LARGEST_SIDE) {
        return false;
    }
    if (weights->type < 0 || weights->type >= GGML_TYPE_COUNT) {
        return false;
    }
    const struct ggml_type_traits * traits = ggml_get_type_traits(weights->type);
    if (weights->type != GGML_TYPE_F32 && traits->to_float == nullptr) {
        return false;
    }
    if (traits->blck_size < 1 || inputs % traits->blck_size != 0 || weights->nb[0] != traits->type_size ||
        weights->nb[1] != ggml_row_size(weights->type, inputs)) {
        return false;
    }

    if (rows->type != GGML_TYPE_F32 || rows->nb[0] != sizeof(float) || rows->ne[0] != inputs) {
        return false;
    }
    int64_t count = 1;
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (rows->ne[i] < 1 || rows->ne[i] > XDNA_LARGEST_SIDE / count) {
            return false;
        }
        count *= rows->ne[i];
    }
    const bool by_rows      = ggml_xdna_by_rows(shared, uint64_t(count), uint32_t(inputs));
    const bool moe_possible = !shared.settings.emulate && shared.moe_ready && !shared.settings.no_moe &&
                              uint64_t(count) >= shared.settings.moe_min_tokens;
    if (!shared.settings.emulate && shared.overlay.output != XDNA_GEMM_OUTPUT_F32 && ggml_xdna_gives_logits(weights) &&
        !by_rows) {
        return false;
    }
    const bool shexp_on_moe = !shared.settings.no_moe_dense && !shared.settings.no_fuse && !shared.settings.emulate &&
                              !shared.settings.moe_gemv && moe_possible &&
                              (ggml_xdna_is_shared_expert_weight(weights) || ggml_xdna_is_shared_gate(weights));
    if (uint64_t(count) < shared.settings.min_rows && shared.settings.full <= 0 && !by_rows && !shexp_on_moe) {
        return false;
    }
    if (ggml_xdna_is_shared_gate(weights) && by_rows && !moe_possible &&
        (!shared.chain_ready || shared.settings.no_chain || count != 1)) {
        return false;
    }
    if (node->type != GGML_TYPE_F32 || node->nb[0] != sizeof(float) || node->ne[0] != outputs) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (node->ne[i] != rows->ne[i]) {
            return false;
        }
    }
    return true;
}

// where the row row of a tensor starts: its dimensions after the first one, counted together
char * ggml_xdna_row_of(const ggml_tensor * tensor, uint64_t row) {
    const uint64_t side1 = uint64_t(tensor->ne[1]);
    const uint64_t side2 = uint64_t(tensor->ne[2]);
    return static_cast<char *>(tensor->data) + (row % side1) * tensor->nb[1] + (row / side1 % side2) * tensor->nb[2] +
           (row / (side1 * side2)) * tensor->nb[3];
}

void ggml_xdna_free_matrix(xdna_shared & shared, xdna_matrix & matrix);
void ggml_xdna_release_mapped_expert_pages(xdna_shared & shared, const ggml_tensor * weights);

void ggml_xdna_note_dense_cached(xdna_shared &                            shared,
                                 const std::vector<const ggml_tensor *> & weights_arr,
                                 bool                                     prompt) {
    if (shared.settings.emulate || shared.settings.copy_weights) {
        return;
    }
    for (const ggml_tensor * weights : weights_arr) {
        if (weights == nullptr || weights->data == nullptr || std::strncmp(weights->name, "blk.", 4) != 0 ||
            ggml_xdna_is_router(weights) || ggml_xdna_is_shared_gate(weights) || ggml_xdna_gives_logits(weights)) {
            continue;
        }
        if (prompt) {
            shared.prompt_cached.insert(weights->data);
        } else {
            shared.gemv_cached.insert(weights->data);
        }
        if (shared.prompt_cached.count(weights->data) != 0 && shared.gemv_cached.count(weights->data) != 0) {
            ggml_xdna_release_mapped_expert_pages(shared, weights);
        }
    }
}

// Converts matrices of weights that multiply the same rows into one matrix, one after the other along the outputs:
// their floats, piece by piece, to what the NPU reads. With one tensor, it is its matrix as it is.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
const bool XDNA_HAS_DEQUANT_AVX2_F16C = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");

__attribute__((target("avx2,f16c"))) void ggml_xdna_dequantize_q8_0_avx2(const char * src,
                                                                         float *      dst,
                                                                         uint32_t     values) {
    const uint32_t blocks = values / 32;
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t * block = reinterpret_cast<const uint8_t *>(src) + size_t(b) * 34;
        uint16_t        half  = 0;
        std::memcpy(&half, block, 2);
        const __m256 d  = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(half)));
        const char * qs = reinterpret_cast<const char *>(block + 2);
        for (uint32_t g = 0; g < 4; g++) {
            const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + g * 8));
            const __m256  q     = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            _mm256_storeu_ps(dst + b * 32 + g * 8, _mm256_mul_ps(q, d));
        }
    }
}

__attribute__((target("avx2,f16c"))) void ggml_xdna_dequantize_q6_k_avx2(const char * src,
                                                                         float *      dst,
                                                                         uint32_t     values) {
    const uint32_t blocks = values / 256;
    const __m256i  mask4  = _mm256_set1_epi8(0x0f);
    const __m256i  mask2  = _mm256_set1_epi8(0x03);
    const __m256i  bias32 = _mm256_set1_epi8(32);
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t * block = reinterpret_cast<const uint8_t *>(src) + size_t(b) * 210;
        uint16_t        half  = 0;
        std::memcpy(&half, block + 208, 2);
        const float    d  = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half)));
        const int8_t * sc = reinterpret_cast<const int8_t *>(block + 192);
        for (uint32_t h = 0; h < 2; h++) {
            const __m256i ql0  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(block + 64 * h));
            const __m256i ql1  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(block + 64 * h + 32));
            const __m256i qh   = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(block + 128 + 32 * h));
            const __m256i q[4] = {
                _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql0, mask4), _mm256_slli_epi16(_mm256_and_si256(qh, mask2), 4)),
                    bias32),
                _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql1, mask4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask2), 4)),
                    bias32),
                _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask2), 4)),
                    bias32),
                _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask2), 4)),
                    bias32),
            };
            float *        out  = dst + b * 256 + h * 128;
            const int8_t * sc_h = sc + h * 8;
            for (uint32_t k = 0; k < 4; k++) {
                const __m128i lo16 = _mm256_castsi256_si128(q[k]);
                const __m128i hi16 = _mm256_extracti128_si256(q[k], 1);
                const __m256  s0   = _mm256_set1_ps(d * float(sc_h[2 * k]));
                const __m256  s1   = _mm256_set1_ps(d * float(sc_h[2 * k + 1]));
                _mm256_storeu_ps(out + 32 * k, _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16))));
                _mm256_storeu_ps(out + 32 * k + 8,
                                 _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8)))));
                _mm256_storeu_ps(out + 32 * k + 16, _mm256_mul_ps(s1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16))));
                _mm256_storeu_ps(out + 32 * k + 24,
                                 _mm256_mul_ps(s1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8)))));
            }
        }
    }
}

__attribute__((target("avx2,f16c"))) void ggml_xdna_dequantize_q5_1_avx2(const char * src,
                                                                         float *      dst,
                                                                         uint32_t     values) {
    const uint32_t blocks  = values / 32;
    const __m128i  mask4   = _mm_set1_epi8(0x0f);
    const __m256i  bit4    = _mm256_set1_epi32(0x10);
    const __m256i  shifts0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i  shifts1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i  shifts2 = _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23);
    const __m256i  shifts3 = _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t * block  = reinterpret_cast<const uint8_t *>(src) + size_t(b) * 24;
        uint32_t        dm     = 0;
        uint32_t        qh_raw = 0;
        std::memcpy(&dm, block, 4);
        std::memcpy(&qh_raw, block + 4, 4);
        const __m128  pair = _mm_cvtph_ps(_mm_cvtsi32_si128(int(dm)));
        const __m256  d    = _mm256_broadcastss_ps(pair);
        const __m256  m    = _mm256_broadcastss_ps(_mm_shuffle_ps(pair, pair, 0x55));
        const __m256i qh   = _mm256_set1_epi32(int(qh_raw));
        const __m128i qs   = _mm_loadu_si128(reinterpret_cast<const __m128i *>(block + 8));
        const __m128i lo16 = _mm_and_si128(qs, mask4);
        const __m128i hi16 = _mm_and_si128(_mm_srli_epi16(qs, 4), mask4);
        const __m256i q0   = _mm256_or_si256(
            _mm256_cvtepu8_epi32(lo16), _mm256_and_si256(_mm256_slli_epi32(_mm256_srlv_epi32(qh, shifts0), 4), bit4));
        const __m256i q1 =
            _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8)),
                            _mm256_and_si256(_mm256_slli_epi32(_mm256_srlv_epi32(qh, shifts1), 4), bit4));
        const __m256i q2 = _mm256_or_si256(
            _mm256_cvtepu8_epi32(hi16), _mm256_and_si256(_mm256_slli_epi32(_mm256_srlv_epi32(qh, shifts2), 4), bit4));
        const __m256i q3 =
            _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8)),
                            _mm256_and_si256(_mm256_slli_epi32(_mm256_srlv_epi32(qh, shifts3), 4), bit4));
        float * out = dst + b * 32;
        _mm256_storeu_ps(out + 0, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q0), d), m));
        _mm256_storeu_ps(out + 8, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q1), d), m));
        _mm256_storeu_ps(out + 16, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q2), d), m));
        _mm256_storeu_ps(out + 24, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q3), d), m));
    }
}

__attribute__((target("avx2"))) void ggml_xdna_dequantize_bf16_avx2(const char * src, float * dst, uint32_t values) {
    const uint16_t * halves = reinterpret_cast<const uint16_t *>(src);
    uint32_t         i      = 0;
    for (; i + 8 <= values; i += 8) {
        const __m128i raw  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(halves + i));
        const __m256i bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(bits));
    }
    for (; i < values; i++) {
        const uint32_t bits = uint32_t(halves[i]) << 16;
        std::memcpy(dst + i, &bits, sizeof(float));
    }
}
#endif

void ggml_xdna_dequantize_weight_row(ggml_type type, const char * from, float * dst, uint32_t values) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, from, size_t(values) * sizeof(float));
        return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (XDNA_HAS_DEQUANT_AVX2_F16C) {
        if (type == GGML_TYPE_Q8_0) {
            ggml_xdna_dequantize_q8_0_avx2(from, dst, values);
            return;
        }
        if (type == GGML_TYPE_Q6_K) {
            ggml_xdna_dequantize_q6_k_avx2(from, dst, values);
            return;
        }
        if (type == GGML_TYPE_Q5_1) {
            ggml_xdna_dequantize_q5_1_avx2(from, dst, values);
            return;
        }
        if (type == GGML_TYPE_BF16) {
            ggml_xdna_dequantize_bf16_avx2(from, dst, values);
            return;
        }
    }
#endif
    ggml_get_type_traits(type)->to_float(from, dst, values);
}

bool ggml_xdna_convert(xdna_shared &                            shared,
                       xdna_backend &                           backend,
                       const std::vector<const ggml_tensor *> & weights_arr,
                       xdna_matrix &                            matrix,
                       std::string &                            error,
                       bool                                     reuse = false) {
    const double   start   = ggml_xdna_now_ms();
    const uint32_t inputs  = uint32_t(weights_arr[0]->ne[0]);
    uint32_t       outputs = 0;
    matrix.types.clear();
    matrix.outputs_arr.clear();
    for (const ggml_tensor * weights : weights_arr) {
        matrix.types.push_back(weights->type);
        matrix.outputs_arr.push_back(uint32_t(weights->ne[1]));
        outputs += uint32_t(weights->ne[1]);
    }
    const auto ranges_k = ggml_xdna_ranges(inputs, shared.max_inputs);
    const auto ranges_n =
        shared.settings.no_overlap ?
            ggml_xdna_ranges_of_members(matrix.outputs_arr, shared.max_outputs) :
            ggml_xdna_ranges_for_overlap(matrix.outputs_arr,
                                         ggml_xdna_ranges_of_members(matrix.outputs_arr, shared.max_outputs),
                                         shared.max_outputs);
    xdna_workers & workers = shared.runner.get_workers();

    matrix.inputs            = inputs;
    matrix.outputs           = outputs;
    matrix.ranges_k          = uint32_t(ranges_k.size());
    matrix.ranges_n          = uint32_t(ranges_n.size());
    const size_t pieces_need = ranges_k.size() * ranges_n.size();
    if (reuse && matrix.pieces.size() > pieces_need) {
        for (size_t k = pieces_need; k < matrix.pieces.size(); k++) {
            shared.runner.free_weights(matrix.pieces[k].weights);
        }
    }
    matrix.pieces.resize(pieces_need);

    const bool allow_comp =
        !shared.settings.emulate && shared.overlay.comp_b == 1 && shared.settings.prompt_format != 0;
    const bool want_q8   = allow_comp && shared.settings.prompt_format == 2;
    const bool want_q6_k = allow_comp && shared.settings.prompt_format == 1;

    for (size_t range_n = 0; range_n < ranges_n.size(); range_n++) {
        const uint32_t first_output = ranges_n[range_n].first;
        const uint32_t count        = ranges_n[range_n].second;
        const uint32_t tasks        = (count + XDNA_ROWS_PER_TASK - 1) / XDNA_ROWS_PER_TASK;

        xdna_prompt_format prompt_fmt = XDNA_PROMPT_FORMAT_BFP16;
        if (want_q6_k || want_q8) {
            const ggml_type expected_type = want_q6_k ? GGML_TYPE_Q6_K : GGML_TYPE_Q8_0;
            const uint32_t  block_align   = want_q6_k ? 256u : 32u;
            const uint32_t  len_align     = want_q6_k ? 512u : 128u;
            bool            all_match     = true;
            uint32_t        member_start  = 0;
            for (size_t m = 0; all_match && m < weights_arr.size(); m++) {
                const uint32_t member_end = member_start + matrix.outputs_arr[m];
                if (member_end > first_output && member_start < first_output + count) {
                    all_match = weights_arr[m]->type == expected_type;
                }
                member_start = member_end;
            }
            for (size_t range_k = 0; all_match && range_k < ranges_k.size(); range_k++) {
                all_match = ranges_k[range_k].first % block_align == 0 && ranges_k[range_k].second % len_align == 0;
            }
            if (all_match) {
                prompt_fmt = want_q6_k ? XDNA_PROMPT_FORMAT_Q6_K : XDNA_PROMPT_FORMAT_Q8_0;
            }
        }

        if (prompt_fmt != XDNA_PROMPT_FORMAT_BFP16) {
            for (size_t range_k = 0; range_k < ranges_k.size(); range_k++) {
                const uint32_t first_input = ranges_k[range_k].first;
                const uint32_t length      = ranges_k[range_k].second;
                xdna_piece &   piece       = matrix.pieces[range_k * ranges_n.size() + range_n];
                piece.first_input          = first_input;
                piece.inputs               = length;
                piece.first_output         = first_output;
                piece.outputs              = count;
                auto row_ptr_fn            = [&](uint32_t in_row) -> const uint8_t * {
                    uint32_t output = first_output + in_row;
                    size_t   member = 0;
                    while (output >= matrix.outputs_arr[member]) {
                        output -= matrix.outputs_arr[member];
                        member++;
                    }
                    const ggml_tensor * weights    = weights_arr[member];
                    const uint32_t      block_size = uint32_t(ggml_blck_size(weights->type));
                    const size_t        type_size  = ggml_type_size(weights->type);
                    return static_cast<const uint8_t *>(weights->data) + size_t(output) * weights->nb[1] +
                           size_t(first_input / block_size) * type_size;
                };
                if (!shared.runner.load_weights_compressed(prompt_fmt, row_ptr_fn, count, length, piece.weights, error,
                                                           reuse)) {
                    ggml_xdna_free_matrix(shared, matrix);
                    return false;
                }
            }
            continue;
        }

        bool can_read_rows_direct = !shared.settings.emulate;
        for (size_t range_k = 0; can_read_rows_direct && range_k < ranges_k.size(); range_k++) {
            for (const ggml_tensor * weights : weights_arr) {
                const int64_t block_size = ggml_blck_size(weights->type);
                if (block_size <= 0 || ranges_k[range_k].first % uint32_t(block_size) != 0 ||
                    ranges_k[range_k].second % uint32_t(block_size) != 0) {
                    can_read_rows_direct = false;
                }
            }
        }
        if (can_read_rows_direct) {
            for (size_t range_k = 0; range_k < ranges_k.size(); range_k++) {
                const uint32_t first_input = ranges_k[range_k].first;
                const uint32_t length      = ranges_k[range_k].second;
                xdna_piece &   piece       = matrix.pieces[range_k * ranges_n.size() + range_n];
                piece.first_input          = first_input;
                piece.inputs               = length;
                piece.first_output         = first_output;
                piece.outputs              = count;
                auto read_row_fn           = [&](uint32_t in_row, float * dst) {
                    uint32_t output = first_output + in_row;
                    size_t   member = 0;
                    while (output >= matrix.outputs_arr[member]) {
                        output -= matrix.outputs_arr[member];
                        member++;
                    }
                    const ggml_tensor * weights    = weights_arr[member];
                    const uint32_t      block_size = uint32_t(ggml_blck_size(weights->type));
                    const size_t        type_size  = ggml_type_size(weights->type);
                    const char * from = static_cast<const char *>(weights->data) + size_t(output) * weights->nb[1] +
                                        size_t(first_input / block_size) * type_size;
                    ggml_xdna_dequantize_weight_row(weights->type, from, dst, length);
                };
                if (!shared.runner.load_weights_rows(read_row_fn, count, length, XDNA_ROUNDING, piece.weights, error,
                                                     reuse)) {
                    ggml_xdna_free_matrix(shared, matrix);
                    return false;
                }
            }
            continue;
        }

        // the outputs of the range, as rows of floats, each from the tensor it belongs to; the floats of one tensor
        // of floats are used where they are
        const float * floats = nullptr;
        if (weights_arr.size() == 1 && weights_arr[0]->type == GGML_TYPE_F32) {
            floats = reinterpret_cast<const float *>(static_cast<const char *>(weights_arr[0]->data) +
                                                     size_t(first_output) * weights_arr[0]->nb[1]);
        } else {
            backend.floats.resize(size_t(count) * inputs);
            workers.for_each(tasks, [&](uint32_t task) {
                const uint32_t last = std::min(count, (task + 1) * XDNA_ROWS_PER_TASK);
                for (uint32_t row = task * XDNA_ROWS_PER_TASK; row < last; row++) {
                    uint32_t output = first_output + row;
                    size_t   member = 0;
                    while (output >= matrix.outputs_arr[member]) {
                        output -= matrix.outputs_arr[member];
                        member++;
                    }
                    const ggml_tensor * weights = weights_arr[member];
                    const char * from = static_cast<const char *>(weights->data) + size_t(output) * weights->nb[1];
                    float *      to   = backend.floats.data() + size_t(row) * inputs;
                    if (weights->type == GGML_TYPE_F32) {
                        std::memcpy(to, from, size_t(inputs) * sizeof(float));
                    } else {
                        ggml_get_type_traits(weights->type)->to_float(from, to, inputs);
                    }
                }
            });
            floats = backend.floats.data();
        }

        for (size_t range_k = 0; range_k < ranges_k.size(); range_k++) {
            const uint32_t first_input = ranges_k[range_k].first;
            const uint32_t length      = ranges_k[range_k].second;
            const float *  part        = floats;
            if (ranges_k.size() > 1) {
                backend.part_b.resize(size_t(count) * length);
                for (uint32_t row = 0; row < count; row++) {
                    std::memcpy(backend.part_b.data() + size_t(row) * length,
                                floats + size_t(row) * inputs + first_input, length * sizeof(float));
                }
                part = backend.part_b.data();
            }

            xdna_piece & piece = matrix.pieces[range_k * ranges_n.size() + range_n];
            piece.first_input  = first_input;
            piece.inputs       = length;
            piece.first_output = first_output;
            piece.outputs      = count;
            bool ok            = true;
            if (shared.settings.emulate) {
                const size_t      row_bytes = size_t(ggml_xdna_blocks_of(length)) * XDNA_BFP16_BYTES;
                std::atomic<bool> finite(true);
                piece.blocks_arr.resize(size_t(count) * row_bytes);
                workers.for_each(tasks, [&](uint32_t task) {
                    const uint32_t first = task * XDNA_ROWS_PER_TASK;
                    const uint32_t rows  = std::min(count, first + XDNA_ROWS_PER_TASK) - first;
                    if (!ggml_xdna_encode_rows(part + size_t(first) * length, rows, length,
                                               piece.blocks_arr.data() + size_t(first) * row_bytes)) {
                        finite = false;
                    }
                });
                ok = finite;
                if (!ok) {
                    error = "the weights have a value that is not finite";
                }
            } else {
                ok = shared.runner.load_weights(part, count, length, XDNA_ROUNDING, piece.weights, error, reuse);
            }
            if (!ok) {
                ggml_xdna_free_matrix(shared, matrix);
                return false;
            }
        }
    }

    std::string names;
    for (const ggml_tensor * weights : weights_arr) {
        names += (names.empty() ? "" : " + ") + std::string(weights->name) + " (" + ggml_type_name(weights->type) + ")";
    }
    GGML_LOG_DEBUG("%s: weights %s: %u inputs, %u outputs, %zu pieces\n", XDNA_NAME, names.c_str(), inputs, outputs,
                   matrix.pieces.size());
    backend.totals.n_matrices += weights_arr.size();
    backend.totals.weights += uint64_t(inputs) * outputs;
    backend.totals.weights_ms += ggml_xdna_now_ms() - start;
    return true;
}

// The converted matrix of some tensors of weights: the one kept from before or, the first time, a new one. What is
// not the weights of a model is converted into temporary, which the caller frees: it may change between graphs.
xdna_matrix * ggml_xdna_matrix_of(xdna_shared &                            shared,
                                  xdna_backend &                           backend,
                                  const std::vector<const ggml_tensor *> & weights_arr,
                                  xdna_matrix &                            temporary,
                                  std::string &                            error,
                                  uint32_t                                 stream_slot = 0) {
    std::vector<const void *> key;
    bool                      kept          = true;
    uint64_t                  outputs_total = 0;
    for (const ggml_tensor * weights : weights_arr) {
        const ggml_backend_buffer_t buf = weights->buffer != nullptr ?
                                              weights->buffer :
                                              (weights->view_src != nullptr ? weights->view_src->buffer : nullptr);
        ggml_xdna_push_weight_key(key, weights);
        kept = kept && buf != nullptr && ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        outputs_total += uint64_t(weights->ne[1]);
    }
    if (!kept) {
        return ggml_xdna_convert(shared, backend, weights_arr, temporary, error) ? &temporary : nullptr;
    }
    const auto found = shared.matrices_map.find(key);
    if (found != shared.matrices_map.end()) {
        xdna_matrix & matrix = found->second;
        bool same = matrix.inputs == uint32_t(weights_arr[0]->ne[0]) && matrix.types.size() == weights_arr.size();
        for (size_t i = 0; same && i < weights_arr.size(); i++) {
            same = matrix.types[i] == weights_arr[i]->type && matrix.outputs_arr[i] == uint32_t(weights_arr[i]->ne[1]);
        }
        if (same) {
            return &matrix;
        }
        ggml_xdna_free_matrix(shared, matrix);
        shared.matrices_map.erase(found);
    }
    for (uint32_t s = 0; s < 2; s++) {
        if (shared.stream_keys[s] == key) {
            xdna_matrix & matrix = shared.stream_matrices[s];
            bool same = matrix.inputs == uint32_t(weights_arr[0]->ne[0]) && matrix.types.size() == weights_arr.size();
            for (size_t i = 0; same && i < weights_arr.size(); i++) {
                same =
                    matrix.types[i] == weights_arr[i]->type && matrix.outputs_arr[i] == uint32_t(weights_arr[i]->ne[1]);
            }
            if (same) {
                return &matrix;
            }
        }
    }
    const bool want_comp = shared.settings.prompt_format == 1 && shared.overlay.comp_b == 1 &&
                           weights_arr[0]->type == GGML_TYPE_Q6_K && weights_arr[0]->ne[0] % 512 == 0;
    const uint64_t bfp16_bytes    = (uint64_t(weights_arr[0]->ne[0]) * outputs_total / 8 * 9) * (want_comp ? 3 : 4) / 4;
    const uint64_t chain_reserved = shared.cached_chain_bytes + (512ull << 20);
    const bool     cache_static =
        shared.settings.dense_total_limit == 0 ||
        (shared.settings.dense_total_limit > chain_reserved &&
         shared.cached_prompt_bytes + bfp16_bytes <= shared.settings.dense_total_limit - chain_reserved);
    if (!cache_static) {
        const uint32_t slot = std::min<uint32_t>(1, stream_slot);
        shared.stream_keys[slot].clear();
        if (!ggml_xdna_convert(shared, backend, weights_arr, shared.stream_matrices[slot], error, true)) {
            return nullptr;
        }
        shared.stream_keys[slot] = std::move(key);
        return &shared.stream_matrices[slot];
    }
    xdna_matrix matrix;
    if (!ggml_xdna_convert(shared, backend, weights_arr, matrix, error)) {
        return nullptr;
    }
    shared.cached_prompt_bytes += bfp16_bytes;
    ggml_xdna_note_dense_cached(shared, weights_arr, true);
    return &shared.matrices_map.emplace(std::move(key), std::move(matrix)).first->second;
}

// The format a tensor of weights goes in to the overlay for generating tokens: Q4_K, Q5_K and Q6_K as they are, which
// the cores decode themselves (from half to three quarters of the bytes of bfp16), when the overlay takes them; any
// other type converted to bfp16.
xdna_gemv_format ggml_xdna_gemv_format_of(const xdna_shared & shared, const ggml_tensor * weights) {
    xdna_gemv_format format = XDNA_GEMV_FORMAT_BFP16;
    if (weights->type == GGML_TYPE_Q4_K) {
        format = XDNA_GEMV_FORMAT_Q4_K;
    } else if (weights->type == GGML_TYPE_Q5_K) {
        format = XDNA_GEMV_FORMAT_Q5_K;
    } else if (weights->type == GGML_TYPE_Q6_K) {
        format = XDNA_GEMV_FORMAT_Q6_K;
    } else if (weights->type == GGML_TYPE_Q8_0) {
        format = XDNA_GEMV_FORMAT_Q8_0;
    }
    const bool    taken  = shared.chain_ready ? shared.chain_overlay.takes(format) : shared.gemv_overlay.takes(format);
    const int64_t step_k = format == XDNA_GEMV_FORMAT_Q8_0 ? 32 : 256;
    if (format != XDNA_GEMV_FORMAT_BFP16 && (!taken || weights->ne[0] % step_k != 0)) {
        format = XDNA_GEMV_FORMAT_BFP16;
    }
    return format;
}

// The same as ggml_xdna_convert for the overlay for generating tokens: every tensor is a member in its format, and the members
// of one format one after another are a segment, which the runner converts one stream at a time. When the tensors
// make more segments than a command takes, they all go in bfp16. With the chained overlay, two tensors are two
// segments whatever their formats (a SwiGLU needs its gate and its up apart, see ggml_xdna_feed_forward), and more tensors go
// as with the other one; a matrix takes 4 segments, in two phases of its command.
bool ggml_xdna_gemv_convert(xdna_shared &                            shared,
                            xdna_backend &                           backend,
                            const std::vector<const ggml_tensor *> & weights_arr,
                            xdna_gemv_matrix &                       matrix,
                            std::string &                            error) {
    const double   start   = ggml_xdna_now_ms();
    const uint32_t inputs  = uint32_t(weights_arr[0]->ne[0]);
    uint32_t       outputs = 0;
    matrix.types.clear();
    matrix.outputs_arr.clear();
    std::vector<xdna_gemv_format> formats_arr;
    uint32_t                      n_segments = 0;
    for (const ggml_tensor * weights : weights_arr) {
        matrix.types.push_back(weights->type);
        matrix.outputs_arr.push_back(uint32_t(weights->ne[1]));
        outputs += uint32_t(weights->ne[1]);
        formats_arr.push_back(ggml_xdna_gemv_format_of(shared, weights));
        n_segments += formats_arr.size() == 1 || formats_arr[formats_arr.size() - 2] != formats_arr.back() ? 1 : 0;
    }
    const bool     apart        = shared.chain_ready && weights_arr.size() <= XDNA_CHAIN_SEGMENTS_MAX;
    const uint32_t segments_max = shared.chain_ready ? XDNA_GEMV_SEGMENTS_MAX : shared.gemv_overlay.n_segments;
    if (n_segments > segments_max) {
        std::fill(formats_arr.begin(), formats_arr.end(), XDNA_GEMV_FORMAT_BFP16);
    }
    matrix.inputs          = inputs;
    matrix.outputs         = outputs;
    xdna_workers & workers = shared.runner.get_workers();

    std::vector<xdna_gemv_member> members;
    std::string                   formats;
    for (size_t i = 0; i < weights_arr.size(); i++) {
        const ggml_tensor * weights = weights_arr[i];
        xdna_gemv_member    member;
        member.format  = formats_arr[i];
        member.outputs = uint32_t(weights->ne[1]);
        if (formats_arr[i] == XDNA_GEMV_FORMAT_BFP16) {
            member.rows_fn = [weights, inputs, &workers](uint32_t first, uint32_t count, void * in_to) {
                const uint32_t tasks = (count + XDNA_ROWS_PER_TASK - 1) / XDNA_ROWS_PER_TASK;
                workers.for_each(tasks, [&](uint32_t task) {
                    const uint32_t last = std::min(count, (task + 1) * XDNA_ROWS_PER_TASK);
                    for (uint32_t row = task * XDNA_ROWS_PER_TASK; row < last; row++) {
                        const char * from =
                            static_cast<const char *>(weights->data) + size_t(first + row) * weights->nb[1];
                        float * to = static_cast<float *>(in_to) + size_t(row) * inputs;
                        if (weights->type == GGML_TYPE_F32) {
                            std::memcpy(to, from, size_t(inputs) * sizeof(float));
                        } else {
                            ggml_get_type_traits(weights->type)->to_float(from, to, inputs);
                        }
                    }
                });
                return true;
            };
        } else {
            member.rows_fn = [weights, inputs](uint32_t first, uint32_t count, void * in_to) {
                const size_t row_bytes = ggml_row_size(weights->type, inputs);
                for (uint32_t row = 0; row < count; row++) {
                    std::memcpy(static_cast<char *>(in_to) + size_t(row) * row_bytes,
                                static_cast<const char *>(weights->data) + size_t(first + row) * weights->nb[1],
                                row_bytes);
                }
                return true;
            };
        }
        formats += std::string(i == 0 ? "" : " ") + xdna_gemv_format_name(formats_arr[i]);
        members.push_back(std::move(member));
    }
    const bool loaded = shared.chain_ready ?
                            shared.runner.load_chain_matrix(members, inputs, apart, matrix.chain_weights, error) :
                            shared.runner.load_gemv_matrix(members, inputs, matrix.weights, error);
    if (!loaded) {
        return false;
    }
    backend.totals.n_matrices++;
    backend.totals.weights += uint64_t(inputs) * outputs;
    backend.totals.weights_ms += ggml_xdna_now_ms() - start;
    GGML_LOG_DEBUG("%s: %s and %zu more taken for generating tokens (%s)\n", XDNA_NAME, weights_arr[0]->name,
                   weights_arr.size() - 1, formats.c_str());
    return true;
}

// The same as ggml_xdna_matrix_of for the overlay for generating tokens.
xdna_gemv_matrix * ggml_xdna_gemv_matrix_of(xdna_shared &                            shared,
                                            xdna_backend &                           backend,
                                            const std::vector<const ggml_tensor *> & weights_arr,
                                            xdna_gemv_matrix &                       temporary,
                                            std::string &                            error) {
    std::vector<const void *> key;
    bool                      kept = true;
    for (const ggml_tensor * weights : weights_arr) {
        const ggml_backend_buffer_t buf = weights->buffer != nullptr ?
                                              weights->buffer :
                                              (weights->view_src != nullptr ? weights->view_src->buffer : nullptr);
        ggml_xdna_push_weight_key(key, weights);
        kept = kept && buf != nullptr && ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    }
    if (!kept) {
        return ggml_xdna_gemv_convert(shared, backend, weights_arr, temporary, error) ? &temporary : nullptr;
    }
    const auto found = shared.gemv_matrices.find(key);
    if (found != shared.gemv_matrices.end()) {
        xdna_gemv_matrix & matrix = found->second;
        bool same = matrix.inputs == uint32_t(weights_arr[0]->ne[0]) && matrix.types.size() == weights_arr.size();
        for (size_t i = 0; same && i < weights_arr.size(); i++) {
            same = matrix.types[i] == weights_arr[i]->type && matrix.outputs_arr[i] == uint32_t(weights_arr[i]->ne[1]);
        }
        if (same) {
            return &matrix;
        }
        const uint64_t old_bytes  = matrix.weights.buffer.size + matrix.chain_weights.buffer.size;
        shared.cached_chain_bytes = shared.cached_chain_bytes > old_bytes ? shared.cached_chain_bytes - old_bytes : 0;
        ggml_xdna_free_gemv_matrix(shared, matrix);
        shared.gemv_matrices.erase(found);
    }
    xdna_gemv_matrix matrix;
    if (!ggml_xdna_gemv_convert(shared, backend, weights_arr, matrix, error)) {
        return nullptr;
    }
    shared.cached_chain_bytes += matrix.weights.buffer.size + matrix.chain_weights.buffer.size;
    ggml_xdna_note_dense_cached(shared, weights_arr, false);
    return &shared.gemv_matrices.emplace(std::move(key), std::move(matrix)).first->second;
}

// The rows of a, count of them (1 to 8), by a matrix converted for generating tokens, into the targets of its
// outputs (targets, counted from the first output of the matrix): one command, or a few when the rows do not fit in
// one (ggml_xdna_rows_per_command), each with its rows and the same targets moved down by them.
bool ggml_xdna_multiply_rows(xdna_shared &                         shared,
                             xdna_backend &                        backend,
                             const float *                         in_a,
                             uint64_t                              count,
                             const xdna_gemv_matrix &              matrix,
                             const std::vector<xdna_gemm_target> & targets,
                             std::string &                         error) {
    const uint64_t each = ggml_xdna_rows_per_command(shared, count, matrix.inputs);
    if (each == 0) {
        error = std::to_string(count) + " rows of " + std::to_string(matrix.inputs) +
                " values do not fit in the overlay for generating tokens";
        return false;
    }
    std::vector<xdna_gemm_target> moved(targets);
    for (uint64_t first = 0; first < count; first += each) {
        const uint64_t rows = std::min(each, count - first);
        for (size_t t = 0; t < targets.size(); t++) {
            moved[t].data = targets[t].data + first * targets[t].stride;
        }
        backend.totals.commands++;
        backend.totals.commands_rows++;
        backend.totals.split_rows += first > 0 ? 1 : 0;
        xdna_gemm_times times;
        const float *   a    = in_a + first * matrix.inputs;
        const bool      done = shared.chain_ready ?
                                   shared.runner.chain_multiply_rows(a, uint32_t(rows), matrix.inputs, matrix.chain_weights,
                                                                     moved.data(), uint32_t(moved.size()), times, error) :
                                   shared.runner.multiply_rows(a, uint32_t(rows), matrix.inputs, matrix.weights,
                                                               moved.data(), uint32_t(moved.size()), times, error);
        if (!done) {
            return false;
        }
        backend.totals.plan_ms += times.plan_ms;
        backend.totals.pack_ms += times.pack_ms;
        backend.totals.npu_ms += times.npu_ms;
        backend.totals.npu_rows_ms += times.npu_ms;
        backend.totals.unpack_ms += times.unpack_ms;
        backend.totals.flush_ms += times.flush_ms;
    }
    return true;
}

// the target that takes the output output, or none
const xdna_gemm_target * ggml_xdna_target_of(const xdna_gemm_target * targets, uint32_t in_targets, uint32_t output) {
    for (uint32_t i = 0; i < in_targets; i++) {
        if (output >= targets[i].first && output - targets[i].first < targets[i].count) {
            return &targets[i];
        }
    }
    return nullptr;
}

// What the NPU computes for rows rows and a piece of weights, on the processor, into the targets of its outputs.
bool ggml_xdna_emulate(xdna_shared &            shared,
                       xdna_backend &           backend,
                       const float *            a,
                       uint32_t                 rows,
                       const xdna_piece &       piece,
                       const xdna_gemm_target * targets,
                       uint32_t                 in_targets,
                       std::string &            error) {
    // the rows, rounded as the NPU would read them; the last block of each is filled with zeros, which add nothing
    double         start  = ggml_xdna_now_ms();
    const uint32_t blocks = ggml_xdna_blocks_of(piece.inputs);
    const uint32_t padded = (blocks * XDNA_BFP16_VALUES + 15) / 16 * 16;  // a multiple of what ggml_xdna_dot takes
    std::vector<uint8_t> encoded(size_t(blocks) * XDNA_BFP16_BYTES);
    backend.rounded.assign(size_t(rows) * padded, 0.0f);
    for (uint32_t row = 0; row < rows; row++) {
        if (!ggml_xdna_encode_rows(a + size_t(row) * piece.inputs, 1, piece.inputs, encoded.data())) {
            error = "a row has a value that is not finite";
            return false;
        }
        ggml_xdna_decode_blocks(encoded.data(), blocks, backend.rounded.data() + size_t(row) * padded);
    }
    backend.totals.pack_ms += ggml_xdna_now_ms() - start;

    start                 = ggml_xdna_now_ms();
    const float * rounded = backend.rounded.data();
    // the sums, rounded as the overlay gives them back
    const bool    to_bf16 = shared.overlay.output == XDNA_GEMM_OUTPUT_BF16;
    auto          work_fn = [&](uint32_t first, uint32_t last) {
        std::vector<float> weights(padded, 0.0f);
        for (uint32_t output = first; output < last; output++) {
            const xdna_gemm_target * target = ggml_xdna_target_of(targets, in_targets, output);
            if (target == nullptr) {
                continue;
            }
            float * to = target->data + (output - target->first);
            ggml_xdna_decode_blocks(piece.blocks_arr.data() + size_t(output) * blocks * XDNA_BFP16_BYTES, blocks,
                                             weights.data());
            for (uint32_t row = 0; row < rows; row++) {
                const float sum = ggml_xdna_dot(rounded + size_t(row) * padded, weights.data(), padded);
                to[size_t(row) * target->stride] = to_bf16 ? xdna_bf16_to_float(xdna_bf16_from_float(sum)) : sum;
            }
        }
    };
    if (uint64_t(rows) * piece.outputs * padded < XDNA_THREADED_WORK) {
        work_fn(0, piece.outputs);
    } else {
        // some outputs for every thread, and several turns for each, so that none is left waiting for the slowest
        const uint32_t tasks = std::min(piece.outputs, shared.runner.get_workers().get_threads() * 4);
        shared.runner.get_workers().for_each(tasks, [&](uint32_t task) {
            work_fn(uint32_t(uint64_t(piece.outputs) * task / tasks),
                    uint32_t(uint64_t(piece.outputs) * (task + 1) / tasks));
        });
    }
    // In block floating point every 8 rows of an output share an exponent, from the first row on, as the cores give
    // the 8 x 8 sums of a multiply transposed: 8 tokens of one output have values of a similar size.
    if (shared.overlay.output == XDNA_GEMM_OUTPUT_BFP16) {
        for (uint32_t output = 0; output < piece.outputs; output++) {
            const xdna_gemm_target * target = ggml_xdna_target_of(targets, in_targets, output);
            if (target == nullptr) {
                continue;
            }
            float * base = target->data + (output - target->first);
            for (uint32_t group = 0; group < rows; group += XDNA_BFP16_VALUES) {
                float values[XDNA_BFP16_VALUES] = {};
                for (uint32_t i = 0; i < XDNA_BFP16_VALUES && group + i < rows; i++) {
                    values[i] = base[size_t(group + i) * target->stride];
                }
                uint8_t block[XDNA_BFP16_BYTES];
                if (!xdna_bfp16_encode_nearest(values, XDNA_BFP16_VALUES, 1, block)) {
                    error = "a result is not finite";
                    return false;
                }
                xdna_bfp16_decode(block, values);
                for (uint32_t i = 0; i < XDNA_BFP16_VALUES && group + i < rows; i++) {
                    base[size_t(group + i) * target->stride] = values[i];
                }
            }
        }
    }
    backend.totals.npu_ms += ggml_xdna_now_ms() - start;
    return true;
}

// Sums over the inputs of a[row][input] * weights[output][input], for one piece of weights, into the targets of
// its outputs (counted from the first output of the piece).
bool ggml_xdna_multiply_piece(xdna_shared &            shared,
                              xdna_backend &           backend,
                              const float *            a,
                              uint32_t                 rows,
                              const xdna_piece &       piece,
                              const xdna_gemm_target * targets,
                              uint32_t                 in_targets,
                              std::string &            error) {
    backend.totals.commands++;
    if (shared.settings.emulate) {
        return ggml_xdna_emulate(shared, backend, a, rows, piece, targets, in_targets, error);
    }
    xdna_gemm_times times;
    if (!shared.runner.multiply(a, rows, piece.weights, XDNA_ROUNDING, targets, in_targets, times, error)) {
        return false;
    }
    backend.totals.plan_ms += times.plan_ms;
    backend.totals.pack_ms += times.pack_ms;
    backend.totals.npu_ms += times.npu_ms;
    backend.totals.unpack_ms += times.unpack_ms;
    backend.totals.flush_ms += times.flush_ms;
    return true;
}

void ggml_xdna_drain_early_packed(xdna_shared & shared, xdna_backend & backend) {
    if (backend.packed.early_sent.valid) {
        xdna_gemm_times ignored_times;
        std::string     ignored_error;
        shared.runner.finish_packed(backend.packed.early_sent, nullptr, 0, false, ignored_times, ignored_error, false);
    }
    backend.packed = xdna_backend::xdna_packed();
}

// The rows of a, count of them, by a converted matrix, into the targets of its outputs (backend.targets, sorted
// and not overlapping): in commands of XDNA_ROWS_PER_COMMAND rows at most and piece by piece. The pieces along the
// outputs fill different results, and the ones along the inputs add up.
bool ggml_xdna_multiply(xdna_shared &               shared,
                        xdna_backend &              backend,
                        const float *               a,
                        uint64_t                    count,
                        const xdna_matrix &         matrix,
                        std::string &               error,
                        const xdna_row_norm *       norm       = nullptr,
                        bool                        in_packed  = false,
                        xdna_runner::xdna_pending * early_sent = nullptr) {
    const std::vector<xdna_gemm_target> & targets = backend.targets;
    // with in_packed, the rows are already in the buffers of A XDNA_RUNNER_FIRST_READY_A on, one per piece
    // along the inputs (ggml_xdna_mul_mat_glu converted them from its SwiGLU), and a is not read
    if (in_packed && (shared.settings.emulate || count > XDNA_ROWS_PER_COMMAND ||
                      matrix.ranges_k > XDNA_RUNNER_SLOTS_A - XDNA_RUNNER_FIRST_READY_A)) {
        error = "the rows converted ahead do not fit this multiplication";
        return false;
    }
    if (!shared.settings.emulate) {
        // Double-buffer up to two in-flight NPU commands so host row packing and C unpacking overlap with NPU execution.
        xdna_runner::xdna_pending     pending;
        std::vector<xdna_gemm_target> pending_targets;
        bool                          pending_add  = false;
        uint32_t                      slot_a       = 0;
        uint32_t                      slot_c       = 0;
        const auto                    add_times_fn = [&](const xdna_gemm_times & in_times) {
            backend.totals.plan_ms += in_times.plan_ms;
            backend.totals.pack_ms += in_times.pack_ms;
            backend.totals.npu_ms += in_times.npu_ms;
            backend.totals.unpack_ms += in_times.unpack_ms;
            backend.totals.flush_ms += in_times.flush_ms;
        };
        const auto finish_fn = [&]() -> bool {
            if (!pending.valid) {
                return true;
            }
            xdna_gemm_times times;
            const bool      ok = shared.runner.finish_packed(pending, pending_targets.data(),
                                                             uint32_t(pending_targets.size()), pending_add, times, error);
            add_times_fn(times);
            return ok;
        };
        for (uint64_t first = 0; first < count; first += XDNA_ROWS_PER_COMMAND) {
            const uint32_t rows = uint32_t(std::min<uint64_t>(XDNA_ROWS_PER_COMMAND, count - first));
            for (uint32_t range_k = 0; range_k < matrix.ranges_k; range_k++) {
                const xdna_piece & along_k = matrix.pieces[size_t(range_k) * matrix.ranges_n];
                xdna_gemm_times    packed;
                // the rows normalised as they are converted, when an RMS_NORM goes with them (ggml-xdna)
                xdna_row_norm      part_norm;
                if (norm != nullptr) {
                    part_norm.scales  = norm->scales + first;
                    part_norm.weights = norm->weights + along_k.first_input;
                }
                const uint32_t slot_now = in_packed ? XDNA_RUNNER_FIRST_READY_A + range_k : slot_a;
                if (!in_packed && !shared.runner.pack_rows(a + first * matrix.inputs + along_k.first_input, rows,
                                                           along_k.inputs, matrix.inputs, XDNA_ROUNDING, packed, error,
                                                           slot_a, norm != nullptr ? &part_norm : nullptr)) {
                    std::string ignored;
                    std::swap(ignored, error);
                    finish_fn();
                    std::swap(ignored, error);
                    return false;
                }
                add_times_fn(packed);
                for (uint32_t range_n = 0; range_n < matrix.ranges_n; range_n++) {
                    const xdna_piece &              piece = matrix.pieces[size_t(range_k) * matrix.ranges_n + range_n];
                    std::vector<xdna_gemm_target> & piece_targets = backend.piece_targets;
                    piece_targets.clear();
                    for (const xdna_gemm_target & target : targets) {
                        const uint32_t from = std::max(target.first, piece.first_output);
                        const uint32_t to   = std::min(target.first + target.count, piece.first_output + piece.outputs);
                        if (from < to) {
                            xdna_gemm_target part;
                            part.data   = target.data + first * target.stride + (from - target.first);
                            part.stride = target.stride;
                            part.first  = from - piece.first_output;
                            part.count  = to - from;
                            if (target.conv_weights != nullptr) {
                                // a short convolution (ggml_xdna_conv_fold: one command of rows, so first is 0)
                                const uint64_t offset = from - target.first;
                                part.conv_weights     = target.conv_weights + offset;
                                part.conv_head        = target.conv_head + offset;
                                part.conv_tail        = target.conv_tail + offset;
                                part.conv_stride      = target.conv_stride;
                                if (offset == 0 && part.count == target.count) {
                                    part.gdn_prepack = target.gdn_prepack;
                                }
                            }
                            piece_targets.push_back(part);
                        }
                    }
                    if (backend.residual.active && range_k + 1 == matrix.ranges_k) {
                        // the last piece along the inputs: the residual ADD, into its own result (ggml-xdna); the pieces
                        // before it added up in the result of the multiplication
                        for (xdna_gemm_target & part : piece_targets) {
                            const uint64_t offset = uint64_t(part.data - backend.residual.product);
                            part.base             = backend.residual.dst != backend.residual.product ?
                                                        backend.residual.product + offset :
                                                        nullptr;
                            part.data             = backend.residual.dst + offset;
                            part.also             = backend.residual.also + offset;
                        }
                    }
                    backend.totals.commands++;
                    xdna_runner::xdna_pending sent;
                    xdna_gemm_times           times;
                    if (early_sent != nullptr && early_sent->valid && first == 0 && range_k == 0 && range_n == 0) {
                        sent        = *early_sent;
                        *early_sent = xdna_runner::xdna_pending();
                    } else if (!shared.runner.submit_packed(piece.weights, slot_now, slot_c, sent, times, error)) {
                        std::string ignored;
                        std::swap(ignored, error);
                        finish_fn();
                        std::swap(ignored, error);
                        return false;
                    }
                    add_times_fn(times);
                    // the one before, while this one runs
                    if (!finish_fn()) {
                        std::string ignored;
                        std::swap(ignored, error);
                        pending = sent;
                        finish_fn();
                        std::swap(ignored, error);
                        return false;
                    }
                    pending     = sent;
                    pending_add = range_k > 0;
                    pending_targets.swap(piece_targets);
                    slot_c ^= 1;
                    if (shared.settings.no_overlap && !finish_fn()) {
                        return false;
                    }
                }
                if (!in_packed) {
                    slot_a ^= 1;
                }
            }
        }
        return finish_fn();
    }
    for (uint64_t first = 0; first < count; first += XDNA_ROWS_PER_COMMAND) {
        const uint32_t rows = uint32_t(std::min<uint64_t>(XDNA_ROWS_PER_COMMAND, count - first));
        for (uint32_t range_k = 0; range_k < matrix.ranges_k; range_k++) {
            const xdna_piece & along_k = matrix.pieces[size_t(range_k) * matrix.ranges_n];
            const float *      part_a  = a + first * matrix.inputs;
            if (matrix.ranges_k > 1) {
                backend.part_a.resize(size_t(rows) * along_k.inputs);
                for (uint32_t row = 0; row < rows; row++) {
                    std::memcpy(backend.part_a.data() + size_t(row) * along_k.inputs,
                                a + (first + row) * matrix.inputs + along_k.first_input,
                                along_k.inputs * sizeof(float));
                }
                part_a = backend.part_a.data();
            }
            for (uint32_t range_n = 0; range_n < matrix.ranges_n; range_n++) {
                const xdna_piece &              piece = matrix.pieces[size_t(range_k) * matrix.ranges_n + range_n];
                // the targets of the outputs of the piece, for the rows of the command, counted from its first output
                std::vector<xdna_gemm_target> & piece_targets = backend.piece_targets;
                piece_targets.clear();
                for (const xdna_gemm_target & target : targets) {
                    const uint32_t from = std::max(target.first, piece.first_output);
                    const uint32_t to   = std::min(target.first + target.count, piece.first_output + piece.outputs);
                    if (from < to) {
                        xdna_gemm_target part;
                        part.data   = target.data + first * target.stride + (from - target.first);
                        part.stride = target.stride;
                        part.first  = from - piece.first_output;
                        part.count  = to - from;
                        piece_targets.push_back(part);
                    }
                }
                if (range_k == 0) {
                    if (!ggml_xdna_multiply_piece(shared, backend, part_a, rows, piece, piece_targets.data(),
                                                  uint32_t(piece_targets.size()), error)) {
                        return false;
                    }
                    continue;
                }
                // the pieces after the first along the inputs add up to what the ones before left
                backend.part_c.resize(size_t(rows) * piece.outputs);
                xdna_gemm_target whole;
                whole.data   = backend.part_c.data();
                whole.stride = piece.outputs;
                whole.first  = 0;
                whole.count  = piece.outputs;
                if (!ggml_xdna_multiply_piece(shared, backend, part_a, rows, piece, &whole, 1, error)) {
                    return false;
                }
                for (const xdna_gemm_target & part : piece_targets) {
                    for (uint32_t row = 0; row < rows; row++) {
                        const float * from = backend.part_c.data() + size_t(row) * piece.outputs + part.first;
                        float *       to   = part.data + size_t(row) * part.stride;
                        for (uint32_t i = 0; i < part.count; i++) {
                            to[i] += from[i];
                        }
                    }
                }
            }
        }
    }
    return true;
}

// Multiplies the rows of the second operand of nodes[0] by the weights of every node of nodes, count of them,
// which all have those same rows: as one matrix with the outputs of all, so that the rows are converted once and
// the NPU gets one command for all of them (see ggml_xdna_graph_compute). Every result gets its own outputs.
// Compute few-row dense projections on host workers when xdna2-moe is active and the shape exceeds MoE core limits.
void ggml_xdna_multiply_rows_on_host(xdna_shared &                            shared,
                                     const float *                            a,
                                     uint64_t                                 count,
                                     uint32_t                                 inputs,
                                     const std::vector<const ggml_tensor *> & weights,
                                     const std::vector<xdna_gemm_target> &    targets) {
    for (size_t i = 0; i < weights.size(); i++) {
        const ggml_tensor *      tensor  = weights[i];
        const xdna_gemm_target & target  = targets[i];
        const uint32_t           outputs = uint32_t(tensor->ne[1]);
        const char *             base    = static_cast<const char *>(tensor->data);
        const uint32_t           threads = std::max<uint32_t>(1, shared.runner.get_workers().get_threads());
        const uint32_t           tasks   = std::min<uint32_t>(threads, std::max<uint32_t>(1, outputs));
        auto                     task_fn = [&](uint32_t task) {
            const uint32_t     out_first = uint32_t(uint64_t(outputs) * task / tasks);
            const uint32_t     out_end   = uint32_t(uint64_t(outputs) * (task + 1) / tasks);
            std::vector<float> row_w(tensor->type == GGML_TYPE_F32 ? 0 : inputs);
            for (uint32_t out_r = out_first; out_r < out_end; out_r++) {
                const char *  src_w = base + size_t(out_r) * tensor->nb[1];
                const float * w_ptr = nullptr;
                if (tensor->type == GGML_TYPE_F32) {
                    w_ptr = reinterpret_cast<const float *>(src_w);
                } else {
                    ggml_xdna_dequantize_weight_row(tensor->type, src_w, row_w.data(), inputs);
                    w_ptr = row_w.data();
                }
                for (uint64_t r = 0; r < count; r++) {
                    target.data[r * target.stride + out_r] = ggml_xdna_dot_row(a + r * inputs, w_ptr, inputs);
                }
            }
        };
        if (tasks > 1 && uint64_t(outputs) * inputs >= 32768) {
            shared.runner.get_workers().for_each(tasks, task_fn);
        } else {
            for (uint32_t t = 0; t < tasks; t++) {
                task_fn(t);
            }
        }
    }
}

bool ggml_xdna_mul_mat(xdna_backend & backend, ggml_tensor * const * nodes, uint32_t in_count, std::string & error) {
    xdna_shared &                    shared = ggml_xdna_shared();
    const ggml_tensor *              rows   = nodes[0]->src[1];
    std::vector<const ggml_tensor *> weights;
    for (uint32_t i = 0; i < in_count; i++) {
        if (!ggml_xdna_mul_mat_taken(shared, nodes[i])) {
            error = "it is not a multiplication this backend takes";
            return false;
        }
        if (nodes[i]->src[1] != rows) {
            error = "the multiplications held together do not have the same rows";
            return false;
        }
        if (nodes[i]->src[0]->data == nullptr || nodes[i]->data == nullptr) {
            error = "a tensor has no memory";
            return false;
        }
        // held together, every result is written where it is
        if (in_count > 1 && !ggml_is_contiguous(nodes[i])) {
            error = "a result of the multiplications held together is not one row after the other";
            return false;
        }
        weights.push_back(nodes[i]->src[0]);
    }
    if (rows->data == nullptr) {
        error = "a tensor has no memory";
        return false;
    }
    const double   start  = ggml_xdna_now_ms();
    const uint32_t inputs = uint32_t(weights[0]->ne[0]);
    const uint64_t count  = uint64_t(rows->ne[1]) * uint64_t(rows->ne[2]) * uint64_t(rows->ne[3]);

    // the rows, each as one row after the other; with an RMS_NORM that goes with them (ggml-xdna), the rows it
    // reads, normalised as they are converted, or normalised here first with few rows or emulating
    const bool moe_by_rows = ggml_xdna_by_rows(shared, count, inputs) && ggml_xdna_moe_active_for_rows(shared, count) &&
                             !shared.settings.moe_gemv && !(backend.redirect.active && backend.redirect.conv_on) &&
                             (!shared.settings.no_moe_dense || (in_count == 1 && ggml_xdna_gives_logits(weights[0]))) &&
                             ggml_xdna_moe_dense_group_fits(shared, weights, count);
    const float *         a = static_cast<const float *>(rows->data);
    xdna_row_norm         norm;
    const xdna_row_norm * by_row = nullptr;
    if (backend.normed.active && rows == backend.normed.rows) {
        norm.scales  = backend.scales_arr.data();
        norm.weights = backend.normed.weights;
        if ((shared.settings.emulate || ggml_xdna_by_rows(shared, count, inputs) ||
             (in_count == 1 && ggml_xdna_is_shared_gate(weights[0]))) &&
            !moe_by_rows) {
            backend.rows_a.resize(count * inputs);
            for (uint64_t row = 0; row < count; row++) {
                const float * from = backend.normed.x + row * inputs;
                float *       to   = backend.rows_a.data() + row * inputs;
                for (uint32_t column = 0; column < inputs; column++) {
                    to[column] = (from[column] * norm.scales[row]) * norm.weights[column];
                }
            }
            a = backend.rows_a.data();
        } else {
            a      = backend.normed.x;
            by_row = &norm;
        }
    } else if (!ggml_is_contiguous(rows)) {
        backend.rows_a.resize(count * inputs);
        for (uint64_t row = 0; row < count; row++) {
            std::memcpy(backend.rows_a.data() + row * inputs, ggml_xdna_row_of(rows, row), inputs * sizeof(float));
        }
        a = backend.rows_a.data();
    }

    // where the outputs go: every result, one after the other; a lone result whose rows are not one after the other
    // gets them first in a room of its own
    backend.targets.clear();
    float *  gathered = nullptr;
    uint32_t first    = 0;
    for (uint32_t i = 0; i < in_count; i++) {
        const uint32_t   outputs = uint32_t(weights[i]->ne[1]);
        xdna_gemm_target target;
        target.data   = static_cast<float *>(nodes[i]->data);
        target.stride = outputs;
        target.first  = first;
        target.count  = outputs;
        if (backend.redirect.active && backend.redirect.member == nodes[i]) {
            target.data = backend.redirect.data;  // straight into a CONCAT (ggml-xdna)
            if (backend.redirect.conv_on) {
                // its short convolution with the SiLU into the SILU instead, and the last 3 rows into the
                // CONCAT (ggml_xdna_conv_fold)
                const xdna_conv_fold & fold = backend.redirect.conv;
                target.data                 = static_cast<float *>(fold.silu->data);
                target.stride               = uint64_t(fold.channels);
                target.conv_weights         = backend.conv_weights_arr.data();
                target.conv_head            = backend.conv_head_arr.data();
                target.conv_tail   = backend.redirect.data + uint64_t(fold.tokens - 3) * uint64_t(fold.channels);
                target.conv_stride = uint64_t(fold.channels);
                if (backend.redirect.gdn_prepack_on && first == 0) {
                    target.gdn_prepack = &backend.redirect.gdn_prepack;
                }
            }
        }
        if (!ggml_is_contiguous(nodes[i])) {
            backend.rows_c_arr.resize(count * outputs);
            gathered    = backend.rows_c_arr.data();
            target.data = gathered;
        }
        backend.targets.push_back(target);
        first += outputs;
    }

    bool ok = false;
    if (in_count == 1 && ggml_xdna_is_shared_gate(weights[0]) && weights[0]->ne[1] == 1) {
        std::vector<float> gate_weights;
        const float *      gate_w = nullptr;
        if (weights[0]->type == GGML_TYPE_F32) {
            gate_w = static_cast<const float *>(weights[0]->data);
        } else {
            gate_weights.resize(inputs);
            ggml_get_type_traits(weights[0]->type)->to_float(weights[0]->data, gate_weights.data(), inputs);
            gate_w = gate_weights.data();
        }
        float * out_data    = backend.targets[0].data;
        auto    gate_row_fn = [&](uint32_t in_row) {
            out_data[in_row] = ggml_xdna_dot_row(a + size_t(in_row) * inputs, gate_w, inputs);
        };
        if (count >= 16) {
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
            shared.runner.get_workers().for_each(uint32_t(count), gate_row_fn);
        } else {
            for (uint32_t r = 0; r < count; r++) {
                gate_row_fn(r);
            }
        }
        ok = true;
    }
    if (!ok) {
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
        if (ggml_xdna_by_rows(shared, count, inputs)) {
            // when a token already runs its routed experts on the mixture-of-experts overlay, run its dense
            // projections and output.weight there too as 1 expert so the token never switches between overlays
            if (moe_by_rows && !(backend.redirect.active && backend.redirect.conv_on)) {
                xdna_moe_weights * moe_group = ggml_xdna_ensure_moe_dense_group(shared, backend, weights, error);
                if (moe_group != nullptr && count <= xdna_moe_max_rows(shared.moe_overlay, moe_group->matrix)) {
                    const xdna_moe_chunk          chunk = { 0, uint32_t(count) };
                    std::vector<uint32_t>         idx(count);
                    std::vector<xdna_gemm_target> moe_targets(backend.targets);
                    if (backend.residual.active && in_count == 1) {
                        moe_targets[0].data = backend.residual.dst;
                        moe_targets[0].also = backend.residual.also;
                    }
                    for (uint64_t r = 0; r < count; r++) {
                        idx[r] = uint32_t(r);
                    }
                    xdna_gemm_times times;
                    ok = shared.runner.run_moe(*moe_group, &chunk, 1, a, inputs, uint32_t(count), idx.data(), nullptr,
                                               nullptr, times, error, nullptr, by_row, moe_targets.data(),
                                               uint32_t(moe_targets.size()));
                    if (ok) {
                        backend.totals.commands++;
                        backend.totals.commands_rows++;
                        backend.totals.moe_dense_cmds++;
                        backend.totals.moe_dense_npu_ms += times.npu_ms;
                        backend.totals.npu_ms += times.npu_ms;
                        backend.totals.npu_rows_ms += times.npu_ms;
                        backend.totals.pack_ms += times.pack_ms;
                        backend.totals.unpack_ms += times.unpack_ms;
                        backend.totals.flush_ms += times.flush_ms;
                        backend.totals.plan_ms += times.plan_ms;
                    }
                }
            }
            if (!ok && error.empty() && ggml_xdna_moe_active_for_rows(shared, count) && !shared.settings.moe_gemv &&
                !shared.settings.emulate && !(backend.redirect.active && backend.redirect.conv_on)) {
                ggml_xdna_multiply_rows_on_host(shared, a, count, inputs, weights, backend.targets);
                ok = true;
            }
            if (!ok && error.empty()) {
                // Pack up to 4 output segments in their native quantization formats into a single token-generation command.
                xdna_gemv_matrix   temporary;
                xdna_gemv_matrix * matrix = ggml_xdna_gemv_matrix_of(shared, backend, weights, temporary, error);
                if (matrix != nullptr) {
                    ok = ggml_xdna_multiply_rows(shared, backend, a, count, *matrix, backend.targets, error);
                    if (matrix == &temporary) {
                        ggml_xdna_free_gemv_matrix(shared, temporary);
                    }
                }
            }
        } else {
            xdna_matrix   temporary;
            xdna_matrix * matrix = ggml_xdna_matrix_of(shared, backend, weights, temporary, error);
            if (matrix != nullptr) {
                const xdna_totals         before = backend.totals;
                // the rows of a SwiGLU that ggml_xdna_mul_mat_glu converted ahead (xdna_backend::packed)
                const bool                ready = backend.packed.active && backend.packed.rows == rows && in_count == 1;
                xdna_runner::xdna_pending early_sent;
                if (ready && backend.packed.early_sent.valid && !matrix->pieces.empty() &&
                    matrix->pieces[0].weights.buffer.handle == backend.packed.early_weight_handle) {
                    early_sent                = backend.packed.early_sent;
                    backend.packed.early_sent = xdna_runner::xdna_pending();
                }
                ggml_xdna_drain_early_packed(shared, backend);
                ok = ggml_xdna_multiply(shared, backend, a, count, *matrix, error, by_row, ready,
                                        early_sent.valid ? &early_sent : nullptr);
                if (early_sent.valid) {
                    xdna_gemm_times ignored_times;
                    std::string     ignored_error;
                    shared.runner.finish_packed(early_sent, nullptr, 0, false, ignored_times, ignored_error, false);
                }
                // what the multiplication of the rows of a SwiGLU takes (ggml_xdna_backend_free)
                if (in_count == 1 && rows->op == GGML_OP_GLU) {
                    backend.totals.down_pack_ms += backend.totals.pack_ms - before.pack_ms;
                    backend.totals.down_npu_ms += backend.totals.npu_ms - before.npu_ms;
                    backend.totals.down_unpack_ms += backend.totals.unpack_ms - before.unpack_ms;
                    backend.totals.downs++;
                }
                if (matrix == &temporary) {
                    ggml_xdna_free_matrix(shared, temporary);
                }
            }
        }
    }
    if (!ok) {
        return false;
    }

    if (gathered != nullptr) {
        const uint32_t outputs = uint32_t(weights[0]->ne[1]);
        for (uint64_t row = 0; row < count; row++) {
            std::memcpy(ggml_xdna_row_of(nodes[0], row), gathered + row * outputs, outputs * sizeof(float));
        }
    }
    backend.totals.n_operations += in_count;
    backend.totals.rows += count * in_count;
    backend.totals.total_ms += ggml_xdna_now_ms() - start;
    return true;
}

// A SwiGLU on the host, from its two results, as the CPU backend computes it (xdna-glu.h): one that could not be
// computed while the C of its multiplications was read (ggml_xdna_mul_mat_glu), as when generating tokens.
bool ggml_xdna_glu_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * gate = node->src[0];
    const ggml_tensor * up   = node->src[1];
    if (gate->data == nullptr || up->data == nullptr || node->data == nullptr) {
        error = "a tensor has no memory";
        return false;
    }
    const double   start  = ggml_xdna_now_ms();
    const uint64_t length = uint64_t(node->ne[0]);
    const uint64_t rows   = uint64_t(ggml_nrows(node));
    const float *  from_g = static_cast<const float *>(gate->data);
    const float *  from_u = static_cast<const float *>(up->data);
    float *        to     = static_cast<float *>(node->data);
    auto           row_fn = [&](uint32_t in_row) {
        xdna_swiglu(from_g + in_row * length, from_u + in_row * length, to + in_row * length, uint32_t(length), 0,
                              length);
    };
    if (rows >= 16) {
        xdna_shared &               shared = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
        shared.runner.get_workers().for_each(uint32_t(rows), row_fn);
    } else {
        for (uint32_t row = 0; row < rows; row++) {
            row_fn(row);
        }
    }
    backend.totals.glus_host++;
    backend.totals.glu_ms += ggml_xdna_now_ms() - start;
    return true;
}

// the scales of RMS_NORM of rows rows of length floats, one after the other, into
// backend.scales, as the CPU backend computes them (xdna_rms_scales), shared between the threads with many rows
void ggml_xdna_row_scales(xdna_backend & backend, const float * x, uint64_t rows, uint64_t length, float eps) {
    backend.scales_arr.resize(rows);
    const uint64_t rows_per_task = XDNA_ROWS_PER_TASK;
    const uint64_t tasks         = (rows + rows_per_task - 1) / rows_per_task;
    auto           task_fn       = [&](uint32_t task) {
        const uint64_t first = uint64_t(task) * rows_per_task;
        const uint64_t count = std::min(rows_per_task, rows - first);
        xdna_rms_scales(x + first * length, count, length, length, eps, backend.scales_arr.data() + first);
    };
    if (tasks > 1) {
        xdna_shared &               shared = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
        shared.runner.get_workers().for_each(uint32_t(tasks), task_fn);
    } else if (tasks == 1) {
        task_fn(0);
    }
}

// an RMS_NORM on the host, as the CPU backend computes it alone: every value times the scale of its
// row (one that did not go with the multiplications, as when generating tokens)
bool ggml_xdna_rms_norm_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * x = node->src[0];
    if (x->data == nullptr || node->data == nullptr) {
        error = "a tensor has no memory";
        return false;
    }
    float eps;
    memcpy(&eps, node->op_params, sizeof(float));
    const uint64_t length = uint64_t(node->ne[0]);
    const uint64_t rows   = uint64_t(ggml_nrows(node));
    const float *  from   = static_cast<const float *>(x->data);
    float *        to     = static_cast<float *>(node->data);
    ggml_xdna_row_scales(backend, from, rows, length, eps);
    for (uint64_t row = 0; row < rows; row++) {
        const float scale = backend.scales_arr[row];
        for (uint64_t column = 0; column < length; column++) {
            to[row * length + column] = from[row * length + column] * scale;
        }
    }
    backend.totals.norms_host++;
    return true;
}

// the MUL of such an RMS_NORM by its weights on the host, as the CPU backend computes it
bool ggml_xdna_mul_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * weights = ggml_xdna_norm_weights_of(node);
    const ggml_tensor * norm    = node->src[0] == weights ? node->src[1] : node->src[0];
    if (weights == nullptr || norm->data == nullptr || weights->data == nullptr || node->data == nullptr) {
        error = "a tensor has no memory";
        return false;
    }
    const uint64_t length = uint64_t(node->ne[0]);
    const uint64_t rows   = uint64_t(ggml_nrows(node));
    const float *  from   = static_cast<const float *>(norm->data);
    const float *  by     = static_cast<const float *>(weights->data);
    float *        to     = static_cast<float *>(node->data);
    for (uint64_t row = 0; row < rows; row++) {
        for (uint64_t column = 0; column < length; column++) {
            to[row * length + column] = from[row * length + column] * by[column];
        }
    }
    backend.totals.norms_host++;
    return true;
}

// a residual ADD on the host, as the CPU backend computes it (a 32-bit float sum for every value):
// one that was not read with the C of its multiplication, as when generating tokens
bool ggml_xdna_add_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (a->data == nullptr || b->data == nullptr || node->data == nullptr) {
        error = "a tensor has no memory";
        return false;
    }
    const double       start    = ggml_xdna_now_ms();
    const uint64_t     count    = uint64_t(ggml_nelements(node));
    const float *      from_a   = static_cast<const float *>(a->data);
    const float *      from_b   = static_cast<const float *>(b->data);
    float *            to       = static_cast<float *>(node->data);
    constexpr uint64_t k_chunk  = 16384;
    const uint64_t     n_chunks = (count + k_chunk - 1) / k_chunk;
    auto               chunk_fn = [&](uint32_t chunk) {
        const uint64_t last = std::min(count, (uint64_t(chunk) + 1) * k_chunk);
        for (uint64_t i = uint64_t(chunk) * k_chunk; i < last; i++) {
            to[i] = from_a[i] + from_b[i];
        }
    };
    if (n_chunks > 1) {
        xdna_shared &               shared = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
        shared.runner.get_workers().for_each(uint32_t(n_chunks), chunk_fn);
    } else if (n_chunks == 1) {
        chunk_fn(0);
    }
    backend.totals.adds_host++;
    backend.totals.add_ms += ggml_xdna_now_ms() - start;
    return true;
}

// Require at least 128 tokens and >= 9/16 utilization of 128-token groups for NPU chunked Gated Delta Net.
bool ggml_xdna_gdn_tokens_taken(int64_t tokens) {
    const int64_t group = 128;
    const int64_t taken = (tokens + group - 1) / group * group;
    return tokens >= group && tokens <= 0x7fffff80 && 16 * tokens >= 9 * taken;
}

// whether node is a GATED_DELTA_NET the backend takes: a batch of tokens like those of Qwen3.5 (heads
// of 128, one gate per head, twice as many value heads as heads of keys, one sequence, K == 1; ggml_xdna_gdn_tokens_taken), on
// an overlay of the prompts with the recurrence ("gdn 1", xdna-gdnp.h); never emulated.
bool ggml_xdna_gdn_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (node->op != GGML_OP_GATED_DELTA_NET || shared.settings.emulate || shared.settings.no_gdn ||
        shared.overlay.gdn != 1) {
        return false;
    }
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    const ggml_tensor * g = node->src[3];
    const ggml_tensor * b = node->src[4];
    const ggml_tensor * s = node->src[5];
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || b == nullptr || s == nullptr ||
        node->src[6] != nullptr) {
        return false;
    }
    for (const ggml_tensor * tensor : { q, k, v, g, b, s, node }) {
        if (tensor->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const int64_t keys   = q->ne[1];
    const int64_t values = v->ne[1];
    const int64_t tokens = v->ne[2];
    return q->ne[0] == 128 && k->ne[0] == 128 && v->ne[0] == 128 && k->ne[1] == keys && keys % 2 == 0 &&
           values >= keys && values % keys == 0 && values <= 4 * keys && q->ne[2] == tokens && k->ne[2] == tokens &&
           ggml_xdna_gdn_tokens_taken(tokens) && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
           q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float) && g->ne[0] == 1 &&
           g->ne[1] == values && g->ne[2] == tokens && g->ne[3] == 1 && ggml_is_contiguous(g) && b->ne[0] == 1 &&
           b->ne[1] == values && b->ne[2] == tokens && b->ne[3] == 1 && ggml_is_contiguous(b) && s->ne[0] == 128 &&
           s->ne[1] == 128 && s->ne[2] == values && s->ne[3] == 1 && ggml_is_contiguous(s) &&
           ggml_is_contiguous(node) && ggml_get_op_params_i32(node, 0) == 1;
}

// a GET_ROWS the backend takes (ggml_xdna_rows_taken) on the host: its id has to be 0, the only row, which is
// copied as it is
bool ggml_xdna_rows_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * rows = node->src[0];
    const ggml_tensor * ids  = node->src[1];
    if (!ggml_xdna_rows_taken(node) || node->data == nullptr || rows->data == nullptr || ids->data == nullptr) {
        error = "it is not a GET_ROWS of this backend";
        return false;
    }
    if (*static_cast<const int32_t *>(ids->data) != 0) {
        error = "it asks for a row that its operand does not have";
        return false;
    }
    if (node->data != rows->data) {
        std::memmove(node->data, rows->data, ggml_nbytes(node));
    }
    backend.totals.rows_host++;
    return true;
}

bool ggml_xdna_is_unary(const ggml_tensor * tensor, enum ggml_unary_op op);

// whether node is a part of the L2 norm of q or k of a layer of linear attention of Qwen3.5 in a batch
// that the backend takes (build_gdn_l2_norm: an RMS_NORM of a view of the SiLU of the convolution, heads of 128, and a
// SCALE of it without a bias), for the batches whose recurrence it takes (ggml_xdna_gdn_tokens_taken): the recurrence then takes
// the norm into the writing of its inputs (xdna_gdn_io::q_norms), and the two are not computed; otherwise they are
// computed on the host as the CPU backend computes them (ggml_xdna_l2_on_host). llama_context::graph_get_cb gives them to the
// backend, as the scheduler would leave them with the processor. GGML_XDNA_NO_L2 leaves them there.
bool ggml_xdna_l2_taken(const xdna_shared & shared, const ggml_tensor * node, int depth = 0) {
    const int64_t dim = XDNA_CHAIN_RECURRENCE_DIM;
    if (depth > 16 || shared.settings.no_l2 || shared.settings.no_gdn || shared.settings.emulate ||
        shared.overlay.gdn != 1 || node->type != GGML_TYPE_F32 || node->ne[0] != dim || node->ne[3] != 1 ||
        !ggml_xdna_gdn_tokens_taken(node->ne[2]) || !ggml_is_contiguous(node)) {
        return false;
    }
    const ggml_tensor * a = node->src[0];
    if (a == nullptr || a->type != GGML_TYPE_F32 || !ggml_are_same_shape(a, node)) {
        return false;
    }
    if (node->op == GGML_OP_RMS_NORM) {
        return a->op == GGML_OP_VIEW && ggml_xdna_is_unary(a->view_src, GGML_UNARY_OP_SILU) &&
               a->nb[0] == sizeof(float) && a->nb[1] == dim * sizeof(float);
    }
    if (node->op == GGML_OP_SCALE) {
        float params[2];
        memcpy(params, node->op_params, sizeof(params));
        return params[1] == 0.0f && a->op == GGML_OP_RMS_NORM && ggml_xdna_l2_taken(shared, a, depth + 1);
    }
    return false;
}

// whether node is an operation of the gate of a layer of linear attention of Qwen3.5 in a batch whose
// recurrence the backend takes (ggml_xdna_gdn_tokens_taken): g = softplus(alpha + ssm_dt) * ssm_a (the ADD, the SOFTPLUS and the
// MUL) and beta = sigmoid(its projection), a value per value head and token. The backend computes them on the host as
// the CPU backend does (ggml_xdna_gate_on_host): with them, the L2 norms and the recurrence are one part of the graph, so that the
// recurrence can take the norms in (ggml_xdna_l2_fold). With GGML_XDNA_NO_L2, as the norms, they stay with the CPU backend.
bool ggml_xdna_gate_taken(const xdna_shared & shared, const ggml_tensor * node, int depth = 0) {
    if (depth > 16 || shared.settings.no_l2 || shared.settings.no_gdn || shared.settings.emulate ||
        shared.overlay.gdn != 1 || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (a == nullptr || a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
        (b != nullptr && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b)))) {
        return false;
    }
    // alpha, g and the values before them: [value heads][tokens]; beta: [1][value heads][tokens]
    const bool by_heads = node->ne[2] == 1 && ggml_xdna_gdn_tokens_taken(node->ne[1]);
    switch (node->op) {
        case GGML_OP_ADD:
            return by_heads && b != nullptr && ggml_are_same_shape(a, node) &&
                   ggml_xdna_through_reshapes(a)->op == GGML_OP_MUL_MAT && ggml_xdna_is_weight(b) &&
                   ggml_nelements(b) == node->ne[0];
        case GGML_OP_UNARY:
            if (ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS) {
                return by_heads && ggml_are_same_shape(a, node) && a->op == GGML_OP_ADD &&
                       ggml_xdna_gate_taken(shared, a, depth + 1);
            }
            return ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && node->ne[0] == 1 &&
                   ggml_xdna_gdn_tokens_taken(node->ne[2]) && ggml_are_same_shape(a, node) &&
                   ggml_xdna_through_reshapes(a)->op == GGML_OP_MUL_MAT;
        case GGML_OP_MUL:
            return by_heads && b != nullptr && ggml_are_same_shape(a, node) &&
                   ggml_xdna_is_unary(a, GGML_UNARY_OP_SOFTPLUS) && ggml_xdna_gate_taken(shared, a, depth + 1) &&
                   ggml_xdna_is_weight(b) && ggml_nelements(b) == node->ne[0];
        default:
            return false;
    }
}

// such an operation of the gate (ggml_xdna_gate_taken) on the host, value by value as the CPU backend computes it
// (binary-ops.cpp, unary-ops.cpp: a + b, a * b, softplus as op_softplus, sigmoid as op_sigmoid)
bool ggml_xdna_gate_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (node->data == nullptr || a->data == nullptr || (b != nullptr && b->data == nullptr)) {
        error = "a tensor has no memory";
        return false;
    }
    const int64_t     count    = ggml_nelements(node);
    const float *     from     = static_cast<const float *>(a->data);
    const float *     other    = b != nullptr ? static_cast<const float *>(b->data) : nullptr;
    const int64_t     every    = b != nullptr ? ggml_nelements(b) : 1;
    float *           to       = static_cast<float *>(node->data);
    const bool        plus     = node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS;
    constexpr int64_t k_piece  = 1024;
    const int64_t     n_pieces = (count + k_piece - 1) / k_piece;
    auto              piece_fn = [&](uint32_t piece) {
        const int64_t end = std::min(count, (int64_t(piece) + 1) * k_piece);
        for (int64_t n = int64_t(piece) * k_piece; n < end; n++) {
            const float x = from[n];
            switch (node->op) {
                case GGML_OP_ADD:
                    to[n] = x + other[n % every];
                    break;
                case GGML_OP_MUL:
                    to[n] = x * other[n % every];
                    break;
                default:
                    to[n] = plus ? ((x > 20.0f) ? x : log1pf(expf(x))) : 1.f / (1.f + expf(-x));
                    break;
            }
        }
    };
    if (n_pieces > 1 && node->op == GGML_OP_UNARY) {
        xdna_shared &               shared = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
        shared.runner.get_workers().for_each(uint32_t(n_pieces), piece_fn);
    } else {
        for (int64_t p = 0; p < n_pieces; p++) {
            piece_fn(uint32_t(p));
        }
    }
    backend.totals.gate_host++;
    return true;
}

// a part of an L2 norm (ggml_xdna_l2_taken) on its own, on the host, as the CPU backend computes it: the RMS_NORM
// as x * its scale (xdna_rms_scales), every head of keys apart, and the SCALE as x * its factor
bool ggml_xdna_l2_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * a = node->src[0];
    if (node->data == nullptr || a->data == nullptr) {
        error = "a tensor has no memory";
        return false;
    }
    const int64_t length = node->ne[0];
    const int64_t heads  = node->ne[1];
    const int64_t tokens = node->ne[2];
    float *       to     = static_cast<float *>(node->data);
    if (node->op == GGML_OP_RMS_NORM) {
        float eps;
        memcpy(&eps, node->op_params, sizeof(float));
        const size_t       head_stride  = a->nb[1] / sizeof(float);
        const size_t       token_stride = a->nb[2] / sizeof(float);
        std::vector<float> scales(static_cast<size_t>(tokens));
        for (int64_t h = 0; h < heads; h++) {
            const float * from = static_cast<const float *>(a->data) + size_t(h) * head_stride;
            xdna_rms_scales(from, uint64_t(tokens), uint64_t(length), token_stride, eps, scales.data());
            for (int64_t t = 0; t < tokens; t++) {
                for (int64_t i = 0; i < length; i++) {
                    to[(t * heads + h) * length + i] = from[size_t(t) * token_stride + size_t(i)] * scales[size_t(t)];
                }
            }
        }
    } else {
        float params[2];
        memcpy(params, node->op_params, sizeof(params));
        const float * from = static_cast<const float *>(a->data);
        for (int64_t n = 0; n < ggml_nelements(node); n++) {
            to[n] = from[n] * params[0];
        }
    }
    backend.totals.l2_host++;
    return true;
}

// whether the recurrence gdn of a batch, which the backend takes (ggml_xdna_gdn_taken), takes the L2 norms of
// its q and k into the writing of its inputs: both an RMS_NORM and a SCALE the backend takes (ggml_xdna_l2_taken) in this part
// of the graph (in_part), used only on the way to it and not outputs of the graph, alike (the same eps and factor).
// fold then holds the inputs of the norms.
bool ggml_xdna_l2_fold(const struct ggml_cgraph *                      graph,
                       const ggml_tensor *                             gdn,
                       const std::unordered_set<const ggml_tensor *> & in_part,
                       xdna_backend::xdna_l2_fold &                    fold) {
    const xdna_shared & shared = ggml_xdna_shared();
    float               eps[2];
    float               factor[2];
    const ggml_tensor * inputs[2];
    for (int side = 0; side < 2; side++) {
        const ggml_tensor * scale = gdn->src[side];
        if (scale == nullptr || scale->op != GGML_OP_SCALE || !ggml_xdna_l2_taken(shared, scale)) {
            return false;
        }
        const ggml_tensor * norm = scale->src[0];
        if (in_part.count(scale) == 0 || in_part.count(norm) == 0 || ggml_xdna_use_count(graph, scale) != 1 ||
            ggml_xdna_use_count(graph, norm) != 1 || (scale->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            (norm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || norm->src[0]->data == nullptr) {
            return false;
        }
        memcpy(&eps[side], norm->op_params, sizeof(float));
        memcpy(&factor[side], scale->op_params, sizeof(float));
        inputs[side] = norm->src[0];
    }
    if (eps[0] != eps[1] || factor[0] != factor[1]) {
        return false;
    }
    fold.q      = inputs[0];
    fold.k      = inputs[1];
    fold.eps    = eps[0];
    fold.factor = factor[0];
    return true;
}

int  ggml_xdna_next_node(const struct ggml_cgraph * graph, int index);
bool ggml_xdna_gated_taken(const xdna_shared & shared, const ggml_tensor * node, int depth = 0);
bool ggml_xdna_state_op_taken(const xdna_shared & shared, const ggml_tensor * node);
bool ggml_xdna_state_op_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error);

// a GATED_DELTA_NET the backend takes (ggml_xdna_gdn_taken), in one command of the overlay of the prompts: the
// outputs into the result (or their gated norm straight into the A buffers of ssm_out), and the final states into the
// cell of the cache (ggml_gated_delta_net_set_state_in_place, or a following CPY into XDNA_State) or after the outputs
bool ggml_xdna_gated_delta_net(xdna_backend &             backend,
                               const struct ggml_cgraph * graph,
                               int                        index,
                               int &                      last,
                               std::string &              error) {
    last                 = index;
    ggml_tensor * node   = graph->nodes[index];
    xdna_shared & shared = ggml_xdna_shared();
    if (!ggml_xdna_gdn_taken(shared, node) || node->data == nullptr) {
        error = "it is not a recurrence of this backend";
        return false;
    }
    const ggml_tensor * q     = node->src[0];
    const ggml_tensor * cur_k = node->src[1];
    const ggml_tensor * v     = node->src[2];
    const ggml_tensor * g     = node->src[3];
    const ggml_tensor * b     = node->src[4];
    ggml_tensor *       cur_s = node->src[5];
    if (q->data == nullptr || cur_k->data == nullptr || v->data == nullptr || g->data == nullptr ||
        b->data == nullptr || cur_s->data == nullptr) {
        error = "a tensor of the recurrence has no memory";
        return false;
    }
    xdna_gdn_io io;
    io.q                  = static_cast<const float *>(q->data);
    io.q_head             = q->nb[1] / sizeof(float);
    io.q_token            = q->nb[2] / sizeof(float);
    io.k                  = static_cast<const float *>(cur_k->data);
    io.k_head             = cur_k->nb[1] / sizeof(float);
    io.k_token            = cur_k->nb[2] / sizeof(float);
    io.v                  = static_cast<const float *>(v->data);
    io.v_head             = v->nb[1] / sizeof(float);
    io.v_token            = v->nb[2] / sizeof(float);
    io.g                  = static_cast<const float *>(g->data);
    io.beta               = static_cast<const float *>(b->data);
    io.state_in           = static_cast<const float *>(cur_s->data);
    io.out                = static_cast<float *>(node->data);
    io.tokens             = uint32_t(v->ne[2]);
    io.key_heads          = uint32_t(q->ne[1]);
    io.value_heads        = uint32_t(v->ne[1]);
    io.scale              = 1.0f / std::sqrt(128.0f);
    io.prepacked_kqv      = backend.prepacked_gdn == node;
    backend.prepacked_gdn = nullptr;
    const bool   in_place = false;
    const size_t scores   = size_t(128) * size_t(v->ne[1]) * size_t(v->ne[2]);
    io.state_out          = in_place ? static_cast<float *>(cur_s->data) : static_cast<float *>(node->data) + scores;

    const ggml_tensor * folded_cpy = nullptr;
    int                 state_last = index;
    if (!in_place && !shared.settings.no_gdn_fold && !shared.settings.emulate) {
        const int at_cpy = ggml_xdna_next_node(graph, index);
        if (at_cpy < graph->n_nodes) {
            const ggml_tensor * cpy      = graph->nodes[at_cpy];
            const ggml_tensor * new_view = cpy->op == GGML_OP_CPY ? cpy->src[0] : nullptr;
            const ggml_tensor * dst_view = cpy->op == GGML_OP_CPY ? cpy->src[1] : nullptr;
            const int64_t state_el = int64_t(128) * int64_t(128) * int64_t(io.value_heads) * int64_t(cur_s->ne[3]);
            if (new_view != nullptr && dst_view != nullptr && ggml_xdna_state_op_taken(shared, cpy) &&
                new_view->op == GGML_OP_VIEW && new_view->view_src == node &&
                new_view->view_offs == scores * sizeof(float) && ggml_is_contiguous(new_view) &&
                ggml_is_contiguous(dst_view) && dst_view->data != nullptr && ggml_nelements(cpy) == state_el &&
                ggml_xdna_use_count(graph, new_view) == 1 && (new_view->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_xdna_use_count(graph, cpy) == 0 && (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                io.state_out = static_cast<float *>(dst_view->data);
                folded_cpy   = cpy;
                state_last   = at_cpy;
            }
        }
    }

    // check whether the gated norm right after this recurrence (past any state bookkeeping ops of the
    // next layer) can be packed straight from gdn_c into the A buffers of ssm_out while the NPU runs the remaining parts
    const ggml_tensor *        gated_rows    = nullptr;
    const ggml_tensor *        gated_weights = nullptr;
    const ggml_tensor *        gated_z       = nullptr;
    const ggml_tensor *        gated_mat     = nullptr;
    float                      gated_eps     = 0.0f;
    bool                       gated_sigmoid = false;
    int                        gated_last    = state_last;
    std::vector<ggml_tensor *> mid_state_ops;
    if (!shared.settings.no_gdn_fold && !shared.settings.no_gated && !shared.settings.no_fuse &&
        !shared.settings.emulate && shared.overlay.tile_m == 64 && shared.overlay.tile_k == 128 &&
        (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        int scan = ggml_xdna_next_node(graph, state_last);
        while (scan < graph->n_nodes && ggml_xdna_state_op_taken(shared, graph->nodes[scan])) {
            ggml_tensor *       mid     = graph->nodes[scan];
            const ggml_tensor * mid_src = mid->src[0];
            if (mid_src == node || (mid_src != nullptr && mid_src->view_src == node)) {
                break;
            }
            mid_state_ops.push_back(mid);
            scan = ggml_xdna_next_node(graph, scan);
        }
        int at[5]     = {};
        at[0]         = scan;
        bool chain_ok = at[0] < graph->n_nodes;
        for (int k = 1; chain_ok && k < 5; k++) {
            at[k]    = ggml_xdna_next_node(graph, at[k - 1]);
            chain_ok = at[k] < graph->n_nodes;
        }
        if (chain_ok) {
            const ggml_tensor * norm     = graph->nodes[at[0]];
            const ggml_tensor * weighted = graph->nodes[at[1]];
            const ggml_tensor * silu_z   = graph->nodes[at[2]];
            const ggml_tensor * out      = graph->nodes[at[3]];
            const ggml_tensor * mat      = graph->nodes[at[4]];
            const ggml_tensor * view_o   = norm->op == GGML_OP_RMS_NORM ? norm->src[0] : nullptr;
            if (view_o != nullptr && view_o->op == GGML_OP_VIEW && view_o->view_src == node && view_o->view_offs == 0 &&
                ggml_xdna_gated_taken(shared, norm) && weighted->op == GGML_OP_MUL && silu_z->op == GGML_OP_UNARY &&
                out->op == GGML_OP_MUL && mat->op == GGML_OP_MUL_MAT && ggml_xdna_gated_taken(shared, weighted) &&
                ggml_xdna_gated_taken(shared, silu_z) && ggml_xdna_gated_taken(shared, out) &&
                (weighted->src[0] == norm || weighted->src[1] == norm) &&
                ((out->src[0] == weighted && out->src[1] == silu_z) ||
                 (out->src[0] == silu_z && out->src[1] == weighted)) &&
                ggml_xdna_use_count(graph, view_o) == 1 && (view_o->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_xdna_use_count(graph, norm) == 1 && (norm->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_xdna_use_count(graph, weighted) == 1 && (weighted->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_xdna_use_count(graph, silu_z) == 1 && (silu_z->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                bool gdn_only_state_other = in_place              ? ggml_xdna_use_count(graph, node) == 1 :
                                            folded_cpy != nullptr ? ggml_xdna_use_count(graph, node) == 2 :
                                                                    true;
                if (!in_place && folded_cpy == nullptr) {
                    for (int j = 0; gdn_only_state_other && j < graph->n_nodes; j++) {
                        const ggml_tensor * consumer = graph->nodes[j];
                        if (consumer == view_o) {
                            continue;
                        }
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (consumer->src[s] == node) {
                                gdn_only_state_other =
                                    consumer->op == GGML_OP_VIEW && consumer->view_offs >= scores * sizeof(float);
                            }
                        }
                    }
                }
                const ggml_tensor * rows = mat->src[1];
                if (gdn_only_state_other && ggml_xdna_through_reshapes(rows) == out &&
                    ggml_xdna_mul_mat_taken(shared, mat) && ggml_is_contiguous(rows)) {
                    bool rows_alone = true;
                    for (const ggml_tensor * step = rows; rows_alone && step != nullptr;
                         step                     = step == out ? nullptr : step->src[0]) {
                        rows_alone =
                            ggml_xdna_use_count(graph, step) == 1 && (step->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
                    }
                    const uint64_t      count   = uint64_t(rows->ne[1]) * uint64_t(rows->ne[2]) * uint64_t(rows->ne[3]);
                    const uint32_t      inputs  = uint32_t(mat->src[0]->ne[0]);
                    const ggml_tensor * weights = weighted->src[0] == norm ? weighted->src[1] : weighted->src[0];
                    const ggml_tensor * z       = silu_z->src[0];
                    if (rows_alone && inputs == uint64_t(out->ne[0] * out->ne[1]) && count == uint64_t(out->ne[2]) &&
                        count <= XDNA_ROWS_PER_COMMAND && !ggml_xdna_by_rows(shared, count, inputs) &&
                        weights->data != nullptr && z->data != nullptr) {
                        gated_rows    = rows;
                        gated_weights = weights;
                        gated_z       = z;
                        gated_mat     = mat;
                        memcpy(&gated_eps, norm->op_params, sizeof(float));
                        gated_sigmoid = ggml_get_unary_op(silu_z) == GGML_UNARY_OP_SIGMOID;
                        gated_last    = at[3];
                    }
                }
            }
        }
    }

    // the L2 norms of q and k taken in (ggml_xdna_l2_fold)
    const auto      fold = backend.l2_folds.find(node);
    xdna_gemm_times times;
    xdna_gemm_times gated_flush_times;
    uint32_t        gated_piece_count = 0;
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
        if (fold != backend.l2_folds.end()) {
            const xdna_backend::xdna_l2_fold & norms  = fold->second;
            const uint32_t                     keys   = io.key_heads;
            const uint32_t                     tokens = io.tokens;
            io.q                                      = static_cast<const float *>(norms.q->data);
            io.q_head                                 = norms.q->nb[1] / sizeof(float);
            io.q_token                                = norms.q->nb[2] / sizeof(float);
            io.k                                      = static_cast<const float *>(norms.k->data);
            io.k_head                                 = norms.k->nb[1] / sizeof(float);
            io.k_token                                = norms.k->nb[2] / sizeof(float);
            io.norm_scale                             = norms.factor;
            if (io.prepacked_kqv) {
                // K, Q, and V^T were already packed into gdn_b while reading strip-layout C.
            } else if (!shared.settings.no_gdn_fold) {
                io.l2_in_pack = true;
                io.l2_eps     = norms.eps;
            } else {
                backend.q_norms_arr.resize(size_t(keys) * tokens);
                backend.k_norms_arr.resize(size_t(keys) * tokens);
                const double start = ggml_xdna_now_ms();
                shared.runner.get_workers().for_each(2 * keys, [&](uint32_t task) {
                    const uint32_t head = task % keys;
                    const bool     is_k = task >= keys;
                    xdna_rms_scales((is_k ? io.k : io.q) + size_t(head) * (is_k ? io.k_head : io.q_head), tokens,
                                    XDNA_CHAIN_RECURRENCE_DIM, is_k ? io.k_token : io.q_token, norms.eps,
                                    (is_k ? backend.k_norms_arr : backend.q_norms_arr).data() + size_t(head) * tokens);
                });
                io.q_norms = backend.q_norms_arr.data();
                io.k_norms = backend.k_norms_arr.data();
                backend.totals.gdn_pack_ms += ggml_xdna_now_ms() - start;
            }
            backend.totals.l2_folded++;
        }

        xdna_gdn_gated_piece gated_pieces[XDNA_RUNNER_SLOTS_A];
        xdna_gdn_gated       gated_spec;
        if (gated_mat != nullptr) {
            xdna_matrix   temporary;
            xdna_matrix * matrix = ggml_xdna_matrix_of(shared, backend, { gated_mat->src[0] }, temporary, error);
            if (matrix == nullptr) {
                return false;
            }
            bool fits = matrix != &temporary && matrix->ranges_k <= XDNA_RUNNER_SLOTS_A - XDNA_RUNNER_FIRST_READY_A;
            for (uint32_t r = 0; fits && r < matrix->ranges_k; r++) {
                const xdna_piece & piece = matrix->pieces[size_t(r) * matrix->ranges_n];
                fits                     = piece.first_input % 128 == 0 && piece.inputs % 128 == 0;
            }
            if (fits) {
                ggml_xdna_drain_early_packed(shared, backend);
                for (uint32_t r = 0; fits && r < matrix->ranges_k; r++) {
                    const xdna_piece & piece = matrix->pieces[size_t(r) * matrix->ranges_n];
                    if (!shared.runner.prepare_rows_a(XDNA_RUNNER_FIRST_READY_A + r, io.tokens, piece.inputs, error)) {
                        return false;
                    }
                    uint32_t  padded_m = 0;
                    uint8_t * buf_a    = shared.runner.prepared_buffer_a(XDNA_RUNNER_FIRST_READY_A + r, padded_m);
                    gated_pieces[r].first_head = piece.first_input / 128;
                    gated_pieces[r].heads      = piece.inputs / 128;
                    gated_pieces[r].padded_m   = padded_m;
                    gated_pieces[r].buffer_a   = buf_a;
                }
                gated_piece_count   = matrix->ranges_k;
                gated_spec.z        = static_cast<const float *>(gated_z->data);
                gated_spec.stride_z = size_t(io.value_heads) * 128;
                gated_spec.weights  = static_cast<const float *>(gated_weights->data);
                gated_spec.eps      = gated_eps;
                gated_spec.sigmoid  = gated_sigmoid;
                gated_spec.steps3   = xdna_gemm_steps3(shared.overlay);
                gated_spec.rounding = XDNA_ROUNDING;
                gated_spec.pieces   = gated_pieces;
                gated_spec.n_pieces = gated_piece_count;
                io.gated            = &gated_spec;
            } else if (matrix == &temporary) {
                ggml_xdna_free_matrix(shared, temporary);
            }
        }

        if (!shared.runner.run_gdn(io, times, error)) {
            return false;
        }
        for (uint32_t r = 0; r < gated_piece_count; r++) {
            if (!shared.runner.mark_flushed_rows_a(XDNA_RUNNER_FIRST_READY_A + r, gated_flush_times, error)) {
                return false;
            }
        }
    }
    if (gated_piece_count > 0) {
        for (ggml_tensor * mid : mid_state_ops) {
            if (!ggml_xdna_state_op_on_host(backend, mid, error)) {
                return false;
            }
        }
        backend.packed.active = true;
        backend.packed.rows   = gated_rows;
        backend.totals.gated_packed++;
        backend.totals.gated_flush_ms += gated_flush_times.flush_ms;
        backend.totals.pack_ms += gated_flush_times.flush_ms;
        last = gated_last;
    } else if (folded_cpy != nullptr) {
        last = state_last;
    }
    backend.totals.gdns++;
    backend.totals.gdn_npu_ms += times.npu_ms;
    backend.totals.gdn_pack_ms += times.pack_ms;
    backend.totals.gdn_unpack_ms += times.unpack_ms;
    return true;
}

// whether the queries of an attention come from an RMS norm (the norm of q of Qwen3.5, QK-norm) through
// views and the RoPE, as build_norm leaves them (RMS_NORM and the MUL by its weights). Then their values are of one
// size, and their blocks of 8 in bfp16 are precise enough (KL 0.000042 with Qwen3.5 0.8B in F32); without it, a few
// dimensions can be much larger than the others, and the others lose their bits in the blocks they share with them (KL
// 0.0039 with Granite 4.2 3B): Q and K go in two parts (ggml_xdna_flash_attention).
bool ggml_xdna_normed_queries(const ggml_tensor * q) {
    const ggml_tensor * at = q;
    for (int i = 0; i < 8 && at != nullptr; i++) {
        switch (at->op) {
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_RESHAPE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_CONT:
            case GGML_OP_ROPE:
                at = at->src[0];
                break;
            case GGML_OP_MUL:
                return at->src[0] != nullptr && at->src[0]->op == GGML_OP_RMS_NORM;
            case GGML_OP_RMS_NORM:
                return true;
            default:
                return false;
        }
    }
    return false;
}

// whether node is a FLASH_ATTN_EXT the backend takes: the attention of a batch of a prompt (as many
// tokens as a multiplication needs for the backend to take it), with the keys and the values in F16 (the cache of
// llama.cpp), at most as many keys as one multiplication has outputs, optional attention sinks in F32 (one per head),
// and no ALiBi, soft cap or rows of the cache (ggml_flash_attn_ext_rows), on an overlay of the prompts that gives C as
// strips of bfloat16 without splitting B; never emulated. The probe of resolve_fused_ops (src/llama-context.cpp) builds
// it with one token, which stays with the CPU, so flash attention stays on.
bool ggml_xdna_attn_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (node->op != GGML_OP_FLASH_ATTN_EXT || shared.settings.no_attn || shared.overlay.rows_c != 1 ||
        shared.overlay.output != XDNA_GEMM_OUTPUT_BF16 || shared.overlay.split != 1) {
        return false;
    }
    const ggml_tensor * q     = node->src[0];
    const ggml_tensor * k     = node->src[1];
    const ggml_tensor * v     = node->src[2];
    const ggml_tensor * mask  = node->src[3];
    const ggml_tensor * sinks = node->src[4];
    if (q == nullptr || k == nullptr || v == nullptr || node->src[5] != nullptr || node->src[6] != nullptr ||
        node->src[7] != nullptr || ggml_get_op_params_i32(node, 4) != 0 || q->type != GGML_TYPE_F32 ||
        k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || node->type != GGML_TYPE_F32) {
        return false;
    }
    float scale    = 0;
    float max_bias = 0;
    float soft_cap = 0;
    std::memcpy(&scale, reinterpret_cast<const float *>(node->op_params) + 0, sizeof(float));
    std::memcpy(&max_bias, reinterpret_cast<const float *>(node->op_params) + 1, sizeof(float));
    std::memcpy(&soft_cap, reinterpret_cast<const float *>(node->op_params) + 2, sizeof(float));
    if (!std::isfinite(scale) || max_bias != 0.0f || soft_cap != 0.0f) {
        return false;
    }
    const int64_t dk       = q->ne[0];
    const int64_t dv       = v->ne[0];
    const int64_t tokens   = q->ne[1];
    const int64_t heads    = q->ne[2];
    const int64_t keys     = k->ne[1];
    const int64_t kv_heads = k->ne[2];
    if (mask != nullptr &&
        (mask->type != GGML_TYPE_F16 || mask->ne[0] < keys || mask->ne[1] < tokens || mask->ne[2] != 1 ||
         mask->ne[3] != 1 || mask->nb[0] != sizeof(uint16_t) || mask->nb[1] % sizeof(uint16_t) != 0)) {
        return false;
    }
    if (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != heads || sinks->ne[1] != 1 ||
                             sinks->ne[2] != 1 || sinks->ne[3] != 1 || sinks->nb[0] != sizeof(float))) {
        return false;
    }
    return dk == k->ne[0] && dk > 0 && dk % 8 == 0 && dv > 0 && dv % 8 == 0 && 3 * dk <= shared.max_inputs &&
           dv <= shared.max_outputs && v->ne[1] == keys && v->ne[2] == kv_heads && kv_heads > 0 &&
           heads % kv_heads == 0 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 && tokens >= 1 &&
           tokens <= (int64_t(1) << 20) && keys >= 1 && keys <= int64_t(shared.max_outputs) &&
           (keys + shared.max_inputs - 1) / shared.max_inputs < int64_t(XDNA_RUNNER_SLOTS_A) &&
           q->nb[0] == sizeof(float) && k->nb[0] == sizeof(uint16_t) && v->nb[0] == sizeof(uint16_t) &&
           q->nb[1] % sizeof(float) == 0 && q->nb[2] % sizeof(float) == 0 && k->nb[1] % sizeof(uint16_t) == 0 &&
           k->nb[2] % sizeof(uint16_t) == 0 && v->nb[1] % sizeof(uint16_t) == 0 && v->nb[2] % sizeof(uint16_t) == 0 &&
           node->ne[0] == dv && node->ne[1] == heads && node->ne[2] == tokens && node->ne[3] == 1 &&
           ggml_is_contiguous(node);
}

bool ggml_xdna_full_op_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error);

bool ggml_xdna_flash_attention(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    xdna_shared & shared = ggml_xdna_shared();
    if (!ggml_xdna_attn_taken(shared, node) || node->data == nullptr) {
        error = "it is not an attention of this backend";
        return false;
    }
    const ggml_tensor * q     = node->src[0];
    const ggml_tensor * k     = node->src[1];
    const ggml_tensor * v     = node->src[2];
    const ggml_tensor * mask  = node->src[3];
    const ggml_tensor * sinks = node->src[4];
    if (q->data == nullptr || k->data == nullptr || v->data == nullptr || (mask != nullptr && mask->data == nullptr) ||
        (sinks != nullptr && sinks->data == nullptr)) {
        error = "a tensor of the attention has no memory";
        return false;
    }
    const bool split =
        shared.settings.attn_split == 1 || (shared.settings.attn_split == -1 && !ggml_xdna_normed_queries(q));
    const uint64_t min_attn_tokens = shared.settings.full >= 2 ? 1u :
                                     shared.settings.emulate   ? uint64_t(XDNA_DEFAULT_MIN_ROWS) :
                                                                 shared.settings.min_rows;
    if (shared.settings.emulate || ggml_flash_attn_ext_get_prec(node) == GGML_PREC_F32 ||
        uint64_t(q->ne[1]) < min_attn_tokens ||
        (split && k->ne[1] < int64_t(XDNA_ATTN_SPLIT_MIN_KEYS) && shared.settings.full == 0)) {
        return ggml_xdna_full_op_on_host(backend, node, error);
    }
    const double   start    = ggml_xdna_now_ms();
    const uint32_t dk       = uint32_t(q->ne[0]);
    const uint32_t dv       = uint32_t(v->ne[0]);
    const uint32_t tokens   = uint32_t(q->ne[1]);
    const uint32_t heads    = uint32_t(q->ne[2]);
    const uint32_t keys     = uint32_t(k->ne[1]);
    const uint32_t kv_heads = uint32_t(k->ne[2]);
    const uint32_t group    = heads / kv_heads;
    float          scale    = 1.0f;
    std::memcpy(&scale, node->op_params, sizeof(float));
    const xdna_overlay & overlay  = shared.overlay;
    const uint32_t       inputs_s = split ? 3 * dk : dk;

    // the pieces of the keys for O = P*V: as few as fit in the inputs of a multiplication, as even as whole tiles of K
    // let them be, each at least the tiles a core takes outside of its loop
    const uint32_t tile_k    = overlay.tile_k;
    const uint32_t min_k     = tile_k * xdna_gemm_tiles_k_outside(overlay);
    const uint32_t n_pieces  = (keys + shared.max_inputs - 1) / shared.max_inputs;
    const uint32_t per_piece = ((keys + n_pieces - 1) / n_pieces + tile_k - 1) / tile_k * tile_k;
    uint64_t       firsts[XDNA_RUNNER_SLOTS_C];
    uint32_t       counts[XDNA_RUNNER_SLOTS_C];
    uint32_t       valid[XDNA_RUNNER_SLOTS_C];
    uint32_t       slots_a[XDNA_RUNNER_SLOTS_C];
    uint32_t       used = 0;
    for (uint32_t p = 0; p < n_pieces && p < XDNA_RUNNER_SLOTS_C; p++) {
        const uint64_t first = uint64_t(p) * per_piece;
        if (first >= keys) {
            break;
        }
        valid[used]   = uint32_t(std::min<uint64_t>(per_piece, keys - first));
        counts[used]  = std::max(min_k, (valid[used] + tile_k - 1) / tile_k * tile_k);
        firsts[used]  = first;
        slots_a[used] = 1 + used;  // slot 0 holds Q
        used++;
    }
    if (used == 0 || used * uint64_t(per_piece) < keys || used + 1 > XDNA_RUNNER_SLOTS_A) {
        error = "the keys do not go into the pieces of a multiplication";
        return false;
    }

    // blocks of tokens of at most the rows of one command (with 5 heads a group, as Granite 4.2, 2048 rows cut a batch of
    // 512 in two, twice the commands)
    const uint32_t block_tokens = std::max<uint32_t>(1, XDNA_ROWS_PER_COMMAND / group);
    const uint32_t block_rows   = std::min(tokens, block_tokens) * group;
    backend.attn_o.resize(size_t(block_rows) * dv);
    backend.attn_sums.resize(block_rows);
    const uint64_t   strips      = (uint64_t(keys) + overlay.tile_n - 1) / overlay.tile_n;
    const uint16_t * mask_data   = mask != nullptr ? static_cast<const uint16_t *>(mask->data) : nullptr;
    const uint64_t   mask_stride = mask != nullptr ? mask->nb[1] / sizeof(uint16_t) : 0;
    const float *    sinks_data  = sinks != nullptr ? static_cast<const float *>(sinks->data) : nullptr;
    const uint64_t   k_stride    = k->nb[1] / sizeof(uint16_t);  // halves from a key to the next
    const uint64_t   v_stride    = v->nb[1] / sizeof(uint16_t);
    float *          out         = static_cast<float *>(node->data);

    xdna_gemm_times times;
    double          p_ms       = 0;
    double          p_flush_ms = 0;
    uint64_t        commands   = 0;
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        if (!ggml_xdna_open_runner(shared, error)) {
            return false;
        }
        xdna_runner & runner = shared.runner;
        runner.set_threads(uint32_t(std::max(1, backend.threads)));
        if (mask != nullptr) {
            backend.attn_kinds.resize(size_t(tokens) * strips);
            xdna_attn_mask_kinds(overlay, mask_data, mask_stride, tokens, keys, backend.attn_kinds.data(),
                                 &runner.get_workers());
        }

        // The work goes by items, a block of tokens of a head of keys each, one after the other: while the NPU multiplies P
        // by V of an item, the host converts the keys, the values and the queries of the next one and sends its S = Q*K^T,
        // which the NPU then computes while the host reads O of the item. The values go into two sets of buffers, one for
        // the head of the item and one for the next; the keys into one, free once the S that reads them is done. S goes
        // into the buffer of C after those of the pieces of P*V, so with 4 pieces (more than 12288 keys), and with
        // GGML_XDNA_NO_OVERLAP or GGML_XDNA_NO_ATTN_OVERLAP, every S waits for the item before it.
        struct xdna_attn_item {
            uint32_t head;  // of keys
            uint32_t first_token;
            uint32_t count;
        };

        std::vector<xdna_attn_item> items;
        for (uint32_t g = 0; g < kv_heads; g++) {
            for (uint32_t first_token = 0; first_token < tokens; first_token += block_tokens) {
                items.push_back({ g, first_token, std::min(block_tokens, tokens - first_token) });
            }
        }
        const bool overlap =
            !shared.settings.no_overlap && !shared.settings.no_attn_overlap && used < XDNA_RUNNER_SLOTS_C;
        // the keys and the values of the head of an item, converted once for all its blocks of tokens
        auto load_head_fn = [&](uint32_t in_head) {
            const uint16_t * keys_of =
                reinterpret_cast<const uint16_t *>(static_cast<const char *>(k->data) + in_head * k->nb[2]);
            const uint16_t * values_of =
                reinterpret_cast<const uint16_t *>(static_cast<const char *>(v->data) + in_head * v->nb[2]);
            if (!runner.load_attn_b(keys_of, k_stride, 1, keys, inputs_s, inputs_s, XDNA_ROUNDING_NEAREST,
                                    shared.attn_k, times, error, split ? dk : 0)) {
                return false;
            }
            for (uint32_t p = 0; p < used; p++) {
                if (!runner.load_attn_b(values_of + firsts[p] * v_stride, 1, v_stride, dv, counts[p], valid[p],
                                        XDNA_ROUNDING_NEAREST, shared.attn_v[in_head % 2][p], times, error)) {
                    return false;
                }
            }
            return true;
        };
        // the queries of an item into the buffer of A 0, and its S = Q*K^T into the buffer of C slot_c
        auto send_scores_fn = [&](const xdna_attn_item & in_item, uint32_t slot_c,
                                  xdna_runner::xdna_pending & in_pending) {
            xdna_attn_rows rows_of;
            rows_of.q            = reinterpret_cast<const float *>(static_cast<const char *>(q->data) +
                                                                   uint64_t(in_item.first_token) * q->nb[1] +
                                                                   uint64_t(in_item.head) * group * q->nb[2]);
            rows_of.token_stride = q->nb[1] / sizeof(float);
            rows_of.head_stride  = q->nb[2] / sizeof(float);
            rows_of.tokens       = in_item.count;
            rows_of.heads        = group;
            rows_of.scale        = scale;
            rows_of.split        = split;
            rows_of.dim          = dk;
            commands++;
            return runner.pack_attn_q(0, rows_of, inputs_s, XDNA_ROUNDING_NEAREST, times, error) &&
                   runner.submit_packed(shared.attn_k, 0, slot_c, in_pending, times, error);
        };
        const uint32_t            slot_s = overlap ? used : 0;  // the buffer of C of S
        xdna_runner::xdna_pending scores;
        if (!load_head_fn(items[0].head) || !send_scores_fn(items[0], slot_s, scores)) {
            return false;
        }
        for (size_t i = 0; i < items.size(); i++) {
            const xdna_attn_item & item = items[i];
            const uint32_t         rows = item.count * group;
            if (!runner.finish_packed(scores, nullptr, 0, false, times, error, false)) {
                return false;
            }
            // P into the rows of the pieces of O = P*V
            for (uint32_t p = 0; p < used; p++) {
                if (!runner.prepare_rows_a(slots_a[p], rows, counts[p], error)) {
                    return false;
                }
            }
            xdna_attn_scores scores_of;
            scores_of.mask = mask_data != nullptr ? mask_data + uint64_t(item.first_token) * mask_stride : nullptr;
            scores_of.mask_stride = mask_stride;
            scores_of.kinds =
                mask_data != nullptr ? backend.attn_kinds.data() + uint64_t(item.first_token) * strips : nullptr;
            scores_of.kinds_stride = uint32_t(strips);
            scores_of.sinks        = sinks_data != nullptr ? sinks_data + uint64_t(item.head) * group : nullptr;
            scores_of.heads        = group;
            xdna_gemm_times p_times;  // apart: its reading of S is not the reading of O
            if (!runner.pack_attn_p(slot_s, scores_of, slots_a, firsts, used, backend.attn_sums.data(),
                                    XDNA_ROUNDING_NEAREST, p_times, error)) {
                return false;
            }
            p_ms += p_times.unpack_ms;
            p_flush_ms += p_times.flush_ms;
            // O = P*V, every piece in flight at once, added up in their order
            xdna_runner::xdna_pending pending[XDNA_RUNNER_SLOTS_C];
            for (uint32_t p = 0; p < used; p++) {
                if (!runner.submit_packed(shared.attn_v[item.head % 2][p], slots_a[p], p, pending[p], times, error)) {
                    return false;
                }
                commands++;
            }
            // the next item while the NPU multiplies these: its keys and values when its head is another, and its S
            const bool next = i + 1 < items.size();
            if (next && overlap) {
                if ((items[i + 1].head != item.head && !load_head_fn(items[i + 1].head)) ||
                    !send_scores_fn(items[i + 1], slot_s, scores)) {
                    return false;
                }
            }
            xdna_gemm_target target;
            target.data   = backend.attn_o.data();
            target.stride = dv;
            target.first  = 0;
            target.count  = dv;
            for (uint32_t p = 0; p < used; p++) {
                if (!runner.finish_packed(pending[p], &target, 1, p > 0, times, error)) {
                    return false;
                }
            }
            // O over the sums of the rows of P, into the rows of the result: row r is the token first_token + r / group of
            // the head head * group + r % group
            const double o_start = ggml_xdna_now_ms();
            runner.get_workers().for_each((rows + 63) / 64, [&](uint32_t task) {
                const uint32_t end = std::min(rows, (task + 1) * 64);
                for (uint32_t r = task * 64; r < end; r++) {
                    const float   sum  = backend.attn_sums[r];
                    const float   inv  = sum > 0.0f ? 1.0f / sum : 0.0f;
                    const float * from = backend.attn_o.data() + size_t(r) * dv;
                    float *       to =
                        out +
                        (uint64_t(item.first_token + r / group) * heads + uint64_t(item.head) * group + r % group) * dv;
                    for (uint32_t d = 0; d < dv; d++) {
                        to[d] = from[d] * inv;
                    }
                }
            });
            times.unpack_ms += ggml_xdna_now_ms() - o_start;
            if (next && !overlap) {
                if ((items[i + 1].head != item.head && !load_head_fn(items[i + 1].head)) ||
                    !send_scores_fn(items[i + 1], slot_s, scores)) {
                    return false;
                }
            }
        }
    }
    backend.totals.attns++;
    backend.totals.attn_commands += commands;
    backend.totals.attn_npu_ms += times.npu_ms;
    backend.totals.attn_pack_ms += times.pack_ms;
    backend.totals.attn_p_ms += p_ms;
    backend.totals.attn_unpack_ms += times.unpack_ms;
    backend.totals.attn_flush_ms += times.flush_ms + p_flush_ms;
    backend.totals.attn_ms += ggml_xdna_now_ms() - start;
    return true;
}

// whether the backend takes the layers of linear attention while a token is generated
// (GGML_XDNA_LINEAR): on the NPU, with the chained overlay (version 9, the only one the host takes) and the recurrent
// states in buffers of the driver
bool ggml_xdna_linear_on(const xdna_shared & shared) {
    const bool want_linear =
        shared.settings.linear ||
        (shared.settings.full >= 2 ||
         (shared.settings.full == 1 && !(ggml_xdna_moe_active_for_rows(shared, 1) && !shared.settings.moe_gemv)));
    return want_linear && shared.chain_ready && !shared.settings.emulate && !shared.settings.no_state_buffers &&
           !shared.state_buffers.empty();
}

bool ggml_xdna_linear_taken(const xdna_shared & shared, const ggml_tensor * node);

bool ggml_xdna_state_op_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (shared.settings.no_gdn_fold || shared.settings.no_gdn || shared.settings.emulate ||
        shared.settings.no_state_buffers || shared.overlay.gdn != 1 || node->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    switch (node->op) {
        case GGML_OP_SCALE:
            {
                if (a == nullptr || b != nullptr || a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
                    !ggml_is_contiguous(node) || !ggml_are_same_shape(a, node)) {
                    return false;
                }
                float params[2] = {};
                memcpy(params, node->op_params, sizeof(params));
                return params[0] == 0.0f && params[1] == 0.0f;
            }
        case GGML_OP_GET_ROWS:
            return a != nullptr && b != nullptr && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_I32 &&
                   a->nb[0] == sizeof(float) && a->ne[2] == 1 && a->ne[3] == 1 && b->nb[0] == sizeof(int32_t) &&
                   b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 && ggml_is_contiguous(b) &&
                   node->ne[0] == a->ne[0] && node->ne[1] == b->ne[0] && node->ne[2] == 1 && node->ne[3] == 1 &&
                   ggml_is_contiguous(node);
        case GGML_OP_CPY:
            {
                if (a == nullptr || b == nullptr || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
                    a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || !ggml_is_contiguous(a) || b->ne[3] != 1 ||
                    !ggml_are_same_shape(b, node) || !ggml_are_same_stride(b, node) ||
                    ggml_nelements(a) != ggml_nelements(node) || b->ne[0] <= 0 ||
                    ggml_nelements(node) % b->ne[0] != 0) {
                    return false;
                }
                const ggml_tensor * root = a->view_src != nullptr ? a->view_src : a;
                return root->op != GGML_OP_GATED_DELTA_NET || ggml_xdna_gdn_taken(shared, root) ||
                       ggml_xdna_linear_taken(shared, root);
            }
        default:
            return false;
    }
}

bool ggml_xdna_state_op_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (node->data == nullptr || a == nullptr || a->data == nullptr || (b != nullptr && b->data == nullptr)) {
        error = "a tensor of a state operation has no memory";
        return false;
    }
    if (node->op == GGML_OP_SCALE || node->op == GGML_OP_CPY) {
        xdna_shared &               shared = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.clean_states.clear();
    }
    constexpr size_t parallel_bytes = 512u << 10;
    switch (node->op) {
        case GGML_OP_SCALE:
            {
                const size_t  count = size_t(ggml_nelements(node));
                const float * src   = static_cast<const float *>(a->data);
                float *       dst   = static_cast<float *>(node->data);
                if (count * sizeof(float) >= parallel_bytes) {
                    xdna_shared &               shared = ggml_xdna_shared();
                    std::lock_guard<std::mutex> lock(shared.mutex);
                    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
                    const uint32_t tasks = std::max(1u, shared.runner.get_workers().get_threads());
                    shared.runner.get_workers().for_each(tasks, [&](uint32_t task) {
                        const size_t first = count * task / tasks;
                        const size_t end   = count * (task + 1) / tasks;
                        for (size_t i = first; i < end; i++) {
                            dst[i] = src[i] * 0.0f;
                        }
                    });
                } else {
                    for (size_t i = 0; i < count; i++) {
                        dst[i] = src[i] * 0.0f;
                    }
                }
                return true;
            }
        case GGML_OP_GET_ROWS:
            {
                const int64_t   rows      = b->ne[0];
                const size_t    row_bytes = size_t(a->ne[0]) * sizeof(float);
                const int32_t * indices   = static_cast<const int32_t *>(b->data);
                const char *    src_base  = static_cast<const char *>(a->data);
                char *          dst_base  = static_cast<char *>(node->data);
                for (int64_t r = 0; r < rows; r++) {
                    if (indices[r] < 0 || indices[r] >= a->ne[1]) {
                        error = "a state row index is out of bounds";
                        return false;
                    }
                }
                if (size_t(rows) * row_bytes >= parallel_bytes) {
                    xdna_shared &               shared = ggml_xdna_shared();
                    std::lock_guard<std::mutex> lock(shared.mutex);
                    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
                    const uint32_t tasks = std::max(1u, shared.runner.get_workers().get_threads());
                    shared.runner.get_workers().for_each(tasks, [&](uint32_t task) {
                        for (int64_t r = 0; r < rows; r++) {
                            const size_t first = row_bytes * task / tasks;
                            const size_t end   = row_bytes * (task + 1) / tasks;
                            std::memcpy(dst_base + size_t(r) * row_bytes + first,
                                        src_base + size_t(indices[r]) * a->nb[1] + first, end - first);
                        }
                    });
                } else {
                    for (int64_t r = 0; r < rows; r++) {
                        std::memcpy(dst_base + size_t(r) * row_bytes, src_base + size_t(indices[r]) * a->nb[1],
                                    row_bytes);
                    }
                }
                return true;
            }
        case GGML_OP_CPY:
            {
                const char * src = static_cast<const char *>(a->data);
                char *       dst = static_cast<char *>(b->data);
                if (ggml_is_contiguous(b)) {
                    const size_t bytes = ggml_nbytes(b);
                    if (src != dst) {
                        if (bytes >= parallel_bytes) {
                            xdna_shared &               shared = ggml_xdna_shared();
                            std::lock_guard<std::mutex> lock(shared.mutex);
                            shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
                            const uint32_t tasks = std::max(1u, shared.runner.get_workers().get_threads());
                            shared.runner.get_workers().for_each(tasks, [&](uint32_t task) {
                                const size_t first = bytes * task / tasks;
                                const size_t end   = bytes * (task + 1) / tasks;
                                std::memcpy(dst + first, src + first, end - first);
                            });
                        } else {
                            std::memcpy(dst, src, bytes);
                        }
                    }
                    return true;
                }
                const size_t row_bytes = size_t(b->ne[0]) * sizeof(float);
                size_t       src_off   = 0;
                for (int64_t i2 = 0; i2 < b->ne[2]; i2++) {
                    for (int64_t i1 = 0; i1 < b->ne[1]; i1++) {
                        std::memcpy(dst + size_t(i1) * b->nb[1] + size_t(i2) * b->nb[2], src + src_off, row_bytes);
                        src_off += row_bytes;
                    }
                }
                return true;
            }
        default:
            error = "it is not a state operation";
            return false;
    }
}

bool ggml_xdna_shape_is(const ggml_tensor * tensor, int64_t p0, int64_t p1, int64_t p2, int64_t p3) {
    return tensor != nullptr && tensor->ne[0] == p0 && tensor->ne[1] == p1 && tensor->ne[2] == p2 &&
           tensor->ne[3] == p3;
}

bool ggml_xdna_is_unary(const ggml_tensor * tensor, enum ggml_unary_op op) {
    return tensor != nullptr && tensor->op == GGML_OP_UNARY && ggml_get_unary_op(tensor) == op;
}

// Short 4-tap 1D convolution + SiLU + 3-row state update on prompt batches (computed while reading strip-layout C when folded, else on host).
bool ggml_xdna_conv_taken(const xdna_shared & shared, const ggml_tensor * node, int depth = 0) {
    if (depth > 16 || shared.settings.no_conv || shared.settings.no_fuse || shared.settings.emulate ||
        node->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (a == nullptr || a->type != GGML_TYPE_F32 || (b != nullptr && b->type != GGML_TYPE_F32)) {
        return false;
    }
    const auto batch_fn = [&](int64_t in_tokens) {
        return in_tokens >= 3 && uint64_t(in_tokens) >= shared.settings.min_rows;
    };
    switch (node->op) {
        case GGML_OP_SSM_CONV:
            {
                // the input [3 + tokens][channels] through a transposed view (the channels the size of a float apart)
                const int64_t channels = node->ne[0];
                const int64_t tokens   = node->ne[1];
                return b != nullptr && ggml_xdna_shape_is(b, 4, channels, 1, 1) && ggml_is_contiguous(b) &&
                       ggml_xdna_shape_is(a, tokens + 3, channels, 1, 1) && a->nb[1] == sizeof(float) &&
                       a->nb[0] != sizeof(float) && node->ne[2] == 1 && node->ne[3] == 1 && ggml_is_contiguous(node) &&
                       channels % 16 == 0 && batch_fn(tokens);
            }
        case GGML_OP_UNARY:
            return ggml_get_unary_op(node) == GGML_UNARY_OP_SILU && a->op == GGML_OP_SSM_CONV &&
                   ggml_xdna_conv_taken(shared, a, depth + 1) && ggml_are_same_shape(a, node) &&
                   ggml_is_contiguous(a) && ggml_is_contiguous(node);
        case GGML_OP_CPY:
            {
                // [3][channels] (the 3 rows of a channel next to each other) from the last rows of such a CONCAT
                const ggml_tensor * concat = a->view_src;
                return b != nullptr && concat != nullptr && concat->op == GGML_OP_CONCAT &&
                       concat->type == GGML_TYPE_F32 && ggml_xdna_shape_is(a, 3, concat->ne[0], 1, 1) &&
                       a->nb[1] == sizeof(float) && ggml_is_contiguous(b) && ggml_nelements(b) == ggml_nelements(a) &&
                       concat->ne[0] % 16 == 0 && batch_fn(concat->ne[1] - 3);
            }
        default:
            return false;
    }
}

// whether two tensors share memory
bool ggml_xdna_overlap(const ggml_tensor * in_a, const ggml_tensor * in_b) {
    if (in_a == nullptr || in_b == nullptr || in_a->data == nullptr || in_b->data == nullptr) {
        return false;
    }
    const char * a = static_cast<const char *>(in_a->data);
    const char * b = static_cast<const char *>(in_b->data);
    return a < b + ggml_nbytes(in_b) && b < a + ggml_nbytes(in_a);
}

// Check whether the short convolution + SiLU following concat_index can be folded into C strip unpacking without aliasing intermediate tensors.
bool ggml_xdna_conv_fold(const struct ggml_cgraph *         graph,
                         int                                concat_index,
                         const std::vector<ggml_tensor *> & group,
                         const ggml_tensor *                member,
                         xdna_conv_fold &                   fold) {
    const xdna_shared & shared = ggml_xdna_shared();
    const ggml_tensor * concat = graph->nodes[concat_index];
    const ggml_tensor * rows   = member->src[1];
    if (shared.settings.no_conv || shared.settings.no_conv_fold || shared.overlay.rows_c != 1 ||
        shared.overlay.tile_n == 0 || shared.overlay.tile_n > 64 || concat->src[0]->ne[1] != 3 ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_is_contiguous(member) || rows == nullptr) {
        return false;
    }
    const ggml_tensor * copy = nullptr;
    const ggml_tensor * conv = nullptr;
    const ggml_tensor * silu = nullptr;
    for (int j = concat_index + 1; j < graph->n_nodes && silu == nullptr; j++) {
        const ggml_tensor * node = graph->nodes[j];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_xdna_does_nothing(node)) {
            continue;
        }
        if (node->op == GGML_OP_CPY && copy == nullptr && conv == nullptr && node->src[0]->view_src == concat &&
            ggml_xdna_conv_taken(shared, node)) {
            copy = node;
        } else if (node->op == GGML_OP_SSM_CONV && conv == nullptr && node->src[0]->view_src == concat &&
                   ggml_xdna_conv_taken(shared, node)) {
            conv = node;
        } else if (conv != nullptr && node->op == GGML_OP_UNARY && node->src[0] == conv &&
                   ggml_xdna_conv_taken(shared, node)) {
            silu = node;
        } else {
            return false;
        }
    }
    if (silu == nullptr || silu->data == nullptr || concat->data == nullptr || conv->src[1]->data == nullptr ||
        concat->src[0]->data == nullptr || ggml_xdna_use_count(graph, conv) != 1 ||
        (conv->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const int64_t  tokens   = conv->ne[1];
    const int64_t  channels = conv->ne[0];
    const uint64_t count    = uint64_t(rows->ne[1]) * uint64_t(rows->ne[2]) * uint64_t(rows->ne[3]);
    const uint64_t inputs   = uint64_t(member->src[0]->ne[0]);
    if (concat->ne[0] != channels || concat->ne[1] != tokens + 3 || member->ne[0] != channels ||
        count != uint64_t(tokens) || count > XDNA_ROWS_PER_COMMAND || inputs > shared.max_inputs ||
        ggml_xdna_by_rows(shared, count, uint32_t(inputs))) {
        return false;
    }
    // nothing else reads the CONCAT, whose rows between the first 3 and the last 3 are then not written
    for (int j = 0; j < graph->n_nodes; j++) {
        const ggml_tensor * node = graph->nodes[j];
        if (node == copy || node == conv || ggml_xdna_does_nothing(node)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * source = node->src[s];
            if (source != nullptr && (source == concat || source->view_src == concat)) {
                return false;
            }
        }
    }
    // and the memory of the SILU apart from what is written or read before its turn
    for (const ggml_tensor * node : group) {
        if (node != member && ggml_xdna_overlap(silu, node)) {
            return false;
        }
    }
    if (ggml_xdna_overlap(silu, concat) || (copy != nullptr && ggml_xdna_overlap(silu, copy))) {
        return false;
    }
    fold.conv     = conv;
    fold.silu     = silu;
    fold.concat   = concat;
    fold.tokens   = tokens;
    fold.channels = channels;
    return true;
}

// the weights of the SSM_CONV conv by tap, [4][channels], into backend.conv_weights_arr, as the CPU
// backend lays them out in its work buffer
void ggml_xdna_conv_weights(xdna_backend & backend, const ggml_tensor * conv) {
    const int64_t       channels = conv->ne[0];
    const ggml_tensor * kernel   = conv->src[1];
    backend.conv_weights_arr.resize(size_t(4 * channels));
    for (int64_t c = 0; c < channels; c++) {
        const float * taps =
            reinterpret_cast<const float *>(static_cast<const char *>(kernel->data) + c * kernel->nb[1]);
        for (int64_t k = 0; k < 4; k++) {
            backend.conv_weights_arr[size_t(k * channels + c)] = taps[k];
        }
    }
}

// for a short convolution that goes with its projection (ggml_xdna_conv_fold), its weights by tap and its old
// states, [3][channels] (the first operand of the CONCAT, read as ggml_xdna_concat_head reads it), into the backend before the
// multiplication writes anything
void ggml_xdna_conv_prepare(xdna_backend & backend, const xdna_conv_fold & fold) {
    const int64_t       channels = fold.channels;
    const ggml_tensor * head     = fold.concat->src[0];
    ggml_xdna_conv_weights(backend, fold.conv);
    backend.conv_head_arr.resize(size_t(3 * channels));
    for (int64_t r = 0; r < 3; r++) {
        for (int64_t c = 0; c < channels; c++) {
            backend.conv_head_arr[size_t(r * channels + c)] = *reinterpret_cast<const float *>(
                static_cast<const char *>(head->data) + c * head->nb[0] + r * head->nb[1]);
        }
    }
}

// an operation of the short convolution of a batch (ggml_xdna_conv_taken) that did not go with its projection,
// on the host with the same arithmetic as the CPU backend: the copy of the states, a SILU alone (row by row, as
// ggml_compute_forward_silu_f32), or the SSM_CONV, with the SILU right after it when nothing else reads the
// convolution (as ggml_cpu_try_fuse_ops: the convolution itself is then not written), and last is then that SILU
bool ggml_xdna_conv_on_host(xdna_backend &             backend,
                            const struct ggml_cgraph * graph,
                            int                        index,
                            int &                      last,
                            std::string &              error) {
    ggml_tensor *       node = graph->nodes[index];
    const ggml_tensor * a    = node->src[0];
    last                     = index;
    if (node->data == nullptr || a->data == nullptr || (node->src[1] != nullptr && node->src[1]->data == nullptr)) {
        error = "a tensor has no memory";
        return false;
    }
    if (node->op == GGML_OP_CPY) {
        // value (k, c) of the source, the row k of the channel c, to k + 3 c of the cell
        const int64_t channels = a->ne[1];
        float *       to       = static_cast<float *>(node->data);
        const char *  from     = static_cast<const char *>(a->data);
        for (int64_t c = 0; c < channels; c++) {
            for (int64_t k = 0; k < 3; k++) {
                to[c * 3 + k] = *reinterpret_cast<const float *>(from + k * a->nb[0] + c * a->nb[1]);
            }
        }
        backend.totals.conv_copies++;
        return true;
    }
    const auto                  start  = std::chrono::steady_clock::now();
    xdna_shared &               shared = ggml_xdna_shared();
    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
    xdna_workers & workers  = shared.runner.get_workers();
    const int64_t  channels = node->ne[0];
    const int64_t  tokens   = node->ne[1];
    if (node->op == GGML_OP_UNARY) {
        workers.for_each(uint32_t(tokens), [&](uint32_t token) {
            xdna_silu(reinterpret_cast<const float *>(static_cast<const char *>(a->data) + token * a->nb[1]),
                      reinterpret_cast<float *>(static_cast<char *>(node->data) + token * node->nb[1]),
                      uint32_t(channels));
        });
        backend.totals.conv_silus++;
        backend.totals.conv_host_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return true;
    }
    // the SSM_CONV, with its SILU when that is the next operation and nothing else reads the convolution
    ggml_tensor * out  = node;
    int           next = index + 1;
    while (next < graph->n_nodes && ((graph->nodes[next]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                     ggml_xdna_does_nothing(graph->nodes[next]))) {
        next++;
    }
    if (next < graph->n_nodes && graph->nodes[next]->op == GGML_OP_UNARY && graph->nodes[next]->src[0] == node &&
        ggml_xdna_conv_taken(shared, graph->nodes[next]) && graph->nodes[next]->data != nullptr &&
        ggml_xdna_use_count(graph, node) == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        out  = graph->nodes[next];
        last = next;
    }
    ggml_xdna_conv_weights(backend, node);
    const float * weights = backend.conv_weights_arr.data();
    const bool    silu    = out != node;
    workers.for_each(uint32_t(tokens), [&](uint32_t token) {
        // the 4 rows of the window of the token (the 3 before it and its own), the channels next to each other
        const char *  from    = static_cast<const char *>(a->data) + token * a->nb[0];
        const float * taps[4] = { reinterpret_cast<const float *>(from),
                                  reinterpret_cast<const float *>(from + a->nb[0]),
                                  reinterpret_cast<const float *>(from + 2 * a->nb[0]),
                                  reinterpret_cast<const float *>(from + 3 * a->nb[0]) };
        xdna_conv_token(taps, weights, uint64_t(channels),
                        reinterpret_cast<float *>(static_cast<char *>(out->data) + token * out->nb[1]),
                        uint32_t(channels), silu);
    });
    backend.totals.convs_host++;
    backend.totals.conv_host_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
}

// whether node is an operation of a layer of linear attention of Qwen3.5 4B while a token is
// generated that the backend takes (ggml_xdna_linear_on), by its shape and by what it reads: the copy of the new states of the
// convolution into their cell of the cache, the convolution and its SiLU, the L2 norms of q and k (RMS_NORM and
// SCALE), the gate g (the ADD of the bias ssm_dt, SOFTPLUS and the MUL by ssm_a), beta (SIGMOID), the recurrence of
// one token in its cell of the cache, and the gated norm (RMS_NORM, the MUL by ssm_norm, the SiLU of z and their MUL).
// The recurrence has to update its state in place (ggml_gated_delta_net_set_state_in_place): the probe of llama.cpp
// for the fused recurrence (resolve_fused_ops) builds it on a cache with a cell to clear, so not in place, and would
// take it as not supported if it went to another device than its layer. The backend gives them to the NPU as one
// phase when they make a whole layer (ggml_xdna_match_linear), and otherwise computes them one by one on the host
// (ggml_xdna_linear_on_host); the copy always goes there.
bool ggml_xdna_linear_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (!ggml_xdna_linear_on(shared) || node->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t       dim      = XDNA_CHAIN_RECURRENCE_DIM;
    const int64_t       heads    = XDNA_CHAIN_LINEAR_HEADS;
    const int64_t       keys     = XDNA_CHAIN_LINEAR_KEYS;
    const int64_t       channels = XDNA_CHAIN_LINEAR_CHANNELS;
    const int64_t       taps     = XDNA_CHAIN_LINEAR_TAPS;
    const ggml_tensor * a        = node->src[0];
    const ggml_tensor * b        = node->src[1];
    if (a == nullptr || a->type != GGML_TYPE_F32 || (b != nullptr && b->type != GGML_TYPE_F32)) {
        return false;
    }
    switch (node->op) {
        case GGML_OP_CPY:
            // the last 3 rows of the CONCAT, transposed, into the cell of the cache
            return b != nullptr && ggml_xdna_shape_is(a, taps - 1, channels, 1, 1) && a->nb[1] == sizeof(float) &&
                   ggml_nelements(b) == (taps - 1) * channels && ggml_is_contiguous(b);
        case GGML_OP_SSM_CONV:
            // of the CONCAT through a transposed view: the 3 old states and the token, channel by channel
            return b != nullptr && ggml_xdna_shape_is(a, taps, channels, 1, 1) && a->nb[1] == sizeof(float) &&
                   ggml_xdna_shape_is(b, taps, channels, 1, 1) && ggml_is_contiguous(b) &&
                   ggml_xdna_shape_is(node, channels, 1, 1, 1) && ggml_is_contiguous(node);
        case GGML_OP_UNARY:
            if (!ggml_are_same_shape(a, node) || !ggml_is_contiguous(a) || !ggml_is_contiguous(node)) {
                return false;
            }
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_SILU:
                    // of the convolution, and of z
                    return (ggml_xdna_shape_is(node, channels, 1, 1, 1) && a->op == GGML_OP_SSM_CONV) ||
                           (ggml_xdna_shape_is(node, dim, heads, 1, 1) &&
                            ggml_xdna_through_reshapes(a)->op == GGML_OP_MUL_MAT);
                case GGML_UNARY_OP_SOFTPLUS:
                    return ggml_xdna_shape_is(node, heads, 1, 1, 1) && a->op == GGML_OP_ADD;
                case GGML_UNARY_OP_SIGMOID:
                    return ggml_xdna_shape_is(node, 1, heads, 1, 1) &&
                           ggml_xdna_through_reshapes(a)->op == GGML_OP_MUL_MAT;
                default:
                    return false;
            }
        case GGML_OP_RMS_NORM:
            {
                // of q or of k, views of the SiLU of the convolution, or of the outputs of the recurrence, a view of it
                const ggml_tensor * base = a->view_src;
                return a->op == GGML_OP_VIEW && base != nullptr && ggml_are_same_shape(a, node) &&
                       a->nb[0] == sizeof(float) && a->nb[1] == dim * sizeof(float) && ggml_is_contiguous(node) &&
                       ((ggml_xdna_shape_is(node, dim, keys, 1, 1) && ggml_xdna_is_unary(base, GGML_UNARY_OP_SILU)) ||
                        (ggml_xdna_shape_is(node, dim, heads, 1, 1) && base->op == GGML_OP_GATED_DELTA_NET));
            }
        case GGML_OP_SCALE:
            return ggml_xdna_shape_is(node, dim, keys, 1, 1) && a->op == GGML_OP_RMS_NORM &&
                   ggml_are_same_shape(a, node) && ggml_is_contiguous(a) && ggml_is_contiguous(node);
        case GGML_OP_ADD:
            // alpha, of its projection, and the bias ssm_dt
            if (b == nullptr || !ggml_xdna_shape_is(node, heads, 1, 1, 1) || !ggml_is_contiguous(node)) {
                return false;
            }
            for (int side = 0; side < 2; side++) {
                const ggml_tensor * alpha = node->src[side];
                const ggml_tensor * bias  = node->src[1 - side];
                if (ggml_xdna_through_reshapes(alpha)->op == GGML_OP_MUL_MAT && ggml_nelements(alpha) == heads &&
                    ggml_is_contiguous(alpha) && ggml_xdna_is_weight(bias) && ggml_nelements(bias) == heads &&
                    ggml_is_contiguous(bias)) {
                    return true;
                }
            }
            return false;
        case GGML_OP_MUL:
            if (b == nullptr || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(node)) {
                return false;
            }
            for (int side = 0; side < 2; side++) {
                const ggml_tensor * self_obj = node->src[side];
                const ggml_tensor * other    = node->src[1 - side];
                // g: softplus(alpha + ssm_dt) by ssm_a
                if (ggml_xdna_shape_is(node, heads, 1, 1, 1) && ggml_xdna_is_unary(self_obj, GGML_UNARY_OP_SOFTPLUS) &&
                    ggml_xdna_is_weight(other) && ggml_nelements(other) == heads) {
                    return true;
                }
                // the gated norm: the norm of the outputs by ssm_norm, and that by silu(z)
                if (ggml_xdna_shape_is(node, dim, heads, 1, 1) && self_obj->op == GGML_OP_RMS_NORM &&
                    ggml_xdna_is_weight(other) && ggml_xdna_shape_is(other, dim, 1, 1, 1)) {
                    return true;
                }
                if (ggml_xdna_shape_is(node, dim, heads, 1, 1) && ggml_xdna_is_unary(self_obj, GGML_UNARY_OP_SILU) &&
                    ggml_xdna_shape_is(self_obj, dim, heads, 1, 1) && other->op == GGML_OP_MUL &&
                    ggml_xdna_shape_is(other, dim, heads, 1, 1)) {
                    return true;
                }
            }
            return false;
        case GGML_OP_GATED_DELTA_NET:
            {
                // one token, the state of the 32 heads in its cell of a buffer of states of this backend, updated there
                const ggml_tensor * k    = node->src[1];
                const ggml_tensor * v    = node->src[2];
                const ggml_tensor * g    = node->src[3];
                const ggml_tensor * beta = node->src[4];
                const ggml_tensor * s    = node->src[5];
                if (k == nullptr || v == nullptr || g == nullptr || beta == nullptr || s == nullptr) {
                    return false;
                }
                for (const ggml_tensor * tensor : { k, v, g, beta, s }) {
                    if (tensor->type != GGML_TYPE_F32) {
                        return false;
                    }
                }
                return ggml_xdna_shape_is(a, dim, keys, 1, 1) && ggml_xdna_shape_is(k, dim, keys, 1, 1) &&
                       ggml_xdna_shape_is(v, dim, heads, 1, 1) && a->nb[0] == sizeof(float) &&
                       k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float) &&
                       ggml_xdna_shape_is(g, 1, heads, 1, 1) && ggml_is_contiguous(g) &&
                       ggml_xdna_shape_is(beta, 1, heads, 1, 1) && ggml_is_contiguous(beta) &&
                       ggml_xdna_shape_is(s, dim, dim, heads, 1) && ggml_is_contiguous(s) && node->src[6] == nullptr &&
                       ggml_get_op_params_i32(node, 0) == 1 && ggml_is_contiguous(node);
            }
        default:
            return false;
    }
}

// the whole layer of linear attention of the recurrence gdn (ggml_xdna_linear_taken) when all its operations
// from the convolution to the gated norm are in the part of the graph graph (index_of: their indexes in it), as
// build_layer_attn_linear makes them, none of them but the last is an output of the graph and their results have no
// other use than the next of them. False otherwise, with nothing done.
bool ggml_xdna_match_linear(const struct ggml_cgraph *                           graph,
                            const ggml_tensor *                                  gdn,
                            const std::unordered_map<const ggml_tensor *, int> & index_of,
                            xdna_linear_block &                                  in_block) {
    const xdna_shared & shared    = ggml_xdna_shared();
    const int64_t       dim       = XDNA_CHAIN_RECURRENCE_DIM;
    const int64_t       heads     = XDNA_CHAIN_LINEAR_HEADS;
    const int64_t       channels  = XDNA_CHAIN_LINEAR_CHANNELS;
    const int64_t       taps      = XDNA_CHAIN_LINEAR_TAPS;
    const size_t        key_bytes = size_t(XDNA_CHAIN_LINEAR_KEYS) * size_t(dim) * sizeof(float);
    xdna_linear_block   block;
    block.gdn     = gdn;
    // q and k: the SCALE of the RMS_NORM of a view of the SiLU of the convolution; v: a view of it
    block.scale_q = gdn->src[0];
    block.scale_k = gdn->src[1];
    if (block.scale_q->op != GGML_OP_SCALE || block.scale_k->op != GGML_OP_SCALE) {
        return false;
    }
    block.norm_q = block.scale_q->src[0];
    block.norm_k = block.scale_k->src[0];
    if (block.norm_q->op != GGML_OP_RMS_NORM || block.norm_k->op != GGML_OP_RMS_NORM) {
        return false;
    }
    const ggml_tensor * view_q = block.norm_q->src[0];
    const ggml_tensor * view_k = block.norm_k->src[0];
    const ggml_tensor * view_v = gdn->src[2];
    block.silu                 = view_q->view_src;
    if (view_q->op != GGML_OP_VIEW || view_k->op != GGML_OP_VIEW || view_v->op != GGML_OP_VIEW ||
        block.silu == nullptr || view_k->view_src != block.silu || view_v->view_src != block.silu ||
        view_q->view_offs != 0 || view_k->view_offs != key_bytes || view_v->view_offs != 2 * key_bytes ||
        !ggml_xdna_is_unary(block.silu, GGML_UNARY_OP_SILU) || block.silu->src[0]->op != GGML_OP_SSM_CONV) {
        return false;
    }
    block.conv                 = block.silu->src[0];
    // the input of the convolution: a transposed view of the whole CONCAT
    const ggml_tensor * input  = block.conv->src[0];
    const ggml_tensor * concat = input->view_src;
    if (input->op != GGML_OP_TRANSPOSE || concat == nullptr || input->view_offs != 0 || concat->data == nullptr ||
        !ggml_xdna_shape_is(concat, channels, taps, 1, 1) || !ggml_is_contiguous(concat)) {
        return false;
    }
    block.input  = static_cast<const float *>(concat->data);
    block.kernel = block.conv->src[1];
    // the L2 norms: an RMS_NORM with eps / 128 and the SCALE by 1 / sqrt(128), without a bias, the two alike
    float scale_q[2];
    float scale_k[2];
    float eps_q;
    float eps_k;
    memcpy(scale_q, block.scale_q->op_params, sizeof(scale_q));
    memcpy(scale_k, block.scale_k->op_params, sizeof(scale_k));
    memcpy(&eps_q, block.norm_q->op_params, sizeof(float));
    memcpy(&eps_k, block.norm_k->op_params, sizeof(float));
    if (scale_q[0] != scale_k[0] || scale_q[1] != 0.0f || scale_k[1] != 0.0f ||
        std::fabs(scale_q[0] * std::sqrt(float(dim)) - 1.0f) > 1e-6f || eps_q != eps_k || !(eps_q >= 0.0f)) {
        return false;
    }
    block.eps_l2 = eps_q * float(dim);
    // g: reshapes of the MUL of the SOFTPLUS of the ADD of alpha and ssm_dt by ssm_a
    block.gate   = ggml_xdna_through_reshapes(gdn->src[3]);
    if (block.gate->op != GGML_OP_MUL) {
        return false;
    }
    for (int side = 0; side < 2; side++) {
        if (ggml_xdna_is_unary(block.gate->src[side], GGML_UNARY_OP_SOFTPLUS) &&
            ggml_xdna_is_weight(block.gate->src[1 - side])) {
            block.softplus = block.gate->src[side];
            block.a        = static_cast<const float *>(block.gate->src[1 - side]->data);
        }
    }
    if (block.softplus == nullptr || block.softplus->src[0]->op != GGML_OP_ADD) {
        return false;
    }
    block.biased = block.softplus->src[0];
    for (int side = 0; side < 2; side++) {
        const ggml_tensor * alpha = block.biased->src[side];
        const ggml_tensor * bias  = block.biased->src[1 - side];
        if (ggml_xdna_through_reshapes(alpha)->op == GGML_OP_MUL_MAT && ggml_xdna_is_weight(bias)) {
            block.alpha = static_cast<const float *>(alpha->data);
            block.dt    = static_cast<const float *>(bias->data);
        }
    }
    // beta: the SIGMOID of its projection
    block.beta = gdn->src[4];
    if (!ggml_xdna_is_unary(block.beta, GGML_UNARY_OP_SIGMOID) || block.alpha == nullptr) {
        return false;
    }
    block.beta_in     = static_cast<const float *>(block.beta->src[0]->data);
    // the gated norm, after the recurrence in the part: the RMS_NORM of the view of its outputs, by ssm_norm, by silu(z)
    const auto at_gdn = index_of.find(gdn);
    if (at_gdn == index_of.end()) {
        return false;
    }
    for (int i = at_gdn->second + 1; i < graph->n_nodes && block.out == nullptr; i++) {
        const ggml_tensor * node = graph->nodes[i];
        if (block.norm_o == nullptr) {
            if (node->op == GGML_OP_RMS_NORM && node->src[0]->op == GGML_OP_VIEW && node->src[0]->view_src == gdn &&
                node->src[0]->view_offs == 0 && ggml_xdna_shape_is(node, dim, heads, 1, 1)) {
                block.norm_o = node;
            }
        } else if (block.weighted == nullptr) {
            for (int side = 0; side < 2 && node->op == GGML_OP_MUL; side++) {
                if (node->src[side] == block.norm_o && ggml_xdna_is_weight(node->src[1 - side]) &&
                    ggml_xdna_shape_is(node->src[1 - side], dim, 1, 1, 1)) {
                    block.weighted = node;
                    block.norm     = node->src[1 - side];
                }
            }
        } else {
            for (int side = 0; side < 2 && node->op == GGML_OP_MUL; side++) {
                const ggml_tensor * other = node->src[1 - side];
                if (node->src[side] == block.weighted && ggml_xdna_is_unary(other, GGML_UNARY_OP_SILU) &&
                    ggml_xdna_shape_is(other, dim, heads, 1, 1) &&
                    ggml_xdna_through_reshapes(other->src[0])->op == GGML_OP_MUL_MAT &&
                    ggml_is_contiguous(other->src[0])) {
                    block.silu_z = other;
                    block.out    = node;
                    block.z      = static_cast<const float *>(other->src[0]->data);
                }
            }
        }
    }
    if (block.out == nullptr || block.out->data == nullptr || !ggml_is_contiguous(block.out)) {
        return false;
    }
    memcpy(&block.eps_gated, block.norm_o->op_params, sizeof(float));
    if (!(block.eps_gated >= 0.0f) || block.z == nullptr || block.beta_in == nullptr || block.dt == nullptr ||
        block.a == nullptr || block.kernel->data == nullptr || block.norm->data == nullptr ||
        gdn->src[5]->data == nullptr) {
        return false;
    }

    // every operation in the part, its result used only by the next of them (the views of the SiLU, the outputs of the
    // recurrence and g through their views and reshapes) and not an output of the graph
    const struct {
        const ggml_tensor * node;
        int                 uses;
    } steps[] = {
        { block.conv,     1  },
        { block.silu,     3  },
        { block.norm_q,   1  },
        { block.scale_q,  1  },
        { block.norm_k,   1  },
        { block.scale_k,  1  },
        { block.biased,   1  },
        { block.softplus, 1  },
        { block.gate,     1  },
        { block.beta,     1  },
        { gdn,            1  },
        { block.norm_o,   1  },
        { block.weighted, 1  },
        { block.silu_z,   1  },
        { block.out,      -1 },
    };

    for (const auto & step : steps) {
        if (index_of.find(step.node) == index_of.end() || (step.node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !ggml_xdna_linear_taken(shared, step.node) ||
            (step.uses >= 0 && (ggml_xdna_use_count(graph, step.node) != step.uses ||
                                (step.node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0))) {
            return false;
        }
    }
    const ggml_tensor * views[] = { view_q, view_k, view_v, gdn->src[3], block.norm_o->src[0] };
    for (const ggml_tensor * view : views) {
        for (const ggml_tensor * step = view; step != nullptr && ggml_xdna_does_nothing(step); step = step->src[0]) {
            if (ggml_xdna_use_count(graph, step) != 1 || (step->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return false;
            }
        }
    }
    in_block = block;
    return true;
}

// the fixed objects of a layer of linear attention, from the weights of its convolution and of its
// gated norm, kept by where they are; with the mutex of shared held
const xdna_chain_weights * ggml_xdna_linear_fixed_of(xdna_shared &       shared,
                                                     const ggml_tensor * kernel,
                                                     const ggml_tensor * norm,
                                                     std::string &       error) {
    const std::pair<const void *, const void *> key(kernel->data, norm->data);
    const auto                                  found = shared.linear_map.find(key);
    if (found != shared.linear_map.end()) {
        return &found->second;
    }
    xdna_chain_weights fixed;
    if (!shared.runner.load_chain_linear(static_cast<const float *>(kernel->data),
                                         static_cast<const float *>(norm->data), fixed, error)) {
        return nullptr;
    }
    return &shared.linear_map.emplace(key, fixed).first->second;
}

// a whole layer of linear attention (ggml_xdna_match_linear) in one command of one phase of the chained overlay
// (xdna_chain_recurrence::linear): e^g and beta on the host, as the CPU backend computes them; the convolution, the
// L2 norms, the recurrence on the state in its cell of the cache and the gated norm on the NPU; its outputs into the
// result of the last MUL of the gated norm. The other operations of the layer are not computed.
bool ggml_xdna_linear_attention(xdna_backend & backend, const xdna_linear_block & block, std::string & error) {
    xdna_shared &  shared = ggml_xdna_shared();
    const double   start  = ggml_xdna_now_ms();
    const uint32_t heads  = XDNA_CHAIN_LINEAR_HEADS;
    // the ADD, the SOFTPLUS (as unary-ops.cpp), the MUL and the exp of the recurrence; the SIGMOID
    float          decay[XDNA_CHAIN_LINEAR_HEADS];
    float          beta[XDNA_CHAIN_LINEAR_HEADS];
    for (uint32_t h = 0; h < heads; h++) {
        const float biased = block.alpha[h] + block.dt[h];
        const float soft   = biased > 20.0f ? biased : log1pf(expf(biased));
        decay[h]           = expf(soft * block.a[h]);
        beta[h]            = 1.0f / (1.0f + expf(-block.beta_in[h]));
    }
    xdna_chain_linear_io inputs;
    inputs.input     = block.input;
    inputs.stride    = XDNA_CHAIN_LINEAR_CHANNELS;
    inputs.z         = block.z;
    inputs.decay     = decay;
    inputs.beta      = beta;
    inputs.eps_l2    = block.eps_l2;
    inputs.eps_gated = block.eps_gated;
    xdna_chain_io io;
    io.linear                         = &inputs;
    io.outputs                        = static_cast<float *>(block.out->data);
    io.scale                          = 1.0f;
    const ggml_tensor *         state = block.gdn->src[5];
    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
    const xdna_chain_weights * fixed = ggml_xdna_linear_fixed_of(shared, block.kernel, block.norm, error);
    if (fixed == nullptr) {
        return false;
    }
    // the buffer of the driver with the cell of the states, and where the cell is in it; the last object of the last
    // head reads 7 rows past it, which the buffer has (ggml_xdna_state_buffer_type_alloc_size)
    auto at = shared.state_buffers.upper_bound(state->data);
    if (at == shared.state_buffers.begin()) {
        error = "the recurrent states are not in a buffer of the driver";
        return false;
    }
    --at;
    const xdna_buffer & buffer = at->second;
    const uint64_t offset = uint64_t(static_cast<const char *>(state->data) - static_cast<const char *>(buffer.map));
    if (offset + ggml_nbytes(state) + 7 * 512 > buffer.size) {
        error = "the recurrent states are not in a buffer of the driver";
        return false;
    }
    // Flush recurrent state from CPU cache unless it was last written by the NPU without intervening host accesses.
    double flush_ms = 0.0;
    if (shared.clean_states.count(state->data) == 0) {
        const double flush_start = ggml_xdna_now_ms();
        xdna_flush_cache(state->data, 1, ggml_nbytes(state), ggml_nbytes(state));
        flush_ms = ggml_xdna_now_ms() - flush_start;
    }
    xdna_chain_phase phase;
    phase.recurrence.heads                = heads;
    phase.recurrence.linear               = 1;
    phase.recurrence.state                = 0;
    phase.recurrence.state_offset         = offset;
    phase.matrix                          = 0;
    const xdna_buffer *        states[1]  = { &buffer };
    const xdna_chain_weights * weights[1] = { fixed };
    xdna_gemm_times            times;
    if (!shared.runner.run_chain(&phase, &io, 1, weights, 1, times, error, states, 1)) {
        return false;
    }
    if (shared.settings.linear || shared.settings.full >= 1) {
        shared.clean_states.insert(state->data);
    } else {
        shared.clean_states.erase(state->data);
    }
    backend.totals.commands++;
    backend.totals.commands_rows++;
    backend.totals.linears++;
    backend.totals.linear_npu_ms += times.npu_ms;
    backend.totals.plan_ms += times.plan_ms;
    backend.totals.pack_ms += times.pack_ms;
    backend.totals.npu_ms += times.npu_ms;
    backend.totals.npu_rows_ms += times.npu_ms;
    backend.totals.unpack_ms += times.unpack_ms;
    backend.totals.flush_ms += times.flush_ms + flush_ms;
    backend.totals.linear_ms += ggml_xdna_now_ms() - start;
    backend.totals.total_ms += ggml_xdna_now_ms() - start;
    return true;
}

// an operation the backend takes for a layer of linear attention (ggml_xdna_linear_taken) that does not go to
// the NPU with the others (ggml_xdna_match_linear), on the host as the CPU backend computes it, but for the order of some sums
// and its approximations of the exponential; the copy of the new states of the convolution into the cache always
// goes this way
bool ggml_xdna_linear_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node->src[i] != nullptr && node->src[i]->data == nullptr) {
            error = "a tensor has no memory";
            return false;
        }
    }
    if (node->data == nullptr) {
        error = "a tensor has no memory";
        return false;
    }
    if (node->op == GGML_OP_CPY || node->op == GGML_OP_GATED_DELTA_NET) {
        xdna_shared &               shared = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.clean_states.clear();
    }
    backend.totals.linear_host++;
    const ggml_tensor * a     = node->src[0];
    const ggml_tensor * b     = node->src[1];
    float *             to    = static_cast<float *>(node->data);
    auto                at_fn = [](const ggml_tensor * tensor, int64_t p0, int64_t p1, int64_t p2, int64_t p3) {
        return reinterpret_cast<const float *>(static_cast<const char *>(tensor->data) + p0 * tensor->nb[0] +
                                                              p1 * tensor->nb[1] + p2 * tensor->nb[2] + p3 * tensor->nb[3]);
    };
    const int64_t count = ggml_nelements(node);
    switch (node->op) {
        case GGML_OP_CPY:
            {
                // into the destination one value after the other, in the order of the source: row by row of the CONCAT
                const int64_t columns = a->ne[0];
                for (int64_t i0 = 0; i0 < columns; i0++) {
                    const float * row = at_fn(a, i0, 0, 0, 0);
                    for (int64_t i1 = 0; i1 < a->ne[1]; i1++) {
                        to[i1 * columns + i0] = row[i1];
                    }
                }
                return true;
            }
        case GGML_OP_SSM_CONV:
            // result[i, t] = the sum over k of x[t + k, i] * w[k, i], in that order
            for (int64_t t = 0; t < node->ne[1]; t++) {
                for (int64_t i = 0; i < node->ne[0]; i++) {
                    float sum = 0.0f;
                    for (int64_t k = 0; k < b->ne[0]; k++) {
                        sum += *at_fn(a, t + k, i, 0, 0) * *at_fn(b, k, i, 0, 0);
                    }
                    to[t * node->ne[0] + i] = sum;
                }
            }
            return true;
        case GGML_OP_UNARY:
            {
                const float *            from = static_cast<const float *>(a->data);
                const enum ggml_unary_op op   = ggml_get_unary_op(node);
                for (int64_t i = 0; i < count; i++) {
                    const float x = from[i];
                    if (op == GGML_UNARY_OP_SILU) {
                        to[i] = x / (1.0f + expf(-x));
                    } else if (op == GGML_UNARY_OP_SOFTPLUS) {
                        to[i] = x > 20.0f ? x : log1pf(expf(x));
                    } else {
                        to[i] = 1.0f / (1.0f + expf(-x));
                    }
                }
                return true;
            }
        case GGML_OP_RMS_NORM:
            {
                float eps;
                memcpy(&eps, node->op_params, sizeof(float));
                const int64_t length = node->ne[0];
                for (int64_t row = 0; row < ggml_nrows(node); row++) {
                    const float * from =
                        at_fn(a, 0, row % a->ne[1], (row / a->ne[1]) % a->ne[2], row / (a->ne[1] * a->ne[2]));
                    double sum = 0;
                    for (int64_t i = 0; i < length; i++) {
                        sum += double(from[i] * from[i]);
                    }
                    const float mean  = float(sum / double(length));
                    const float scale = 1.0f / sqrtf(mean + eps);
                    for (int64_t i = 0; i < length; i++) {
                        to[row * length + i] = from[i] * scale;
                    }
                }
                return true;
            }
        case GGML_OP_SCALE:
            {
                float params[2];
                memcpy(params, node->op_params, sizeof(params));
                const float * from = static_cast<const float *>(a->data);
                for (int64_t i = 0; i < count; i++) {
                    to[i] = params[1] == 0.0f ? from[i] * params[0] : from[i] * params[0] + params[1];
                }
                return true;
            }
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            {
                // the second operand repeats over the first, as ggml_add and ggml_mul allow; both one value after the other
                const float * from_a = static_cast<const float *>(a->data);
                const float * from_b = static_cast<const float *>(b->data);
                int64_t       n      = 0;
                for (int64_t i3 = 0; i3 < node->ne[3]; i3++) {
                    for (int64_t i2 = 0; i2 < node->ne[2]; i2++) {
                        for (int64_t i1 = 0; i1 < node->ne[1]; i1++) {
                            const int64_t row_b =
                                ((i3 % b->ne[3]) * b->ne[2] + i2 % b->ne[2]) * b->ne[1] + i1 % b->ne[1];
                            for (int64_t i0 = 0; i0 < node->ne[0]; i0++, n++) {
                                const float other = from_b[row_b * b->ne[0] + i0 % b->ne[0]];
                                to[n]             = node->op == GGML_OP_ADD ? from_a[n] + other : from_a[n] * other;
                            }
                        }
                    }
                }
                return true;
            }
        case GGML_OP_GATED_DELTA_NET:
            {
                // one token, the state updated in its cell (ggml_xdna_linear_taken): row by row of every head, as the CPU backend does it
                const ggml_tensor * q     = node->src[0];
                const ggml_tensor * cur_k = node->src[1];
                const ggml_tensor * v     = node->src[2];
                const float *       g     = static_cast<const float *>(node->src[3]->data);
                const float *       beta  = static_cast<const float *>(node->src[4]->data);
                float *             state = static_cast<float *>(node->src[5]->data);
                const int64_t       dim   = v->ne[0];
                const float         scale = 1.0f / sqrtf(float(dim));
                for (int64_t h = 0; h < v->ne[1]; h++) {
                    const float * qh    = at_fn(q, 0, h % q->ne[1], 0, 0);
                    const float * kh    = at_fn(cur_k, 0, h % cur_k->ne[1], 0, 0);
                    const float * vh    = at_fn(v, 0, h, 0, 0);
                    const float   decay = expf(g[h]);
                    float *       head  = state + h * dim * dim;
                    for (int64_t j = 0; j < dim; j++) {
                        float * row = head + j * dim;
                        float   dot = 0.0f;
                        for (int64_t i = 0; i < dim; i++) {
                            row[i] *= decay;
                            dot += row[i] * kh[i];
                        }
                        const float delta = (vh[j] - dot) * beta[h];
                        float       out   = 0.0f;
                        for (int64_t i = 0; i < dim; i++) {
                            row[i] += kh[i] * delta;
                            out += row[i] * qh[i];
                        }
                        to[h * dim + j] = out * scale;
                    }
                }
                return true;
            }
        default:
            error = "it is not an operation of a layer of linear attention";
            return false;
    }
}

// Fuse feed-forward gate/up prompt GEMMs with SwiGLU unpacking, optionally packing directly into ffn_down A buffers (in_down).
bool ggml_xdna_mul_mat_glu(xdna_backend &        backend,
                           ggml_tensor * const * nodes,
                           ggml_tensor *         glu,
                           const ggml_tensor *   in_down,
                           bool &                fused,
                           std::string &         err_out) {
    fused                      = false;
    xdna_shared &       shared = ggml_xdna_shared();
    const ggml_tensor * rows   = nodes[0]->src[1];
    if (shared.settings.emulate || nodes[1]->src[1] != rows || !ggml_xdna_mul_mat_taken(shared, nodes[0]) ||
        !ggml_xdna_mul_mat_taken(shared, nodes[1]) || rows->data == nullptr || glu->data == nullptr ||
        nodes[0]->src[0]->ne[1] != nodes[1]->src[0]->ne[1]) {
        return true;
    }
    const uint32_t inputs = uint32_t(nodes[0]->src[0]->ne[0]);
    const uint64_t count  = uint64_t(rows->ne[1]) * uint64_t(rows->ne[2]) * uint64_t(rows->ne[3]);
    if (ggml_xdna_by_rows(shared, count, inputs) || uint64_t(ggml_nrows(glu)) != count) {
        return true;
    }
    const std::vector<const ggml_tensor *> weights = { nodes[0]->src[0], nodes[1]->src[0] };
    const uint32_t                         gate    = glu->src[0] == nodes[0] ? 0 : 1;  // which one is the gate
    const uint32_t                         outputs = uint32_t(weights[0]->ne[1]);
    const double                           start   = ggml_xdna_now_ms();

    // the rows, one after the other; with an RMS_NORM that goes with them, the rows it reads, normalised as they are
    // converted (ggml-xdna)
    const float * a      = static_cast<const float *>(rows->data);
    const bool    normed = backend.normed.active && rows == backend.normed.rows;
    if (normed) {
        a = backend.normed.x;
    } else if (!ggml_is_contiguous(rows)) {
        backend.rows_a.resize(count * inputs);
        for (uint64_t row = 0; row < count; row++) {
            std::memcpy(backend.rows_a.data() + row * inputs, ggml_xdna_row_of(rows, row), inputs * sizeof(float));
        }
        a = backend.rows_a.data();
    }

    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
    xdna_matrix   temporary;
    xdna_matrix * matrix = ggml_xdna_matrix_of(shared, backend, weights, temporary, err_out);
    if (matrix == nullptr) {
        return false;
    }
    // the matrix cut exactly at the end of the first member: in two pieces, or in four (the two halves of each member,
    // ggml_xdna_ranges_for_overlap), each half of the outputs read while the NPU multiplies the next one
    const uint32_t halves = matrix->ranges_n == 4 ? 2 : 1;
    bool           cut    = matrix->ranges_k == 1 && (matrix->ranges_n == 2 || matrix->ranges_n == 4);
    for (uint32_t member = 0; cut && member < 2; member++) {
        uint32_t next = member * outputs;
        for (uint32_t half = 0; cut && half < halves; half++) {
            const xdna_piece & piece = matrix->pieces[member * halves + half];
            cut                      = piece.first_output == next && piece.outputs > 0;
            next                     = piece.first_output + piece.outputs;
        }
        cut = cut && next == (member + 1) * outputs;
    }
    // the pieces along the inputs of in_down that the SwiGLU goes into, one buffer of A each, if every half
    // of the gate gives whole tiles of them
    uint32_t      slots[XDNA_RUNNER_SLOTS_A];
    uint64_t      firsts[XDNA_RUNNER_SLOTS_A];
    uint32_t      counts[XDNA_RUNNER_SLOTS_A];
    uint32_t      n_pieces  = 0;
    xdna_matrix * down_kept = nullptr;
    if (in_down != nullptr && cut && count <= XDNA_ROWS_PER_COMMAND && !shared.settings.no_pack_glu) {
        xdna_matrix   down_temporary;
        xdna_matrix * down = ggml_xdna_matrix_of(shared, backend, { in_down->src[0] }, down_temporary, err_out, 1);
        if (down == nullptr) {
            if (matrix == &temporary) {
                ggml_xdna_free_matrix(shared, temporary);
            }
            return false;
        }
        if (down != &down_temporary && down->inputs == outputs &&
            down->ranges_k <= XDNA_RUNNER_SLOTS_A - XDNA_RUNNER_FIRST_READY_A) {
            for (uint32_t r = 0; r < down->ranges_k; r++) {
                const xdna_piece & piece = down->pieces[size_t(r) * down->ranges_n];
                slots[r]                 = XDNA_RUNNER_FIRST_READY_A + r;
                firsts[r]                = piece.first_input;
                counts[r]                = piece.inputs;
            }
            n_pieces = down->ranges_k;
            for (uint32_t half = 0; n_pieces > 0 && half < halves; half++) {
                const xdna_piece & gate_piece = matrix->pieces[gate * halves + half];
                if (!shared.runner.swiglu_rows_fit(uint32_t(count), gate_piece.first_output - gate * outputs,
                                                   gate_piece.outputs, firsts, counts, n_pieces)) {
                    n_pieces = 0;
                }
            }
            if (n_pieces >= 2 && halves == 2 && down->ranges_n == 1 && !shared.settings.no_overlap) {
                down_kept = down;
            }
        }
        if (down == &down_temporary) {
            ggml_xdna_free_matrix(shared, down_temporary);
        }
    }
    bool                      ok = true;
    xdna_runner::xdna_pending early_sent;
    uint32_t                  early_handle = 0;
    if (cut) {
        for (uint64_t first = 0; ok && first < count; first += XDNA_ROWS_PER_COMMAND) {
            const uint32_t  rows_now = uint32_t(std::min<uint64_t>(XDNA_ROWS_PER_COMMAND, count - first));
            xdna_gemm_times times;
            xdna_row_norm   norm;
            norm.scales  = normed ? backend.scales_arr.data() + first : nullptr;
            norm.weights = backend.normed.weights;
            ok = shared.runner.pack_rows(a + first * inputs, rows_now, inputs, inputs, XDNA_ROUNDING, times, err_out, 0,
                                         normed ? &norm : nullptr);
            for (uint32_t r = 0; ok && r < n_pieces; r++) {
                ok = shared.runner.prepare_rows_a(slots[r], rows_now, counts[r], err_out);
            }
            // Submit gate and up back-to-back into paired C slots while unpacking SwiGLU from the previous half.
            uint32_t ready             = 0;
            uint32_t ready_half        = 0;
            uint32_t first_ready_piece = 0;
            auto     read_half_fn      = [&](uint32_t in_half) -> bool {
                const xdna_piece & gate_piece = matrix->pieces[gate * halves + in_half];
                const uint32_t     column     = gate_piece.first_output - gate * outputs;
                const uint32_t     slot       = 2 * (in_half % 2);
                if (n_pieces > 0) {
                    return shared.runner.unpack_swiglu_rows(slot, slot + 1, slots + first_ready_piece,
                                                                     firsts + first_ready_piece, n_pieces - first_ready_piece,
                                                                     XDNA_ROUNDING, times, err_out, column, outputs);
                }
                xdna_gemm_target target;
                target.data   = static_cast<float *>(glu->data) + first * outputs + column;
                target.stride = outputs;
                target.first  = 0;
                target.count  = gate_piece.outputs;
                return shared.runner.unpack_swiglu(slot, slot + 1, target, times, err_out, column, outputs);
            };
            for (uint32_t half = 0; ok && half < halves; half++) {
                const uint32_t            slot = 2 * (half % 2);
                xdna_runner::xdna_pending gate_sent;
                xdna_runner::xdna_pending up_sent;
                ok = shared.runner.submit_packed(matrix->pieces[gate * halves + half].weights, 0, slot, gate_sent,
                                                 times, err_out) &&
                     shared.runner.submit_packed(matrix->pieces[(1 - gate) * halves + half].weights, 0, slot + 1,
                                                 up_sent, times, err_out);
                if (ok && ready > 0) {
                    ok    = read_half_fn(ready_half);
                    ready = 0;
                }
                std::string error;
                if (gate_sent.valid &&
                    !shared.runner.finish_packed(gate_sent, nullptr, 0, false, times, error, false) && ok) {
                    ok      = false;
                    err_out = error;
                }
                if (up_sent.valid && !shared.runner.finish_packed(up_sent, nullptr, 0, false, times, error, false) &&
                    ok) {
                    ok      = false;
                    err_out = error;
                }
                ready      = 1;
                ready_half = half;
                backend.totals.commands += 2;
            }
            // when the first half already completed piece 0 of ffn_down, flush and submit piece 0 into C[0]
            // right away so the NPU multiplies ffn_down piece 0 while the host unpacks the second half (from C[2..3])
            if (ok && down_kept != nullptr && first == 0 &&
                firsts[0] + counts[0] <= matrix->pieces[gate * halves].outputs) {
                ok = shared.runner.ready_rows_a(slots[0], times, err_out) &&
                     shared.runner.submit_packed(down_kept->pieces[0].weights, slots[0], 0, early_sent, times, err_out);
                if (ok) {
                    first_ready_piece = 1;
                    early_handle      = down_kept->pieces[0].weights.buffer.handle;
                }
            }
            if (ok && ready > 0) {
                ok = read_half_fn(ready_half);
            }
            for (uint32_t r = first_ready_piece; ok && r < n_pieces; r++) {
                ok = shared.runner.ready_rows_a(slots[r], times, err_out);
            }
            if (!ok && early_sent.valid) {
                xdna_gemm_times ignored_times;
                std::string     ignored_error;
                shared.runner.finish_packed(early_sent, nullptr, 0, false, ignored_times, ignored_error, false);
            }
            backend.totals.plan_ms += times.plan_ms;
            backend.totals.pack_ms += times.pack_ms;
            backend.totals.npu_ms += times.npu_ms;
            backend.totals.unpack_ms += times.unpack_ms;
            backend.totals.flush_ms += times.flush_ms;
            backend.totals.swiglu_unpack_ms += times.unpack_ms;
        }
    }
    if (matrix == &temporary) {
        ggml_xdna_free_matrix(shared, temporary);
    }
    if (!ok || !cut) {
        return ok;
    }
    backend.totals.n_operations += 2;
    backend.totals.rows += count * 2;
    backend.totals.glus_fused++;
    if (n_pieces > 0) {
        ggml_xdna_drain_early_packed(shared, backend);
        backend.packed.active              = true;
        backend.packed.rows                = glu;
        backend.packed.early_sent          = early_sent;
        backend.packed.early_weight_handle = early_handle;
        backend.totals.glus_packed++;
    }
    backend.totals.total_ms += ggml_xdna_now_ms() - start;
    fused = true;
    return true;
}

const char * ggml_xdna_backend_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return ggml_xdna_shared().device_name.c_str();
}

void ggml_xdna_backend_free(ggml_backend_t backend) {
    xdna_shared &       shared  = ggml_xdna_shared();
    xdna_backend *      context = static_cast<xdna_backend *>(backend->context);
    const xdna_totals & totals  = context->totals;
    const bool          profile = ggml_xdna_flag("GGML_XDNA_PROFILE");
    if (profile && totals.n_operations > 0) {
        GGML_LOG_INFO(
            "%s: %llu multiplications of %llu rows in %llu commands, %.1f ms: %s %.1f ms, converting rows "
            "%.1f ms, reading results %.1f ms (%.1f ms of them flushing the cache), instruction streams "
            "%.1f ms; %llu matrices of weights converted (%.1f million weights) in %.1f ms; %llu commands "
            "of the overlay for generating tokens, %.1f ms of NPU; SwiGLU %llu times while reading C, %llu "
            "on the host (%.1f ms); residual ADD %llu times while reading C, %llu on the host (%.1f ms); CONCAT "
            "%llu times written by the multiplication, %llu on the host; RMS_NORM %llu times with the "
            "conversion of the rows, %llu RMS_NORM or MUL on the host; %llu feed-forward blocks in one command "
            "of the chained overlay, %.1f ms of NPU, %llu of them with the norm and the multiplications of the "
            "next layer (%llu with the output norm and the logits); GET_ROWS of one row %llu times on the host; "
            "%llu commands more for rows that did not fit in one\n",
            XDNA_NAME, (unsigned long long) totals.n_operations, (unsigned long long) totals.rows,
            (unsigned long long) totals.commands, totals.total_ms, shared.settings.emulate ? "emulation" : "NPU",
            totals.npu_ms, totals.pack_ms, totals.unpack_ms, totals.flush_ms, totals.plan_ms,
            (unsigned long long) totals.n_matrices, double(totals.weights) / 1e6, totals.weights_ms,
            (unsigned long long) totals.commands_rows, totals.npu_rows_ms, (unsigned long long) totals.glus_fused,
            (unsigned long long) totals.glus_host, totals.glu_ms, (unsigned long long) totals.adds_fused,
            (unsigned long long) totals.adds_host, totals.add_ms, (unsigned long long) totals.concats_fused,
            (unsigned long long) totals.concats_host, (unsigned long long) totals.norms_fused,
            (unsigned long long) totals.norms_host, (unsigned long long) totals.chains_ffn, totals.chains_ffn_ms,
            (unsigned long long) totals.chains_next, (unsigned long long) totals.chains_logits,
            (unsigned long long) totals.rows_host, (unsigned long long) totals.split_rows);
    }
    if (profile && (totals.downs > 0 || totals.swiglu_unpack_ms > 0)) {
        GGML_LOG_INFO(
            "%s: of them, %llu multiplications of the rows of a SwiGLU: converting their rows %.1f ms, NPU %.1f "
            "ms, reading their results %.1f ms; reading the gates and the ups with their SwiGLU %.1f ms, %llu "
            "times into the rows of the next multiplication\n",
            XDNA_NAME, (unsigned long long) totals.downs, totals.down_pack_ms, totals.down_npu_ms,
            totals.down_unpack_ms, totals.swiglu_unpack_ms, (unsigned long long) totals.glus_packed);
    }
    if (profile && (totals.gated_packed > 0 || totals.gated_host > 0)) {
        GGML_LOG_INFO(
            "%s: %llu gated norms of a batch converted into the rows of the next multiplication, %.1f ms "
            "(converting %.1f ms, flushing the cache %.1f ms); %llu of their operations on the host\n",
            XDNA_NAME, (unsigned long long) totals.gated_packed, totals.gated_ms, totals.gated_pack_ms,
            totals.gated_flush_ms, (unsigned long long) totals.gated_host);
    }
    if (profile && (totals.linears > 0 || totals.linear_host > 0)) {
        GGML_LOG_INFO(
            "%s: %llu layers of linear attention in one phase of the chained overlay, %.1f ms of NPU, %.1f ms in "
            "the backend; %llu of their operations on the host\n",
            XDNA_NAME, (unsigned long long) totals.linears, totals.linear_npu_ms, totals.linear_ms,
            (unsigned long long) totals.linear_host);
    }
    if (profile && totals.gdns > 0) {
        GGML_LOG_INFO(
            "%s: %llu recurrences of a batch of tokens on the NPU: %.1f ms of NPU, writing their inputs %.1f ms, "
            "reading their results %.1f ms; %llu of them with the L2 norms of their q and k, %llu parts of L2 "
            "norms and %llu operations of gates on the host\n",
            XDNA_NAME, (unsigned long long) totals.gdns, totals.gdn_npu_ms, totals.gdn_pack_ms, totals.gdn_unpack_ms,
            (unsigned long long) totals.l2_folded, (unsigned long long) totals.l2_host,
            (unsigned long long) totals.gate_host);
    }
    if (profile && totals.convs_fused + totals.convs_host + totals.conv_silus + totals.conv_copies > 0) {
        GGML_LOG_INFO(
            "%s: %llu short convolutions of a batch with their SiLU computed while the C of their projection was "
            "read, %llu on the host and %llu SiLUs of them alone (%.1f ms); %llu copies of their states into the "
            "cache\n",
            XDNA_NAME, (unsigned long long) totals.convs_fused, (unsigned long long) totals.convs_host,
            (unsigned long long) totals.conv_silus, totals.conv_host_ms, (unsigned long long) totals.conv_copies);
    }
    if (profile && shared.dev_open && shared.runner.get_overlay_switches() > 0) {
        // of the runner, which the backends of the process share
        GGML_LOG_INFO(
            "%s: the NPU went from one overlay to the other %llu times since it was opened, some 2.5 ms each\n",
            XDNA_NAME, (unsigned long long) shared.runner.get_overlay_switches());
    }
    if (profile && totals.attns > 0) {
        GGML_LOG_INFO(
            "%s: %llu attentions of a batch on the NPU in %llu commands, %.1f ms: NPU %.1f ms, converting Q, K "
            "and V %.1f ms, P from S %.1f ms, reading O %.1f ms, flushing the cache %.1f ms\n",
            XDNA_NAME, (unsigned long long) totals.attns, (unsigned long long) totals.attn_commands, totals.attn_ms,
            totals.attn_npu_ms, totals.attn_pack_ms, totals.attn_p_ms, totals.attn_unpack_ms, totals.attn_flush_ms);
    }
    if (profile &&
        (totals.moe_ops > 0 || totals.moe_tail_host > 0 || totals.moe_dense_cmds > 0 || totals.chains_shexp > 0)) {
        GGML_LOG_INFO(
            "%s: %llu expert projections (MUL_MAT_ID) in %llu commands, %.1f ms: NPU %.1f ms, converting rows "
            "%.1f ms, reading results %.1f ms, instruction streams %.1f ms; %llu expert matrices converted in "
            "%.1f ms; %llu gate+up+SwiGLU fused, %llu weighted reductions fused, %llu shared experts folded "
            "(%llu tail ops on the host); %llu dense MoE-overlay commands (%.1f ms of NPU); %llu chained "
            "shared-expert blocks (%.1f ms of NPU)\n",
            XDNA_NAME, (unsigned long long) totals.moe_ops, (unsigned long long) totals.moe_commands, totals.moe_ms,
            totals.moe_npu_ms, totals.moe_pack_ms, totals.moe_unpack_ms, totals.moe_plan_ms,
            (unsigned long long) totals.moe_matrices, totals.moe_weights_ms, (unsigned long long) totals.moe_fused_glu,
            (unsigned long long) totals.moe_tail_fused, (unsigned long long) totals.moe_fused_shexp,
            (unsigned long long) totals.moe_tail_host, (unsigned long long) totals.moe_dense_cmds,
            totals.moe_dense_npu_ms, (unsigned long long) totals.chains_shexp, totals.chains_shexp_ms);
    }
    if (profile && totals.full_ops_host > 0) {
        GGML_LOG_INFO("%s: %llu full-subgraph glue operations executed inside the XDNA backend in %.1f ms\n", XDNA_NAME,
                      (unsigned long long) totals.full_ops_host, totals.full_ops_ms);
    }
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.backends--;
        ggml_xdna_close_if_idle(shared);
    }
    delete context;
    delete backend;
}

// the next node of graph after index that computes something, or graph->n_nodes
int ggml_xdna_next_node(const struct ggml_cgraph * graph, int index) {
    int next = index + 1;
    while (next < graph->n_nodes && ((graph->nodes[next]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                     ggml_xdna_does_nothing(graph->nodes[next]))) {
        next++;
    }
    return next;
}

// whether operand is product, or a reshape of it or a GET_ROWS the backend takes (its only row),
// whose every step only leads to operand
bool ggml_xdna_is_result(const struct ggml_cgraph * graph, const ggml_tensor * operand, const ggml_tensor * product) {
    if (ggml_xdna_through_identities(operand) != product) {
        return false;
    }
    for (const ggml_tensor * step = operand; step != product; step = step->src[0]) {
        if (ggml_xdna_use_count(graph, step) != 1 || (step->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
    }
    return true;
}

// the multiplication of group whose result goes into the CONCAT concat as its second operand (or
// through reshapes of it) and nothing else, when the backend takes that CONCAT: its result can then be written
// straight into the CONCAT, after the rows of the first operand. Null otherwise.
const ggml_tensor * ggml_xdna_concat_member(const struct ggml_cgraph *         graph,
                                            const ggml_tensor *                concat,
                                            const std::vector<ggml_tensor *> & group) {
    if (concat == nullptr || concat->op != GGML_OP_CONCAT || !ggml_xdna_concat_taken(ggml_xdna_shared(), concat) ||
        concat->data == nullptr || concat->src[0]->data == nullptr) {
        return nullptr;
    }
    const ggml_tensor * product = ggml_xdna_through_reshapes(concat->src[1]);
    bool alone = ggml_xdna_use_count(graph, product) == 1 && (product->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                 ggml_is_contiguous(product);
    for (const ggml_tensor * step = concat->src[1]; step != product; step = step->src[0]) {
        alone = alone && ggml_xdna_use_count(graph, step) == 1 && (step->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    }
    for (const ggml_tensor * in_group : group) {
        if (alone && in_group == product) {
            return product;
        }
    }
    return nullptr;
}

// Fuse a single-token feed-forward block (and optional next-layer norm + projections or output norm + logits) into one 3- or 4-phase chained command.
bool ggml_xdna_feed_forward(xdna_backend &             backend,
                            const struct ggml_cgraph * graph,
                            int                        index,
                            int &                      in_last,
                            bool &                     done,
                            std::string &              error) {
    done                 = false;
    xdna_shared & shared = ggml_xdna_shared();
    int           at_arr[9];
    at_arr[0] = index;
    // In the last layer the GET_ROWS of the rows it outputs come between W0 and A1 (of P and of R): with one row they
    // are those rows as they are (ggml_xdna_rows_taken), and the command reads them where they are.
    std::vector<const ggml_tensor *> rows_out_arr;
    at_arr[1] = ggml_xdna_next_node(graph, index);
    while (at_arr[1] < graph->n_nodes && rows_out_arr.size() < 2 && ggml_xdna_rows_taken(graph->nodes[at_arr[1]])) {
        rows_out_arr.push_back(graph->nodes[at_arr[1]]);
        at_arr[1] = ggml_xdna_next_node(graph, at_arr[1]);
    }
    if (at_arr[1] >= graph->n_nodes) {
        return true;
    }
    for (int i = 2; i < 9; i++) {
        at_arr[i] = ggml_xdna_next_node(graph, at_arr[i - 1]);
        if (at_arr[i] >= graph->n_nodes) {
            return true;
        }
    }
    ggml_tensor * p     = graph->nodes[at_arr[0]];
    ggml_tensor * a1    = graph->nodes[at_arr[1]];
    ggml_tensor * n     = graph->nodes[at_arr[2]];
    ggml_tensor * cur_m = graph->nodes[at_arr[3]];
    ggml_tensor * x4    = graph->nodes[at_arr[4]];
    ggml_tensor * x5    = graph->nodes[at_arr[5]];
    ggml_tensor * s     = graph->nodes[at_arr[6]];
    ggml_tensor * d     = graph->nodes[at_arr[7]];
    ggml_tensor * a2    = graph->nodes[at_arr[8]];
    // the operations, in this order
    if (p->op != GGML_OP_MUL_MAT || a1->op != GGML_OP_ADD || n->op != GGML_OP_RMS_NORM || cur_m->op != GGML_OP_MUL ||
        x4->op != GGML_OP_MUL_MAT || x5->op != GGML_OP_MUL_MAT || s->op != GGML_OP_GLU || d->op != GGML_OP_MUL_MAT ||
        a2->op != GGML_OP_ADD) {
        return true;
    }
    // one row, and every multiplication one the backend takes
    const ggml_tensor * rows = p->src[1];
    if (rows->ne[1] != 1 || rows->ne[2] != 1 || rows->ne[3] != 1 || !ggml_xdna_mul_mat_taken(shared, p) ||
        !ggml_xdna_mul_mat_taken(shared, x4) || !ggml_xdna_mul_mat_taken(shared, x5) ||
        !ggml_xdna_mul_mat_taken(shared, d) || !ggml_is_contiguous(p) || !ggml_is_contiguous(x4) ||
        !ggml_is_contiguous(x5) || !ggml_is_contiguous(d)) {
        return true;
    }
    // A1 = P + R
    if (!ggml_xdna_add_taken(shared, a1) || ggml_xdna_use_count(graph, p) != 1 ||
        (p->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return true;
    }
    int side = -1;
    for (int operand = 0; operand < 2; operand++) {
        if (ggml_xdna_is_result(graph, a1->src[operand], p)) {
            side = operand;
        }
    }
    if (side < 0) {
        return true;
    }
    const ggml_tensor * residual      = a1->src[1 - side];
    // every GET_ROWS in between is on the way from P to A1 (whose steps ggml_xdna_is_result checked) or is R, used only by A1:
    // then R is read where its row is
    const ggml_tensor * residual_rows = residual;
    for (const ggml_tensor * rows_out : rows_out_arr) {
        bool on_the_way = false;
        for (const ggml_tensor * step = a1->src[side]; step != p; step = step->src[0]) {
            on_the_way = on_the_way || step == rows_out;
        }
        if (rows_out == residual && ggml_xdna_use_count(graph, residual) == 1 &&
            (residual->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            residual_rows = residual->src[0];
        } else if (!on_the_way) {
            return true;
        }
    }
    // N = RMS_NORM(A1), M = N * w
    const ggml_tensor * norm_weights = ggml_xdna_norm_weights_of(cur_m);
    if (n->src[0] != a1 || !ggml_xdna_rms_norm_taken(n) || norm_weights == nullptr ||
        ggml_xdna_use_count(graph, n) != 1 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (cur_m->src[0] != n && cur_m->src[1] != n)) {
        return true;
    }
    // G and U of M, and S = SwiGLU(G, U): the gate is its first operand
    if (x4->src[1] != cur_m || x5->src[1] != cur_m || ggml_xdna_use_count(graph, cur_m) != 2 ||
        (cur_m->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_xdna_glu_taken(s) || shared.settings.no_glu) {
        return true;
    }
    ggml_tensor * g = s->src[0];
    ggml_tensor * u = s->src[1];
    if (!((g == x4 && u == x5) || (g == x5 && u == x4)) || ggml_xdna_use_count(graph, g) != 1 ||
        ggml_xdna_use_count(graph, u) != 1 || (g->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (u->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return true;
    }
    // D of S, and A2 = D + A1
    if (d->src[1] != s || ggml_xdna_use_count(graph, s) != 1 || (s->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !ggml_xdna_add_taken(shared, a2) || ggml_xdna_use_count(graph, d) != 1 ||
        (d->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return true;
    }
    if (!((ggml_xdna_is_result(graph, a2->src[0], d) && a2->src[1] == a1) ||
          (ggml_xdna_is_result(graph, a2->src[1], d) && a2->src[0] == a1))) {
        return true;
    }
    // the sizes: R, h and the result of D of the outputs of W0; the gate and the up of the same outputs, which D takes
    const ggml_tensor * w0        = p->src[0];
    const ggml_tensor * wg        = g->src[0];
    const ggml_tensor * wu        = u->src[0];
    const ggml_tensor * wd        = d->src[0];
    const int64_t       embedding = w0->ne[1];
    const int64_t       hidden    = wg->ne[1];
    if (ggml_nelements(residual) != embedding || ggml_nelements(a1) != embedding || wg->ne[0] != embedding ||
        wu->ne[0] != embedding || wu->ne[1] != hidden || wd->ne[0] != hidden || wd->ne[1] != embedding ||
        ggml_nelements(a2) != embedding || norm_weights->ne[0] != embedding || rows->data == nullptr ||
        residual_rows->data == nullptr || norm_weights->data == nullptr || a1->data == nullptr || a2->data == nullptr ||
        !ggml_is_contiguous(a1) || !ggml_is_contiguous(a2)) {
        return true;
    }
    float eps;
    memcpy(&eps, n->op_params, sizeof(float));

    // the next layer: N2 = RMS_NORM(A2) and M2 = N2 * w2 right after A2, and the multiplications of M2 right after
    // them, which have to be all its uses; then maybe the CONCAT
    std::vector<ggml_tensor *> next_arr;
    const ggml_tensor *        norm_next       = nullptr;  // w2
    float                      eps_next        = 0;
    ggml_tensor *              concat          = nullptr;
    const ggml_tensor *        member          = nullptr;  // the multiplication whose result goes into the CONCAT
    ggml_tensor *              normed_out      = nullptr;  // M2 when it is an output of the graph, written on the host
    int                        last            = at_arr[8];
    auto                       without_next_fn = [&]() {
        next_arr.clear();
        concat     = nullptr;
        member     = nullptr;
        normed_out = nullptr;
        last       = at_arr[8];
    };
    auto overlaps_fn = [](const ggml_tensor * in_a, const ggml_tensor * in_b) {
        const char * a = static_cast<const char *>(in_a->data);
        const char * b = static_cast<const char *>(in_b->data);
        return a < b + ggml_nbytes(in_b) && b < a + ggml_nbytes(in_a);
    };
    if (!shared.settings.no_chain_next) {
        const int           at_n2    = ggml_xdna_next_node(graph, at_arr[8]);
        const int           at_m2    = at_n2 < graph->n_nodes ? ggml_xdna_next_node(graph, at_n2) : graph->n_nodes;
        ggml_tensor *       n2       = at_n2 < graph->n_nodes ? graph->nodes[at_n2] : nullptr;
        ggml_tensor *       m2       = at_m2 < graph->n_nodes ? graph->nodes[at_m2] : nullptr;
        const ggml_tensor * weights2 = m2 != nullptr ? ggml_xdna_norm_weights_of(m2) : nullptr;
        // M2 may be an output of the graph: the output norm of the last layer, before the logits, which llama.cpp
        // always marks as one (the embeddings, and the hidden state of the multi-token prediction)
        if (n2 != nullptr && n2->op == GGML_OP_RMS_NORM && n2->src[0] == a2 && ggml_xdna_rms_norm_taken(n2) &&
            ggml_xdna_use_count(graph, n2) == 1 && (n2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && weights2 != nullptr &&
            (m2->src[0] == n2 || m2->src[1] == n2) && m2->data != nullptr && ggml_is_contiguous(m2) &&
            weights2->data != nullptr && weights2->ne[0] == embedding && ggml_nelements(m2) == embedding) {
            ggml_tensor * m2_rows = m2;
            int           at      = ggml_xdna_next_node(graph, at_m2);
            if (at < graph->n_nodes && ggml_xdna_rows_taken(graph->nodes[at]) && graph->nodes[at]->src[0] == m2 &&
                ggml_xdna_use_count(graph, m2) == 1 && (graph->nodes[at]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                m2_rows = graph->nodes[at];
                at      = ggml_xdna_next_node(graph, at);
            }
            while (at < graph->n_nodes) {
                ggml_tensor * next = graph->nodes[at];
                if (next->op != GGML_OP_MUL_MAT || next->src[1] != m2_rows || !ggml_is_contiguous(next) ||
                    !ggml_xdna_mul_mat_taken(shared, next) || next->src[0]->data == nullptr || next->data == nullptr) {
                    break;
                }
                next_arr.push_back(next);
                last = at;
                at   = ggml_xdna_next_node(graph, at);
            }
            if (!next_arr.empty() && ggml_xdna_use_count(graph, m2_rows) == int(next_arr.size())) {
                norm_next = weights2;
                memcpy(&eps_next, n2->op_params, sizeof(float));
                member = at < graph->n_nodes ? ggml_xdna_concat_member(graph, graph->nodes[at], next_arr) : nullptr;
                if (member != nullptr) {
                    concat = graph->nodes[at];
                    last   = at;
                }
                // M2 an output: the host writes it from A2 after the command, so what the fourth phase writes (written
                // after A2) cannot be where A2 is
                if ((m2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    bool apart = concat == nullptr || !overlaps_fn(concat, a2);
                    for (const ggml_tensor * next : next_arr) {
                        apart = apart && !overlaps_fn(next, a2);
                    }
                    if (apart) {
                        normed_out = m2;
                    } else {
                        without_next_fn();
                    }
                }
            } else {
                without_next_fn();
            }
        }
    }

    const double                start = ggml_xdna_now_ms();
    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
    // the three matrices, kept for the model: the gate and the up as two segments of one, in that order; and that of
    // the multiplications of the next layer, as they go when they run alone
    xdna_gemv_matrix   temporary[4];
    xdna_gemv_matrix * matrices[4] = {
        ggml_xdna_gemv_matrix_of(shared, backend, { w0 }, temporary[0], error),
        nullptr,
        nullptr,
        nullptr,
    };
    if (matrices[0] != nullptr) {
        matrices[1] = ggml_xdna_gemv_matrix_of(shared, backend, { wg, wu }, temporary[1], error);
    }
    if (matrices[1] != nullptr) {
        matrices[2] = ggml_xdna_gemv_matrix_of(shared, backend, { wd }, temporary[2], error);
    }
    if (matrices[2] != nullptr && !next_arr.empty()) {
        std::vector<const ggml_tensor *> weights_next;
        for (const ggml_tensor * next : next_arr) {
            weights_next.push_back(next->src[0]);
        }
        matrices[3] = ggml_xdna_gemv_matrix_of(shared, backend, weights_next, temporary[3], error);
    }
    bool kept = true;
    for (int m = 0; m < 3; m++) {
        kept = kept && matrices[m] != nullptr && matrices[m] != &temporary[m];
        ggml_xdna_free_gemv_matrix(shared, temporary[m]);
    }
    if (matrices[0] == nullptr || matrices[1] == nullptr || matrices[2] == nullptr ||
        (!next_arr.empty() && matrices[3] == nullptr)) {
        ggml_xdna_free_gemv_matrix(shared, temporary[3]);
        return false;
    }
    // the next layer only with its matrix kept, and in the segments of one phase
    if (!next_arr.empty() && (matrices[3] == &temporary[3] ||
                              matrices[3]->chain_weights.matrix.n_segments > shared.chain_overlay.n_segments)) {
        without_next_fn();
    }
    ggml_xdna_free_gemv_matrix(shared, temporary[3]);
    if (!kept || matrices[1]->chain_weights.matrix.n_segments != 2) {
        return true;  // as separate multiplications
    }
    xdna_chain_phase phases[4];
    phases[0].prologue     = XDNA_CHAIN_PROLOGUE_FLOATS;
    phases[0].epilogue     = XDNA_CHAIN_EPILOGUE_RESIDUAL;
    phases[0].matrix       = 0;
    phases[1].prologue     = XDNA_CHAIN_PROLOGUE_NORM;
    phases[1].from_phase   = 0;
    phases[1].epilogue     = XDNA_CHAIN_EPILOGUE_SWIGLU;
    phases[1].eps          = eps;
    phases[1].matrix       = 1;
    phases[1].n_segments   = 2;
    phases[2].prologue     = XDNA_CHAIN_PROLOGUE_FLOATS;
    phases[2].from_phase   = 1;
    phases[2].from_segment = 1;
    phases[2].epilogue     = XDNA_CHAIN_EPILOGUE_ADD_H;
    phases[2].matrix       = 2;
    // phase 3: the norm of A2, from the Y of phase 2, and the multiplications of the next layer
    if (!next_arr.empty()) {
        phases[3].prologue   = XDNA_CHAIN_PROLOGUE_NORM;
        phases[3].from_phase = 2;
        phases[3].epilogue   = XDNA_CHAIN_EPILOGUE_NONE;
        phases[3].eps        = eps_next;
        phases[3].matrix     = 3;
        phases[3].n_segments = matrices[3]->chain_weights.matrix.n_segments;
    }
    // whether the overlay can run it, before anything is sent: with the next layer, or else without it
    for (uint32_t n_phases = next_arr.empty() ? 3 : 4;; n_phases = 3) {
        xdna_chain_matrix  shapes[4] = { matrices[0]->chain_weights.matrix, matrices[1]->chain_weights.matrix,
                                         matrices[2]->chain_weights.matrix,
                                        n_phases == 4 ? matrices[3]->chain_weights.matrix : xdna_chain_matrix() };
        xdna_chain_command command;
        std::string        why;
        if (xdna_chain_command_shape(shared.chain_overlay, phases, n_phases, shapes, n_phases, command, why)) {
            break;
        }
        if (n_phases == 3) {
            GGML_LOG_DEBUG("%s: the feed-forward block of %s goes as separate multiplications: %s\n", XDNA_NAME,
                           a2->name, why.c_str());
            return true;
        }
        GGML_LOG_DEBUG("%s: the feed-forward block of %s goes without the next layer: %s\n", XDNA_NAME, a2->name,
                       why.c_str());
        without_next_fn();
    }
    const uint32_t         n_phases   = next_arr.empty() ? 3 : 4;
    const xdna_gemm_target target_h   = { static_cast<float *>(a1->data), uint64_t(embedding), 0, uint32_t(embedding) };
    const xdna_gemm_target target_out = { static_cast<float *>(a2->data), uint64_t(embedding), 0, uint32_t(embedding) };
    // the results of the multiplications of the next layer, one after the other as in their matrix; the one of the
    // CONCAT into it, after the rows of its first operand
    std::vector<xdna_gemm_target> targets_next;
    uint32_t                      first_next = 0;
    for (const ggml_tensor * next : next_arr) {
        const uint32_t   outputs = uint32_t(next->src[0]->ne[1]);
        xdna_gemm_target target  = { static_cast<float *>(next->data), uint64_t(outputs), first_next, outputs };
        if (next == member) {
            target.data = static_cast<float *>(concat->data) + concat->src[0]->ne[1] * concat->ne[0];
        }
        targets_next.push_back(target);
        first_next += outputs;
    }
    xdna_chain_io io[4];
    io[0].x         = static_cast<const float *>(rows->data);
    io[0].stride    = size_t(rows->ne[0]);
    io[0].residual  = static_cast<const float *>(residual_rows->data);
    io[0].targets   = &target_h;
    io[0].n_targets = 1;
    io[1].norm      = static_cast<const float *>(norm_weights->data);
    io[2].targets   = &target_out;
    io[2].n_targets = 1;
    if (n_phases == 4) {
        io[3].norm      = static_cast<const float *>(norm_next->data);
        io[3].targets   = targets_next.data();
        io[3].n_targets = uint32_t(targets_next.size());
    }
    const xdna_chain_weights * weights[4] = { &matrices[0]->chain_weights, &matrices[1]->chain_weights,
                                              &matrices[2]->chain_weights,
                                              n_phases == 4 ? &matrices[3]->chain_weights : nullptr };
    xdna_gemm_times            times;
    if (!shared.runner.run_chain(phases, io, n_phases, weights, n_phases, times, error)) {
        return false;
    }
    if (concat != nullptr) {
        ggml_xdna_concat_head(concat);
        backend.totals.concats_fused++;
    }
    // M2 an output of the graph: from A2, as ggml_xdna_rms_norm_on_host and then ggml_xdna_mul_on_host compute it (through a copy, as M2 may
    // be where A2 is)
    if (normed_out != nullptr) {
        const float *      from  = static_cast<const float *>(a2->data);
        const float *      by    = static_cast<const float *>(norm_next->data);
        float              scale = 0;
        std::vector<float> normed_arr(static_cast<size_t>(embedding));
        xdna_rms_scales(from, 1, uint64_t(embedding), uint64_t(embedding), eps_next, &scale);
        for (int64_t i = 0; i < embedding; i++) {
            const float normed    = from[i] * scale;
            normed_arr[size_t(i)] = normed * by[i];
        }
        std::memcpy(normed_out->data, normed_arr.data(), normed_arr.size() * sizeof(float));
        backend.totals.norms_host++;
        backend.totals.chains_logits++;
    }
    backend.totals.n_operations += 4 + next_arr.size();
    backend.totals.commands++;
    backend.totals.commands_rows++;
    backend.totals.rows += 4 + next_arr.size();
    backend.totals.chains_ffn++;
    backend.totals.chains_next += n_phases == 4 ? 1 : 0;
    backend.totals.chains_ffn_ms += times.npu_ms;
    backend.totals.plan_ms += times.plan_ms;
    backend.totals.pack_ms += times.pack_ms;
    backend.totals.npu_ms += times.npu_ms;
    backend.totals.npu_rows_ms += times.npu_ms;
    backend.totals.unpack_ms += times.unpack_ms;
    backend.totals.flush_ms += times.flush_ms;
    backend.totals.total_ms += ggml_xdna_now_ms() - start;
    in_last = last;
    done    = true;
    return true;
}

// generating a token on the chained overlay when the routed experts of a layer ran on the processor
// (GGML_XDNA_NO_MOE or GGML_XDNA_MOE_MIN_TOKENS >= 2): chains the shared expert ({gate_shexp, up_shexp} + SwiGLU +
// down_shexp + optional scalar sigmoid gate + ADD with moe_out + ADD with ffn_residual) together with the norm and
// projections of the next layer (or output_norm + output.weight in the last layer) in one command of 2 or 3 phases.
bool ggml_xdna_shared_expert_chain(xdna_backend &             backend,
                                   const struct ggml_cgraph * graph,
                                   int                        index,
                                   int &                      in_last,
                                   bool &                     done,
                                   std::string &              error) {
    done                 = false;
    xdna_shared & shared = ggml_xdna_shared();
    if (shared.settings.no_moe_dense || shared.settings.no_chain || shared.settings.no_fuse ||
        shared.settings.emulate || ggml_xdna_moe_active_for_rows(shared, 1)) {
        return true;
    }
    const int at1 = ggml_xdna_next_node(graph, index);
    const int at2 = at1 < graph->n_nodes ? ggml_xdna_next_node(graph, at1) : graph->n_nodes;
    const int at3 = at2 < graph->n_nodes ? ggml_xdna_next_node(graph, at2) : graph->n_nodes;
    if (at3 >= graph->n_nodes) {
        return true;
    }
    ggml_tensor * x0 = graph->nodes[index];
    ggml_tensor * x1 = graph->nodes[at1];
    ggml_tensor * s  = graph->nodes[at2];
    ggml_tensor * d  = graph->nodes[at3];
    if (x0->op != GGML_OP_MUL_MAT || x1->op != GGML_OP_MUL_MAT || s->op != GGML_OP_GLU || d->op != GGML_OP_MUL_MAT ||
        !ggml_xdna_is_shared_expert_weight(x0->src[0]) || !ggml_xdna_is_shared_expert_weight(x1->src[0]) ||
        !ggml_xdna_is_shared_expert_weight(d->src[0])) {
        return true;
    }
    const ggml_tensor * m = x0->src[1];
    if (m == nullptr || m->ne[1] != 1 || m->ne[2] != 1 || m->ne[3] != 1 || x1->src[1] != m ||
        !ggml_xdna_mul_mat_taken(shared, x0) || !ggml_xdna_mul_mat_taken(shared, x1) ||
        !ggml_xdna_mul_mat_taken(shared, d) || !ggml_is_contiguous(m) || !ggml_is_contiguous(x0) ||
        !ggml_is_contiguous(x1) || !ggml_is_contiguous(d) || !ggml_xdna_glu_taken(s) || shared.settings.no_glu) {
        return true;
    }
    ggml_tensor * g = s->src[0];
    ggml_tensor * u = s->src[1];
    if (!((g == x0 && u == x1) || (g == x1 && u == x0)) || ggml_xdna_use_count(graph, g) != 1 ||
        ggml_xdna_use_count(graph, u) != 1 || (g->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (u->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || d->src[1] != s || ggml_xdna_use_count(graph, s) != 1 ||
        (s->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_xdna_use_count(graph, d) != 1 ||
        (d->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return true;
    }

    const ggml_tensor * gate_inp_weights = nullptr;
    const ggml_tensor * shexp_branch     = d;
    ggml_tensor *       ffn_out          = nullptr;
    int                 at_ffn_out       = -1;
    const int           at4              = ggml_xdna_next_node(graph, at3);
    if (at4 >= graph->n_nodes) {
        return true;
    }
    ggml_tensor * n4 = graph->nodes[at4];
    if (n4->op == GGML_OP_MUL_MAT && ggml_xdna_is_shared_gate(n4->src[0]) && n4->src[1] == m &&
        ggml_xdna_use_count(graph, n4) == 1 && (n4->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_nelements(n4) == 1) {
        const int at5 = ggml_xdna_next_node(graph, at4);
        const int at6 = at5 < graph->n_nodes ? ggml_xdna_next_node(graph, at5) : graph->n_nodes;
        const int at7 = at6 < graph->n_nodes ? ggml_xdna_next_node(graph, at6) : graph->n_nodes;
        if (at7 >= graph->n_nodes) {
            return true;
        }
        ggml_tensor * sig   = graph->nodes[at5];
        ggml_tensor * gated = graph->nodes[at6];
        ggml_tensor * sum   = graph->nodes[at7];
        if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != n4 ||
            ggml_xdna_use_count(graph, sig) != 1 || (sig->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            gated->op != GGML_OP_MUL ||
            !((gated->src[0] == d && gated->src[1] == sig) || (gated->src[0] == sig && gated->src[1] == d)) ||
            ggml_xdna_use_count(graph, gated) != 1 || (gated->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            sum->op != GGML_OP_ADD || (sum->src[0] != gated && sum->src[1] != gated)) {
            return true;
        }
        gate_inp_weights = n4->src[0];
        shexp_branch     = gated;
        ffn_out          = sum;
        at_ffn_out       = at7;
    } else if (n4->op == GGML_OP_ADD && (n4->src[0] == d || n4->src[1] == d)) {
        ffn_out    = n4;
        at_ffn_out = at4;
    } else {
        return true;
    }
    const ggml_tensor * moe_out = ffn_out->src[0] == shexp_branch ? ffn_out->src[1] : ffn_out->src[0];
    const int           at_a2   = ggml_xdna_next_node(graph, at_ffn_out);
    if (at_a2 >= graph->n_nodes || ggml_xdna_use_count(graph, ffn_out) != 1 ||
        (ffn_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return true;
    }
    ggml_tensor * a2 = graph->nodes[at_a2];
    if (a2->op != GGML_OP_ADD || !ggml_xdna_add_taken(shared, a2) || (a2->src[0] != ffn_out && a2->src[1] != ffn_out)) {
        return true;
    }
    const ggml_tensor * residual  = a2->src[0] == ffn_out ? a2->src[1] : a2->src[0];
    const ggml_tensor * wg        = g->src[0];
    const ggml_tensor * wu        = u->src[0];
    const ggml_tensor * wd        = d->src[0];
    const int64_t       embedding = wd->ne[1];
    const int64_t       hidden    = wg->ne[1];
    if (wg->ne[0] != embedding || wu->ne[0] != embedding || wu->ne[1] != hidden || wd->ne[0] != hidden ||
        ggml_nelements(m) != embedding || ggml_nelements(moe_out) != embedding ||
        ggml_nelements(residual) != embedding || ggml_nelements(a2) != embedding || !ggml_is_contiguous(moe_out) ||
        !ggml_is_contiguous(residual) || !ggml_is_contiguous(a2) || m->data == nullptr || moe_out->data == nullptr ||
        residual->data == nullptr || a2->data == nullptr ||
        (gate_inp_weights != nullptr &&
         (gate_inp_weights->data == nullptr || gate_inp_weights->ne[0] != embedding || gate_inp_weights->ne[1] != 1))) {
        return true;
    }

    float shared_gate = 1.0f;
    if (gate_inp_weights != nullptr) {
        std::vector<float> gate_w;
        const float *      gate_w_ptr = nullptr;
        if (gate_inp_weights->type == GGML_TYPE_F32) {
            gate_w_ptr = static_cast<const float *>(gate_inp_weights->data);
        } else {
            gate_w.resize(size_t(embedding));
            ggml_get_type_traits(gate_inp_weights->type)->to_float(gate_inp_weights->data, gate_w.data(), embedding);
            gate_w_ptr = gate_w.data();
        }
        const float logit = ggml_xdna_dot_row(static_cast<const float *>(m->data), gate_w_ptr, uint32_t(embedding));
        shared_gate       = 1.0f / (1.0f + std::exp(-logit));
        if (!(shared_gate >= 1e-4f && std::isfinite(shared_gate))) {
            return true;
        }
    }

    std::vector<ggml_tensor *> next_arr;
    const ggml_tensor *        norm_next       = nullptr;
    float                      eps_next        = 0;
    ggml_tensor *              concat          = nullptr;
    const ggml_tensor *        member          = nullptr;
    ggml_tensor *              normed_out      = nullptr;
    int                        last            = at_a2;
    auto                       without_next_fn = [&]() {
        next_arr.clear();
        concat     = nullptr;
        member     = nullptr;
        normed_out = nullptr;
        last       = at_a2;
    };
    auto overlaps_fn = [](const ggml_tensor * in_a, const ggml_tensor * in_b) {
        const char * a = static_cast<const char *>(in_a->data);
        const char * b = static_cast<const char *>(in_b->data);
        return a < b + ggml_nbytes(in_b) && b < a + ggml_nbytes(in_a);
    };
    if (!shared.settings.no_chain_next) {
        const int           at_n2    = ggml_xdna_next_node(graph, at_a2);
        const int           at_m2    = at_n2 < graph->n_nodes ? ggml_xdna_next_node(graph, at_n2) : graph->n_nodes;
        ggml_tensor *       n2       = at_n2 < graph->n_nodes ? graph->nodes[at_n2] : nullptr;
        ggml_tensor *       m2       = at_m2 < graph->n_nodes ? graph->nodes[at_m2] : nullptr;
        const ggml_tensor * weights2 = m2 != nullptr ? ggml_xdna_norm_weights_of(m2) : nullptr;
        if (n2 != nullptr && n2->op == GGML_OP_RMS_NORM && n2->src[0] == a2 && ggml_xdna_rms_norm_taken(n2) &&
            ggml_xdna_use_count(graph, n2) == 1 && (n2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && weights2 != nullptr &&
            (m2->src[0] == n2 || m2->src[1] == n2) && m2->data != nullptr && ggml_is_contiguous(m2) &&
            weights2->data != nullptr && weights2->ne[0] == embedding && ggml_nelements(m2) == embedding) {
            int at = ggml_xdna_next_node(graph, at_m2);
            while (at < graph->n_nodes) {
                ggml_tensor * next = graph->nodes[at];
                if (next->op != GGML_OP_MUL_MAT || next->src[1] != m2 || !ggml_is_contiguous(next) ||
                    !ggml_xdna_mul_mat_taken(shared, next) || ggml_xdna_is_shared_gate(next->src[0]) ||
                    next->src[0]->data == nullptr || next->data == nullptr) {
                    break;
                }
                next_arr.push_back(next);
                last = at;
                at   = ggml_xdna_next_node(graph, at);
            }
            if (!next_arr.empty() && ggml_xdna_use_count(graph, m2) == int(next_arr.size())) {
                norm_next = weights2;
                memcpy(&eps_next, n2->op_params, sizeof(float));
                member = at < graph->n_nodes ? ggml_xdna_concat_member(graph, graph->nodes[at], next_arr) : nullptr;
                if (member != nullptr) {
                    concat = graph->nodes[at];
                    last   = at;
                }
                if ((m2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    bool apart = concat == nullptr || !overlaps_fn(concat, a2);
                    for (const ggml_tensor * next : next_arr) {
                        apart = apart && !overlaps_fn(next, a2);
                    }
                    if (apart) {
                        normed_out = m2;
                    } else {
                        without_next_fn();
                    }
                }
            } else {
                without_next_fn();
            }
        }
    }

    const double                start = ggml_xdna_now_ms();
    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
    xdna_gemv_matrix   temporary[3];
    xdna_gemv_matrix * matrices[3] = {
        ggml_xdna_gemv_matrix_of(shared, backend, { wg, wu }, temporary[0], error),
        nullptr,
        nullptr,
    };
    if (matrices[0] != nullptr) {
        matrices[1] = ggml_xdna_gemv_matrix_of(shared, backend, { wd }, temporary[1], error);
    }
    if (matrices[1] != nullptr && !next_arr.empty()) {
        std::vector<const ggml_tensor *> weights_next;
        for (const ggml_tensor * next : next_arr) {
            weights_next.push_back(next->src[0]);
        }
        matrices[2] = ggml_xdna_gemv_matrix_of(shared, backend, weights_next, temporary[2], error);
    }
    const bool kept = matrices[0] != nullptr && matrices[0] != &temporary[0] && matrices[1] != nullptr &&
                      matrices[1] != &temporary[1];
    ggml_xdna_free_gemv_matrix(shared, temporary[0]);
    ggml_xdna_free_gemv_matrix(shared, temporary[1]);
    if (matrices[0] == nullptr || matrices[1] == nullptr || (!next_arr.empty() && matrices[2] == nullptr)) {
        ggml_xdna_free_gemv_matrix(shared, temporary[2]);
        return false;
    }
    if (!next_arr.empty() && (matrices[2] == &temporary[2] ||
                              matrices[2]->chain_weights.matrix.n_segments > shared.chain_overlay.n_segments)) {
        without_next_fn();
    }
    ggml_xdna_free_gemv_matrix(shared, temporary[2]);
    if (!kept || matrices[0]->chain_weights.matrix.n_segments != 2) {
        return true;
    }

    const float        inv_gate = gate_inp_weights != nullptr ? 1.0f / shared_gate : 1.0f;
    std::vector<float> combined_residual(static_cast<size_t>(embedding));
    const float *      moe_ptr = static_cast<const float *>(moe_out->data);
    const float *      res_ptr = static_cast<const float *>(residual->data);
    for (int64_t k = 0; k < embedding; k++) {
        combined_residual[size_t(k)] = (moe_ptr[k] + res_ptr[k]) * inv_gate;
    }

    xdna_chain_phase phases[3];
    phases[0].prologue     = XDNA_CHAIN_PROLOGUE_FLOATS;
    phases[0].epilogue     = XDNA_CHAIN_EPILOGUE_SWIGLU;
    phases[0].matrix       = 0;
    phases[0].n_segments   = 2;
    phases[1].prologue     = XDNA_CHAIN_PROLOGUE_FLOATS;
    phases[1].from_phase   = 0;
    phases[1].from_segment = 1;
    phases[1].epilogue     = XDNA_CHAIN_EPILOGUE_RESIDUAL;
    phases[1].matrix       = 1;
    if (!next_arr.empty()) {
        phases[2].prologue   = XDNA_CHAIN_PROLOGUE_NORM;
        phases[2].from_phase = 1;
        phases[2].epilogue   = XDNA_CHAIN_EPILOGUE_NONE;
        phases[2].eps        = eps_next * inv_gate * inv_gate;
        phases[2].matrix     = 2;
        phases[2].n_segments = matrices[2]->chain_weights.matrix.n_segments;
    }
    for (uint32_t try_idx = next_arr.empty() ? 2 : 3;; try_idx = 2) {
        xdna_chain_matrix  shapes[3] = { matrices[0]->chain_weights.matrix, matrices[1]->chain_weights.matrix,
                                        try_idx == 3 ? matrices[2]->chain_weights.matrix : xdna_chain_matrix() };
        xdna_chain_command command;
        std::string        why;
        if (xdna_chain_command_shape(shared.chain_overlay, phases, try_idx, shapes, try_idx, command, why)) {
            break;
        }
        if (try_idx == 2) {
            return true;
        }
        without_next_fn();
    }

    const uint32_t         n_phases = next_arr.empty() ? 2 : 3;
    std::vector<float>     unscaled_out(gate_inp_weights != nullptr ? size_t(embedding) : 0);
    const xdna_gemm_target target_out = { gate_inp_weights != nullptr ? unscaled_out.data() :
                                                                        static_cast<float *>(a2->data),
                                          uint64_t(embedding), 0, uint32_t(embedding) };
    std::vector<xdna_gemm_target> targets_next;
    uint32_t                      first_next = 0;
    for (const ggml_tensor * next : next_arr) {
        const uint32_t   outputs = uint32_t(next->src[0]->ne[1]);
        xdna_gemm_target target  = { static_cast<float *>(next->data), uint64_t(outputs), first_next, outputs };
        if (next == member) {
            target.data = static_cast<float *>(concat->data) + concat->src[0]->ne[1] * concat->ne[0];
        }
        targets_next.push_back(target);
        first_next += outputs;
    }
    xdna_chain_io io[3];
    io[0].x         = static_cast<const float *>(m->data);
    io[0].stride    = size_t(m->ne[0]);
    io[1].residual  = combined_residual.data();
    io[1].targets   = &target_out;
    io[1].n_targets = 1;
    if (n_phases == 3) {
        io[2].norm      = static_cast<const float *>(norm_next->data);
        io[2].targets   = targets_next.data();
        io[2].n_targets = uint32_t(targets_next.size());
    }
    const xdna_chain_weights * weights[3] = { &matrices[0]->chain_weights, &matrices[1]->chain_weights,
                                              n_phases == 3 ? &matrices[2]->chain_weights : nullptr };
    xdna_gemm_times            times;
    if (!shared.runner.run_chain(phases, io, n_phases, weights, n_phases, times, error)) {
        return false;
    }
    if (gate_inp_weights != nullptr) {
        float * out_a2 = static_cast<float *>(a2->data);
        for (int64_t k = 0; k < embedding; k++) {
            out_a2[k] = unscaled_out[size_t(k)] * shared_gate;
        }
    }
    if (concat != nullptr) {
        ggml_xdna_concat_head(concat);
        backend.totals.concats_fused++;
    }
    if (normed_out != nullptr) {
        const float *      from  = static_cast<const float *>(a2->data);
        const float *      by    = static_cast<const float *>(norm_next->data);
        float              scale = 0;
        std::vector<float> normed_arr(static_cast<size_t>(embedding));
        xdna_rms_scales(from, 1, uint64_t(embedding), uint64_t(embedding), eps_next, &scale);
        for (int64_t i = 0; i < embedding; i++) {
            const float normed    = from[i] * scale;
            normed_arr[size_t(i)] = normed * by[i];
        }
        std::memcpy(normed_out->data, normed_arr.data(), normed_arr.size() * sizeof(float));
        backend.totals.norms_host++;
        backend.totals.chains_logits++;
    }
    backend.totals.n_operations += 3 + next_arr.size();
    backend.totals.commands++;
    backend.totals.commands_rows++;
    backend.totals.rows += 3 + next_arr.size();
    backend.totals.chains_shexp++;
    backend.totals.chains_next += n_phases == 3 ? 1 : 0;
    backend.totals.chains_shexp_ms += times.npu_ms;
    backend.totals.plan_ms += times.plan_ms;
    backend.totals.pack_ms += times.pack_ms;
    backend.totals.npu_ms += times.npu_ms;
    backend.totals.npu_rows_ms += times.npu_ms;
    backend.totals.unpack_ms += times.unpack_ms;
    backend.totals.flush_ms += times.flush_ms;
    backend.totals.total_ms += ggml_xdna_now_ms() - start;
    in_last = last;
    done    = true;
    return true;
}

// whether node is the SIGMOID or MUL of the output gate of a full-attention layer in a prompt batch
// (qwen35/qwen35moe: gate_sigmoid = SIGMOID(CPY(VIEW(Qcur_full))), attn_gated = MUL(FLASH_ATTN_EXT, gate_sigmoid))
bool ggml_xdna_attn_gate_taken(const xdna_shared & shared, const ggml_tensor * node, int depth = 0) {
    if (depth > 16 || shared.settings.no_fuse || shared.settings.emulate || shared.settings.no_attn ||
        node == nullptr || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[0] < 64 ||
        node->ne[2] != 1 || node->ne[3] != 1 || uint64_t(node->ne[1]) < shared.settings.min_rows) {
        return false;
    }
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        const ggml_tensor * src = node->src[0];
        return src != nullptr && src->op == GGML_OP_CPY && src->type == GGML_TYPE_F32 &&
               ggml_are_same_shape(src, node) && ggml_is_contiguous(src);
    }
    if (node->op == GGML_OP_MUL) {
        for (int side = 0; side < 2; side++) {
            const ggml_tensor * attn = ggml_xdna_through_reshapes(node->src[side]);
            const ggml_tensor * sig  = node->src[1 - side];
            if (attn != nullptr && attn->op == GGML_OP_FLASH_ATTN_EXT && ggml_xdna_attn_taken(shared, attn) &&
                sig != nullptr && sig->op == GGML_OP_UNARY && ggml_are_same_shape(node->src[side], node) &&
                ggml_is_contiguous(node->src[side]) && ggml_xdna_attn_gate_taken(shared, sig, depth + 1)) {
                return true;
            }
        }
    }
    return false;
}

bool ggml_xdna_attn_gate_step(xdna_backend &             backend,
                              const struct ggml_cgraph * graph,
                              int                        index,
                              int &                      last_index,
                              std::string &              error) {
    last_index                        = index;
    ggml_tensor *     node            = graph->nodes[index];
    const int64_t     count           = ggml_nelements(node);
    xdna_shared &     shared          = ggml_xdna_shared();
    constexpr int64_t chunk           = 4096;
    const uint32_t    tasks           = uint32_t(std::max<int64_t>(1, (count + chunk - 1) / chunk));
    auto              run_parallel_fn = [&](auto && fn) {
        if (tasks > 1) {
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
            shared.runner.get_workers().for_each(tasks, fn);
        } else {
            fn(0);
        }
    };
    if (node->op == GGML_OP_UNARY) {
        if (node->src[0] == nullptr || node->src[0]->data == nullptr || node->data == nullptr) {
            error = "a tensor of gate_sigmoid has no memory";
            return false;
        }
        const int mul_at = ggml_xdna_next_node(graph, index);
        if (mul_at < graph->n_nodes && ggml_xdna_use_count(graph, node) == 1 &&
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            ggml_tensor * mul = graph->nodes[mul_at];
            if (mul->op == GGML_OP_MUL && ggml_xdna_attn_gate_taken(shared, mul) && mul->data != nullptr &&
                (mul->src[0] == node || mul->src[1] == node)) {
                const ggml_tensor * attn_src = mul->src[0] == node ? mul->src[1] : mul->src[0];
                if (attn_src != nullptr && attn_src->data != nullptr) {
                    const float * gate = static_cast<const float *>(node->src[0]->data);
                    const float * attn = static_cast<const float *>(attn_src->data);
                    float *       out  = static_cast<float *>(mul->data);
                    run_parallel_fn([&](uint32_t task) {
                        const int64_t start = int64_t(task) * chunk;
                        const int64_t end   = std::min(count, start + chunk);
                        for (int64_t k = start; k < end; k++) {
                            out[k] = attn[k] * (1.0f / (1.0f + std::exp(-gate[k])));
                        }
                    });
                    last_index = mul_at;
                    return true;
                }
            }
        }
        const float * gate = static_cast<const float *>(node->src[0]->data);
        float *       out  = static_cast<float *>(node->data);
        run_parallel_fn([&](uint32_t task) {
            const int64_t start = int64_t(task) * chunk;
            const int64_t end   = std::min(count, start + chunk);
            for (int64_t k = start; k < end; k++) {
                out[k] = 1.0f / (1.0f + std::exp(-gate[k]));
            }
        });
        return true;
    }
    if (node->src[0] == nullptr || node->src[1] == nullptr || node->src[0]->data == nullptr ||
        node->src[1]->data == nullptr || node->data == nullptr) {
        error = "a tensor of attn_gated has no memory";
        return false;
    }
    const float * a   = static_cast<const float *>(node->src[0]->data);
    const float * b   = static_cast<const float *>(node->src[1]->data);
    float *       out = static_cast<float *>(node->data);
    run_parallel_fn([&](uint32_t task) {
        const int64_t start = int64_t(task) * chunk;
        const int64_t end   = std::min(count, start + chunk);
        for (int64_t k = start; k < end; k++) {
            out[k] = a[k] * b[k];
        }
    });
    return true;
}

// whether node is an operation of the gated norm of a layer of linear attention of Qwen3.5 in a batch
// of a prompt that the backend takes (build_norm_gated in src/models/qwen35.cpp: the RMS_NORM of the outputs of the
// recurrence, the MUL by ssm_norm, the SILU of z and their MUL), heads of 128 for at least the rows a multiplication
// needs to go to the NPU, as the multiplication that reads them (ssm_out). When the four come one after the other right
// before it, they go into the conversion of its rows (ggml_xdna_gated_norm); otherwise they are computed on the host as the CPU
// backend computes them (ggml_xdna_gated_on_host). GGML_XDNA_NO_GATED leaves them to the CPU backend.
bool ggml_xdna_gated_taken(const xdna_shared & shared, const ggml_tensor * node, int depth) {
    const int64_t dim = XDNA_CHAIN_RECURRENCE_DIM;
    if (depth > 16 || shared.settings.no_gated || shared.settings.no_fuse || shared.settings.emulate ||
        node->type != GGML_TYPE_F32 || node->ne[0] != dim || node->ne[2] < 2 ||
        uint64_t(node->ne[2]) < shared.settings.min_rows || node->ne[3] != 1 || !ggml_is_contiguous(node)) {
        return false;
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (a == nullptr || a->type != GGML_TYPE_F32 || (b != nullptr && b->type != GGML_TYPE_F32)) {
        return false;
    }
    switch (node->op) {
        case GGML_OP_RMS_NORM:
            // of the outputs of the recurrence: a view of it, its rows one after the other
            return a->op == GGML_OP_VIEW && a->view_src != nullptr && a->view_src->op == GGML_OP_GATED_DELTA_NET &&
                   ggml_are_same_shape(a, node) && a->nb[0] == sizeof(float) && a->nb[1] == dim * sizeof(float) &&
                   a->nb[2] == size_t(a->ne[1]) * a->nb[1];
        case GGML_OP_UNARY:
            {
                // silu(z) or sigmoid(z), z the result of a multiplication
                const enum ggml_unary_op unary = ggml_get_unary_op(node);
                return (unary == GGML_UNARY_OP_SILU || unary == GGML_UNARY_OP_SIGMOID) &&
                       ggml_are_same_shape(a, node) && ggml_is_contiguous(a) &&
                       ggml_xdna_through_reshapes(a)->op == GGML_OP_MUL_MAT;
            }
        case GGML_OP_MUL:
            if (b == nullptr || !ggml_is_contiguous(a) || !ggml_is_contiguous(b)) {
                return false;
            }
            for (int side = 0; side < 2; side++) {
                const ggml_tensor * self_obj = node->src[side];
                const ggml_tensor * other    = node->src[1 - side];
                // the norm by ssm_norm
                if (self_obj->op == GGML_OP_RMS_NORM && ggml_are_same_shape(self_obj, node) &&
                    ggml_xdna_gated_taken(shared, self_obj, depth + 1) && ggml_xdna_is_weight(other) &&
                    ggml_xdna_shape_is(other, dim, 1, 1, 1)) {
                    return true;
                }
                // and that by silu(z) or sigmoid(z)
                if ((ggml_xdna_is_unary(self_obj, GGML_UNARY_OP_SILU) ||
                     ggml_xdna_is_unary(self_obj, GGML_UNARY_OP_SIGMOID)) &&
                    ggml_are_same_shape(self_obj, node) && ggml_xdna_gated_taken(shared, self_obj, depth + 1) &&
                    other->op == GGML_OP_MUL && ggml_are_same_shape(other, node) &&
                    ggml_xdna_gated_taken(shared, other, depth + 1)) {
                    return true;
                }
            }
            return false;
        default:
            return false;
    }
}

// an operation of the gated norm (ggml_xdna_gated_taken) on its own, on the host, as the CPU backend computes it:
// RMS_NORM (xdna_rms_scales, x * scale), the MULs, and SILU with the vectors of the CPU backend (xdna_swiglu by 1)
bool ggml_xdna_gated_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (node->data == nullptr || a->data == nullptr || (b != nullptr && b->data == nullptr)) {
        error = "a tensor has no memory";
        return false;
    }
    const uint64_t length = uint64_t(node->ne[0]);
    const uint64_t rows   = uint64_t(ggml_nrows(node));
    const float *  from   = static_cast<const float *>(a->data);
    float *        to     = static_cast<float *>(node->data);
    switch (node->op) {
        case GGML_OP_RMS_NORM:
            {
                float eps;
                memcpy(&eps, node->op_params, sizeof(float));
                std::vector<float> scales(rows);
                xdna_rms_scales(from, rows, length, length, eps, scales.data());
                for (uint64_t r = 0; r < rows; r++) {
                    for (uint64_t i = 0; i < length; i++) {
                        to[r * length + i] = from[r * length + i] * scales[r];
                    }
                }
                break;
            }
        case GGML_OP_UNARY:
            {
                const bool               sigmoid = ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID;
                const std::vector<float> ones(length, 1.0f);
                for (uint64_t r = 0; r < rows; r++) {
                    if (sigmoid) {
                        xdna_sigmoid_mul(from + r * length, ones.data(), to + r * length, uint32_t(length), 0, length);
                    } else {
                        xdna_swiglu(from + r * length, ones.data(), to + r * length, uint32_t(length), 0, length);
                    }
                }
                break;
            }
        case GGML_OP_MUL:
            {
                // the smaller operand repeats over the rows (the weights of the norm), or both are whole
                const float *  other = static_cast<const float *>(b->data);
                const uint64_t every = uint64_t(ggml_nelements(b)) == length ? length : length * rows;
                if (uint64_t(ggml_nelements(a)) == length && uint64_t(ggml_nelements(b)) != length) {
                    std::swap(from, other);
                }
                for (uint64_t n = 0; n < length * rows; n++) {
                    to[n] = from[n] * other[n % every];
                }
                break;
            }
        default:
            error = "it is not an operation of the gated norm";
            return false;
    }
    backend.totals.gated_host++;
    return true;
}

// the gated norm whose RMS_NORM is at index, when its MUL by ssm_norm, the SILU of z and their MUL
// follow it in this order, each used only by the next and none an output of the graph, and right after them the
// multiplication that reads the last one (ssm_out, through reshapes) on the NPU of the prompts: the norm goes into the
// rows of that multiplication, converted ahead piece by piece along its inputs into the buffers of A from
// XDNA_RUNNER_FIRST_READY_A on (xdna_runner::pack_gated_norm_rows, the same bytes), and the four are not computed; ggml_xdna_mul_mat
// takes those rows (xdna_backend::packed). done is false, with nothing done, when they do not make such a run;
// otherwise last is the index of the last of the four.
bool ggml_xdna_gated_norm(xdna_backend &             backend,
                          const struct ggml_cgraph * graph,
                          int                        index,
                          int &                      last,
                          bool &                     done,
                          std::string &              error) {
    done                 = false;
    xdna_shared & shared = ggml_xdna_shared();
    const int64_t dim    = XDNA_CHAIN_RECURRENCE_DIM;
    int           at[5]  = { index, 0, 0, 0, 0 };
    for (int k = 1; k < 5; k++) {
        at[k] = ggml_xdna_next_node(graph, at[k - 1]);
        if (at[k] >= graph->n_nodes) {
            return true;
        }
    }
    const ggml_tensor * norm     = graph->nodes[at[0]];
    const ggml_tensor * weighted = graph->nodes[at[1]];
    const ggml_tensor * silu_z   = graph->nodes[at[2]];
    const ggml_tensor * out      = graph->nodes[at[3]];
    const ggml_tensor * mat      = graph->nodes[at[4]];
    if (weighted->op != GGML_OP_MUL || silu_z->op != GGML_OP_UNARY || out->op != GGML_OP_MUL ||
        mat->op != GGML_OP_MUL_MAT || !ggml_xdna_gated_taken(shared, weighted) ||
        !ggml_xdna_gated_taken(shared, silu_z) || !ggml_xdna_gated_taken(shared, out) ||
        !(weighted->src[0] == norm || weighted->src[1] == norm) ||
        !((out->src[0] == weighted && out->src[1] == silu_z) || (out->src[0] == silu_z && out->src[1] == weighted))) {
        return true;
    }
    for (const ggml_tensor * step : { norm, weighted, silu_z }) {
        if (ggml_xdna_use_count(graph, step) != 1 || (step->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return true;
        }
    }
    // the multiplication reads the last one, through reshapes used only on the way
    const ggml_tensor * rows = mat->src[1];
    if (ggml_xdna_through_reshapes(rows) != out || !ggml_xdna_mul_mat_taken(shared, mat) || !ggml_is_contiguous(rows)) {
        return true;
    }
    for (const ggml_tensor * step = rows; step != nullptr; step = step == out ? nullptr : step->src[0]) {
        if (ggml_xdna_use_count(graph, step) != 1 || (step->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return true;
        }
    }
    const uint64_t count  = uint64_t(rows->ne[1]) * uint64_t(rows->ne[2]) * uint64_t(rows->ne[3]);
    const uint32_t inputs = uint32_t(mat->src[0]->ne[0]);
    if (inputs != uint64_t(out->ne[0] * out->ne[1]) || count != uint64_t(out->ne[2]) || count > XDNA_ROWS_PER_COMMAND ||
        ggml_xdna_by_rows(shared, count, inputs)) {
        return true;
    }
    const ggml_tensor * weights = weighted->src[0] == norm ? weighted->src[1] : weighted->src[0];
    const ggml_tensor * z       = silu_z->src[0];
    const ggml_tensor * o       = norm->src[0];
    if (weights->data == nullptr || z->data == nullptr || o->data == nullptr) {
        return true;
    }
    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    const double                start = ggml_xdna_now_ms();
    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
    xdna_matrix   temporary;
    xdna_matrix * matrix = ggml_xdna_matrix_of(shared, backend, { mat->src[0] }, temporary, error);
    if (matrix == nullptr) {
        return false;
    }
    // every piece along the inputs whole tiles of K of whole heads
    const uint32_t tile_k = shared.overlay.tile_k;
    bool           fits = matrix != &temporary && matrix->ranges_k <= XDNA_RUNNER_SLOTS_A - XDNA_RUNNER_FIRST_READY_A &&
                tile_k % dim == 0;
    for (uint32_t r = 0; fits && r < matrix->ranges_k; r++) {
        const xdna_piece & piece = matrix->pieces[size_t(r) * matrix->ranges_n];
        fits                     = piece.first_input % tile_k == 0 && piece.inputs % tile_k == 0;
    }
    if (!fits) {
        if (matrix == &temporary) {
            ggml_xdna_free_matrix(shared, temporary);
        }
        return true;
    }
    xdna_gemm_times times;
    const uint64_t  stride  = uint64_t(inputs);  // a row of the outputs of the recurrence and of z: every head
    const bool      sigmoid = ggml_get_unary_op(silu_z) == GGML_UNARY_OP_SIGMOID;
    for (uint32_t r = 0; r < matrix->ranges_k; r++) {
        const xdna_piece & piece = matrix->pieces[size_t(r) * matrix->ranges_n];
        if (!shared.runner.pack_gated_norm_rows(
                XDNA_RUNNER_FIRST_READY_A + r, uint32_t(count), piece.inputs, piece.first_input,
                static_cast<const float *>(o->data), stride, static_cast<const float *>(z->data), stride,
                static_cast<const float *>(weights->data), uint32_t(dim), eps, XDNA_ROUNDING, times, error, sigmoid)) {
            return false;
        }
    }
    backend.packed.active = true;
    backend.packed.rows   = rows;
    backend.totals.pack_ms += times.pack_ms + times.flush_ms;
    backend.totals.gated_pack_ms += times.pack_ms;
    backend.totals.gated_flush_ms += times.flush_ms;
    backend.totals.gated_packed++;
    backend.totals.gated_ms += ggml_xdna_now_ms() - start;
    backend.totals.total_ms += ggml_xdna_now_ms() - start;
    last = at[3];
    done = true;
    return true;
}

//
// Mixture of experts (GGML_OP_MUL_MAT_ID)
//

xdna_gemv_format ggml_xdna_moe_format_of(const xdna_shared & shared, const ggml_tensor * weights) {
    xdna_gemv_format format = XDNA_GEMV_FORMAT_BFP16;
    if (weights->type == GGML_TYPE_Q4_K) {
        format = XDNA_GEMV_FORMAT_Q4_K;
    } else if (weights->type == GGML_TYPE_Q5_K) {
        format = XDNA_GEMV_FORMAT_Q5_K;
    } else if (weights->type == GGML_TYPE_Q6_K) {
        format = XDNA_GEMV_FORMAT_Q6_K;
    } else if (weights->type == GGML_TYPE_Q8_0) {
        format = XDNA_GEMV_FORMAT_Q8_0;
    } else if (weights->type == GGML_TYPE_Q5_1 || weights->type == GGML_TYPE_Q5_0) {
        format = XDNA_GEMV_FORMAT_Q5_1;
    }
    const bool    supported = shared.settings.emulate || shared.moe_overlay.takes(format);
    const int64_t step_k    = (format == XDNA_GEMV_FORMAT_Q8_0 || format == XDNA_GEMV_FORMAT_Q5_1) ? 32 : 256;
    if (format != XDNA_GEMV_FORMAT_BFP16 && (!supported || weights->ne[0] % step_k != 0)) {
        format = XDNA_GEMV_FORMAT_BFP16;
    }
    return format;
}

bool ggml_xdna_moe_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT_ID || shared.settings.no_moe ||
        (!shared.moe_ready && !shared.settings.emulate)) {
        return false;
    }
    if (ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(node, 1) != GGML_HINT_NONE) {
        return false;
    }
    const enum ggml_prec precision = ggml_prec_get_src(node, 1);
    if (precision != GGML_PREC_UNDEFINED && precision != GGML_PREC_Q8 && precision != GGML_PREC_Q4) {
        return false;
    }
    const ggml_tensor * weights = node->src[0];
    const ggml_tensor * rows    = node->src[1];
    const ggml_tensor * ids     = node->src[2];
    if (weights == nullptr || rows == nullptr || ids == nullptr) {
        return false;
    }
    if (weights->op != GGML_OP_NONE || weights->view_src != nullptr) {
        return false;
    }
    const int64_t inputs  = weights->ne[0];
    const int64_t outputs = weights->ne[1];
    const int64_t experts = weights->ne[2];
    if (weights->ne[3] != 1 || inputs < 1 || inputs > XDNA_LARGEST_SIDE || outputs < 1 || outputs > XDNA_LARGEST_SIDE ||
        experts <= 1 || experts > 65535) {
        return false;
    }
    if (weights->type < 0 || weights->type >= GGML_TYPE_COUNT) {
        return false;
    }
    const struct ggml_type_traits * traits = ggml_get_type_traits(weights->type);
    if (weights->type != GGML_TYPE_F32 && traits->to_float == nullptr) {
        return false;
    }
    if (traits->blck_size < 1 || inputs % traits->blck_size != 0 || weights->nb[0] != traits->type_size ||
        weights->nb[1] != ggml_row_size(weights->type, inputs) || weights->nb[2] != weights->nb[1] * size_t(outputs)) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[0] < 1 || ids->ne[1] < 1 ||
        ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    const int64_t used   = ids->ne[0];
    const int64_t tokens = ids->ne[1];
    if (rows->type != GGML_TYPE_F32 || rows->nb[0] != sizeof(float) || rows->ne[0] != inputs ||
        (rows->ne[1] != 1 && rows->ne[1] != used) || rows->ne[2] != tokens || rows->ne[3] != 1) {
        return false;
    }
    if (node->type != GGML_TYPE_F32 || node->nb[0] != sizeof(float) || !ggml_is_contiguous(node) ||
        node->ne[0] != outputs || node->ne[1] != used || node->ne[2] != tokens || node->ne[3] != 1) {
        return false;
    }
    if (!shared.settings.emulate) {
        const xdna_gemv_part part = { ggml_xdna_moe_format_of(shared, weights), uint32_t(outputs) };
        xdna_moe_matrix      matrix;
        std::string          error;
        if (!xdna_moe_matrix_shape(shared.moe_overlay, uint32_t(experts), uint32_t(inputs), &part, 1, false, matrix,
                                   error)) {
            return false;
        }
    }
    return uint64_t(tokens) >= shared.settings.moe_min_tokens;
}

const ggml_tensor * ggml_xdna_moe_weighted_mul_base(const xdna_shared & shared,
                                                    const ggml_tensor * node,
                                                    int                 depth = 0) {
    if (depth > 16 || node == nullptr || node->op != GGML_OP_MUL || node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(node) || node->ne[3] != 1) {
        return nullptr;
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (a == nullptr || b == nullptr || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(a) || !ggml_are_same_shape(a, node) || b->ne[0] != 1 || b->ne[1] != node->ne[1] ||
        b->ne[2] != node->ne[2] || b->ne[3] != 1 || b->nb[0] != sizeof(float)) {
        return nullptr;
    }
    if (a->op == GGML_OP_MUL_MAT_ID && ggml_xdna_moe_taken(shared, a)) {
        return a;
    }
    if (a->op == GGML_OP_MUL) {
        return ggml_xdna_moe_weighted_mul_base(shared, a, depth + 1);
    }
    return nullptr;
}

const ggml_tensor * ggml_xdna_moe_expert_slot_view(const xdna_shared & shared,
                                                   const ggml_tensor * view,
                                                   int64_t &           in_slot) {
    if (view == nullptr || view->op != GGML_OP_VIEW || view->src[0] == nullptr || view->type != GGML_TYPE_F32 ||
        view->ne[2] != 1 || view->ne[3] != 1 || view->nb[0] != sizeof(float)) {
        return nullptr;
    }
    const ggml_tensor * weighted = view->src[0];
    if (ggml_xdna_moe_weighted_mul_base(shared, weighted) == nullptr || view->ne[0] != weighted->ne[0] ||
        view->ne[1] != weighted->ne[2] || view->nb[1] != weighted->nb[2] || weighted->nb[1] == 0 ||
        view->view_offs % weighted->nb[1] != 0) {
        return nullptr;
    }
    const int64_t slot = int64_t(view->view_offs / weighted->nb[1]);
    if (slot < 0 || slot >= weighted->ne[1]) {
        return nullptr;
    }
    in_slot = slot;
    return weighted;
}

const ggml_tensor * ggml_xdna_moe_amax_chain_glu(const ggml_tensor * node) {
    const ggml_tensor * cur = node;
    for (int step = 0; step < 10 && cur != nullptr; step++) {
        if (cur->op == GGML_OP_GLU) {
            return step > 0 ? cur : nullptr;
        }
        if (cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur)) {
            return nullptr;
        }
        if (cur->op == GGML_OP_UNARY) {
            const enum ggml_unary_op op = ggml_get_unary_op(cur);
            if (op != GGML_UNARY_OP_ABS && op != GGML_UNARY_OP_CEIL && op != GGML_UNARY_OP_EXP) {
                return nullptr;
            }
            cur = cur->src[0];
        } else if (cur->op == GGML_OP_POOL_1D) {
            if (ggml_get_op_params_i32(cur, 0) != GGML_OP_POOL_MAX || cur->ne[0] != 1) {
                return nullptr;
            }
            cur = cur->src[0];
        } else if (cur->op == GGML_OP_LOG || cur->op == GGML_OP_SCALE || cur->op == GGML_OP_CLAMP) {
            cur = cur->src[0];
        } else {
            return nullptr;
        }
    }
    return nullptr;
}

// Check whether node belongs to an amax rescaling sequence between SwiGLU and down_exps on a routed-expert layer.
bool ggml_xdna_moe_amax_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (shared.settings.no_fuse || shared.settings.no_moe_dense || shared.settings.emulate || node == nullptr ||
        node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
        return false;
    }
    const ggml_tensor * glu = nullptr;
    if (node->op == GGML_OP_DIV) {
        if (node->src[0] == nullptr || node->src[1] == nullptr || node->src[0]->op != GGML_OP_GLU ||
            !ggml_are_same_shape(node->src[0], node)) {
            return false;
        }
        glu = ggml_xdna_moe_amax_chain_glu(node->src[1]);
        if (glu != node->src[0]) {
            return false;
        }
    } else {
        glu = ggml_xdna_moe_amax_chain_glu(node);
    }
    return glu != nullptr && glu->src[0] != nullptr && glu->src[0]->op == GGML_OP_MUL_MAT_ID &&
           ggml_xdna_glu_taken(glu);
}

bool ggml_xdna_moe_amax_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * a = node->src[0];
    if (a == nullptr || a->data == nullptr || node->data == nullptr) {
        error = "a tensor of the expert amax scale has no memory";
        return false;
    }
    const float *  from  = static_cast<const float *>(a->data);
    float *        to    = static_cast<float *>(node->data);
    const uint64_t count = uint64_t(ggml_nelements(node));
    if (node->op == GGML_OP_UNARY) {
        const enum ggml_unary_op op = ggml_get_unary_op(node);
        for (uint64_t i = 0; i < count; i++) {
            const float val = from[i];
            to[i]           = op == GGML_UNARY_OP_ABS  ? std::fabs(val) :
                              op == GGML_UNARY_OP_CEIL ? std::ceil(val) :
                                                         std::exp(val);
        }
    } else if (node->op == GGML_OP_LOG) {
        for (uint64_t i = 0; i < count; i++) {
            to[i] = std::log(from[i]);
        }
    } else if (node->op == GGML_OP_POOL_1D) {
        const uint64_t len  = uint64_t(a->ne[0]);
        const uint64_t rows = uint64_t(ggml_nrows(a));
        for (uint64_t r = 0; r < rows; r++) {
            const float * row     = from + r * len;
            float         cur_max = row[0];
            for (uint64_t i = 1; i < len; i++) {
                cur_max = std::max(cur_max, row[i]);
            }
            to[r] = cur_max;
        }
    } else if (node->op == GGML_OP_SCALE) {
        const float factor = ggml_get_op_params_f32(node, 0);
        const float bias   = ggml_get_op_params_f32(node, 1);
        for (uint64_t i = 0; i < count; i++) {
            to[i] = from[i] * factor + bias;
        }
    } else if (node->op == GGML_OP_CLAMP) {
        const float cur_min = ggml_get_op_params_f32(node, 0);
        const float cur_max = ggml_get_op_params_f32(node, 1);
        for (uint64_t i = 0; i < count; i++) {
            to[i] = std::min(cur_max, std::max(cur_min, from[i]));
        }
    } else if (node->op == GGML_OP_DIV) {
        const ggml_tensor * b = node->src[1];
        if (b == nullptr || b->data == nullptr) {
            error = "a tensor of the expert amax division has no memory";
            return false;
        }
        const uint64_t cols = uint64_t(node->ne[0]);
        const uint64_t rows = uint64_t(ggml_nrows(node));
        const float *  div  = static_cast<const float *>(b->data);
        for (uint64_t r = 0; r < rows; r++) {
            const float inv = 1.0f / div[r];
            for (uint64_t c = 0; c < cols; c++) {
                to[r * cols + c] = from[r * cols + c] * inv;
            }
        }
    } else {
        error = "unexpected expert amax operation";
        return false;
    }
    backend.totals.moe_tail_host++;
    return true;
}

bool ggml_xdna_shared_gate_op_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * a = node->src[0];
    if (a == nullptr || a->data == nullptr || node->data == nullptr) {
        error = "a tensor of the shared-expert gate has no memory";
        return false;
    }
    float * to = static_cast<float *>(node->data);
    if (node->op == GGML_OP_UNARY) {
        const float *  from  = static_cast<const float *>(a->data);
        const uint64_t count = uint64_t(ggml_nelements(node));
        for (uint64_t i = 0; i < count; i++) {
            to[i] = 1.0f / (1.0f + std::exp(-from[i]));
        }
        return true;
    }
    if (node->op == GGML_OP_MUL) {
        const ggml_tensor * b = node->src[1];
        if (b == nullptr || b->data == nullptr) {
            error = "a tensor of the shared-expert gate has no memory";
            return false;
        }
        const ggml_tensor * down   = a->ne[0] == 1 && b->ne[0] > 1 ? b : a;
        const ggml_tensor * gate   = down == a ? b : a;
        const uint32_t      cols   = uint32_t(node->ne[0]);
        const uint32_t      rows   = uint32_t(ggml_nrows(node));
        const float *       src    = static_cast<const float *>(down->data);
        const float *       sig    = static_cast<const float *>(gate->data);
        auto                row_fn = [&](uint32_t row) {
            const float   scale = sig[row];
            const float * in    = src + size_t(row) * cols;
            float *       out   = to + size_t(row) * cols;
            for (uint32_t c = 0; c < cols; c++) {
                out[c] = in[c] * scale;
            }
        };
        if (uint64_t(rows) * cols >= 16384) {
            xdna_shared &               shared = ggml_xdna_shared();
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
            shared.runner.get_workers().for_each(rows, row_fn);
        } else {
            for (uint32_t r = 0; r < rows; r++) {
                row_fn(r);
            }
        }
        return true;
    }
    error = "unexpected shared-expert gate operation";
    return false;
}

bool ggml_xdna_moe_tail_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (shared.settings.no_fuse || node == nullptr) {
        return false;
    }
    if (node->op == GGML_OP_MUL) {
        return ggml_xdna_moe_weighted_mul_base(shared, node) != nullptr;
    }
    if (node->op == GGML_OP_ADD) {
        if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[2] != 1 || node->ne[3] != 1) {
            return false;
        }
        int64_t             right_slot = -1;
        const ggml_tensor * weighted   = ggml_xdna_moe_expert_slot_view(shared, node->src[1], right_slot);
        if (weighted == nullptr || right_slot < 1 || right_slot > 256 || node->ne[0] != weighted->ne[0] ||
            node->ne[1] != weighted->ne[2]) {
            return false;
        }
        const ggml_tensor * cur = node->src[0];
        for (int64_t expected = right_slot - 1; expected >= 1; expected--) {
            if (cur == nullptr || cur->op != GGML_OP_ADD || cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) ||
                !ggml_are_same_shape(cur, node)) {
                return false;
            }
            int64_t slot = -1;
            if (ggml_xdna_moe_expert_slot_view(shared, cur->src[1], slot) != weighted || slot != expected) {
                return false;
            }
            cur = cur->src[0];
        }
        int64_t zero_slot = -1;
        return ggml_xdna_moe_expert_slot_view(shared, cur, zero_slot) == weighted && zero_slot == 0;
    }
    return false;
}

bool ggml_xdna_moe_tail_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr || node->data == nullptr) {
        error = "a tensor of the expert tail has no memory";
        return false;
    }
    const uint32_t cols = uint32_t(node->ne[0]);
    if (node->op == GGML_OP_MUL) {
        const uint32_t used   = uint32_t(node->ne[1]);
        const uint32_t tokens = uint32_t(node->ne[2]);
        const uint32_t rows   = used * tokens;
        const float *  from   = static_cast<const float *>(a->data);
        float *        to     = static_cast<float *>(node->data);
        auto           row_fn = [&](uint32_t row) {
            const uint32_t slot  = row % used;
            const uint32_t token = row / used;
            const float    scale = *reinterpret_cast<const float *>(static_cast<const char *>(b->data) +
                                                                              size_t(slot) * b->nb[1] + size_t(token) * b->nb[2]);
            const float *  src   = from + size_t(row) * cols;
            float *        dst   = to + size_t(row) * cols;
            for (uint32_t i = 0; i < cols; i++) {
                dst[i] = src[i] * scale;
            }
        };
        if (uint64_t(rows) * cols >= 16384) {
            xdna_shared &               shared = ggml_xdna_shared();
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
            shared.runner.get_workers().for_each(rows, row_fn);
        } else {
            for (uint32_t r = 0; r < rows; r++) {
                row_fn(r);
            }
        }
        backend.totals.moe_tail_host++;
        return true;
    }
    if (node->op == GGML_OP_ADD) {
        const uint32_t tokens = uint32_t(node->ne[1]);
        float *        to     = static_cast<float *>(node->data);
        auto           tok_fn = [&](uint32_t in_token) {
            const float * row_a =
                reinterpret_cast<const float *>(static_cast<const char *>(a->data) + size_t(in_token) * a->nb[1]);
            const float * row_b =
                reinterpret_cast<const float *>(static_cast<const char *>(b->data) + size_t(in_token) * b->nb[1]);
            float * dst = to + size_t(in_token) * cols;
            for (uint32_t i = 0; i < cols; i++) {
                dst[i] = row_a[i] + row_b[i];
            }
        };
        if (uint64_t(tokens) * cols >= 16384) {
            xdna_shared &               shared = ggml_xdna_shared();
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
            shared.runner.get_workers().for_each(tokens, tok_fn);
        } else {
            for (uint32_t t = 0; t < tokens; t++) {
                tok_fn(t);
            }
        }
        backend.totals.moe_tail_host++;
        return true;
    }
    error = "unexpected expert tail operation";
    return false;
}

bool ggml_xdna_is_read_only_shared_mapping(const void * data, size_t size) {
    if (data == nullptr || size == 0) {
        return false;
    }
    std::ifstream maps("/proc/self/maps");
    if (!maps) {
        return false;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(data);
    const uintptr_t end   = start + size;
    if (end < start) {
        return false;
    }
    std::string line;
    while (std::getline(maps, line)) {
        unsigned long long low      = 0;
        unsigned long long high     = 0;
        char               perms[8] = {};
        if (std::sscanf(line.c_str(), "%llx-%llx %7s", &low, &high, perms) == 3) {
            if (start >= uintptr_t(low) && end <= uintptr_t(high)) {
                return std::strcmp(perms, "r--s") == 0;
            }
        }
    }
    return false;
}

void ggml_xdna_release_mapped_expert_pages(xdna_shared & shared, const ggml_tensor * weights) {
    if (weights == nullptr || weights->data == nullptr) {
        return;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(weights->data);
    const uintptr_t end   = start + ggml_nbytes(weights);
    for (const auto & entry : shared.foreign_mappings) {
        if (!entry.second.second) {
            continue;
        }
        const uintptr_t map_start = reinterpret_cast<uintptr_t>(entry.first);
        const uintptr_t map_end   = map_start + entry.second.first;
        if (start >= map_start && end <= map_end) {
            const uintptr_t first_page = (start + 4095u) & ~uintptr_t(4095u);
            const uintptr_t end_page   = end & ~uintptr_t(4095u);
            if (end_page > first_page) {
                (void) ::madvise(reinterpret_cast<void *>(first_page), end_page - first_page, MADV_DONTNEED);
            }
            return;
        }
    }
}

uint64_t ggml_xdna_moe_source_row_bytes(xdna_gemv_format format, uint32_t inputs, const ggml_tensor * tensor) {
    if (format == XDNA_GEMV_FORMAT_BFP16) {
        return uint64_t(inputs) * sizeof(float);
    }
    if (format == XDNA_GEMV_FORMAT_Q5_1) {
        return uint64_t(inputs / 32) * 24;
    }
    return uint64_t(tensor->nb[1]);
}

bool ggml_xdna_moe_tensor_is_direct(xdna_gemv_format format, const ggml_tensor * tensor) {
    if (format == XDNA_GEMV_FORMAT_BFP16) {
        return tensor->type == GGML_TYPE_F32;
    }
    if (format == XDNA_GEMV_FORMAT_Q5_1) {
        return tensor->type == GGML_TYPE_Q5_1;
    }
    return true;
}

// Converts rows rows of GGML_TYPE_Q5_0 (22 bytes per 32 values: d, qh, qs) into GGML_TYPE_Q5_1 (24 bytes per 32
// values: d, m = fp16(-16 * d), qh, qs) so xdna2-moe decodes both 5-bit formats with q5_1.
void ggml_xdna_convert_rows_q5_0_to_q5_1(const void * src,
                                         size_t       src_stride,
                                         uint32_t     rows,
                                         uint32_t     inputs,
                                         uint8_t *    dst) {
    const uint32_t blocks = inputs / 32;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t * in  = static_cast<const uint8_t *>(src) + size_t(r) * src_stride;
        uint8_t *       out = dst + size_t(r) * blocks * 24;
        for (uint32_t b = 0; b < blocks; b++) {
            const uint8_t * from   = in + size_t(b) * 22;
            uint8_t *       to     = out + size_t(b) * 24;
            uint16_t        half_d = 0;
            std::memcpy(&half_d, from, 2);
            const ggml_fp16_t half_m = ggml_fp32_to_fp16(-16.0f * xdna_half_to_float(half_d));
            std::memcpy(to, &half_d, 2);
            std::memcpy(to + 2, &half_m, 2);
            std::memcpy(to + 4, from + 2, 20);
        }
    }
}

xdna_moe_weights * ggml_xdna_ensure_moe_dense_group(xdna_shared &                            shared,
                                                    xdna_backend &                           backend,
                                                    const std::vector<const ggml_tensor *> & weights,
                                                    std::string &                            error) {
    std::vector<const void *> key;
    key.reserve(weights.size() * 2);
    for (const ggml_tensor * tensor : weights) {
        if (tensor == nullptr || tensor->data == nullptr) {
            error = "a dense weight tensor has no memory";
            return nullptr;
        }
        ggml_xdna_push_weight_key(key, tensor);
    }
    auto found = shared.moe_matrices_map.find(key);
    if (found != shared.moe_matrices_map.end()) {
        return &found->second;
    }
    if (!ggml_xdna_open_runner(shared, error)) {
        return nullptr;
    }
    const double     start        = ggml_xdna_now_ms();
    const uint32_t   inputs       = uint32_t(weights[0]->ne[0]);
    xdna_gemv_format format       = ggml_xdna_moe_format_of(shared, weights[0]);
    uint32_t         total_output = 0;
    for (const ggml_tensor * tensor : weights) {
        if (ggml_xdna_moe_format_of(shared, tensor) != format) {
            format = XDNA_GEMV_FORMAT_BFP16;
        }
        total_output += uint32_t(tensor->ne[1]);
    }
    const uint64_t          row_bytes = ggml_xdna_moe_source_row_bytes(format, inputs, weights[0]);
    xdna_moe_segment_source source;
    source.format         = format;
    source.outputs        = total_output;
    source.row_bytes      = row_bytes;
    const bool direct     = weights.size() == 1 && ggml_xdna_moe_tensor_is_direct(format, weights[0]);
    source.needs_scratch  = !direct;
    source.expert_rows_fn = [&weights, format, inputs, row_bytes, direct](uint32_t, uint8_t * scratch) -> const void * {
        if (direct) {
            return weights[0]->data;
        }
        uint8_t * cursor = scratch;
        for (const ggml_tensor * tensor : weights) {
            const uint32_t out = uint32_t(tensor->ne[1]);
            if (ggml_xdna_moe_tensor_is_direct(format, tensor)) {
                const size_t bytes = size_t(out) * row_bytes;
                std::memcpy(cursor, tensor->data, bytes);
                cursor += bytes;
            } else if (format == XDNA_GEMV_FORMAT_Q5_1 && tensor->type == GGML_TYPE_Q5_0) {
                ggml_xdna_convert_rows_q5_0_to_q5_1(tensor->data, tensor->nb[1], out, inputs, cursor);
                cursor += size_t(out) * row_bytes;
            } else {
                float *      floats = reinterpret_cast<float *>(cursor);
                const char * base   = static_cast<const char *>(tensor->data);
                for (uint32_t r = 0; r < out; r++) {
                    ggml_xdna_dequantize_weight_row(tensor->type, base + size_t(r) * tensor->nb[1],
                                                    floats + size_t(r) * inputs, inputs);
                }
                cursor += size_t(out) * inputs * sizeof(float);
            }
        }
        return scratch;
    };
    xdna_moe_weights loaded;
    if (!shared.runner.load_moe_matrix(1, inputs, &source, 1, false, loaded, error)) {
        return nullptr;
    }
    backend.totals.moe_matrices++;
    backend.totals.moe_weights_ms += ggml_xdna_now_ms() - start;
    if (shared.settings.moe_min_tokens <= 1) {
        ggml_xdna_note_dense_cached(shared, weights, false);
    }
    return &shared.moe_matrices_map.emplace(std::move(key), std::move(loaded)).first->second;
}

xdna_moe_weights * ggml_xdna_ensure_moe_dense_pair(xdna_shared &       shared,
                                                   xdna_backend &      backend,
                                                   const ggml_tensor * gate,
                                                   const ggml_tensor * up,
                                                   std::string &       error) {
    if (gate == nullptr || up == nullptr || gate->data == nullptr || up->data == nullptr) {
        error = "a dense feed-forward tensor has no memory";
        return nullptr;
    }
    std::vector<const void *> key   = { gate->data, up->data };
    auto                      found = shared.moe_matrices_map.find(key);
    if (found != shared.moe_matrices_map.end()) {
        return &found->second;
    }
    if (!ggml_xdna_open_runner(shared, error)) {
        return nullptr;
    }
    const double            start   = ggml_xdna_now_ms();
    const uint32_t          inputs  = uint32_t(gate->ne[0]);
    const ggml_tensor *     pair[2] = { gate, up };
    xdna_moe_segment_source sources[2];
    for (int s = 0; s < 2; s++) {
        const ggml_tensor *       tensor = pair[s];
        const xdna_gemv_format    format = ggml_xdna_moe_format_of(shared, tensor);
        const uint32_t            out    = uint32_t(tensor->ne[1]);
        const bool                direct = ggml_xdna_moe_tensor_is_direct(format, tensor);
        xdna_moe_segment_source & source = sources[s];
        source.format                    = format;
        source.outputs                   = out;
        source.row_bytes                 = ggml_xdna_moe_source_row_bytes(format, inputs, tensor);
        source.needs_scratch             = !direct;
        source.expert_rows_fn = [tensor, format, direct, out, inputs](uint32_t, uint8_t * scratch) -> const void * {
            if (direct) {
                return tensor->data;
            }
            if (format == XDNA_GEMV_FORMAT_Q5_1 && tensor->type == GGML_TYPE_Q5_0) {
                ggml_xdna_convert_rows_q5_0_to_q5_1(tensor->data, tensor->nb[1], out, inputs, scratch);
                return scratch;
            }
            float *      floats = reinterpret_cast<float *>(scratch);
            const char * base   = static_cast<const char *>(tensor->data);
            for (uint32_t r = 0; r < out; r++) {
                ggml_xdna_dequantize_weight_row(tensor->type, base + size_t(r) * tensor->nb[1],
                                                floats + size_t(r) * inputs, inputs);
            }
            return floats;
        };
    }
    xdna_moe_weights loaded;
    if (!shared.runner.load_moe_matrix(1, inputs, sources, 2, true, loaded, error)) {
        return nullptr;
    }
    backend.totals.moe_matrices++;
    backend.totals.moe_weights_ms += ggml_xdna_now_ms() - start;
    if (shared.settings.moe_min_tokens <= 1) {
        ggml_xdna_note_dense_cached(shared, { gate, up }, false);
    }
    return &shared.moe_matrices_map.emplace(std::move(key), std::move(loaded)).first->second;
}

xdna_moe_weights * ggml_xdna_ensure_moe_with_shared(xdna_shared &                            shared,
                                                    xdna_backend &                           backend,
                                                    const std::vector<const ggml_tensor *> & exps,
                                                    const std::vector<const ggml_tensor *> & shexp,
                                                    uint32_t                                 virtual_count,
                                                    bool                                     swiglu,
                                                    std::string &                            error) {
    std::vector<const void *> key;
    key.reserve(exps.size() + shexp.size());
    bool kept = true;
    for (const ggml_tensor * tensor : exps) {
        if (tensor == nullptr || tensor->data == nullptr) {
            error = "an expert weight tensor has no memory";
            return nullptr;
        }
        key.push_back(tensor->data);
        kept = kept && tensor->buffer != nullptr &&
               ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    }
    for (const ggml_tensor * tensor : shexp) {
        if (tensor == nullptr || tensor->data == nullptr) {
            error = "a shared-expert weight tensor has no memory";
            return nullptr;
        }
        key.push_back(tensor->data);
        kept = kept && tensor->buffer != nullptr &&
               ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    }
    auto found = shared.moe_matrices_map.find(key);
    if (found != shared.moe_matrices_map.end()) {
        if (kept) {
            return &found->second;
        }
        shared.runner.free_moe_weights(found->second);
        shared.moe_matrices_map.erase(found);
    }
    if (kept && shexp.empty()) {
        const uint32_t base_exps = uint32_t(exps[0]->ne[2]);
        for (auto & entry : shared.moe_matrices_map) {
            if (entry.first.size() > key.size() && entry.second.matrix.n_segments == key.size() &&
                entry.second.matrix.swiglu == swiglu && entry.second.matrix.experts > base_exps &&
                std::equal(key.begin(), key.end(), entry.first.begin())) {
                return &entry.second;
            }
        }
    }
    if (!ggml_xdna_open_runner(shared, error)) {
        return nullptr;
    }
    const double            start        = ggml_xdna_now_ms();
    const uint32_t          base_experts = uint32_t(exps[0]->ne[2]);
    const uint32_t          total_exps   = base_experts + virtual_count;
    const uint32_t          inputs       = uint32_t(exps[0]->ne[0]);
    xdna_moe_segment_source sources[XDNA_MOE_SEGMENTS_MAX];
    for (size_t s = 0; s < exps.size(); s++) {
        const ggml_tensor *       tensor       = exps[s];
        const ggml_tensor *       shexp_tensor = virtual_count > 0 ? shexp[s] : nullptr;
        const xdna_gemv_format    format       = ggml_xdna_moe_format_of(shared, tensor);
        const uint32_t            out          = uint32_t(tensor->ne[1]);
        const uint64_t            row_bytes    = ggml_xdna_moe_source_row_bytes(format, inputs, tensor);
        const bool                slice_down   = virtual_count > 1 && !swiglu;
        xdna_moe_segment_source & source       = sources[s];
        source.format                          = format;
        source.outputs                         = out;
        source.row_bytes                       = row_bytes;
        source.needs_scratch                   = !ggml_xdna_moe_tensor_is_direct(format, tensor) ||
                               (shexp_tensor != nullptr && !ggml_xdna_moe_tensor_is_direct(format, shexp_tensor)) ||
                               slice_down;
        source.expert_rows_fn = [tensor, shexp_tensor, base_experts, swiglu, format, out, inputs, row_bytes](
                                    uint32_t expert, uint8_t * scratch) -> const void * {
            if (expert < base_experts) {
                const char * expert_base = static_cast<const char *>(tensor->data) + size_t(expert) * tensor->nb[2];
                if (ggml_xdna_moe_tensor_is_direct(format, tensor)) {
                    return expert_base;
                }
                if (format == XDNA_GEMV_FORMAT_Q5_1 && tensor->type == GGML_TYPE_Q5_0) {
                    ggml_xdna_convert_rows_q5_0_to_q5_1(expert_base, tensor->nb[1], out, inputs, scratch);
                    return scratch;
                }
                float * floats = reinterpret_cast<float *>(scratch);
                for (uint32_t r = 0; r < out; r++) {
                    ggml_xdna_dequantize_weight_row(tensor->type, expert_base + size_t(r) * tensor->nb[1],
                                                    floats + size_t(r) * inputs, inputs);
                }
                return floats;
            }
            const uint32_t sub        = expert - base_experts;
            const char *   shexp_base = static_cast<const char *>(shexp_tensor->data);
            if (swiglu) {
                const char * slice = shexp_base + size_t(sub * out) * shexp_tensor->nb[1];
                if (ggml_xdna_moe_tensor_is_direct(format, shexp_tensor)) {
                    return slice;
                }
                if (format == XDNA_GEMV_FORMAT_Q5_1 && shexp_tensor->type == GGML_TYPE_Q5_0) {
                    ggml_xdna_convert_rows_q5_0_to_q5_1(slice, shexp_tensor->nb[1], out, inputs, scratch);
                    return scratch;
                }
                float * floats = reinterpret_cast<float *>(scratch);
                for (uint32_t r = 0; r < out; r++) {
                    ggml_xdna_dequantize_weight_row(shexp_tensor->type, slice + size_t(r) * shexp_tensor->nb[1],
                                                    floats + size_t(r) * inputs, inputs);
                }
                return floats;
            }
            if (uint64_t(shexp_tensor->ne[0]) == uint64_t(inputs)) {
                if (ggml_xdna_moe_tensor_is_direct(format, shexp_tensor)) {
                    return shexp_base;
                }
                if (format == XDNA_GEMV_FORMAT_Q5_1 && shexp_tensor->type == GGML_TYPE_Q5_0) {
                    ggml_xdna_convert_rows_q5_0_to_q5_1(shexp_base, shexp_tensor->nb[1], out, inputs, scratch);
                    return scratch;
                }
                float * floats = reinterpret_cast<float *>(scratch);
                for (uint32_t r = 0; r < out; r++) {
                    ggml_xdna_dequantize_weight_row(shexp_tensor->type, shexp_base + size_t(r) * shexp_tensor->nb[1],
                                                    floats + size_t(r) * inputs, inputs);
                }
                return floats;
            }
            if (format != XDNA_GEMV_FORMAT_BFP16) {
                if (format == XDNA_GEMV_FORMAT_Q5_1 && shexp_tensor->type == GGML_TYPE_Q5_0) {
                    const size_t sub_src_off = size_t(sub * (inputs / 32)) * 22;
                    ggml_xdna_convert_rows_q5_0_to_q5_1(shexp_base + sub_src_off, shexp_tensor->nb[1], out, inputs,
                                                        scratch);
                    return scratch;
                }
                for (uint32_t r = 0; r < out; r++) {
                    std::memcpy(scratch + size_t(r) * row_bytes,
                                shexp_base + size_t(r) * shexp_tensor->nb[1] + size_t(sub) * row_bytes,
                                size_t(row_bytes));
                }
                return scratch;
            }
            const uint32_t     full_inputs = uint32_t(shexp_tensor->ne[0]);
            std::vector<float> full_row(full_inputs);
            float *            floats = reinterpret_cast<float *>(scratch);
            for (uint32_t r = 0; r < out; r++) {
                ggml_xdna_dequantize_weight_row(shexp_tensor->type, shexp_base + size_t(r) * shexp_tensor->nb[1],
                                                full_row.data(), full_inputs);
                std::memcpy(floats + size_t(r) * inputs, full_row.data() + size_t(sub) * inputs,
                            size_t(inputs) * sizeof(float));
            }
            return floats;
        };
    }
    xdna_moe_weights loaded;
    if (!shared.runner.load_moe_matrix(total_exps, inputs, sources, uint32_t(exps.size()), swiglu, loaded, error)) {
        return nullptr;
    }
    backend.totals.moe_matrices++;
    backend.totals.moe_weights_ms += ggml_xdna_now_ms() - start;
    if (shared.settings.moe_min_tokens <= 1) {
        for (const ggml_tensor * tensor : exps) {
            ggml_xdna_release_mapped_expert_pages(shared, tensor);
        }
        if (!shexp.empty()) {
            ggml_xdna_note_dense_cached(shared, shexp, false);
        }
    }
    return &shared.moe_matrices_map.emplace(std::move(key), std::move(loaded)).first->second;
}

xdna_moe_weights * ggml_xdna_ensure_moe_weights(xdna_shared &                            shared,
                                                xdna_backend &                           backend,
                                                const std::vector<const ggml_tensor *> & tensors,
                                                bool                                     swiglu,
                                                std::string &                            error) {
    return ggml_xdna_ensure_moe_with_shared(shared, backend, tensors, {}, 0, swiglu, error);
}

struct xdna_moe_routing {
    std::vector<xdna_moe_chunk> chunks;
    std::vector<uint32_t>       pairs;    // packed (token * used + slot) for each routed row in chunk order
    std::vector<uint32_t>       skipped;  // packed (token * used + slot) where expert id < 0
};

bool ggml_xdna_build_moe_routing(const ggml_tensor * ids,
                                 uint32_t            experts,
                                 uint32_t            max_rows_chunk,
                                 xdna_moe_routing &  routing,
                                 std::string &       error) {
    const uint32_t used   = uint32_t(ids->ne[0]);
    const uint32_t tokens = uint32_t(ids->ne[1]);
    routing.chunks.clear();
    routing.pairs.clear();
    routing.skipped.clear();
    std::vector<uint32_t> counts(experts, 0);
    uint32_t              valid = 0;
    for (uint32_t t = 0; t < tokens; t++) {
        const int32_t * row_ids =
            reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(t) * ids->nb[1]);
        for (uint32_t s = 0; s < used; s++) {
            const int32_t id = row_ids[s];
            if (id < 0) {
                routing.skipped.push_back(t * used + s);
                continue;
            }
            if (uint32_t(id) >= experts) {
                error = "an expert index in MUL_MAT_ID is out of range";
                return false;
            }
            counts[uint32_t(id)]++;
            valid++;
        }
    }
    if (valid == 0) {
        return true;
    }
    std::vector<uint32_t> offsets(experts + 1, 0);
    for (uint32_t e = 0; e < experts; e++) {
        offsets[e + 1] = offsets[e] + counts[e];
        for (uint32_t left = counts[e]; left > 0;) {
            const uint32_t take = std::min(max_rows_chunk, left);
            routing.chunks.push_back({ e, take });
            left -= take;
        }
    }
    routing.pairs.resize(valid);
    std::vector<uint32_t> cursor = offsets;
    for (uint32_t t = 0; t < tokens; t++) {
        const int32_t * row_ids =
            reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(t) * ids->nb[1]);
        for (uint32_t s = 0; s < used; s++) {
            const int32_t id = row_ids[s];
            if (id >= 0) {
                routing.pairs[cursor[uint32_t(id)]++] = t * used + s;
            }
        }
    }
    return true;
}

bool ggml_xdna_emulate_mul_mat_id(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    const ggml_tensor * weights = node->src[0];
    const ggml_tensor * rows    = node->src[1];
    const ggml_tensor * ids     = node->src[2];
    if (weights->data == nullptr || rows->data == nullptr || ids->data == nullptr || node->data == nullptr) {
        error = "a tensor of MUL_MAT_ID has no memory";
        return false;
    }
    const double   start    = ggml_xdna_now_ms();
    const uint32_t inputs   = uint32_t(weights->ne[0]);
    const uint32_t outputs  = uint32_t(weights->ne[1]);
    const uint32_t experts  = uint32_t(weights->ne[2]);
    const uint32_t used     = uint32_t(ids->ne[0]);
    const uint32_t tokens   = uint32_t(ids->ne[1]);
    const uint32_t blocks_k = (inputs + XDNA_BFP16_VALUES - 1) / XDNA_BFP16_VALUES;
    const auto *   traits   = ggml_get_type_traits(weights->type);

    for (uint32_t t = 0; t < tokens; t++) {
        const int32_t * row_ids =
            reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(t) * ids->nb[1]);
        for (uint32_t s = 0; s < used; s++) {
            float *       dst = static_cast<float *>(node->data) + (size_t(t) * used + s) * outputs;
            const int32_t id  = row_ids[s];
            if (id < 0) {
                std::memset(dst, 0, size_t(outputs) * sizeof(float));
                continue;
            }
            if (uint32_t(id) >= experts) {
                error = "an expert index in MUL_MAT_ID is out of range";
                return false;
            }
            const float *      src_row  = reinterpret_cast<const float *>(static_cast<const char *>(rows->data) +
                                                                          size_t(rows->ne[1] == 1 ? 0 : s) * rows->nb[1] +
                                                                          size_t(t) * rows->nb[2]);
            const uint32_t     padded_k = (blocks_k * XDNA_BFP16_VALUES + 15u) & ~15u;
            std::vector<float> rounded_x(padded_k, 0.0f);
            for (uint32_t b = 0; b < blocks_k; b++) {
                float   blk[XDNA_BFP16_VALUES] = {};
                uint8_t enc[XDNA_BFP16_BYTES];
                for (uint32_t i = 0; i < XDNA_BFP16_VALUES && b * XDNA_BFP16_VALUES + i < inputs; i++) {
                    blk[i] = src_row[b * XDNA_BFP16_VALUES + i];
                }
                if (!xdna_bfp16_encode(blk, enc, XDNA_ROUNDING)) {
                    error = "an input row of MUL_MAT_ID has a value that is not finite";
                    return false;
                }
                xdna_bfp16_decode(enc, rounded_x.data() + size_t(b) * XDNA_BFP16_VALUES);
            }
            std::vector<float> row_w(inputs);
            std::vector<float> decoded_w(padded_k, 0.0f);
            const char *       expert_base = static_cast<const char *>(weights->data) + size_t(id) * weights->nb[2];
            for (uint32_t n = 0; n < outputs; n++) {
                const char * from_w = expert_base + size_t(n) * weights->nb[1];
                if (weights->type == GGML_TYPE_F32) {
                    std::memcpy(row_w.data(), from_w, size_t(inputs) * sizeof(float));
                } else {
                    traits->to_float(from_w, row_w.data(), inputs);
                }
                std::vector<uint8_t> enc_w(size_t(blocks_k) * XDNA_BFP16_BYTES);
                for (uint32_t b = 0; b < blocks_k; b++) {
                    float blk[XDNA_BFP16_VALUES] = {};
                    for (uint32_t i = 0; i < XDNA_BFP16_VALUES && b * XDNA_BFP16_VALUES + i < inputs; i++) {
                        blk[i] = row_w[b * XDNA_BFP16_VALUES + i];
                    }
                    if (!xdna_bfp16_encode(blk, enc_w.data() + size_t(b) * XDNA_BFP16_BYTES, XDNA_ROUNDING)) {
                        error = "an expert weight is not finite";
                        return false;
                    }
                }
                ggml_xdna_decode_blocks(enc_w.data(), blocks_k, decoded_w.data());
                dst[n] = ggml_xdna_dot(rounded_x.data(), decoded_w.data(), padded_k);
            }
        }
    }
    backend.totals.moe_ops++;
    backend.totals.moe_ms += ggml_xdna_now_ms() - start;
    backend.totals.total_ms += ggml_xdna_now_ms() - start;
    return true;
}

struct xdna_moe_tail_match {
    bool                matched    = false;
    int                 last_index = -1;
    ggml_tensor *       moe_out    = nullptr;
    const ggml_tensor * scale_s    = nullptr;  // optional amax scale [1, used, tokens]
    const ggml_tensor * weights    = nullptr;  // expert routing weights [1, used, tokens]
};

xdna_moe_tail_match ggml_xdna_match_moe_tail(const xdna_shared &        shared,
                                             const struct ggml_cgraph * graph,
                                             int                        down_index,
                                             const ggml_tensor *        down) {
    xdna_moe_tail_match result;
    if (shared.settings.no_fuse || shared.settings.emulate || ggml_xdna_use_count(graph, down) != 1 ||
        (down->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return result;
    }
    const int64_t used    = down->ne[1];
    const int     mul1_at = ggml_xdna_next_node(graph, down_index);
    if (mul1_at >= graph->n_nodes) {
        return result;
    }
    const ggml_tensor * mul1 = graph->nodes[mul1_at];
    if (mul1->op != GGML_OP_MUL || mul1->src[0] != down || !ggml_xdna_moe_tail_taken(shared, mul1) ||
        (mul1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return result;
    }
    const ggml_tensor * weighted     = mul1;
    int                 weighted_at  = mul1_at;
    const ggml_tensor * scale_tensor = nullptr;
    const int           after_mul1   = ggml_xdna_next_node(graph, mul1_at);
    if (ggml_xdna_use_count(graph, mul1) == 1 && after_mul1 < graph->n_nodes &&
        graph->nodes[after_mul1]->op == GGML_OP_MUL && graph->nodes[after_mul1]->src[0] == mul1 &&
        ggml_xdna_moe_tail_taken(shared, graph->nodes[after_mul1]) &&
        (graph->nodes[after_mul1]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        scale_tensor = mul1->src[1];
        weighted     = graph->nodes[after_mul1];
        weighted_at  = after_mul1;
    }
    if (used < 2 || ggml_xdna_use_count(graph, weighted) != int(used)) {
        return result;
    }
    int           cur_at   = weighted_at;
    ggml_tensor * prev_add = nullptr;
    for (int64_t s = 1; s < used; s++) {
        const int add_at = ggml_xdna_next_node(graph, cur_at);
        if (add_at >= graph->n_nodes) {
            return result;
        }
        ggml_tensor * add = graph->nodes[add_at];
        if (add->op != GGML_OP_ADD || !ggml_xdna_moe_tail_taken(shared, add)) {
            return result;
        }
        int64_t right_slot = -1;
        if (ggml_xdna_moe_expert_slot_view(shared, add->src[1], right_slot) != weighted || right_slot != s ||
            ggml_xdna_use_count(graph, add->src[1]) != 1 || (add->src[1]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return result;
        }
        if (s == 1) {
            int64_t zero_slot = -1;
            if (ggml_xdna_moe_expert_slot_view(shared, add->src[0], zero_slot) != weighted || zero_slot != 0 ||
                ggml_xdna_use_count(graph, add->src[0]) != 1 || (add->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return result;
            }
        } else if (add->src[0] != prev_add || ggml_xdna_use_count(graph, prev_add) != 1 ||
                   (prev_add->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return result;
        }
        prev_add = add;
        cur_at   = add_at;
    }
    if (prev_add == nullptr || prev_add->data == nullptr || weighted->src[1]->data == nullptr ||
        (scale_tensor != nullptr && scale_tensor->data == nullptr)) {
        return result;
    }
    result.matched    = true;
    result.last_index = cur_at;
    result.moe_out    = prev_add;
    result.scale_s    = scale_tensor;
    result.weights    = weighted->src[1];
    return result;
}

bool ggml_xdna_tensors_overlap(const ggml_tensor * in_a, const ggml_tensor * in_b) {
    if (in_a == nullptr || in_b == nullptr || in_a->data == nullptr || in_b->data == nullptr) {
        return false;
    }
    const char * a = static_cast<const char *>(in_a->data);
    const char * b = static_cast<const char *>(in_b->data);
    return a < b + ggml_nbytes(in_b) && b < a + ggml_nbytes(in_a);
}

struct xdna_moe_amax_match {
    bool                matched    = false;
    int                 div_index  = -1;
    ggml_tensor *       div_node   = nullptr;
    const ggml_tensor * scale_node = nullptr;
};

xdna_moe_amax_match ggml_xdna_match_moe_amax(const xdna_shared &        shared,
                                             const struct ggml_cgraph * graph,
                                             int                        glu_index,
                                             const ggml_tensor *        glu) {
    xdna_moe_amax_match result;
    if (shared.settings.no_fuse || shared.settings.no_moe_dense || shared.settings.emulate ||
        ggml_xdna_use_count(graph, glu) != 2 || (glu->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return result;
    }
    int at[10];
    at[0] = ggml_xdna_next_node(graph, glu_index);
    if (at[0] >= graph->n_nodes) {
        return result;
    }
    for (int k = 1; k < 10; k++) {
        at[k] = ggml_xdna_next_node(graph, at[k - 1]);
        if (at[k] >= graph->n_nodes) {
            return result;
        }
    }
    ggml_tensor * abs   = graph->nodes[at[0]];
    ggml_tensor * pool  = graph->nodes[at[1]];
    ggml_tensor * sc0   = graph->nodes[at[2]];
    ggml_tensor * log   = graph->nodes[at[3]];
    ggml_tensor * sc1   = graph->nodes[at[4]];
    ggml_tensor * ceil  = graph->nodes[at[5]];
    ggml_tensor * clamp = graph->nodes[at[6]];
    ggml_tensor * sc2   = graph->nodes[at[7]];
    ggml_tensor * exp   = graph->nodes[at[8]];
    ggml_tensor * div   = graph->nodes[at[9]];
    if (abs->op != GGML_OP_UNARY || ggml_get_unary_op(abs) != GGML_UNARY_OP_ABS || abs->src[0] != glu ||
        pool->op != GGML_OP_POOL_1D || ggml_get_op_params_i32(pool, 0) != GGML_OP_POOL_MAX || pool->src[0] != abs ||
        sc0->op != GGML_OP_SCALE || sc0->src[0] != pool || log->op != GGML_OP_LOG || log->src[0] != sc0 ||
        sc1->op != GGML_OP_SCALE || sc1->src[0] != log || ceil->op != GGML_OP_UNARY ||
        ggml_get_unary_op(ceil) != GGML_UNARY_OP_CEIL || ceil->src[0] != sc1 || clamp->op != GGML_OP_CLAMP ||
        clamp->src[0] != ceil || sc2->op != GGML_OP_SCALE || sc2->src[0] != clamp || exp->op != GGML_OP_UNARY ||
        ggml_get_unary_op(exp) != GGML_UNARY_OP_EXP || exp->src[0] != sc2 || div->op != GGML_OP_DIV ||
        div->src[0] != glu || div->src[1] != exp) {
        return result;
    }
    for (int k = 0; k < 8; k++) {
        if (ggml_xdna_use_count(graph, graph->nodes[at[k]]) != 1 ||
            (graph->nodes[at[k]]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return result;
        }
    }
    if (ggml_xdna_use_count(graph, exp) != 2 || (exp->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_xdna_use_count(graph, div) != 1 || (div->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return result;
    }
    result.matched    = true;
    result.div_index  = at[9];
    result.div_node   = div;
    result.scale_node = exp;
    return result;
}

struct xdna_moe_shexp_match {
    bool                matched          = false;
    int                 last_index       = -1;
    uint32_t            virtual_count    = 0;
    const ggml_tensor * gate_weights     = nullptr;
    const ggml_tensor * up_weights       = nullptr;
    const ggml_tensor * down_weights     = nullptr;
    const ggml_tensor * gate_inp_weights = nullptr;
    const ggml_tensor * input_rows       = nullptr;
    const ggml_tensor * residual         = nullptr;
    ggml_tensor *       final_out        = nullptr;
};

xdna_moe_shexp_match ggml_xdna_match_moe_shared_expert(const xdna_shared &         shared,
                                                       const struct ggml_cgraph *  graph,
                                                       const ggml_tensor *         gate_exps,
                                                       const ggml_tensor *         up_exps,
                                                       const ggml_tensor *         down_exps,
                                                       const xdna_moe_tail_match & tail,
                                                       uint32_t                    tokens) {
    xdna_moe_shexp_match result;
    if (!tail.matched || shared.settings.no_fuse || shared.settings.no_moe_dense || shared.settings.emulate ||
        gate_exps == nullptr || up_exps == nullptr || down_exps == nullptr ||
        ggml_xdna_use_count(graph, tail.moe_out) != 1 || (tail.moe_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return result;
    }
    const int at0 = ggml_xdna_next_node(graph, tail.last_index);
    const int at1 = at0 < graph->n_nodes ? ggml_xdna_next_node(graph, at0) : graph->n_nodes;
    const int at2 = at1 < graph->n_nodes ? ggml_xdna_next_node(graph, at1) : graph->n_nodes;
    const int at3 = at2 < graph->n_nodes ? ggml_xdna_next_node(graph, at2) : graph->n_nodes;
    if (at3 >= graph->n_nodes) {
        return result;
    }
    ggml_tensor * x0 = graph->nodes[at0];
    ggml_tensor * x1 = graph->nodes[at1];
    ggml_tensor * s  = graph->nodes[at2];
    ggml_tensor * d  = graph->nodes[at3];
    if (x0->op != GGML_OP_MUL_MAT || x1->op != GGML_OP_MUL_MAT || s->op != GGML_OP_GLU || d->op != GGML_OP_MUL_MAT ||
        !ggml_xdna_is_shared_expert_weight(x0->src[0]) || !ggml_xdna_is_shared_expert_weight(x1->src[0]) ||
        !ggml_xdna_is_shared_expert_weight(d->src[0]) || !ggml_xdna_mul_mat_taken(shared, x0) ||
        !ggml_xdna_mul_mat_taken(shared, x1) || !ggml_xdna_mul_mat_taken(shared, d) || !ggml_xdna_glu_taken(s) ||
        shared.settings.no_glu) {
        return result;
    }
    const ggml_tensor * m = x0->src[1];
    if (m == nullptr || x1->src[1] != m || m->data == nullptr || !ggml_is_contiguous(m) ||
        m->ne[0] != gate_exps->ne[0] || uint64_t(ggml_nrows(m)) != uint64_t(tokens)) {
        return result;
    }
    ggml_tensor * g = s->src[0];
    ggml_tensor * u = s->src[1];
    if (!((g == x0 && u == x1) || (g == x1 && u == x0)) || ggml_xdna_use_count(graph, g) != 1 ||
        ggml_xdna_use_count(graph, u) != 1 || (g->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (u->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || d->src[1] != s || ggml_xdna_use_count(graph, s) != 1 ||
        (s->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_xdna_use_count(graph, d) != 1 ||
        (d->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return result;
    }

    const int64_t exp_ff   = gate_exps->ne[1];
    const int64_t shexp_ff = g->src[0]->ne[1];
    if (exp_ff <= 0 || shexp_ff <= 0 || shexp_ff % exp_ff != 0 || u->src[0]->ne[1] != shexp_ff ||
        d->src[0]->ne[0] != shexp_ff || d->src[0]->ne[1] != down_exps->ne[1]) {
        return result;
    }
    const uint32_t virtual_count = uint32_t(shexp_ff / exp_ff);
    if (virtual_count == 0 || virtual_count > 4) {
        return result;
    }
    const xdna_gemv_format fmt_g     = ggml_xdna_moe_format_of(shared, gate_exps);
    const xdna_gemv_format fmt_u     = ggml_xdna_moe_format_of(shared, up_exps);
    const xdna_gemv_format fmt_d     = ggml_xdna_moe_format_of(shared, down_exps);
    const int64_t          step_down = (fmt_d == XDNA_GEMV_FORMAT_Q8_0 || fmt_d == XDNA_GEMV_FORMAT_Q5_1) ? 32 : 256;
    if (ggml_xdna_moe_format_of(shared, g->src[0]) != fmt_g || ggml_xdna_moe_format_of(shared, u->src[0]) != fmt_u ||
        ggml_xdna_moe_format_of(shared, d->src[0]) != fmt_d ||
        (virtual_count > 1 && fmt_d != XDNA_GEMV_FORMAT_BFP16 && exp_ff % step_down != 0)) {
        return result;
    }

    const int at4 = ggml_xdna_next_node(graph, at3);
    if (at4 >= graph->n_nodes) {
        return result;
    }
    const ggml_tensor * gate_inp_weights = nullptr;
    ggml_tensor *       ffn_out          = nullptr;
    int                 at_ffn_out       = -1;
    ggml_tensor *       n4               = graph->nodes[at4];
    if (n4->op == GGML_OP_MUL_MAT && ggml_xdna_is_shared_gate(n4->src[0]) && n4->src[1] == m &&
        ggml_xdna_use_count(graph, n4) == 1 && (n4->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && n4->ne[0] == 1 &&
        uint64_t(ggml_nrows(n4)) == uint64_t(tokens) && n4->src[0]->data != nullptr) {
        const int at5 = ggml_xdna_next_node(graph, at4);
        const int at6 = at5 < graph->n_nodes ? ggml_xdna_next_node(graph, at5) : graph->n_nodes;
        const int at7 = at6 < graph->n_nodes ? ggml_xdna_next_node(graph, at6) : graph->n_nodes;
        if (at7 >= graph->n_nodes) {
            return result;
        }
        ggml_tensor * sig   = graph->nodes[at5];
        ggml_tensor * gated = graph->nodes[at6];
        ggml_tensor * sum   = graph->nodes[at7];
        if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != n4 ||
            ggml_xdna_use_count(graph, sig) != 1 || (sig->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            gated->op != GGML_OP_MUL ||
            !((gated->src[0] == d && gated->src[1] == sig) || (gated->src[0] == sig && gated->src[1] == d)) ||
            ggml_xdna_use_count(graph, gated) != 1 || (gated->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            sum->op != GGML_OP_ADD ||
            !((sum->src[0] == tail.moe_out && sum->src[1] == gated) ||
              (sum->src[0] == gated && sum->src[1] == tail.moe_out))) {
            return result;
        }
        gate_inp_weights = n4->src[0];
        ffn_out          = sum;
        at_ffn_out       = at7;
    } else if (n4->op == GGML_OP_ADD &&
               ((n4->src[0] == tail.moe_out && n4->src[1] == d) || (n4->src[0] == d && n4->src[1] == tail.moe_out))) {
        ffn_out    = n4;
        at_ffn_out = at4;
    } else {
        return result;
    }
    if (!ggml_is_contiguous(ffn_out) || !ggml_are_same_shape(ffn_out, tail.moe_out) || ffn_out->data == nullptr) {
        return result;
    }

    ggml_tensor *       final_out = ffn_out;
    int                 last_idx  = at_ffn_out;
    const ggml_tensor * residual  = nullptr;
    const int           at_post   = ggml_xdna_next_node(graph, at_ffn_out);
    if (ggml_xdna_use_count(graph, ffn_out) == 1 && (ffn_out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        at_post < graph->n_nodes) {
        ggml_tensor * post = graph->nodes[at_post];
        if (post->op == GGML_OP_ADD && post->type == GGML_TYPE_F32 && ggml_is_contiguous(post) &&
            ggml_are_same_shape(post, ffn_out) && post->data != nullptr &&
            (post->src[0] == ffn_out || post->src[1] == ffn_out)) {
            const ggml_tensor * res = post->src[0] == ffn_out ? post->src[1] : post->src[0];
            if (res != nullptr && res->type == GGML_TYPE_F32 && ggml_is_contiguous(res) &&
                ggml_are_same_shape(res, post) && res->data != nullptr && !ggml_xdna_is_weight(res) &&
                (post->data == res->data || !ggml_xdna_tensors_overlap(post, res))) {
                final_out = post;
                last_idx  = at_post;
                residual  = res;
            }
        }
    }

    result.matched          = true;
    result.last_index       = last_idx;
    result.virtual_count    = virtual_count;
    result.gate_weights     = g->src[0];
    result.up_weights       = u->src[0];
    result.down_weights     = d->src[0];
    result.gate_inp_weights = gate_inp_weights;
    result.input_rows       = m;
    result.residual         = residual;
    result.final_out        = final_out;
    return result;
}

bool ggml_xdna_run_moe_step(xdna_backend &       backend,
                            struct ggml_cgraph * graph,
                            int                  index,
                            int &                last_index,
                            std::string &        error) {
    xdna_shared & shared = ggml_xdna_shared();
    ggml_tensor * first  = graph->nodes[index];
    last_index           = index;
    if (shared.settings.emulate) {
        return ggml_xdna_emulate_mul_mat_id(backend, first, error);
    }
    const double total_start = ggml_xdna_now_ms();

    // Detect {up_exps, gate_exps} + SwiGLU [ + amax ] [ + adjacent down_exps ] [ + weighted moe_out ] [ + shexp ]
    ggml_tensor *       gate_node  = nullptr;
    ggml_tensor *       up_node    = nullptr;
    ggml_tensor *       glu_node   = nullptr;
    ggml_tensor *       down_node  = nullptr;
    int                 glu_index  = -1;
    int                 down_index = -1;
    xdna_moe_amax_match amax;
    if (!shared.settings.no_fuse && ggml_xdna_use_count(graph, first) == 1 &&
        (first->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        const int second_at = ggml_xdna_next_node(graph, index);
        const int glu_at    = second_at < graph->n_nodes ? ggml_xdna_next_node(graph, second_at) : graph->n_nodes;
        if (glu_at < graph->n_nodes) {
            ggml_tensor * second = graph->nodes[second_at];
            ggml_tensor * glu    = graph->nodes[glu_at];
            if (second->op == GGML_OP_MUL_MAT_ID && ggml_xdna_moe_taken(shared, second) &&
                second->src[1] == first->src[1] && second->src[2] == first->src[2] &&
                second->src[0]->ne[0] == first->src[0]->ne[0] && second->src[0]->ne[1] == first->src[0]->ne[1] &&
                second->src[0]->ne[2] == first->src[0]->ne[2] && ggml_xdna_use_count(graph, second) == 1 &&
                (second->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && glu->op == GGML_OP_GLU && ggml_xdna_glu_taken(glu) &&
                ((glu->src[0] == first && glu->src[1] == second) || (glu->src[0] == second && glu->src[1] == first))) {
                ggml_tensor *        gate_candidate = glu->src[0] == first ? first : second;
                ggml_tensor *        up_candidate   = glu->src[0] == first ? second : first;
                const xdna_gemv_part fused_parts[2] = {
                    { ggml_xdna_moe_format_of(shared, gate_candidate->src[0]),
                     uint32_t(gate_candidate->src[0]->ne[1])                                                         },
                    { ggml_xdna_moe_format_of(shared, up_candidate->src[0]),   uint32_t(up_candidate->src[0]->ne[1]) },
                };
                xdna_moe_matrix fused_shape;
                std::string     shape_error;
                if (xdna_moe_matrix_shape(shared.moe_overlay, uint32_t(first->src[0]->ne[2]),
                                          uint32_t(first->src[0]->ne[0]), fused_parts, 2, true, fused_shape,
                                          shape_error)) {
                    gate_node           = gate_candidate;
                    up_node             = up_candidate;
                    glu_node            = glu;
                    glu_index           = glu_at;
                    const int after_glu = ggml_xdna_next_node(graph, glu_at);
                    if (after_glu < graph->n_nodes && ggml_xdna_use_count(graph, glu) == 1 &&
                        (glu->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        ggml_tensor * candidate = graph->nodes[after_glu];
                        if (candidate->op == GGML_OP_MUL_MAT_ID && ggml_xdna_moe_taken(shared, candidate) &&
                            candidate->src[1] == glu && candidate->src[2] == first->src[2] &&
                            candidate->src[0]->ne[2] == first->src[0]->ne[2]) {
                            down_node  = candidate;
                            down_index = after_glu;
                        }
                    } else {
                        xdna_moe_amax_match try_amax = ggml_xdna_match_moe_amax(shared, graph, glu_at, glu);
                        if (try_amax.matched) {
                            const int after_div = ggml_xdna_next_node(graph, try_amax.div_index);
                            if (after_div < graph->n_nodes) {
                                ggml_tensor * candidate = graph->nodes[after_div];
                                if (candidate->op == GGML_OP_MUL_MAT_ID && ggml_xdna_moe_taken(shared, candidate) &&
                                    candidate->src[1] == try_amax.div_node && candidate->src[2] == first->src[2] &&
                                    candidate->src[0]->ne[2] == first->src[0]->ne[2]) {
                                    xdna_moe_tail_match check_tail =
                                        ggml_xdna_match_moe_tail(shared, graph, after_div, candidate);
                                    if (check_tail.matched && check_tail.scale_s == try_amax.scale_node) {
                                        amax       = try_amax;
                                        down_node  = candidate;
                                        down_index = after_div;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    ggml_tensor *       tail_anchor = down_node != nullptr ? down_node : (glu_node == nullptr ? first : nullptr);
    const int           tail_from   = down_node != nullptr ? down_index : index;
    xdna_moe_tail_match tail        = tail_anchor != nullptr ?
                                          ggml_xdna_match_moe_tail(shared, graph, tail_from, tail_anchor) :
                                          xdna_moe_tail_match();
    if (amax.matched && tail.matched) {
        tail.scale_s = nullptr;  // SwiGLU was not divided by amax scale_s, so down_exps is not multiplied by it
    }

    const ggml_tensor *  rows_tensor  = first->src[1];
    const ggml_tensor *  ids_tensor   = first->src[2];
    const uint32_t       base_experts = uint32_t(first->src[0]->ne[2]);
    const uint32_t       used         = uint32_t(ids_tensor->ne[0]);
    const uint32_t       tokens       = uint32_t(ids_tensor->ne[1]);
    xdna_moe_shexp_match shexp =
        down_node != nullptr ? ggml_xdna_match_moe_shared_expert(shared, graph, gate_node->src[0], up_node->src[0],
                                                                 down_node->src[0], tail, tokens) :
                               xdna_moe_shexp_match();

    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));

    xdna_moe_weights * main_weights = nullptr;
    xdna_moe_weights * down_weights = nullptr;
    if (glu_node != nullptr) {
        if (shexp.matched) {
            main_weights = ggml_xdna_ensure_moe_with_shared(shared, backend, { gate_node->src[0], up_node->src[0] },
                                                            { shexp.gate_weights, shexp.up_weights },
                                                            shexp.virtual_count, true, error);
        } else {
            main_weights =
                ggml_xdna_ensure_moe_weights(shared, backend, { gate_node->src[0], up_node->src[0] }, true, error);
        }
    } else {
        main_weights = ggml_xdna_ensure_moe_weights(shared, backend, { first->src[0] }, false, error);
    }
    if (main_weights == nullptr) {
        return false;
    }
    if (down_node != nullptr) {
        if (shexp.matched) {
            down_weights = ggml_xdna_ensure_moe_with_shared(shared, backend, { down_node->src[0] },
                                                            { shexp.down_weights }, shexp.virtual_count, false, error);
        } else {
            down_weights = ggml_xdna_ensure_moe_weights(shared, backend, { down_node->src[0] }, false, error);
        }
        if (down_weights == nullptr) {
            return false;
        }
        if (shexp.matched && (main_weights->matrix.experts < base_experts + shexp.virtual_count ||
                              down_weights->matrix.experts < base_experts + shexp.virtual_count)) {
            shexp = xdna_moe_shexp_match();
        }
    }

    uint32_t max_rows_chunk = xdna_moe_max_rows(shared.moe_overlay, main_weights->matrix);
    if (down_weights != nullptr) {
        max_rows_chunk = std::min(max_rows_chunk, xdna_moe_max_rows(shared.moe_overlay, down_weights->matrix));
    }

    xdna_moe_routing routing;
    if (!ggml_xdna_build_moe_routing(ids_tensor, base_experts, max_rows_chunk, routing, error)) {
        return false;
    }

    const uint32_t max_chunks = shared.moe_overlay.chunks_max;
    if (shexp.matched) {
        const uint32_t shexp_chunks = shexp.virtual_count * ((tokens + max_rows_chunk - 1) / max_rows_chunk);
        if (routing.chunks.size() + shexp_chunks > max_chunks &&
            (ggml_xdna_tensors_overlap(shexp.final_out, rows_tensor) ||
             ggml_xdna_tensors_overlap(shexp.final_out, shexp.input_rows))) {
            shexp = xdna_moe_shexp_match();
        }
    }

    ggml_tensor * final_dst = shexp.matched        ? shexp.final_out :
                              tail.matched         ? tail.moe_out :
                              down_node != nullptr ? down_node :
                              glu_node != nullptr  ? glu_node :
                                                     first;
    if (rows_tensor->data == nullptr || ids_tensor->data == nullptr || final_dst->data == nullptr) {
        error = "a tensor of the experts has no memory";
        return false;
    }

    std::vector<float> shared_gates;
    if (shexp.matched && shexp.gate_inp_weights != nullptr) {
        shared_gates.resize(tokens);
        const uint32_t     inputs = uint32_t(shexp.input_rows->ne[0]);
        std::vector<float> gate_w_arr;
        const float *      gate_w = nullptr;
        if (shexp.gate_inp_weights->type == GGML_TYPE_F32) {
            gate_w = static_cast<const float *>(shexp.gate_inp_weights->data);
        } else {
            gate_w_arr.resize(inputs);
            ggml_get_type_traits(shexp.gate_inp_weights->type)
                ->to_float(shexp.gate_inp_weights->data, gate_w_arr.data(), inputs);
            gate_w = gate_w_arr.data();
        }
        const float * in_ptr = static_cast<const float *>(shexp.input_rows->data);
        auto          tok_fn = [&](uint32_t in_tok) {
            const float logit    = ggml_xdna_dot_row(in_ptr + size_t(in_tok) * inputs, gate_w, inputs);
            shared_gates[in_tok] = 1.0f / (1.0f + std::exp(-logit));
        };
        if (tokens >= 16) {
            shared.runner.get_workers().for_each(tokens, tok_fn);
        } else {
            for (uint32_t t = 0; t < tokens; t++) {
                tok_fn(t);
            }
        }
    }

    const uint32_t valid_rows = uint32_t(routing.pairs.size());
    const uint32_t out_width  = uint32_t(final_dst->ne[0]);
    float *        out_base   = static_cast<float *>(final_dst->data);
    const float *  init_src =
        shexp.matched && shexp.residual != nullptr ? static_cast<const float *>(shexp.residual->data) : nullptr;
    std::vector<xdna_moe_row_out> rows_out(valid_rows);
    std::vector<bool>             token_seen(tokens, init_src != nullptr);
    if (tail.matched) {
        for (uint32_t r = 0; r < valid_rows; r++) {
            const uint32_t pair  = routing.pairs[r];
            const uint32_t tok   = pair / used;
            const uint32_t slot  = pair % used;
            float          scale = *reinterpret_cast<const float *>(static_cast<const char *>(tail.weights->data) +
                                                                    size_t(slot) * tail.weights->nb[1] +
                                                                    size_t(tok) * tail.weights->nb[2]);
            if (tail.scale_s != nullptr) {
                scale *= *reinterpret_cast<const float *>(static_cast<const char *>(tail.scale_s->data) +
                                                          size_t(slot) * tail.scale_s->nb[1] +
                                                          size_t(tok) * tail.scale_s->nb[2]);
            }
            rows_out[r]     = { out_base + size_t(tok) * out_width, scale, token_seen[tok] };
            token_seen[tok] = true;
        }
    } else {
        for (uint32_t r = 0; r < valid_rows; r++) {
            rows_out[r] = { out_base + size_t(routing.pairs[r]) * out_width, 1.0f, false };
        }
    }

    const bool shared_input_rows = rows_tensor->ne[1] == 1 && rows_tensor->nb[2] % sizeof(float) == 0 &&
                                   (!shexp.matched || (shexp.input_rows->data == rows_tensor->data &&
                                                       shexp.input_rows->nb[1] == rows_tensor->nb[2]));
    std::vector<uint32_t>      token_indices;
    std::vector<const float *> distinct_ptrs;
    if (shared_input_rows) {
        token_indices.resize(valid_rows);
        for (uint32_t r = 0; r < valid_rows; r++) {
            token_indices[r] = routing.pairs[r] / used;
        }
    } else {
        distinct_ptrs.resize(valid_rows);
        for (uint32_t r = 0; r < valid_rows; r++) {
            const uint32_t pair = routing.pairs[r];
            const uint32_t tok  = pair / used;
            const uint32_t slot = pair % used;
            distinct_ptrs[r] =
                reinterpret_cast<const float *>(static_cast<const char *>(rows_tensor->data) +
                                                size_t(slot) * rows_tensor->nb[1] + size_t(tok) * rows_tensor->nb[2]);
        }
    }

    if (shexp.matched) {
        for (uint32_t sub = 0; sub < shexp.virtual_count; sub++) {
            const uint32_t expert_id = base_experts + sub;
            for (uint32_t tok_first = 0; tok_first < tokens; tok_first += max_rows_chunk) {
                const uint32_t take = std::min(max_rows_chunk, tokens - tok_first);
                routing.chunks.push_back({ expert_id, take });
                for (uint32_t m = 0; m < take; m++) {
                    const uint32_t tok   = tok_first + m;
                    const float    scale = !shared_gates.empty() ? shared_gates[tok] : 1.0f;
                    rows_out.push_back({ out_base + size_t(tok) * out_width, scale, token_seen[tok] });
                    token_seen[tok] = true;
                    if (shared_input_rows) {
                        token_indices.push_back(tok);
                    } else {
                        distinct_ptrs.push_back(reinterpret_cast<const float *>(
                            static_cast<const char *>(shexp.input_rows->data) + size_t(tok) * shexp.input_rows->nb[1]));
                    }
                }
            }
        }
    }

    xdna_gemm_times times;
    uint64_t        commands_sent     = 0;
    const uint32_t  total_chunks      = uint32_t(routing.chunks.size());
    uint32_t        row_offset        = 0;
    bool            prepared_dst      = false;
    auto            prepare_unseen_fn = [&]() {
        if (prepared_dst) {
            return;
        }
        prepared_dst = true;
        if (tail.matched) {
            if (init_src == nullptr) {
                for (uint32_t t = 0; t < tokens; t++) {
                    if (!token_seen[t]) {
                        std::memset(out_base + size_t(t) * out_width, 0, size_t(out_width) * sizeof(float));
                    }
                }
            }
        } else {
            for (uint32_t pair : routing.skipped) {
                std::memset(out_base + size_t(pair) * out_width, 0, size_t(out_width) * sizeof(float));
            }
        }
    };
    if (total_chunks == 0) {
        prepare_unseen_fn();
        if (init_src != nullptr && init_src != out_base) {
            std::memcpy(out_base, init_src, size_t(tokens) * out_width * sizeof(float));
        }
    }
    for (uint32_t chunk_first = 0; chunk_first < total_chunks; chunk_first += max_chunks) {
        const uint32_t chunk_count = std::min(max_chunks, total_chunks - chunk_first);
        uint32_t       sub_rows    = 0;
        for (uint32_t c = 0; c < chunk_count; c++) {
            sub_rows += routing.chunks[chunk_first + c].rows;
        }
        const float *         shared_ptr = shared_input_rows ? static_cast<const float *>(rows_tensor->data) : nullptr;
        const size_t          shared_str = shared_input_rows ? rows_tensor->nb[2] / sizeof(float) : 0;
        const uint32_t *      sub_idx    = shared_input_rows ? token_indices.data() + row_offset : nullptr;
        const float * const * sub_row_ptrs  = shared_input_rows ? nullptr : distinct_ptrs.data() + row_offset;
        const float *         pass_init_src = chunk_first == 0 ? init_src : nullptr;
        float *               pass_init_dst = chunk_first == 0 && init_src != nullptr ? out_base : nullptr;
        const uint32_t        pass_init_r   = chunk_first == 0 && init_src != nullptr ? tokens : 0;
        if (down_weights != nullptr) {
            xdna_moe_command kept;
            if (!shared.runner.run_moe(*main_weights, routing.chunks.data() + chunk_first, chunk_count, shared_ptr,
                                       shared_str, tokens, sub_idx, sub_row_ptrs, nullptr, times, error, &kept)) {
                return false;
            }
            prepare_unseen_fn();
            if (!shared.runner.run_moe_from_kept(kept, *down_weights, nullptr, rows_out.data() + row_offset, times,
                                                 error, nullptr, 0, pass_init_src, pass_init_dst, pass_init_r,
                                                 out_width)) {
                return false;
            }
            commands_sent += 2;
        } else {
            if (!shared.runner.run_moe(*main_weights, routing.chunks.data() + chunk_first, chunk_count, shared_ptr,
                                       shared_str, tokens, sub_idx, sub_row_ptrs, rows_out.data() + row_offset, times,
                                       error)) {
                return false;
            }
            prepare_unseen_fn();
            commands_sent += 1;
        }
        row_offset += sub_rows;
    }

    backend.totals.moe_ops += down_node != nullptr ? 3 : (glu_node != nullptr ? 2 : 1);
    backend.totals.moe_commands += commands_sent;
    if (glu_node != nullptr) {
        backend.totals.moe_fused_glu++;
    }
    if (tail.matched) {
        backend.totals.moe_tail_fused++;
    }
    if (shexp.matched) {
        backend.totals.moe_fused_shexp++;
        backend.totals.n_operations += 3 + (shexp.gate_inp_weights != nullptr ? 1 : 0);
        backend.totals.rows += uint64_t(tokens) * (3 + (shexp.gate_inp_weights != nullptr ? 1 : 0));
    }
    backend.totals.moe_npu_ms += times.npu_ms;
    backend.totals.moe_pack_ms += times.pack_ms;
    backend.totals.moe_unpack_ms += times.unpack_ms;
    backend.totals.moe_plan_ms += times.plan_ms;
    const double elapsed = ggml_xdna_now_ms() - total_start;
    backend.totals.moe_ms += elapsed;
    backend.totals.total_ms += elapsed;

    last_index = shexp.matched        ? shexp.last_index :
                 tail.matched         ? tail.last_index :
                 down_node != nullptr ? down_index :
                 glu_node != nullptr  ? glu_index :
                                        index;
    return true;
}

// Run a dense feed-forward block ({gate, up} + SwiGLU + down [+ residual ADD]) of 1..8 rows as 1 expert on xdna2-moe to avoid overlay switches on hybrid MoE models.
bool ggml_xdna_run_dense_moe_ffn(xdna_backend &             backend,
                                 const struct ggml_cgraph * graph,
                                 ggml_tensor * const *      pair,
                                 const ggml_tensor *        glu,
                                 int                        down_index,
                                 const ggml_tensor *        down,
                                 int &                      last_index,
                                 bool &                     done,
                                 std::string &              error) {
    done                       = false;
    xdna_shared &       shared = ggml_xdna_shared();
    const ggml_tensor * rows   = pair[0]->src[1];
    const uint32_t      inputs = uint32_t(pair[0]->src[0]->ne[0]);
    const uint64_t      count  = uint64_t(ggml_nrows(rows));
    if (down == nullptr || shared.settings.no_moe_dense || shared.settings.no_fuse || shared.settings.emulate ||
        shared.settings.moe_gemv || !ggml_xdna_by_rows(shared, count, inputs) ||
        !ggml_xdna_moe_active_for_rows(shared, count) || !ggml_is_contiguous(rows) || !ggml_is_contiguous(down) ||
        rows->data == nullptr || down->data == nullptr) {
        return true;
    }
    const ggml_tensor * gate_w = glu->src[0]->src[0];
    const ggml_tensor * up_w   = glu->src[1]->src[0];
    const ggml_tensor * down_w = down->src[0];
    if (gate_w->ne[1] != up_w->ne[1] || down_w->ne[0] != gate_w->ne[1] ||
        !ggml_xdna_moe_dense_fits(shared, gate_w, uint32_t(count), true) ||
        !ggml_xdna_moe_dense_fits(shared, down_w, uint32_t(count), false)) {
        return true;
    }
    int           last    = down_index;
    float *       out_dst = static_cast<float *>(down->data);
    const float * also    = nullptr;
    const int     add_at  = ggml_xdna_next_node(graph, down_index);
    if (ggml_xdna_use_count(graph, down) == 1 && (down->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        add_at < graph->n_nodes) {
        ggml_tensor * add = graph->nodes[add_at];
        if (add->op == GGML_OP_ADD && ggml_xdna_add_taken(shared, add) && add->data != nullptr &&
            (add->src[0] == down || add->src[1] == down)) {
            const ggml_tensor * other = add->src[0] == down ? add->src[1] : add->src[0];
            if (other != nullptr && other->data != nullptr && ggml_is_contiguous(other) &&
                ggml_are_same_shape(other, add)) {
                out_dst = static_cast<float *>(add->data);
                also    = static_cast<const float *>(other->data);
                last    = add_at;
            }
        }
    }

    const double          start = ggml_xdna_now_ms();
    const float *         a     = static_cast<const float *>(rows->data);
    xdna_row_norm         norm;
    const xdna_row_norm * by_row = nullptr;
    if (backend.normed.active && rows == backend.normed.rows) {
        norm.scales  = backend.scales_arr.data();
        norm.weights = backend.normed.weights;
        a            = backend.normed.x;
        by_row       = &norm;
    }

    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
    xdna_moe_weights * pair_w = ggml_xdna_ensure_moe_dense_pair(shared, backend, gate_w, up_w, error);
    if (pair_w == nullptr) {
        return false;
    }
    xdna_moe_weights * down_moe_w = ggml_xdna_ensure_moe_dense_group(shared, backend, { down_w }, error);
    if (down_moe_w == nullptr) {
        return false;
    }

    const xdna_moe_chunk  chunk = { 0, uint32_t(count) };
    std::vector<uint32_t> idx(count);
    for (uint64_t r = 0; r < count; r++) {
        idx[r] = uint32_t(r);
    }
    const uint32_t   outputs = uint32_t(down_w->ne[1]);
    xdna_gemm_target target;
    target.data   = out_dst;
    target.stride = outputs;
    target.first  = 0;
    target.count  = outputs;
    target.also   = also;

    xdna_gemm_times  times;
    xdna_moe_command kept;
    if (!shared.runner.run_moe(*pair_w, &chunk, 1, a, inputs, uint32_t(count), idx.data(), nullptr, nullptr, times,
                               error, &kept, by_row) ||
        !shared.runner.run_moe_from_kept(kept, *down_moe_w, nullptr, nullptr, times, error, &target, 1)) {
        return false;
    }
    backend.totals.n_operations += 3;
    backend.totals.rows += count * 3;
    backend.totals.commands += 2;
    backend.totals.commands_rows += 2;
    backend.totals.moe_dense_cmds += 2;
    backend.totals.moe_dense_npu_ms += times.npu_ms;
    backend.totals.glus_fused++;
    if (also != nullptr) {
        backend.totals.adds_fused++;
    }
    backend.totals.npu_ms += times.npu_ms;
    backend.totals.npu_rows_ms += times.npu_ms;
    backend.totals.pack_ms += times.pack_ms;
    backend.totals.unpack_ms += times.unpack_ms;
    backend.totals.flush_ms += times.flush_ms;
    backend.totals.plan_ms += times.plan_ms;
    backend.totals.total_ms += ggml_xdna_now_ms() - start;
    last_index = last;
    done       = true;
    return true;
}

// under GGML_XDNA_FULL=1/2, claim all remaining graph operations so the entire prompt and generation
// graphs execute as a single XDNA subgraph (splits = 1, 0 scheduler copies).
bool ggml_xdna_full_op_taken(const xdna_shared & shared, const ggml_tensor * node) {
    if (shared.settings.full <= 0 || shared.settings.emulate || node == nullptr) {
        return false;
    }
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    const ggml_tensor * c = node->src[2];
    switch (node->op) {
        case GGML_OP_GET_ROWS:
            {
                if (a == nullptr || b == nullptr || a->type < 0 || a->type >= GGML_TYPE_COUNT ||
                    node->type != GGML_TYPE_F32 || node->nb[0] != sizeof(float) || a->ne[3] != 1 ||
                    b->type != GGML_TYPE_I32 || b->ne[3] != 1 || a->ne[2] != b->ne[1] || node->ne[0] != a->ne[0] ||
                    node->ne[1] != b->ne[0] || node->ne[2] != b->ne[1] || node->ne[3] != b->ne[2]) {
                    return false;
                }
                if (a->type == GGML_TYPE_F32) {
                    return a->nb[0] == sizeof(float);
                }
                if (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16) {
                    return a->nb[0] == sizeof(uint16_t);
                }
                const struct ggml_type_traits * traits = ggml_get_type_traits(a->type);
                return traits != nullptr && traits->to_float != nullptr && traits->blck_size > 0 &&
                       a->ne[0] % traits->blck_size == 0 && a->nb[0] == traits->type_size;
            }
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            return a != nullptr && (a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16) && node->type == a->type &&
                   ggml_is_contiguous(node) && ggml_nelements(a) == ggml_nelements(node);
        case GGML_OP_ROPE:
            {
                if (a == nullptr || b == nullptr || (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_F16) ||
                    b->type != GGML_TYPE_I32 || !ggml_is_contiguous(b) ||
                    (c != nullptr && (c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c))) || node->type != a->type ||
                    a->nb[0] != ggml_type_size(a->type) || node->nb[0] != a->nb[0] || !ggml_are_same_shape(a, node)) {
                    return false;
                }
                const int32_t * params = reinterpret_cast<const int32_t *>(node->op_params);
                const int32_t   n_dims = params[1];
                const int32_t   mode   = params[2];
                if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_MROPE &&
                    mode != GGML_ROPE_TYPE_IMROPE && mode != GGML_ROPE_TYPE_VISION) {
                    return false;
                }
                const int64_t req_pos = (mode & GGML_ROPE_TYPE_MROPE) != 0 ? a->ne[2] * 4 : a->ne[2];
                const int64_t rot_n = mode == GGML_ROPE_TYPE_VISION ? a->ne[0] : int64_t(std::max<int32_t>(0, n_dims));
                return ggml_nelements(b) >= req_pos && (c == nullptr || ggml_nelements(c) >= rot_n / 2);
            }
        case GGML_OP_SET_ROWS:
            return a != nullptr && b != nullptr && (a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16) &&
                   (b->type == GGML_TYPE_I64 || b->type == GGML_TYPE_I32) &&
                   (node->type == GGML_TYPE_F16 || node->type == GGML_TYPE_F32) &&
                   a->nb[0] == ggml_type_size(a->type) && node->nb[0] == ggml_type_size(node->type) &&
                   node->ne[0] == a->ne[0] && node->ne[2] == a->ne[2] && node->ne[3] == a->ne[3] &&
                   b->ne[0] >= a->ne[1] && b->ne[1] > 0 && b->ne[2] > 0 && b->ne[3] == 1 && a->ne[2] % b->ne[1] == 0 &&
                   a->ne[3] % b->ne[2] == 0;
        case GGML_OP_RMS_NORM:
            return a != nullptr && a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                   a->nb[0] == sizeof(float) && ggml_is_contiguous(node) && ggml_are_same_shape(a, node);
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return a != nullptr && b != nullptr && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                   node->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float) &&
                   ggml_is_contiguous(node) && ggml_are_same_shape(a, node) && b->ne[0] > 0 && b->ne[1] > 0 &&
                   b->ne[2] > 0 && b->ne[3] > 0 && node->ne[0] % b->ne[0] == 0 && node->ne[1] % b->ne[1] == 0 &&
                   node->ne[2] % b->ne[2] == 0 && node->ne[3] % b->ne[3] == 0;
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
            return a != nullptr && a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                   a->nb[0] == sizeof(float) && ggml_is_contiguous(node) && ggml_are_same_shape(a, node);
        case GGML_OP_UNARY:
            {
                if (a == nullptr || a->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
                    a->nb[0] != sizeof(float) || !ggml_is_contiguous(node) || !ggml_are_same_shape(a, node)) {
                    return false;
                }
                switch (ggml_get_unary_op(node)) {
                    case GGML_UNARY_OP_SILU:
                    case GGML_UNARY_OP_SIGMOID:
                    case GGML_UNARY_OP_SOFTPLUS:
                    case GGML_UNARY_OP_ABS:
                    case GGML_UNARY_OP_CEIL:
                    case GGML_UNARY_OP_EXP:
                    case GGML_UNARY_OP_TANH:
                    case GGML_UNARY_OP_RELU:
                    case GGML_UNARY_OP_GELU:
                    case GGML_UNARY_OP_GELU_ERF:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_SUM_ROWS:
            return a != nullptr && a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                   a->nb[0] == sizeof(float) && node->ne[0] == 1 && node->ne[1] == a->ne[1] &&
                   node->ne[2] == a->ne[2] && node->ne[3] == a->ne[3] && ggml_is_contiguous(node);
        case GGML_OP_SOFT_MAX:
            return a != nullptr && a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                   a->nb[0] == sizeof(float) && ggml_is_contiguous(node) && ggml_are_same_shape(a, node) &&
                   (b == nullptr ||
                    ((b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_F32) && b->nb[0] == ggml_type_size(b->type) &&
                     b->ne[0] >= a->ne[0] && b->ne[1] >= a->ne[1] && b->ne[2] > 0 && b->ne[3] > 0)) &&
                   (c == nullptr ||
                    (c->type == GGML_TYPE_F32 && ggml_is_contiguous(c) && ggml_nelements(c) >= a->ne[2]));
        case GGML_OP_ARGSORT:
            return a != nullptr && a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_I32 &&
                   a->nb[0] == sizeof(float) && node->nb[0] == sizeof(int32_t) && ggml_are_same_shape(a, node);
        case GGML_OP_CPY:
            return a != nullptr && b != nullptr && ggml_nelements(a) == ggml_nelements(node) &&
                   (((a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32) ||
                     (a->type == GGML_TYPE_F16 && node->type == GGML_TYPE_F16)) ||
                    ((a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16) &&
                     (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16) && ggml_is_contiguous(a) &&
                     ggml_is_contiguous(node)));
        case GGML_OP_SSM_CONV:
            return a != nullptr && b != nullptr && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                   node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 && ggml_is_contiguous(node) &&
                   a->ne[0] == node->ne[1] + b->ne[0] - 1 && a->ne[1] == node->ne[0] && b->ne[1] == node->ne[0];
        case GGML_OP_GATED_DELTA_NET:
            {
                const ggml_tensor * g     = node->src[3];
                const ggml_tensor * beta  = node->src[4];
                const ggml_tensor * state = node->src[5];
                if (a == nullptr || b == nullptr || c == nullptr || g == nullptr || beta == nullptr ||
                    state == nullptr || node->src[6] != nullptr || node->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(node)) {
                    return false;
                }
                for (const ggml_tensor * t : { a, b, c, g, beta, state }) {
                    if (t->type != GGML_TYPE_F32) {
                        return false;
                    }
                }
                return a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float) && c->nb[0] == sizeof(float) &&
                       ggml_is_contiguous(g) && ggml_is_contiguous(beta) && ggml_is_contiguous(state) &&
                       g->ne[0] == 1 && beta->ne[0] == 1 && c->ne[0] == a->ne[0] && b->ne[0] == a->ne[0] &&
                       a->ne[1] > 0 && b->ne[1] == a->ne[1] && c->ne[1] % a->ne[1] == 0 &&
                       ggml_get_op_params_i32(node, 0) == 1;
            }
        case GGML_OP_FLASH_ATTN_EXT:
            {
                if (shared.settings.full >= 2 && ggml_xdna_attn_taken(shared, node)) {
                    return true;
                }
                const ggml_tensor * mask  = node->src[3];
                const ggml_tensor * sinks = node->src[4];
                if (a == nullptr || b == nullptr || c == nullptr || node->src[5] != nullptr ||
                    node->src[6] != nullptr || node->src[7] != nullptr || ggml_get_op_params_i32(node, 4) != 0 ||
                    a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F16 || c->type != GGML_TYPE_F16 ||
                    node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
                    return false;
                }
                float scale    = 0.0f;
                float max_bias = 0.0f;
                float soft_cap = 0.0f;
                std::memcpy(&scale, reinterpret_cast<const float *>(node->op_params) + 0, sizeof(float));
                std::memcpy(&max_bias, reinterpret_cast<const float *>(node->op_params) + 1, sizeof(float));
                std::memcpy(&soft_cap, reinterpret_cast<const float *>(node->op_params) + 2, sizeof(float));
                if (!std::isfinite(scale) || max_bias != 0.0f || soft_cap != 0.0f) {
                    return false;
                }
                return a->ne[0] == b->ne[0] && c->ne[1] == b->ne[1] && c->ne[2] == b->ne[2] && b->ne[2] > 0 &&
                       a->ne[2] % b->ne[2] == 0 && a->ne[3] == 1 && b->ne[3] == 1 && c->ne[3] == 1 &&
                       a->nb[0] == sizeof(float) && b->nb[0] == sizeof(uint16_t) && c->nb[0] == sizeof(uint16_t) &&
                       (mask == nullptr || (mask->type == GGML_TYPE_F16 && mask->nb[0] == sizeof(uint16_t) &&
                                            mask->ne[0] >= b->ne[1] && mask->ne[1] >= a->ne[1])) &&
                       (sinks == nullptr || (sinks->type == GGML_TYPE_F32 && sinks->nb[0] == sizeof(float) &&
                                             ggml_nelements(sinks) >= a->ne[2]));
            }
        default:
            return false;
    }
}

void ggml_xdna_full_rope_yarn(float       theta_extrap,
                              float       freq_scale,
                              const float corr_dims[2],
                              int64_t     i0,
                              float       ext_factor,
                              float       in_mscale,
                              float &     cos,
                              float &     sin) {
    const float theta_interp = freq_scale * theta_extrap;
    float       theta        = theta_interp;
    float       mscale       = in_mscale;
    if (ext_factor != 0.0f) {
        const float y        = (float(i0 / 2) - corr_dims[0]) / std::max(0.001f, corr_dims[1] - corr_dims[0]);
        const float ramp_mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
        theta                = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos = cosf(theta) * mscale;
    sin = sinf(theta) * mscale;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
const bool XDNA_HAS_FULL_AVX2_FMA = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");

__attribute__((target("avx2,fma"))) float ggml_xdna_hsum256_avx2(__m256 vec) {
    const __m128 lo = _mm256_castps256_ps128(vec);
    const __m128 hi = _mm256_extractf128_ps(vec, 1);
    __m128       s4 = _mm_add_ps(lo, hi);
    s4              = _mm_hadd_ps(s4, s4);
    s4              = _mm_hadd_ps(s4, s4);
    return _mm_cvtss_f32(s4);
}

__attribute__((target("avx2,fma"))) void ggml_xdna_gdn_head128_avx2(float *       head,
                                                                    const float * qh,
                                                                    const float * kh,
                                                                    const float * vh,
                                                                    float         decay,
                                                                    float         beta,
                                                                    float         scale,
                                                                    float *       out) {
    const __m256 dec = _mm256_set1_ps(decay);
    for (int64_t j = 0; j < 128; j += 2) {
        float * row_a  = head + j * 128;
        float * row_b  = row_a + 128;
        __m256  dot_a0 = _mm256_setzero_ps();
        __m256  dot_a1 = _mm256_setzero_ps();
        __m256  dot_b0 = _mm256_setzero_ps();
        __m256  dot_b1 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 16) {
            const __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(row_a + i), dec);
            const __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(row_a + i + 8), dec);
            const __m256 b0 = _mm256_mul_ps(_mm256_loadu_ps(row_b + i), dec);
            const __m256 b1 = _mm256_mul_ps(_mm256_loadu_ps(row_b + i + 8), dec);
            const __m256 k0 = _mm256_loadu_ps(kh + i);
            const __m256 k1 = _mm256_loadu_ps(kh + i + 8);
            _mm256_storeu_ps(row_a + i, a0);
            _mm256_storeu_ps(row_a + i + 8, a1);
            _mm256_storeu_ps(row_b + i, b0);
            _mm256_storeu_ps(row_b + i + 8, b1);
            dot_a0 = _mm256_fmadd_ps(a0, k0, dot_a0);
            dot_a1 = _mm256_fmadd_ps(a1, k1, dot_a1);
            dot_b0 = _mm256_fmadd_ps(b0, k0, dot_b0);
            dot_b1 = _mm256_fmadd_ps(b1, k1, dot_b1);
        }
        const float  delta_a = (vh[j] - ggml_xdna_hsum256_avx2(_mm256_add_ps(dot_a0, dot_a1))) * beta;
        const float  delta_b = (vh[j + 1] - ggml_xdna_hsum256_avx2(_mm256_add_ps(dot_b0, dot_b1))) * beta;
        const __m256 da      = _mm256_set1_ps(delta_a);
        const __m256 db      = _mm256_set1_ps(delta_b);
        __m256       out_a0  = _mm256_setzero_ps();
        __m256       out_a1  = _mm256_setzero_ps();
        __m256       out_b0  = _mm256_setzero_ps();
        __m256       out_b1  = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 16) {
            const __m256 k0 = _mm256_loadu_ps(kh + i);
            const __m256 k1 = _mm256_loadu_ps(kh + i + 8);
            const __m256 q0 = _mm256_loadu_ps(qh + i);
            const __m256 q1 = _mm256_loadu_ps(qh + i + 8);
            const __m256 a0 = _mm256_fmadd_ps(k0, da, _mm256_loadu_ps(row_a + i));
            const __m256 a1 = _mm256_fmadd_ps(k1, da, _mm256_loadu_ps(row_a + i + 8));
            const __m256 b0 = _mm256_fmadd_ps(k0, db, _mm256_loadu_ps(row_b + i));
            const __m256 b1 = _mm256_fmadd_ps(k1, db, _mm256_loadu_ps(row_b + i + 8));
            _mm256_storeu_ps(row_a + i, a0);
            _mm256_storeu_ps(row_a + i + 8, a1);
            _mm256_storeu_ps(row_b + i, b0);
            _mm256_storeu_ps(row_b + i + 8, b1);
            out_a0 = _mm256_fmadd_ps(a0, q0, out_a0);
            out_a1 = _mm256_fmadd_ps(a1, q1, out_a1);
            out_b0 = _mm256_fmadd_ps(b0, q0, out_b0);
            out_b1 = _mm256_fmadd_ps(b1, q1, out_b1);
        }
        out[j]     = ggml_xdna_hsum256_avx2(_mm256_add_ps(out_a0, out_a1)) * scale;
        out[j + 1] = ggml_xdna_hsum256_avx2(_mm256_add_ps(out_b0, out_b1)) * scale;
    }
}

__attribute__((target("avx2,fma"))) void ggml_xdna_scale_row_avx2(const float * src,
                                                                  float *       dst,
                                                                  float         scale,
                                                                  int64_t       count) {
    const __m256 sc = _mm256_set1_ps(scale);
    int64_t      k  = 0;
    for (; k + 8 <= count; k += 8) {
        _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_loadu_ps(src + k), sc));
    }
    for (; k < count; k++) {
        dst[k] = src[k] * scale;
    }
}

__attribute__((target("avx2,f16c"))) void ggml_xdna_cvt_f32_to_f16_row_avx2(const float * src,
                                                                            ggml_fp16_t * dst,
                                                                            int64_t       count) {
    int64_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const __m256  vec = _mm256_loadu_ps(src + k);
        const __m128i ph  = _mm256_cvtps_ph(vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + k), ph);
    }
    for (; k < count; k++) {
        dst[k] = ggml_fp32_to_fp16(src[k]);
    }
}

__attribute__((target("avx2,f16c"))) float ggml_xdna_dot_f32_f16_avx2(const float *       q,
                                                                      const ggml_fp16_t * k,
                                                                      int64_t             count) {
    __m256 sum_vec = _mm256_setzero_ps();
    for (int64_t d = 0; d < count; d += 8) {
        const __m128i half = _mm_loadu_si128(reinterpret_cast<const __m128i *>(k + d));
        const __m256  kf   = _mm256_cvtph_ps(half);
        const __m256  qf   = _mm256_loadu_ps(q + d);
        sum_vec            = _mm256_add_ps(sum_vec, _mm256_mul_ps(qf, kf));
    }
    const __m128 lo = _mm256_castps256_ps128(sum_vec);
    const __m128 hi = _mm256_extractf128_ps(sum_vec, 1);
    __m128       s4 = _mm_add_ps(lo, hi);
    s4              = _mm_hadd_ps(s4, s4);
    s4              = _mm_hadd_ps(s4, s4);
    return _mm_cvtss_f32(s4);
}

__attribute__((target("avx2,f16c"))) void ggml_xdna_mad_f16_avx2(float               weight,
                                                                 const ggml_fp16_t * v,
                                                                 float *             acc,
                                                                 int64_t             count) {
    const __m256 w_vec = _mm256_set1_ps(weight);
    for (int64_t d = 0; d < count; d += 8) {
        const __m128i half = _mm_loadu_si128(reinterpret_cast<const __m128i *>(v + d));
        const __m256  vf   = _mm256_cvtph_ps(half);
        const __m256  cur  = _mm256_loadu_ps(acc + d);
        _mm256_storeu_ps(acc + d, _mm256_add_ps(cur, _mm256_mul_ps(w_vec, vf)));
    }
}
#endif

bool ggml_xdna_full_op_on_host(xdna_backend & backend, ggml_tensor * node, std::string & error) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node->src[i] != nullptr && node->src[i]->data == nullptr) {
            error = "a tensor of a full-subgraph operation has no memory";
            return false;
        }
    }
    if (node->data == nullptr) {
        error = "the output tensor of a full-subgraph operation has no memory";
        return false;
    }
    const double        start  = ggml_xdna_now_ms();
    xdna_shared &       shared = ggml_xdna_shared();
    const ggml_tensor * cur_a  = node->src[0];
    const ggml_tensor * cur_b  = node->src[1];
    const ggml_tensor * cur_c  = node->src[2];
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.clean_states.clear();
    }
    auto parallel_fn = [&](uint32_t items, auto && work_fn) {
        if (items <= 1 || backend.threads <= 1) {
            for (uint32_t t = 0; t < items; t++) {
                work_fn(t);
            }
            return;
        }
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.runner.set_threads(uint32_t(std::max(1, backend.threads)));
        shared.runner.get_workers().for_each(items, work_fn);
    };

    switch (node->op) {
        case GGML_OP_GET_ROWS:
            {
                const int64_t nc   = cur_a->ne[0];
                const int64_t ne10 = cur_b->ne[0];
                const int64_t ne11 = cur_b->ne[1];
                const int64_t ne12 = cur_b->ne[2];
                const int64_t rows = ne10 * ne11 * ne12;
                for (int64_t r = 0; r < rows; r++) {
                    const int64_t i12 = r / (ne11 * ne10);
                    const int64_t i11 = (r - i12 * ne11 * ne10) / ne10;
                    const int64_t i10 = r - i12 * ne11 * ne10 - i11 * ne10;
                    const int32_t id =
                        *reinterpret_cast<const int32_t *>(static_cast<const char *>(cur_b->data) + i10 * cur_b->nb[0] +
                                                           i11 * cur_b->nb[1] + i12 * cur_b->nb[2]);
                    if (id < 0 || id >= cur_a->ne[1]) {
                        error = "GET_ROWS index out of bounds";
                        return false;
                    }
                }
                const uint32_t tasks =
                    rows * nc >= 65536 ? uint32_t(std::min<int64_t>(rows, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t r0 = rows * task / tasks;
                    const int64_t r1 = rows * (task + 1) / tasks;
                    for (int64_t r = r0; r < r1; r++) {
                        const int64_t i12 = r / (ne11 * ne10);
                        const int64_t i11 = (r - i12 * ne11 * ne10) / ne10;
                        const int64_t i10 = r - i12 * ne11 * ne10 - i11 * ne10;
                        const int32_t id  = *reinterpret_cast<const int32_t *>(static_cast<const char *>(cur_b->data) +
                                                                               i10 * cur_b->nb[0] + i11 * cur_b->nb[1] +
                                                                               i12 * cur_b->nb[2]);
                        const char *  src = static_cast<const char *>(cur_a->data) + size_t(id) * cur_a->nb[1] +
                                           size_t(i11) * cur_a->nb[2] + size_t(i12) * cur_a->nb[3];
                        float * dst =
                            reinterpret_cast<float *>(static_cast<char *>(node->data) + size_t(i10) * node->nb[1] +
                                                      size_t(i11) * node->nb[2] + size_t(i12) * node->nb[3]);
                        if (cur_a->type == GGML_TYPE_F16) {
                            const ggml_fp16_t * cur_h = reinterpret_cast<const ggml_fp16_t *>(src);
                            for (int64_t k = 0; k < nc; k++) {
                                dst[k] = ggml_fp16_to_fp32(cur_h[k]);
                            }
                        } else {
                            ggml_xdna_dequantize_weight_row(cur_a->type, src, dst, uint32_t(nc));
                        }
                    }
                });
                break;
            }
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_CPY:
            {
                if (cur_a->type != node->type) {
                    const int64_t cur_n = ggml_nelements(node);
                    if (cur_a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F16) {
                        const float * f     = static_cast<const float *>(cur_a->data);
                        ggml_fp16_t * cur_h = static_cast<ggml_fp16_t *>(node->data);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (XDNA_HAS_DEQUANT_AVX2_F16C) {
                            ggml_xdna_cvt_f32_to_f16_row_avx2(f, cur_h, cur_n);
                            break;
                        }
#endif
                        for (int64_t k = 0; k < cur_n; k++) {
                            cur_h[k] = ggml_fp32_to_fp16(f[k]);
                        }
                    } else if (cur_a->type == GGML_TYPE_F16 && node->type == GGML_TYPE_F32) {
                        const ggml_fp16_t * cur_h = static_cast<const ggml_fp16_t *>(cur_a->data);
                        float *             f     = static_cast<float *>(node->data);
                        for (int64_t k = 0; k < cur_n; k++) {
                            f[k] = ggml_fp16_to_fp32(cur_h[k]);
                        }
                    } else if (cur_a->type == GGML_TYPE_BF16 && node->type == GGML_TYPE_F32) {
                        ggml_xdna_dequantize_weight_row(GGML_TYPE_BF16, static_cast<const char *>(cur_a->data),
                                                        static_cast<float *>(node->data), uint32_t(cur_n));
                    } else {
                        const uint16_t * bf    = static_cast<const uint16_t *>(cur_a->data);
                        ggml_fp16_t *    cur_h = static_cast<ggml_fp16_t *>(node->data);
                        for (int64_t k = 0; k < cur_n; k++) {
                            const uint32_t bits = uint32_t(bf[k]) << 16;
                            float          val  = 0.0f;
                            std::memcpy(&val, &bits, sizeof(float));
                            cur_h[k] = ggml_fp32_to_fp16(val);
                        }
                    }
                    break;
                }
                const size_t elem_size = ggml_type_size(node->type);
                if (ggml_is_contiguous(cur_a) && ggml_is_contiguous(node)) {
                    if (cur_a->data != node->data) {
                        std::memcpy(node->data, cur_a->data, size_t(ggml_nelements(node)) * elem_size);
                    }
                    break;
                }
                if (cur_a->nb[0] == elem_size && ggml_is_contiguous(node) && cur_a->ne[0] == node->ne[0]) {
                    const int64_t  rows      = cur_a->ne[1] * cur_a->ne[2] * cur_a->ne[3];
                    const size_t   row_bytes = size_t(cur_a->ne[0]) * elem_size;
                    const uint32_t tasks     = rows * cur_a->ne[0] >= 65536 ?
                                                   uint32_t(std::min<int64_t>(rows, std::max(1, backend.threads))) :
                                                   1u;
                    parallel_fn(tasks, [&](uint32_t task) {
                        const int64_t r0 = rows * task / tasks;
                        const int64_t r1 = rows * (task + 1) / tasks;
                        for (int64_t r = r0; r < r1; r++) {
                            const int64_t i1 = r % cur_a->ne[1];
                            const int64_t i2 = (r / cur_a->ne[1]) % cur_a->ne[2];
                            const int64_t i3 = r / (cur_a->ne[1] * cur_a->ne[2]);
                            std::memcpy(static_cast<char *>(node->data) + size_t(r) * row_bytes,
                                        static_cast<const char *>(cur_a->data) + size_t(i1) * cur_a->nb[1] +
                                            size_t(i2) * cur_a->nb[2] + size_t(i3) * cur_a->nb[3],
                                        row_bytes);
                        }
                    });
                    break;
                }
                if (ggml_are_same_shape(cur_a, node)) {
                    for (int64_t i3 = 0; i3 < cur_a->ne[3]; i3++) {
                        for (int64_t i2 = 0; i2 < cur_a->ne[2]; i2++) {
                            for (int64_t i1 = 0; i1 < cur_a->ne[1]; i1++) {
                                const char * sr = static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                  i2 * cur_a->nb[2] + i3 * cur_a->nb[3];
                                char * dr = static_cast<char *>(node->data) + i1 * node->nb[1] + i2 * node->nb[2] +
                                            i3 * node->nb[3];
                                if (elem_size == sizeof(uint32_t)) {
                                    for (int64_t i0 = 0; i0 < cur_a->ne[0]; i0++) {
                                        *reinterpret_cast<uint32_t *>(dr + i0 * node->nb[0]) =
                                            *reinterpret_cast<const uint32_t *>(sr + i0 * cur_a->nb[0]);
                                    }
                                } else {
                                    for (int64_t i0 = 0; i0 < cur_a->ne[0]; i0++) {
                                        *reinterpret_cast<uint16_t *>(dr + i0 * node->nb[0]) =
                                            *reinterpret_cast<const uint16_t *>(sr + i0 * cur_a->nb[0]);
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                if (ggml_is_contiguous(node)) {
                    char * dp = static_cast<char *>(node->data);
                    if (elem_size == sizeof(uint32_t)) {
                        uint32_t * out32 = reinterpret_cast<uint32_t *>(dp);
                        for (int64_t i3 = 0; i3 < cur_a->ne[3]; i3++) {
                            for (int64_t i2 = 0; i2 < cur_a->ne[2]; i2++) {
                                for (int64_t i1 = 0; i1 < cur_a->ne[1]; i1++) {
                                    const char * sr = static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                      i2 * cur_a->nb[2] + i3 * cur_a->nb[3];
                                    for (int64_t i0 = 0; i0 < cur_a->ne[0]; i0++) {
                                        *out32++ = *reinterpret_cast<const uint32_t *>(sr + i0 * cur_a->nb[0]);
                                    }
                                }
                            }
                        }
                    } else {
                        uint16_t * out16 = reinterpret_cast<uint16_t *>(dp);
                        for (int64_t i3 = 0; i3 < cur_a->ne[3]; i3++) {
                            for (int64_t i2 = 0; i2 < cur_a->ne[2]; i2++) {
                                for (int64_t i1 = 0; i1 < cur_a->ne[1]; i1++) {
                                    const char * sr = static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                      i2 * cur_a->nb[2] + i3 * cur_a->nb[3];
                                    for (int64_t i0 = 0; i0 < cur_a->ne[0]; i0++) {
                                        *out16++ = *reinterpret_cast<const uint16_t *>(sr + i0 * cur_a->nb[0]);
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                const int64_t total = ggml_nelements(node);
                const char *  src0  = static_cast<const char *>(cur_a->data);
                char *        dst0  = static_cast<char *>(node->data);
                for (int64_t n = 0; n < total; n++) {
                    const int64_t a0 = n % cur_a->ne[0];
                    const int64_t a1 = (n / cur_a->ne[0]) % cur_a->ne[1];
                    const int64_t a2 = (n / (cur_a->ne[0] * cur_a->ne[1])) % cur_a->ne[2];
                    const int64_t a3 = n / (cur_a->ne[0] * cur_a->ne[1] * cur_a->ne[2]);
                    const int64_t d0 = n % node->ne[0];
                    const int64_t d1 = (n / node->ne[0]) % node->ne[1];
                    const int64_t d2 = (n / (node->ne[0] * node->ne[1])) % node->ne[2];
                    const int64_t d3 = n / (node->ne[0] * node->ne[1] * node->ne[2]);
                    std::memcpy(dst0 + d0 * node->nb[0] + d1 * node->nb[1] + d2 * node->nb[2] + d3 * node->nb[3],
                                src0 + a0 * cur_a->nb[0] + a1 * cur_a->nb[1] + a2 * cur_a->nb[2] + a3 * cur_a->nb[3],
                                elem_size);
                }
                break;
            }
        case GGML_OP_ROPE:
            {
                const int32_t * params      = reinterpret_cast<const int32_t *>(node->op_params);
                const int32_t   n_dims      = params[1];
                const int32_t   mode        = params[2];
                const int32_t   n_ctx_orig  = params[4];
                const bool      truncate    = ggml_rope_get_truncate(node);
                const int32_t   n_offs      = params[15];
                float           freq_base   = 0.0f;
                float           freq_scale  = 0.0f;
                float           ext_factor  = 0.0f;
                float           attn_factor = 0.0f;
                float           beta_fast   = 0.0f;
                float           beta_slow   = 0.0f;
                int             sections[4] = {};
                std::memcpy(&freq_base, params + 5, sizeof(float));
                std::memcpy(&freq_scale, params + 6, sizeof(float));
                std::memcpy(&ext_factor, params + 7, sizeof(float));
                std::memcpy(&attn_factor, params + 8, sizeof(float));
                std::memcpy(&beta_fast, params + 9, sizeof(float));
                std::memcpy(&beta_slow, params + 10, sizeof(float));
                std::memcpy(sections, params + 11, sizeof(sections));
                const int64_t ne0       = node->ne[0];
                const int64_t ne1       = node->ne[1];
                const int64_t ne2       = node->ne[2];
                const int64_t ne3       = node->ne[3];
                const bool    is_vision = mode == GGML_ROPE_TYPE_VISION;
                if (n_dims < 0 || n_dims % 2 != 0 || n_offs < 0 || n_offs % 2 != 0 ||
                    int64_t(n_offs) + int64_t(n_dims) > ne0 || (!is_vision && ne0 % 2 != 0) ||
                    (is_vision && (ne0 % 2 != 0 || int64_t(n_dims) * 2 > ne0))) {
                    error = "invalid RoPE dimensions";
                    return false;
                }
                const float theta_scale  = powf(freq_base, -2.0f / float(std::max(1, n_dims)));
                float       corr_dims[2] = {};
                ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);
                const bool      is_imrope    = mode == GGML_ROPE_TYPE_IMROPE;
                const bool      mrope_used   = (mode & GGML_ROPE_TYPE_MROPE) != 0;
                const float *   freq_factors = cur_c != nullptr ? static_cast<const float *>(cur_c->data) : nullptr;
                const int32_t * pos          = static_cast<const int32_t *>(cur_b->data);
                const int64_t   rot_n        = is_vision ? ne0 : n_dims;
                const int64_t   rows         = ne1 * ne2 * ne3;
                const uint32_t  tasks =
                    rows * ne0 >= 32768 ? uint32_t(std::min<int64_t>(rows, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t      r0 = rows * task / tasks;
                    const int64_t      r1 = rows * (task + 1) / tasks;
                    std::vector<float> cache(static_cast<size_t>(std::max<int64_t>(2, rot_n)));
                    int64_t            last_i2 = -1;
                    for (int64_t r = r0; r < r1; r++) {
                        const int64_t i1 = r % ne1;
                        const int64_t i2 = (r / ne1) % ne2;
                        const int64_t i3 = r / (ne1 * ne2);
                        if (last_i2 != i2) {
                            if (!mrope_used) {
                                float theta = float(pos[i2]);
                                for (int64_t i0 = 0; i0 < rot_n; i0 += 2) {
                                    const float ff = freq_factors != nullptr ? freq_factors[i0 / 2] : 1.0f;
                                    ggml_xdna_full_rope_yarn(theta / ff, freq_scale, corr_dims, i0, ext_factor,
                                                             attn_factor, cache[size_t(i0)], cache[size_t(i0 + 1)]);
                                    theta *= theta_scale;
                                }
                            } else {
                                const float base_t    = float(pos[i2]);
                                const float base_h    = float(pos[i2 + ne2]);
                                const float base_w    = float(pos[i2 + ne2 * 2]);
                                const float base_e    = float(pos[i2 + ne2 * 3]);
                                float       theta_t   = base_t;
                                float       theta_h   = base_h;
                                float       theta_w   = base_w;
                                float       theta_e   = base_e;
                                const int   sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
                                const int   sec_w     = sections[1] + sections[0];
                                const int   sec_e     = sections[2] + sec_w;
                                for (int64_t i0 = 0; i0 < rot_n; i0 += 2) {
                                    const float ff     = freq_factors != nullptr ? freq_factors[i0 / 2] : 1.0f;
                                    const int   sector = int((i0 / 2) % std::max(1, sect_dims));
                                    if (is_vision) {
                                        if (sector == 0) {
                                            theta_t = base_t;
                                        } else if (sector == sections[0]) {
                                            theta_h = base_h;
                                        } else if (sector == sec_w) {
                                            theta_w = base_w;
                                        } else if (sector == sec_e) {
                                            theta_e = base_e;
                                        }
                                    }
                                    float theta = theta_t;
                                    if (is_imrope) {
                                        if (sector % 3 == 1 && sector < 3 * sections[1]) {
                                            theta = theta_h;
                                        } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                                            theta = theta_w;
                                        } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                                            theta = theta_t;
                                        } else {
                                            theta = theta_e;
                                        }
                                    } else {
                                        if (sector >= sections[0] && sector < sec_w) {
                                            theta = theta_h;
                                        } else if (sector >= sec_w && sector < sec_w + sections[2]) {
                                            theta = theta_w;
                                        } else if (sector >= sec_w + sections[2]) {
                                            theta = theta_e;
                                        }
                                    }
                                    ggml_xdna_full_rope_yarn(theta / ff, freq_scale, corr_dims, i0, ext_factor,
                                                             attn_factor, cache[size_t(i0)], cache[size_t(i0 + 1)]);
                                    theta_t *= theta_scale;
                                    theta_w *= theta_scale;
                                    theta_h *= theta_scale;
                                    theta_e *= theta_scale;
                                }
                            }
                            last_i2 = i2;
                        }
                        const char * src_row = static_cast<const char *>(cur_a->data) + i3 * cur_a->nb[3] +
                                               i2 * cur_a->nb[2] + i1 * cur_a->nb[1];
                        char * dst_row =
                            static_cast<char *>(node->data) + i3 * node->nb[3] + i2 * node->nb[2] + i1 * node->nb[1];
                        const int64_t offset = mode == GGML_ROPE_TYPE_NORMAL ? 1 : (is_vision ? n_dims : n_dims / 2);
                        const int64_t scale  = mode == GGML_ROPE_TYPE_NORMAL ? 1 : 2;
                        const int64_t base   = is_vision ? 0 : n_offs;
                        if (node->type == GGML_TYPE_F32) {
                            const float * cur_s = reinterpret_cast<const float *>(src_row);
                            float *       cur_d = reinterpret_cast<float *>(dst_row);
                            for (int64_t i0 = 0; i0 < rot_n; i0 += 2) {
                                const int64_t ic   = base + i0 / scale;
                                const float   cos  = cache[size_t(i0)];
                                const float   sin  = cache[size_t(i0 + 1)];
                                const float   x0   = cur_s[ic];
                                const float   x1   = cur_s[ic + offset];
                                cur_d[ic]          = x0 * cos - x1 * sin;
                                cur_d[ic + offset] = x0 * sin + x1 * cos;
                            }
                            if (!is_vision) {
                                for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
                                    if (i0 == n_offs && n_dims > 0) {
                                        i0 += n_dims - 2;
                                        continue;
                                    }
                                    cur_d[i0]     = cur_s[i0];
                                    cur_d[i0 + 1] = cur_s[i0 + 1];
                                }
                            }
                        } else {
                            const ggml_fp16_t * cur_s = reinterpret_cast<const ggml_fp16_t *>(src_row);
                            ggml_fp16_t *       cur_d = reinterpret_cast<ggml_fp16_t *>(dst_row);
                            for (int64_t i0 = 0; i0 < rot_n; i0 += 2) {
                                const int64_t ic   = base + i0 / scale;
                                const float   cos  = cache[size_t(i0)];
                                const float   sin  = cache[size_t(i0 + 1)];
                                const float   x0   = ggml_fp16_to_fp32(cur_s[ic]);
                                const float   x1   = ggml_fp16_to_fp32(cur_s[ic + offset]);
                                cur_d[ic]          = ggml_fp32_to_fp16(x0 * cos - x1 * sin);
                                cur_d[ic + offset] = ggml_fp32_to_fp16(x0 * sin + x1 * cos);
                            }
                            if (!is_vision) {
                                for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
                                    if (i0 == n_offs && n_dims > 0) {
                                        i0 += n_dims - 2;
                                        continue;
                                    }
                                    cur_d[i0]     = cur_s[i0];
                                    cur_d[i0 + 1] = cur_s[i0 + 1];
                                }
                            }
                        }
                    }
                });
                break;
            }
        case GGML_OP_SET_ROWS:
            {
                const int64_t  nc = cur_a->ne[0];
                const int64_t  nr = cur_a->ne[1];
                const uint32_t tasks =
                    nr * nc >= 65536 ? uint32_t(std::min<int64_t>(nr, std::max(1, backend.threads))) : 1u;
                for (int64_t i03 = 0; i03 < cur_a->ne[3]; i03++) {
                    for (int64_t i02 = 0; i02 < cur_a->ne[2]; i02++) {
                        for (int64_t i = 0; i < nr; i++) {
                            const char * idx_ptr = static_cast<const char *>(cur_b->data) + i * cur_b->nb[0] +
                                                   (i02 % cur_b->ne[1]) * cur_b->nb[1] +
                                                   (i03 % cur_b->ne[2]) * cur_b->nb[2];
                            const int64_t row = cur_b->type == GGML_TYPE_I64 ?
                                                    *reinterpret_cast<const int64_t *>(idx_ptr) :
                                                    int64_t(*reinterpret_cast<const int32_t *>(idx_ptr));
                            if (row < 0 || row >= node->ne[1]) {
                                error = "SET_ROWS index out of bounds";
                                return false;
                            }
                        }
                    }
                }
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t r0 = nr * task / tasks;
                    const int64_t r1 = nr * (task + 1) / tasks;
                    for (int64_t i03 = 0; i03 < cur_a->ne[3]; i03++) {
                        for (int64_t i02 = 0; i02 < cur_a->ne[2]; i02++) {
                            for (int64_t i = r0; i < r1; i++) {
                                const char * idx_ptr = static_cast<const char *>(cur_b->data) + i * cur_b->nb[0] +
                                                       (i02 % cur_b->ne[1]) * cur_b->nb[1] +
                                                       (i03 % cur_b->ne[2]) * cur_b->nb[2];
                                const int64_t row = cur_b->type == GGML_TYPE_I64 ?
                                                        *reinterpret_cast<const int64_t *>(idx_ptr) :
                                                        int64_t(*reinterpret_cast<const int32_t *>(idx_ptr));
                                const char *  src = static_cast<const char *>(cur_a->data) + i * cur_a->nb[1] +
                                                   i02 * cur_a->nb[2] + i03 * cur_a->nb[3];
                                char * dst = static_cast<char *>(node->data) + row * node->nb[1] + i02 * node->nb[2] +
                                             i03 * node->nb[3];
                                if (cur_a->type == node->type) {
                                    std::memcpy(dst, src, size_t(nc) * ggml_type_size(node->type));
                                } else if (cur_a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F16) {
                                    const float * f     = reinterpret_cast<const float *>(src);
                                    ggml_fp16_t * cur_h = reinterpret_cast<ggml_fp16_t *>(dst);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                                    if (XDNA_HAS_DEQUANT_AVX2_F16C) {
                                        ggml_xdna_cvt_f32_to_f16_row_avx2(f, cur_h, nc);
                                    } else
#endif
                                    {
                                        for (int64_t k = 0; k < nc; k++) {
                                            cur_h[k] = ggml_fp32_to_fp16(f[k]);
                                        }
                                    }
                                } else {
                                    const ggml_fp16_t * cur_h = reinterpret_cast<const ggml_fp16_t *>(src);
                                    float *             f     = reinterpret_cast<float *>(dst);
                                    for (int64_t k = 0; k < nc; k++) {
                                        f[k] = ggml_fp16_to_fp32(cur_h[k]);
                                    }
                                }
                            }
                        }
                    }
                });
                break;
            }
        case GGML_OP_RMS_NORM:
            {
                float eps = 0.0f;
                std::memcpy(&eps, node->op_params, sizeof(float));
                const int64_t  len  = node->ne[0];
                const int64_t  rows = ggml_nrows(node);
                const uint32_t tasks =
                    rows * len >= 65536 ? uint32_t(std::min<int64_t>(rows, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t r0 = rows * task / tasks;
                    const int64_t r1 = rows * (task + 1) / tasks;
                    for (int64_t r = r0; r < r1; r++) {
                        const int64_t i1 = r % cur_a->ne[1];
                        const int64_t i2 = (r / cur_a->ne[1]) % cur_a->ne[2];
                        const int64_t i3 = r / (cur_a->ne[1] * cur_a->ne[2]);
                        const float * from =
                            reinterpret_cast<const float *>(static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                            i2 * cur_a->nb[2] + i3 * cur_a->nb[3]);
                        float * to    = static_cast<float *>(node->data) + r * len;
                        float   scale = 0.0f;
                        xdna_rms_scales(from, 1, uint64_t(len), uint64_t(len), eps, &scale);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (XDNA_HAS_FULL_AVX2_FMA) {
                            ggml_xdna_scale_row_avx2(from, to, scale, len);
                            continue;
                        }
#endif
                        for (int64_t k = 0; k < len; k++) {
                            to[k] = from[k] * scale;
                        }
                    }
                });
                break;
            }
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            {
                const int64_t  ne0  = node->ne[0];
                const int64_t  rows = node->ne[1] * node->ne[2] * node->ne[3];
                const uint32_t tasks =
                    rows * ne0 >= 65536 ? uint32_t(std::min<int64_t>(rows, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t r0 = rows * task / tasks;
                    const int64_t r1 = rows * (task + 1) / tasks;
                    for (int64_t r = r0; r < r1; r++) {
                        const int64_t i1 = r % node->ne[1];
                        const int64_t i2 = (r / node->ne[1]) % node->ne[2];
                        const int64_t i3 = r / (node->ne[1] * node->ne[2]);
                        const float * sa =
                            reinterpret_cast<const float *>(static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                            i2 * cur_a->nb[2] + i3 * cur_a->nb[3]);
                        const float * sb = reinterpret_cast<const float *>(
                            static_cast<const char *>(cur_b->data) + (i1 % cur_b->ne[1]) * cur_b->nb[1] +
                            (i2 % cur_b->ne[2]) * cur_b->nb[2] + (i3 % cur_b->ne[3]) * cur_b->nb[3]);
                        float * dst = static_cast<float *>(node->data) + r * ne0;
                        if (node->op == GGML_OP_ADD) {
                            for (int64_t i0 = 0; i0 < ne0; i0++) {
                                dst[i0] = sa[i0] + sb[i0 % cur_b->ne[0]];
                            }
                        } else if (node->op == GGML_OP_MUL) {
                            for (int64_t i0 = 0; i0 < ne0; i0++) {
                                dst[i0] = sa[i0] * sb[i0 % cur_b->ne[0]];
                            }
                        } else {
                            for (int64_t i0 = 0; i0 < ne0; i0++) {
                                dst[i0] = sa[i0] / sb[i0 % cur_b->ne[0]];
                            }
                        }
                    }
                });
                break;
            }
        case GGML_OP_SCALE:
            {
                float params_arr[2] = {};
                std::memcpy(params_arr, node->op_params, sizeof(params_arr));
                const int64_t ne0  = node->ne[0];
                const int64_t rows = ggml_nrows(node);
                for (int64_t r = 0; r < rows; r++) {
                    const int64_t i1 = r % cur_a->ne[1];
                    const int64_t i2 = (r / cur_a->ne[1]) % cur_a->ne[2];
                    const int64_t i3 = r / (cur_a->ne[1] * cur_a->ne[2]);
                    const float * sa =
                        reinterpret_cast<const float *>(static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                        i2 * cur_a->nb[2] + i3 * cur_a->nb[3]);
                    float * dst = static_cast<float *>(node->data) + r * ne0;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        dst[i0] =
                            params_arr[1] == 0.0f ? sa[i0] * params_arr[0] : sa[i0] * params_arr[0] + params_arr[1];
                    }
                }
                break;
            }
        case GGML_OP_CLAMP:
            {
                float params_arr[2] = {};
                std::memcpy(params_arr, node->op_params, sizeof(params_arr));
                const int64_t ne0  = node->ne[0];
                const int64_t rows = ggml_nrows(node);
                for (int64_t r = 0; r < rows; r++) {
                    const int64_t i1 = r % cur_a->ne[1];
                    const int64_t i2 = (r / cur_a->ne[1]) % cur_a->ne[2];
                    const int64_t i3 = r / (cur_a->ne[1] * cur_a->ne[2]);
                    const float * sa =
                        reinterpret_cast<const float *>(static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                        i2 * cur_a->nb[2] + i3 * cur_a->nb[3]);
                    float * dst = static_cast<float *>(node->data) + r * ne0;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = sa[i0];
                        dst[i0]       = x < params_arr[0] ? params_arr[0] : (x > params_arr[1] ? params_arr[1] : x);
                    }
                }
                break;
            }
        case GGML_OP_UNARY:
            {
                const enum ggml_unary_op op   = ggml_get_unary_op(node);
                const int64_t            ne0  = node->ne[0];
                const int64_t            rows = ggml_nrows(node);
                const uint32_t           tasks =
                    rows * ne0 >= 65536 ? uint32_t(std::min<int64_t>(rows, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t r0 = rows * task / tasks;
                    const int64_t r1 = rows * (task + 1) / tasks;
                    for (int64_t r = r0; r < r1; r++) {
                        const int64_t i1 = r % cur_a->ne[1];
                        const int64_t i2 = (r / cur_a->ne[1]) % cur_a->ne[2];
                        const int64_t i3 = r / (cur_a->ne[1] * cur_a->ne[2]);
                        const float * sa =
                            reinterpret_cast<const float *>(static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                            i2 * cur_a->nb[2] + i3 * cur_a->nb[3]);
                        float * dst = static_cast<float *>(node->data) + r * ne0;
                        if (op == GGML_UNARY_OP_SILU) {
                            xdna_silu(sa, dst, uint32_t(ne0));
                            continue;
                        }
                        for (int64_t i0 = 0; i0 < ne0; i0++) {
                            const float x = sa[i0];
                            switch (op) {
                                case GGML_UNARY_OP_SIGMOID:
                                    dst[i0] = 1.0f / (1.0f + expf(-x));
                                    break;
                                case GGML_UNARY_OP_SOFTPLUS:
                                    dst[i0] = x > 20.0f ? x : log1pf(expf(x));
                                    break;
                                case GGML_UNARY_OP_ABS:
                                    dst[i0] = std::fabs(x);
                                    break;
                                case GGML_UNARY_OP_CEIL:
                                    dst[i0] = std::ceil(x);
                                    break;
                                case GGML_UNARY_OP_EXP:
                                    dst[i0] = expf(x);
                                    break;
                                case GGML_UNARY_OP_TANH:
                                    dst[i0] = tanhf(x);
                                    break;
                                case GGML_UNARY_OP_RELU:
                                    dst[i0] = x > 0.0f ? x : 0.0f;
                                    break;
                                case GGML_UNARY_OP_GELU:
                                    {
                                        constexpr float sqrt2_pi = 0.79788456080286535587989211986876f;
                                        constexpr float coef     = 0.044715f;
                                        dst[i0] = 0.5f * x * (1.0f + tanhf(sqrt2_pi * x * (1.0f + coef * x * x)));
                                        break;
                                    }
                                case GGML_UNARY_OP_GELU_ERF:
                                    {
                                        constexpr float inv_sqrt2 = 0.70710678118654752440084436210485f;
                                        dst[i0]                   = 0.5f * x * (1.0f + erff(x * inv_sqrt2));
                                        break;
                                    }
                                default:
                                    dst[i0] = x;
                                    break;
                            }
                        }
                    }
                });
                break;
            }
        case GGML_OP_SUM_ROWS:
            {
                const int64_t ne0  = cur_a->ne[0];
                const int64_t rows = ggml_nrows(cur_a);
                float *       dst  = static_cast<float *>(node->data);
                for (int64_t r = 0; r < rows; r++) {
                    const int64_t i1 = r % cur_a->ne[1];
                    const int64_t i2 = (r / cur_a->ne[1]) % cur_a->ne[2];
                    const int64_t i3 = r / (cur_a->ne[1] * cur_a->ne[2]);
                    const float * sa =
                        reinterpret_cast<const float *>(static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                        i2 * cur_a->nb[2] + i3 * cur_a->nb[3]);
                    double sum = 0.0;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        sum += double(sa[i0]);
                    }
                    dst[r] = float(sum);
                }
                break;
            }
        case GGML_OP_SOFT_MAX:
            {
                float scale    = 1.0f;
                float max_bias = 0.0f;
                std::memcpy(&scale, reinterpret_cast<const float *>(node->op_params) + 0, sizeof(float));
                std::memcpy(&max_bias, reinterpret_cast<const float *>(node->op_params) + 1, sizeof(float));
                const int64_t  ne00      = cur_a->ne[0];
                const int64_t  ne01      = cur_a->ne[1];
                const int64_t  ne02      = cur_a->ne[2];
                const int64_t  ne03      = cur_a->ne[3];
                const uint32_t head      = uint32_t(std::max<int64_t>(1, ne02));
                const uint32_t head_log2 = 1u << uint32_t(std::floor(std::log2(double(head))));
                const float    m0        = powf(2.0f, -max_bias / float(head_log2));
                const float    m1        = powf(2.0f, -(max_bias / 2.0f) / float(head_log2));
                const bool     use_f16   = cur_b != nullptr && cur_b->type == GGML_TYPE_F16;
                const float *  sinks     = cur_c != nullptr ? static_cast<const float *>(cur_c->data) : nullptr;
                const int64_t  rows      = ne01 * ne02 * ne03;
                const uint32_t tasks =
                    rows * ne00 >= 32768 ? uint32_t(std::min<int64_t>(rows, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t      r0 = rows * task / tasks;
                    const int64_t      r1 = rows * (task + 1) / tasks;
                    std::vector<float> work(static_cast<size_t>(ne00));
                    for (int64_t r = r0; r < r1; r++) {
                        const int64_t i01 = r % ne01;
                        const int64_t i02 = (r / ne01) % ne02;
                        const int64_t i03 = r / (ne01 * ne02);
                        const float   slope =
                            max_bias > 0.0f ?
                                  (uint32_t(i02) < head_log2 ? powf(m0, float(i02 + 1)) :
                                                               powf(m1, float(2 * (uint32_t(i02) - head_log2) + 1))) :
                                  1.0f;
                        const float * sp      = reinterpret_cast<const float *>(static_cast<const char *>(cur_a->data) +
                                                                                i01 * cur_a->nb[1] + i02 * cur_a->nb[2] +
                                                                                i03 * cur_a->nb[3]);
                        float *       dp      = static_cast<float *>(node->data) + r * ne00;
                        float         cur_max = -INFINITY;
                        if (cur_b != nullptr) {
                            const char * mp = static_cast<const char *>(cur_b->data) + i01 * cur_b->nb[1] +
                                              (i02 % cur_b->ne[2]) * cur_b->nb[2] + (i03 % cur_b->ne[3]) * cur_b->nb[3];
                            if (use_f16) {
                                const ggml_fp16_t * mh = reinterpret_cast<const ggml_fp16_t *>(mp);
                                for (int64_t k = 0; k < ne00; k++) {
                                    work[size_t(k)] = sp[k] * scale + slope * ggml_fp16_to_fp32(mh[k]);
                                    cur_max         = std::max(cur_max, work[size_t(k)]);
                                }
                            } else {
                                const float * mf = reinterpret_cast<const float *>(mp);
                                for (int64_t k = 0; k < ne00; k++) {
                                    work[size_t(k)] = sp[k] * scale + slope * mf[k];
                                    cur_max         = std::max(cur_max, work[size_t(k)]);
                                }
                            }
                        } else {
                            for (int64_t k = 0; k < ne00; k++) {
                                work[size_t(k)] = sp[k] * scale;
                                cur_max         = std::max(cur_max, work[size_t(k)]);
                            }
                        }
                        if (sinks != nullptr) {
                            cur_max = std::max(cur_max, sinks[i02]);
                        }
                        double sum = 0.0;
                        for (int64_t k = 0; k < ne00; k++) {
                            const float e = work[size_t(k)] == -INFINITY ? 0.0f : expf(work[size_t(k)] - cur_max);
                            dp[k]         = e;
                            sum += double(e);
                        }
                        if (sinks != nullptr) {
                            sum += double(expf(sinks[i02] - cur_max));
                        }
                        const float inv = sum > 0.0 ? float(1.0 / sum) : 0.0f;
                        for (int64_t k = 0; k < ne00; k++) {
                            dp[k] *= inv;
                        }
                    }
                });
                break;
            }
        case GGML_OP_ARGSORT:
            {
                const int64_t         ne0   = cur_a->ne[0];
                const int64_t         rows  = ggml_nrows(cur_a);
                const ggml_sort_order order = ggml_sort_order(ggml_get_op_params_i32(node, 0));
                const uint32_t        tasks =
                    rows * ne0 >= 16384 ? uint32_t(std::min<int64_t>(rows, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t r0 = rows * task / tasks;
                    const int64_t r1 = rows * (task + 1) / tasks;
                    for (int64_t r = r0; r < r1; r++) {
                        const int64_t i1 = r % cur_a->ne[1];
                        const int64_t i2 = (r / cur_a->ne[1]) % cur_a->ne[2];
                        const int64_t i3 = r / (cur_a->ne[1] * cur_a->ne[2]);
                        const float * sp =
                            reinterpret_cast<const float *>(static_cast<const char *>(cur_a->data) + i1 * cur_a->nb[1] +
                                                            i2 * cur_a->nb[2] + i3 * cur_a->nb[3]);
                        int32_t * dp = reinterpret_cast<int32_t *>(static_cast<char *>(node->data) + i1 * node->nb[1] +
                                                                   i2 * node->nb[2] + i3 * node->nb[3]);
                        for (int64_t k = 0; k < ne0; k++) {
                            dp[k] = int32_t(k);
                        }
                        if (order == GGML_SORT_ORDER_ASC) {
                            std::sort(dp, dp + ne0, [sp](int32_t a, int32_t b) { return sp[a] < sp[b]; });
                        } else {
                            std::sort(dp, dp + ne0, [sp](int32_t a, int32_t b) { return sp[a] > sp[b]; });
                        }
                    }
                });
                break;
            }
        case GGML_OP_SSM_CONV:
            {
                const int64_t  channels = node->ne[0];
                const int64_t  tokens   = node->ne[1];
                const int64_t  taps     = cur_b->ne[0];
                const uint32_t tasks    = channels * tokens >= 32768 ? uint32_t(std::max(1, backend.threads)) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t c0 = channels * task / tasks;
                    const int64_t c1 = channels * (task + 1) / tasks;
                    for (int64_t t = 0; t < tokens; t++) {
                        float * to = static_cast<float *>(node->data) + t * channels;
                        for (int64_t c = c0; c < c1; c++) {
                            const float * w   = reinterpret_cast<const float *>(static_cast<const char *>(cur_b->data) +
                                                                                c * cur_b->nb[1]);
                            float         sum = 0.0f;
                            for (int64_t k = 0; k < taps; k++) {
                                const float in = *reinterpret_cast<const float *>(
                                    static_cast<const char *>(cur_a->data) + (t + k) * cur_a->nb[0] + c * cur_a->nb[1]);
                                sum += in * w[k];
                            }
                            to[c] = sum;
                        }
                    }
                });
                break;
            }
        case GGML_OP_GATED_DELTA_NET:
            {
                const ggml_tensor * q        = node->src[0];
                const ggml_tensor * cur_k    = node->src[1];
                const ggml_tensor * v        = node->src[2];
                const ggml_tensor * g        = node->src[3];
                const ggml_tensor * beta     = node->src[4];
                ggml_tensor *       state    = node->src[5];
                const int64_t       dim      = v->ne[0];
                const int64_t       heads    = v->ne[1];
                const int64_t       tokens   = v->ne[2];
                const int64_t       seqs     = v->ne[3];
                const bool          in_place = false;
                float *             out_base = static_cast<float *>(node->data);
                float *             st_base =
                    in_place ? static_cast<float *>(state->data) : (out_base + dim * heads * tokens * seqs);
                if (!in_place && st_base != static_cast<const float *>(state->data)) {
                    std::memcpy(st_base, state->data, size_t(dim * dim * heads * seqs) * sizeof(float));
                }
                const float    scale = 1.0f / sqrtf(float(dim));
                const int64_t  total = heads * seqs;
                const uint32_t tasks =
                    total * tokens >= 48 ? uint32_t(std::min<int64_t>(total, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t h0 = total * task / tasks;
                    const int64_t h1 = total * (task + 1) / tasks;
                    for (int64_t ir = h0; ir < h1; ir++) {
                        const int64_t h    = ir % heads;
                        const int64_t s    = ir / heads;
                        const int64_t hq   = h % q->ne[1];
                        const int64_t hk   = h % cur_k->ne[1];
                        const int64_t sq   = s % q->ne[3];
                        const int64_t sk   = s % cur_k->ne[3];
                        float *       head = st_base + (s * heads + h) * dim * dim;
                        for (int64_t t = 0; t < tokens; t++) {
                            const float * qh = reinterpret_cast<const float *>(
                                static_cast<const char *>(q->data) + hq * q->nb[1] + t * q->nb[2] + sq * q->nb[3]);
                            const float * kh = reinterpret_cast<const float *>(static_cast<const char *>(cur_k->data) +
                                                                               hk * cur_k->nb[1] + t * cur_k->nb[2] +
                                                                               sk * cur_k->nb[3]);
                            const float * vh = reinterpret_cast<const float *>(
                                static_cast<const char *>(v->data) + h * v->nb[1] + t * v->nb[2] + s * v->nb[3]);
                            const float g_val = *reinterpret_cast<const float *>(
                                static_cast<const char *>(g->data) + h * g->nb[1] + t * g->nb[2] + s * g->nb[3]);
                            const float b_val =
                                *reinterpret_cast<const float *>(static_cast<const char *>(beta->data) +
                                                                 h * beta->nb[1] + t * beta->nb[2] + s * beta->nb[3]);
                            const float decay = expf(g_val);
                            float *     out   = out_base + ((s * tokens + t) * heads + h) * dim;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                            if (XDNA_HAS_FULL_AVX2_FMA && dim == 128) {
                                ggml_xdna_gdn_head128_avx2(head, qh, kh, vh, decay, b_val, scale, out);
                                continue;
                            }
#endif
                            for (int64_t j = 0; j < dim; j++) {
                                float * row = head + j * dim;
                                float   dot = 0.0f;
                                for (int64_t k = 0; k < dim; k++) {
                                    row[k] *= decay;
                                    dot += row[k] * kh[k];
                                }
                                const float delta = (vh[j] - dot) * b_val;
                                float       acc   = 0.0f;
                                for (int64_t k = 0; k < dim; k++) {
                                    row[k] += kh[k] * delta;
                                    acc += row[k] * qh[k];
                                }
                                out[j] = acc * scale;
                            }
                        }
                    }
                });
                break;
            }
        case GGML_OP_FLASH_ATTN_EXT:
            {
                const ggml_tensor * q      = node->src[0];
                const ggml_tensor * cur_k  = node->src[1];
                const ggml_tensor * v      = node->src[2];
                const ggml_tensor * mask   = node->src[3];
                const ggml_tensor * sinks  = node->src[4];
                const int64_t       dk     = q->ne[0];
                const int64_t       dv     = v->ne[0];
                const int64_t       tokens = q->ne[1];
                const int64_t       heads  = q->ne[2];
                const int64_t       keys   = cur_k->ne[1];
                const int64_t       kv_h   = cur_k->ne[2];
                const int64_t       gqa    = heads / kv_h;
                float               scale  = 1.0f;
                std::memcpy(&scale, node->op_params, sizeof(float));
                const float *  sink_data = sinks != nullptr ? static_cast<const float *>(sinks->data) : nullptr;
                float *        out_base  = static_cast<float *>(node->data);
                const int64_t  total     = heads * tokens;
                const uint32_t tasks =
                    total * keys >= 16384 ? uint32_t(std::min<int64_t>(total, std::max(1, backend.threads))) : 1u;
                parallel_fn(tasks, [&](uint32_t task) {
                    const int64_t      cur_i0 = total * task / tasks;
                    const int64_t      cur_i1 = total * (task + 1) / tasks;
                    std::vector<float> acc_arr(static_cast<size_t>(dv));
                    for (int64_t idx = cur_i0; idx < cur_i1; idx++) {
                        const int64_t       h   = idx % heads;
                        const int64_t       t   = idx / heads;
                        const int64_t       hkv = h / gqa;
                        const float *       qh  = reinterpret_cast<const float *>(static_cast<const char *>(q->data) +
                                                                                  t * q->nb[1] + h * q->nb[2]);
                        const ggml_fp16_t * mp  = mask != nullptr ?
                                                      reinterpret_cast<const ggml_fp16_t *>(
                                                         static_cast<const char *>(mask->data) + t * mask->nb[1]) :
                                                      nullptr;
                        std::fill(acc_arr.begin(), acc_arr.end(), 0.0f);
                        float cur_max = sink_data != nullptr ? sink_data[h] : -INFINITY;
                        float sum     = sink_data != nullptr ? 1.0f : 0.0f;
                        for (int64_t kv = 0; kv < keys; kv++) {
                            float m_val = 0.0f;
                            if (mp != nullptr) {
                                m_val = ggml_fp16_to_fp32(mp[kv]);
                                if (m_val == -INFINITY) {
                                    continue;
                                }
                            }
                            const ggml_fp16_t * kh = reinterpret_cast<const ggml_fp16_t *>(
                                static_cast<const char *>(cur_k->data) + kv * cur_k->nb[1] + hkv * cur_k->nb[2]);
                            float dot = 0.0f;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                            if (XDNA_HAS_DEQUANT_AVX2_F16C && dk % 8 == 0) {
                                dot = ggml_xdna_dot_f32_f16_avx2(qh, kh, dk);
                            } else
#endif
                            {
                                for (int64_t d = 0; d < dk; d++) {
                                    dot += qh[d] * ggml_fp16_to_fp32(kh[d]);
                                }
                            }
                            const float score = dot * scale + m_val;
                            float       w     = 0.0f;
                            if (score > cur_max) {
                                const float rescale = cur_max == -INFINITY ? 0.0f : expf(cur_max - score);
                                for (int64_t d = 0; d < dv; d++) {
                                    acc_arr[size_t(d)] *= rescale;
                                }
                                sum     = sum * rescale + 1.0f;
                                cur_max = score;
                                w       = 1.0f;
                            } else {
                                w = expf(score - cur_max);
                                sum += w;
                            }
                            const ggml_fp16_t * vh = reinterpret_cast<const ggml_fp16_t *>(
                                static_cast<const char *>(v->data) + kv * v->nb[1] + hkv * v->nb[2]);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                            if (XDNA_HAS_DEQUANT_AVX2_F16C && dv % 8 == 0) {
                                ggml_xdna_mad_f16_avx2(w, vh, acc_arr.data(), dv);
                            } else
#endif
                            {
                                for (int64_t d = 0; d < dv; d++) {
                                    acc_arr[size_t(d)] += w * ggml_fp16_to_fp32(vh[d]);
                                }
                            }
                        }
                        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                        float *     out = out_base + (t * heads + h) * dv;
                        for (int64_t d = 0; d < dv; d++) {
                            out[d] = acc_arr[size_t(d)] * inv;
                        }
                    }
                });
                break;
            }
        default:
            error = "unsupported full-subgraph operation";
            return false;
    }

    const double elapsed = ggml_xdna_now_ms() - start;
    backend.totals.full_ops_host++;
    backend.totals.full_ops_ms += elapsed;
    return true;
}

enum ggml_status ggml_xdna_graph_compute(ggml_backend_t backend, struct ggml_cgraph * graph) {
    xdna_backend *               context = static_cast<xdna_backend *>(backend->context);
    std::vector<ggml_tensor *> & group   = context->group;
    std::vector<int>             indexes;  // of the nodes of the group in the graph
    // the layers of linear attention of this part of the graph that go to the NPU whole, found by their
    // recurrence of one token (ggml_xdna_match_linear); each one runs when the graph gets to its last operation, and the others are
    // not computed
    context->linear_arr.clear();
    context->linear_of.clear();
    // the recurrences of a batch of this part of the graph that take the L2 norms of their q and k into
    // the writing of their inputs (ggml_xdna_l2_fold); those norms are then not computed
    context->l2_folds.clear();
    context->l2_folded_set.clear();
    // the short convolutions of a batch that go with their projection (ggml_xdna_conv_fold); their SSM_CONV and
    // SILU are then not computed
    context->conv_done.clear();
    context->prepacked_gdn = nullptr;
    if (!ggml_xdna_shared().settings.no_l2) {
        std::unordered_set<const ggml_tensor *> in_part;
        for (int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if (node->op != GGML_OP_GATED_DELTA_NET || !ggml_xdna_gdn_taken(ggml_xdna_shared(), node)) {
                continue;
            }
            if (in_part.empty()) {
                in_part.insert(graph->nodes, graph->nodes + graph->n_nodes);
            }
            xdna_backend::xdna_l2_fold fold;
            if (ggml_xdna_l2_fold(graph, node, in_part, fold)) {
                context->l2_folds[node] = fold;
                for (int side = 0; side < 2; side++) {
                    context->l2_folded_set.insert(node->src[side]);
                    context->l2_folded_set.insert(node->src[side]->src[0]);
                }
            }
        }
    }
    if (ggml_xdna_linear_on(ggml_xdna_shared())) {
        std::unordered_map<const ggml_tensor *, int> index_of;
        for (int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if (node->op != GGML_OP_GATED_DELTA_NET || !ggml_xdna_linear_taken(ggml_xdna_shared(), node)) {
                continue;
            }
            if (index_of.empty()) {
                for (int j = 0; j < graph->n_nodes; j++) {
                    index_of[graph->nodes[j]] = j;
                }
            }
            xdna_linear_block block;
            if (!ggml_xdna_match_linear(graph, node, index_of, block)) {
                GGML_LOG_DEBUG(
                    "%s: the layer of linear attention of %s goes on the host: its operations are not those of a "
                    "whole layer\n",
                    XDNA_NAME, node->name);
                continue;
            }
            const int index = int(context->linear_arr.size());
            context->linear_arr.push_back(block);
            for (const ggml_tensor * part : { block.conv, block.silu, block.norm_q, block.scale_q, block.norm_k,
                                              block.scale_k, block.biased, block.softplus, block.gate, block.beta,
                                              block.gdn, block.norm_o, block.weighted, block.silu_z, block.out }) {
                context->linear_of[part] = index;
            }
        }
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_xdna_does_nothing(node)) {
            continue;
        }
        std::string error;
        // the rows of an RMS_NORM that goes with the multiplications are only for the ones right after it
        if (context->normed.active && !(node->op == GGML_OP_MUL_MAT && node->src[1] == context->normed.rows)) {
            context->normed = xdna_backend::xdna_normed();
        }
        // and so are the rows of a SwiGLU converted ahead
        if (context->packed.active && !(node->op == GGML_OP_MUL_MAT && node->src[1] == context->packed.rows)) {
            context->packed = xdna_backend::xdna_packed();
        }
        // an operation of a layer of linear attention: the whole layer on the NPU at its last operation,
        // or on the host one by one
        if (!context->linear_of.empty()) {
            const auto in = context->linear_of.find(node);
            if (in != context->linear_of.end()) {
                const xdna_linear_block & block = context->linear_arr[size_t(in->second)];
                if (node == block.out && !ggml_xdna_linear_attention(*context, block, error)) {
                    GGML_LOG_ERROR("%s: the layer of linear attention of %s failed: %s\n", XDNA_NAME, block.gdn->name,
                                   error.c_str());
                    return GGML_STATUS_FAILED;
                }
                continue;
            }
        }
        if (!context->conv_done.empty() && context->conv_done.count(node) != 0) {
            continue;
        }
        if (ggml_xdna_shared().settings.full == 0 && ggml_xdna_linear_taken(ggml_xdna_shared(), node)) {
            if (!ggml_xdna_linear_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the operation %s (%s) of a layer of linear attention failed: %s\n", XDNA_NAME,
                               node->name, ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        // an operation of the short convolution of a batch that did not go with its projection: on the
        // host, the SSM_CONV with its SILU
        if (ggml_xdna_conv_taken(ggml_xdna_shared(), node)) {
            int last = i;
            if (!ggml_xdna_conv_on_host(*context, graph, i, last, error)) {
                GGML_LOG_ERROR("%s: the operation %s (%s) of a short convolution failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            i = last;
            continue;
        }
        // an L2 norm of q or k that a recurrence takes in, or else on the host
        if (!context->l2_folded_set.empty() && context->l2_folded_set.count(node) != 0) {
            continue;
        }
        if (ggml_xdna_state_op_taken(ggml_xdna_shared(), node)) {
            if (!ggml_xdna_state_op_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the state operation %s (%s) failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (ggml_xdna_gate_taken(ggml_xdna_shared(), node)) {
            if (!ggml_xdna_gate_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the operation %s (%s) of a gate failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (ggml_xdna_l2_taken(ggml_xdna_shared(), node)) {
            if (!ggml_xdna_l2_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the operation %s (%s) of an L2 norm failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (ggml_xdna_moe_amax_taken(ggml_xdna_shared(), node)) {
            if (!ggml_xdna_moe_amax_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the operation %s (%s) of an expert amax scale failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (ggml_xdna_shared_gate_op_taken(ggml_xdna_shared(), node)) {
            if (!ggml_xdna_shared_gate_op_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the operation %s (%s) of a shared-expert gate failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (ggml_xdna_attn_gate_taken(ggml_xdna_shared(), node)) {
            int last = i;
            if (!ggml_xdna_attn_gate_step(*context, graph, i, last, error)) {
                GGML_LOG_ERROR("%s: the operation %s (%s) of an attention gate failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            i = last;
            continue;
        }
        // the gated norm of a layer of linear attention in a batch: into the rows of the multiplication
        // right after it, or else on the host
        if (ggml_xdna_gated_taken(ggml_xdna_shared(), node)) {
            if (node->op == GGML_OP_RMS_NORM) {
                int  last = i;
                bool done = false;
                if (!ggml_xdna_gated_norm(*context, graph, i, last, done, error)) {
                    GGML_LOG_ERROR("%s: the gated norm from %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                    return GGML_STATUS_FAILED;
                }
                if (done) {
                    i = last;
                    continue;
                }
            }
            if (!ggml_xdna_gated_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the operation %s (%s) of a gated norm failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM && ggml_xdna_rms_norm_taken(node)) {
            // with its MUL and the multiplications that read its result right after them, and nothing
            // else: the scales of its rows now, and the rows normalised as they are converted for those multiplications
            int mul_index = i + 1;
            while (mul_index < graph->n_nodes && ((graph->nodes[mul_index]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                                  ggml_xdna_does_nothing(graph->nodes[mul_index]))) {
                mul_index++;
            }
            ggml_tensor *       mul     = mul_index < graph->n_nodes ? graph->nodes[mul_index] : nullptr;
            const ggml_tensor * weights = mul != nullptr ? ggml_xdna_norm_weights_of(mul) : nullptr;
            bool                fuse    = weights != nullptr && weights->data != nullptr &&
                        (mul->src[0] == node || mul->src[1] == node) && node->src[0]->data != nullptr &&
                        ggml_xdna_use_count(graph, node) == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            if (fuse) {
                int uses = 0;  // the multiplications right after, of its result
                for (int j = mul_index + 1; j < graph->n_nodes; j++) {
                    ggml_tensor * next = graph->nodes[j];
                    if ((next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_xdna_does_nothing(next)) {
                        continue;
                    }
                    if (next->op != GGML_OP_MUL_MAT || next->src[1] != mul || !ggml_is_contiguous(next) ||
                        !ggml_xdna_mul_mat_taken(ggml_xdna_shared(), next)) {
                        break;
                    }
                    uses++;
                }
                fuse = uses > 0 && ggml_xdna_use_count(graph, mul) == uses;
            }
            if (fuse) {
                float eps;
                memcpy(&eps, node->op_params, sizeof(float));
                ggml_xdna_row_scales(*context, static_cast<const float *>(node->src[0]->data),
                                     uint64_t(ggml_nrows(node)), uint64_t(node->ne[0]), eps);
                context->normed.active  = true;
                context->normed.rows    = mul;
                context->normed.x       = static_cast<const float *>(node->src[0]->data);
                context->normed.weights = static_cast<const float *>(weights->data);
                context->totals.norms_fused++;
                i = mul_index;
                continue;
            }
            if (!ggml_xdna_rms_norm_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the RMS_NORM %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op == GGML_OP_MUL &&
            (ggml_xdna_norm_weights_of(node) != nullptr || ggml_xdna_moe_tail_taken(ggml_xdna_shared(), node))) {
            if (ggml_xdna_moe_tail_taken(ggml_xdna_shared(), node)) {
                if (!ggml_xdna_moe_tail_on_host(*context, node, error)) {
                    GGML_LOG_ERROR("%s: the MUL %s of the experts failed: %s\n", XDNA_NAME, node->name, error.c_str());
                    return GGML_STATUS_FAILED;
                }
                continue;
            }
            // the MUL of an RMS_NORM that did not go with the multiplications: on the host
            if (!ggml_xdna_mul_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the MUL %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op == GGML_OP_GLU) {
            // a SwiGLU that did not go with its multiplications: on the host, from its two results
            if (!ggml_xdna_glu_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the SwiGLU %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op == GGML_OP_CONCAT) {
            // a CONCAT that did not go with its multiplication: on the host, the first operand value by value and then
            // the result of the multiplication, row by row
            const ggml_tensor * rest = node->src[1];
            if (node->data == nullptr || node->src[0]->data == nullptr || rest->data == nullptr) {
                GGML_LOG_ERROR("%s: the CONCAT %s has a tensor without memory\n", XDNA_NAME, node->name);
                return GGML_STATUS_FAILED;
            }
            ggml_xdna_concat_head(node);
            std::memcpy(static_cast<float *>(node->data) + node->src[0]->ne[1] * node->ne[0], rest->data,
                        size_t(ggml_nelements(rest)) * sizeof(float));
            context->totals.concats_host++;
            continue;
        }
        if (node->op == GGML_OP_ADD &&
            (ggml_xdna_add_taken(ggml_xdna_shared(), node) || ggml_xdna_moe_tail_taken(ggml_xdna_shared(), node))) {
            if (ggml_xdna_moe_tail_taken(ggml_xdna_shared(), node)) {
                if (!ggml_xdna_moe_tail_on_host(*context, node, error)) {
                    GGML_LOG_ERROR("%s: the ADD %s of the experts failed: %s\n", XDNA_NAME, node->name, error.c_str());
                    return GGML_STATUS_FAILED;
                }
                continue;
            }
            // a residual ADD that did not go with its multiplication: on the host
            if (!ggml_xdna_add_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the ADD %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op == GGML_OP_GET_ROWS && ggml_xdna_rows_taken(node)) {
            // the only row of a result, that did not go with a command: copied on the host
            if (!ggml_xdna_rows_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the GET_ROWS %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op == GGML_OP_GATED_DELTA_NET && ggml_xdna_gdn_taken(ggml_xdna_shared(), node)) {
            // the recurrence of a batch of tokens, in one command of the overlay of the prompts
            int last = i;
            if (!ggml_xdna_gated_delta_net(*context, graph, i, last, error)) {
                GGML_LOG_ERROR("%s: the recurrence %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            i = last;
            continue;
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT && ggml_xdna_attn_taken(ggml_xdna_shared(), node)) {
            // the attention of a batch, as two multiplications for every head of keys on the overlay of the
            // prompts
            if (!ggml_xdna_flash_attention(*context, node, error)) {
                GGML_LOG_ERROR("%s: the attention %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT_ID) {
            ggml_xdna_shared().moe_seen.store(true);
            int last = i;
            if (!ggml_xdna_run_moe_step(*context, graph, i, last, error)) {
                GGML_LOG_ERROR("%s: the experts %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            i = last;
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT && ggml_xdna_full_op_taken(ggml_xdna_shared(), node)) {
            if (!ggml_xdna_full_op_on_host(*context, node, error)) {
                GGML_LOG_ERROR("%s: the full-subgraph operation %s (%s) failed: %s\n", XDNA_NAME, node->name,
                               ggml_op_name(node->op), error.c_str());
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT) {
            GGML_LOG_ERROR("%s: the operation %s (%s) is not one of this backend\n", XDNA_NAME, node->name,
                           ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }
        // generating a token with the chained overlay, the feed-forward block of a layer that starts
        // with this multiplication, in one command
        if (ggml_xdna_shared().chain_ready && !ggml_xdna_shared().settings.no_chain &&
            !ggml_xdna_shared().settings.no_fuse &&
            !(ggml_xdna_moe_active_for_rows(ggml_xdna_shared(), 1) && !ggml_xdna_shared().settings.moe_gemv)) {
            int  last = i;
            bool done = false;
            if (!ggml_xdna_feed_forward(*context, graph, i, last, done, error)) {
                GGML_LOG_ERROR("%s: the feed-forward block from %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
                return GGML_STATUS_FAILED;
            }
            if (done) {
                i = last;
                continue;
            }
            if (!ggml_xdna_shared_expert_chain(*context, graph, i, last, done, error)) {
                GGML_LOG_ERROR("%s: the shared-expert block from %s failed: %s\n", XDNA_NAME, node->name,
                               error.c_str());
                return GGML_STATUS_FAILED;
            }
            if (done) {
                i = last;
                continue;
            }
        }
        // The multiplications that follow with the same rows, with nothing to compute between them, go together with
        // this one: the rows are converted once and the NPU gets one command for all of them. None of them can need
        // the result of another: their rows were computed before the first one. The results have to be one row after
        // the other, as they are written where they are.
        group.assign(1, node);
        indexes.assign(1, i);
        for (int j = i + 1; j < graph->n_nodes && ggml_is_contiguous(node) && !ggml_xdna_is_shared_gate(node->src[0]);
             j++) {
            struct ggml_tensor * next = graph->nodes[j];
            if ((next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_xdna_does_nothing(next)) {
                continue;
            }
            if (next->op != GGML_OP_MUL_MAT || next->src[1] != node->src[1] || !ggml_is_contiguous(next) ||
                ggml_xdna_is_shared_gate(next->src[0])) {
                break;
            }
            group.push_back(next);
            indexes.push_back(j);
            i = j;
        }
        // A SwiGLU right after two multiplications, of their results, which nothing else uses (the counts of uses are
        // those of the whole graph, of which this one is a part): computed while their C is read.
        if (group.size() == 2) {
            int next_index = i + 1;
            while (next_index < graph->n_nodes && ((graph->nodes[next_index]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                                   ggml_xdna_does_nothing(graph->nodes[next_index]))) {
                next_index++;
            }
            struct ggml_tensor * glu = next_index < graph->n_nodes ? graph->nodes[next_index] : nullptr;
            const bool           pattern =
                glu != nullptr && ggml_xdna_glu_taken(glu) &&
                ((glu->src[0] == group[0] && glu->src[1] == group[1]) ||
                 (glu->src[0] == group[1] && glu->src[1] == group[0])) &&
                ggml_node_get_use_count(graph, indexes[0]) == 1 && ggml_node_get_use_count(graph, indexes[1]) == 1 &&
                (group[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (group[1]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            if (pattern) {
                // the multiplication of the rows of the SwiGLU right after it, when nothing else reads them
                const ggml_tensor * down       = nullptr;
                const int           down_index = ggml_xdna_next_node(graph, next_index);
                if (down_index < graph->n_nodes) {
                    const ggml_tensor * next = graph->nodes[down_index];
                    if (next->op == GGML_OP_MUL_MAT && next->src[1] == glu &&
                        ggml_xdna_mul_mat_taken(ggml_xdna_shared(), next) && ggml_xdna_use_count(graph, glu) == 1 &&
                        (glu->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_is_contiguous(glu)) {
                        down = next;
                    }
                }
                int  moe_ffn_last = i;
                bool moe_ffn_done = false;
                if (!ggml_xdna_run_dense_moe_ffn(*context, graph, group.data(), glu, down_index, down, moe_ffn_last,
                                                 moe_ffn_done, error)) {
                    GGML_LOG_ERROR("%s: the dense feed-forward block %s and %s failed: %s\n", XDNA_NAME, group[0]->name,
                                   group[1]->name, error.c_str());
                    return GGML_STATUS_FAILED;
                }
                if (moe_ffn_done) {
                    i = moe_ffn_last;
                    continue;
                }
                bool fused = false;
                if (!ggml_xdna_mul_mat_glu(*context, group.data(), glu, down, fused, error)) {
                    GGML_LOG_ERROR("%s: the multiplications %s and %s with their SwiGLU failed: %s\n", XDNA_NAME,
                                   group[0]->name, group[1]->name, error.c_str());
                    return GGML_STATUS_FAILED;
                }
                if (fused) {
                    i = next_index;
                    continue;
                }
            }
        }
        // a CONCAT right after the multiplications, of the result of one of them (through a reshape) that
        // nothing else uses: that result goes straight into the CONCAT, after the rows of its first operand
        if (!ggml_xdna_shared().settings.no_fuse) {
            int next_index = i + 1;
            while (next_index < graph->n_nodes && ((graph->nodes[next_index]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                                   ggml_xdna_does_nothing(graph->nodes[next_index]))) {
                next_index++;
            }
            ggml_tensor *       concat = next_index < graph->n_nodes ? graph->nodes[next_index] : nullptr;
            const ggml_tensor * member = ggml_xdna_concat_member(graph, concat, group);
            if (member != nullptr) {
                context->redirect.active = true;
                context->redirect.member = member;
                context->redirect.data   = static_cast<float *>(concat->data) + concat->src[0]->ne[1] * concat->ne[0];
                // and the short convolution of the CONCAT with its SiLU, computed while C is read
                xdna_conv_fold      fold;
                const bool          conv        = ggml_xdna_conv_fold(graph, next_index, group, member, fold);
                const ggml_tensor * matched_gdn = nullptr;
                if (conv) {
                    ggml_xdna_conv_prepare(*context, fold);
                    context->redirect.conv_on = true;
                    context->redirect.conv    = fold;
                    if (!ggml_xdna_shared().settings.no_gdn_fold && !ggml_xdna_shared().settings.emulate &&
                        member == group[0] && ggml_xdna_shared().overlay.tile_n == 64 &&
                        ggml_xdna_use_count(graph, fold.silu) == 3 &&
                        (fold.silu->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        for (int k = next_index + 1; k < graph->n_nodes; k++) {
                            const ggml_tensor * ahead = graph->nodes[k];
                            if ((ahead->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_xdna_does_nothing(ahead)) {
                                continue;
                            }
                            if (ahead == fold.conv || ahead == fold.silu ||
                                ggml_xdna_conv_taken(ggml_xdna_shared(), ahead) ||
                                context->l2_folded_set.count(ahead) != 0 ||
                                ggml_xdna_gate_taken(ggml_xdna_shared(), ahead) ||
                                ggml_xdna_state_op_taken(ggml_xdna_shared(), ahead)) {
                                continue;
                            }
                            if (ahead->op == GGML_OP_GATED_DELTA_NET &&
                                ggml_xdna_gdn_taken(ggml_xdna_shared(), ahead)) {
                                matched_gdn = ahead;
                            }
                            break;
                        }
                        if (matched_gdn != nullptr) {
                            const auto          l2_it  = context->l2_folds.find(matched_gdn);
                            const bool          has_l2 = l2_it != context->l2_folds.end();
                            const ggml_tensor * view_q = has_l2 ? l2_it->second.q : matched_gdn->src[0];
                            const ggml_tensor * view_k = has_l2 ? l2_it->second.k : matched_gdn->src[1];
                            const ggml_tensor * view_v = matched_gdn->src[2];
                            const uint32_t      keys   = uint32_t(view_q->ne[1]);
                            const uint32_t      values = uint32_t(view_v->ne[1]);
                            const uint32_t      tokens = uint32_t(view_v->ne[2]);
                            const size_t        row_b  = size_t(fold.channels) * sizeof(float);
                            if (view_q->op == GGML_OP_VIEW && view_k->op == GGML_OP_VIEW &&
                                view_v->op == GGML_OP_VIEW && view_q->view_src == fold.silu &&
                                view_k->view_src == fold.silu && view_v->view_src == fold.silu &&
                                view_q->view_offs == 0 && view_k->view_offs == size_t(keys) * 128 * sizeof(float) &&
                                view_v->view_offs == size_t(2 * keys) * 128 * sizeof(float) &&
                                view_q->nb[1] == 128 * sizeof(float) && view_k->nb[1] == 128 * sizeof(float) &&
                                view_v->nb[1] == 128 * sizeof(float) && view_q->nb[2] == row_b &&
                                view_k->nb[2] == row_b && view_v->nb[2] == row_b &&
                                fold.channels == int64_t(2 * keys + values) * 128 && fold.tokens == int64_t(tokens) &&
                                ggml_xdna_use_count(graph, view_q) == 1 && ggml_xdna_use_count(graph, view_k) == 1 &&
                                ggml_xdna_use_count(graph, view_v) == 1 &&
                                (view_q->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                (view_k->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                (view_v->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                                xdna_shared &               shared = ggml_xdna_shared();
                                std::lock_guard<std::mutex> lock(shared.mutex);
                                if (ggml_xdna_open_runner(shared, error)) {
                                    xdna_gdn_prepack & prep = context->redirect.gdn_prepack;
                                    xdna_gemm_times    prep_times;
                                    if (shared.runner.prepare_gdn_b(tokens, keys, values, prep.b, prep.part_bytes_b,
                                                                    prep.parts, prep_times, error)) {
                                        prep.tokens                      = tokens;
                                        prep.key_heads                   = keys;
                                        prep.value_heads                 = values;
                                        prep.scale                       = 1.0f / std::sqrt(128.0f);
                                        prep.has_l2                      = has_l2;
                                        prep.l2_eps                      = has_l2 ? l2_it->second.eps : 0.0f;
                                        prep.norm_scale                  = has_l2 ? l2_it->second.factor : 1.0f;
                                        context->redirect.gdn_prepack_on = true;
                                        context->totals.plan_ms += prep_times.plan_ms;
                                    } else {
                                        error.clear();
                                        matched_gdn = nullptr;
                                    }
                                } else {
                                    error.clear();
                                    matched_gdn = nullptr;
                                }
                            } else {
                                matched_gdn = nullptr;
                            }
                        }
                    }
                }
                const bool prepacked = context->redirect.gdn_prepack_on;
                const bool ok        = ggml_xdna_mul_mat(*context, group.data(), uint32_t(group.size()), error);
                context->redirect    = xdna_backend::xdna_redirect();
                if (!ok) {
                    GGML_LOG_ERROR("%s: the multiplication %s with its CONCAT failed: %s\n", XDNA_NAME, node->name,
                                   error.c_str());
                    return GGML_STATUS_FAILED;
                }
                if (conv) {
                    // the rows of the CONCAT that only the convolution reads are not written: neither the old states nor the
                    // tokens before the last 3
                    context->conv_done.insert(fold.conv);
                    context->conv_done.insert(fold.silu);
                    context->totals.convs_fused++;
                    if (prepacked) {
                        context->prepacked_gdn = matched_gdn;
                    }
                } else {
                    ggml_xdna_concat_head(concat);
                }
                context->totals.concats_fused++;
                i = next_index;
                continue;
            }
        }
        // a residual ADD right after a lone multiplication on the NPU of the prompts, of its result (or a
        // reshape of it) that nothing else uses: computed while its C is read, into the result of the ADD
        if (group.size() == 1 && !ggml_xdna_shared().settings.no_fuse && !ggml_xdna_shared().settings.emulate &&
            ggml_is_contiguous(group[0]) && (group[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            int next_index = i + 1;
            while (next_index < graph->n_nodes && ((graph->nodes[next_index]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                                   ggml_xdna_does_nothing(graph->nodes[next_index]))) {
                next_index++;
            }
            ggml_tensor *       add   = next_index < graph->n_nodes ? graph->nodes[next_index] : nullptr;
            const ggml_tensor * rows  = group[0]->src[1];
            const uint64_t      count = uint64_t(rows->ne[1]) * uint64_t(rows->ne[2]) * uint64_t(rows->ne[3]);
            int                 side  = -1;  // the operand of the ADD that is the result of the multiplication
            if (add != nullptr && add->op == GGML_OP_ADD && ggml_xdna_add_taken(ggml_xdna_shared(), add) &&
                add->data != nullptr && !ggml_xdna_is_shared_gate(group[0]->src[0]) &&
                (!ggml_xdna_by_rows(ggml_xdna_shared(), count, uint32_t(group[0]->src[0]->ne[0])) ||
                 (ggml_xdna_moe_active_for_rows(ggml_xdna_shared(), count) &&
                  !ggml_xdna_shared().settings.no_moe_dense && !ggml_xdna_shared().settings.moe_gemv &&
                  count <= UINT32_MAX &&
                  ggml_xdna_moe_dense_fits(ggml_xdna_shared(), group[0]->src[0], uint32_t(count), false))) &&
                ggml_xdna_use_count(graph, group[0]) == 1) {
                for (int operand = 0; operand < 2; operand++) {
                    const ggml_tensor * source = add->src[operand];
                    if (ggml_xdna_through_reshapes(source) != group[0]) {
                        continue;
                    }
                    bool alone = true;  // every reshape between them used only on the way to the ADD
                    for (const ggml_tensor * step = source; step != group[0]; step = step->src[0]) {
                        alone = alone && ggml_xdna_use_count(graph, step) == 1 &&
                                (step->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
                    }
                    if (alone && add->src[1 - operand]->data != nullptr) {
                        side = operand;
                    }
                }
            }
            if (side >= 0) {
                context->residual.active  = true;
                context->residual.dst     = static_cast<float *>(add->data);
                context->residual.product = static_cast<const float *>(group[0]->data);
                context->residual.also    = static_cast<const float *>(add->src[1 - side]->data);
                const bool ok             = ggml_xdna_mul_mat(*context, group.data(), 1, error);
                context->residual         = xdna_backend::xdna_residual();
                if (!ok) {
                    GGML_LOG_ERROR("%s: the multiplication %s with its ADD failed: %s\n", XDNA_NAME, node->name,
                                   error.c_str());
                    return GGML_STATUS_FAILED;
                }
                context->totals.adds_fused++;
                i = next_index;
                continue;
            }
        }
        if (!ggml_xdna_mul_mat(*context, group.data(), uint32_t(group.size()), error)) {
            GGML_LOG_ERROR("%s: the multiplication %s failed: %s\n", XDNA_NAME, node->name, error.c_str());
            return GGML_STATUS_FAILED;
        }
    }
    context->normed = xdna_backend::xdna_normed();
    ggml_xdna_drain_early_packed(ggml_xdna_shared(), *context);
    return GGML_STATUS_SUCCESS;
}

// llama.cpp looks for it by name in the registry of every backend
void ggml_xdna_set_threads(ggml_backend_t backend, int threads) {
    static_cast<xdna_backend *>(backend->context)->threads = threads;
}

ggml_guid_t ggml_xdna_guid() {
    static ggml_guid guid = { 0x58, 0x44, 0x4e, 0x41, 0x32, 0x9c, 0x4b, 0x07,
                              0xb1, 0x6e, 0x2d, 0xf3, 0x85, 0x1a, 0xc4, 0x70 };
    return &guid;
}

//
// Buffers: host memory, as the ones of the processor
//

const char * ggml_xdna_buffer_type_name(ggml_backend_buffer_type_t type) {
    GGML_UNUSED(type);
    return ggml_xdna_shared().device_name.c_str();
}

void * ggml_xdna_buffer_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

void ggml_xdna_forget_buffer(ggml_backend_buffer_t buffer) {
    xdna_shared & shared = ggml_xdna_shared();
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        if (buffer->size > 0 && --shared.live_buffers <= 0) {
            shared.live_buffers = 0;
            shared.moe_seen.store(false);
        }
        const bool      free_all     = shared.live_buffers == 0 && buffer->size > 0;
        const uintptr_t base         = reinterpret_cast<uintptr_t>(buffer->context);
        auto            in_buffer_fn = [base, buffer](const void * ptr) {
            const uintptr_t data = reinterpret_cast<uintptr_t>(ptr);
            return (data & XDNA_WEIGHT_VIEW_KEY_TAG) == 0 && data >= base && data - base < buffer->size;
        };
        for (uint32_t s = 0; s < 2; s++) {
            bool inside = false;
            for (const void * weights : shared.stream_keys[s]) {
                inside = inside || in_buffer_fn(weights);
            }
            if (inside || free_all) {
                ggml_xdna_free_matrix(shared, shared.stream_matrices[s]);
                shared.stream_keys[s].clear();
            }
        }
        for (auto at = shared.prompt_cached.begin(); at != shared.prompt_cached.end();) {
            if (free_all || in_buffer_fn(*at)) {
                at = shared.prompt_cached.erase(at);
            } else {
                ++at;
            }
        }
        for (auto at = shared.gemv_cached.begin(); at != shared.gemv_cached.end();) {
            if (free_all || in_buffer_fn(*at)) {
                at = shared.gemv_cached.erase(at);
            } else {
                ++at;
            }
        }
        for (auto at = shared.matrices_map.begin(); at != shared.matrices_map.end();) {
            bool inside = free_all;
            for (const void * weights : at->first) {
                inside = inside || in_buffer_fn(weights);
            }
            if (inside) {
                uint64_t bytes = 0;
                for (const xdna_piece & piece : at->second.pieces) {
                    bytes += piece.weights.buffer.size;
                }
                shared.cached_prompt_bytes =
                    shared.cached_prompt_bytes > bytes ? shared.cached_prompt_bytes - bytes : 0;
                ggml_xdna_free_matrix(shared, at->second);
                at = shared.matrices_map.erase(at);
            } else {
                ++at;
            }
        }
        for (auto at = shared.gemv_matrices.begin(); at != shared.gemv_matrices.end();) {
            bool inside = free_all;
            for (const void * weights : at->first) {
                inside = inside || in_buffer_fn(weights);
            }
            if (inside) {
                const uint64_t bytes      = at->second.weights.buffer.size + at->second.chain_weights.buffer.size;
                shared.cached_chain_bytes = shared.cached_chain_bytes > bytes ? shared.cached_chain_bytes - bytes : 0;
                ggml_xdna_free_gemv_matrix(shared, at->second);
                at = shared.gemv_matrices.erase(at);
            } else {
                ++at;
            }
        }
        for (auto at = shared.moe_matrices_map.begin(); at != shared.moe_matrices_map.end();) {
            bool inside = free_all;
            for (const void * weights : at->first) {
                inside = inside || in_buffer_fn(weights);
            }
            if (inside) {
                shared.runner.free_moe_weights(at->second);
                at = shared.moe_matrices_map.erase(at);
            } else {
                ++at;
            }
        }
        if (free_all || ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            for (auto & entry : shared.linear_map) {
                shared.runner.free_chain_weights(entry.second);
            }
            shared.linear_map.clear();
        }
        ggml_xdna_close_if_idle(shared);
    }
}

void ggml_xdna_buffer_free(ggml_backend_buffer_t buffer) {
    ggml_xdna_forget_buffer(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

// a buffer over memory of others (buffer_from_host_ptr: the mapping of the file of a model): what the
// NPU kept of its weights goes, the memory stays
void ggml_xdna_buffer_free_foreign(ggml_backend_buffer_t buffer) {
    {
        xdna_shared &               shared = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.foreign_mappings.erase(buffer->context);
    }
    ggml_xdna_forget_buffer(buffer);
}

void ggml_xdna_buffer_memset_tensor(ggml_backend_buffer_t buffer,
                                    struct ggml_tensor *  tensor,
                                    uint8_t               value,
                                    size_t                offset,
                                    size_t                size) {
    GGML_UNUSED(buffer);
    std::memset(static_cast<char *>(tensor->data) + offset, value, size);
}

void ggml_xdna_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                 struct ggml_tensor *  tensor,
                                 const void *          data,
                                 size_t                offset,
                                 size_t                size) {
    GGML_UNUSED(buffer);
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

void ggml_xdna_buffer_get_tensor(ggml_backend_buffer_t      buffer,
                                 const struct ggml_tensor * tensor,
                                 void *                     data,
                                 size_t                     offset,
                                 size_t                     size) {
    GGML_UNUSED(buffer);
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

bool ggml_xdna_buffer_copy_tensor(ggml_backend_buffer_t      buffer,
                                  const struct ggml_tensor * from,
                                  struct ggml_tensor *       to) {
    GGML_UNUSED(buffer);
    if (!ggml_backend_buffer_is_host(from->buffer)) {
        return false;
    }
    std::memcpy(to->data, from->data, ggml_nbytes(from));
    return true;
}

void ggml_xdna_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::memset(buffer->context, value, buffer->size);
}

ggml_backend_buffer_t ggml_xdna_buffer_type_alloc(ggml_backend_buffer_type_t type, size_t size) {
    void * data = ggml_aligned_malloc(size);
    if (data == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate a buffer of %zu bytes\n", XDNA_NAME, size);
        return nullptr;
    }
    struct ggml_backend_buffer_i interface = {};
    interface.free_buffer                  = ggml_xdna_buffer_free;
    interface.get_base                     = ggml_xdna_buffer_base;
    interface.memset_tensor                = ggml_xdna_buffer_memset_tensor;
    interface.set_tensor                   = ggml_xdna_buffer_set_tensor;
    interface.get_tensor                   = ggml_xdna_buffer_get_tensor;
    interface.cpy_tensor                   = ggml_xdna_buffer_copy_tensor;
    interface.clear                        = ggml_xdna_buffer_clear;
    if (size > 0) {
        xdna_shared &               shared = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.live_buffers++;
    }
    return ggml_backend_buffer_init(type, interface, data, size);
}

size_t ggml_xdna_buffer_type_alignment(ggml_backend_buffer_type_t type) {
    GGML_UNUSED(type);
    return TENSOR_ALIGNMENT;
}

// the weights of a model straight in the mapping of its file, as the CPU backend keeps them, instead of
// copied into a buffer of this backend: llama.cpp asks for it when the model is mapped (its default) and the device says
// it can (buffer_from_host_ptr). The original weights are then pages of the file, which the system can take back,
// instead of anonymous memory beside the copies the NPU reads: 2.6 GB less with Qwen3.5 4B Q4_K_M. The backend only reads
// them, to convert them. The tensors keep their places in the file, as llama.cpp gives them.
ggml_backend_buffer_t ggml_xdna_device_buffer_from_host_ptr(ggml_backend_dev_t device,
                                                            void *             data,
                                                            size_t             size,
                                                            size_t             max_tensor_size) {
    GGML_UNUSED(device);
    GGML_UNUSED(max_tensor_size);
    struct ggml_backend_buffer_i interface = {};
    interface.free_buffer                  = ggml_xdna_buffer_free_foreign;
    interface.get_base                     = ggml_xdna_buffer_base;
    interface.memset_tensor                = ggml_xdna_buffer_memset_tensor;
    interface.set_tensor                   = ggml_xdna_buffer_set_tensor;
    interface.get_tensor                   = ggml_xdna_buffer_get_tensor;
    interface.cpy_tensor                   = ggml_xdna_buffer_copy_tensor;
    interface.clear                        = ggml_xdna_buffer_clear;
    if (size > 0) {
        const bool                  read_only_shared = ggml_xdna_is_read_only_shared_mapping(data, size);
        xdna_shared &               shared           = ggml_xdna_shared();
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.live_buffers++;
        shared.foreign_mappings[data] = { size, read_only_shared };
    }
    return ggml_backend_buffer_init(ggml_xdna_buffer_type(), interface, data, size);
}

bool ggml_xdna_buffer_type_is_host(ggml_backend_buffer_type_t type) {
    GGML_UNUSED(type);
    return true;
}

//
// Device
//

const char * ggml_xdna_device_name(ggml_backend_dev_t device) {
    GGML_UNUSED(device);
    return ggml_xdna_shared().device_name.c_str();
}

const char * ggml_xdna_device_description(ggml_backend_dev_t device) {
    GGML_UNUSED(device);
    return ggml_xdna_shared().description.c_str();
}

void ggml_xdna_device_memory(ggml_backend_dev_t device, size_t * free_bytes, size_t * total) {
    GGML_UNUSED(device);
    const xdna_shared & shared    = ggml_xdna_shared();
    const long          pages     = sysconf(_SC_PHYS_PAGES);
    const long          page_size = sysconf(_SC_PAGE_SIZE);
    uint64_t            ram_total = pages > 0 && page_size > 0 ? uint64_t(pages) * uint64_t(page_size) : (8ull << 30);
    uint64_t            ram_avail = 0;
    std::ifstream       meminfo("/proc/meminfo");
    std::string         line;
    while (std::getline(meminfo, line)) {
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1) {
            ram_avail = uint64_t(kb) * 1024ull;
            break;
        }
    }
    if (ram_avail == 0) {
        const long av_pages = sysconf(_SC_AVPHYS_PAGES);
        ram_avail           = av_pages > 0 && page_size > 0 ? uint64_t(av_pages) * uint64_t(page_size) : ram_total;
    }
    const uint64_t budget_total = shared.settings.weights_limit_explicit && shared.settings.weights_limit > 0 ?
                                      shared.settings.weights_limit :
                                      ram_total;
    *total                      = size_t(budget_total);
    *free_bytes                 = size_t(std::min(budget_total, ram_avail));
}

enum ggml_backend_dev_type ggml_xdna_device_type(ggml_backend_dev_t device) {
    GGML_UNUSED(device);
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}

void ggml_xdna_device_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    const xdna_shared & shared = ggml_xdna_shared();
    *props                     = {};
    props->name                = ggml_xdna_device_name(device);
    props->description         = ggml_xdna_device_description(device);
    props->device_id           = shared.device_id.empty() ? nullptr : shared.device_id.c_str();
    props->type                = ggml_xdna_device_type(device);
    ggml_xdna_device_memory(device, &props->memory_free, &props->memory_total);
    props->caps.mmap_support         = true;
    props->caps.buffer_from_host_ptr = !shared.settings.copy_weights;
}

ggml_backend_t ggml_xdna_device_init(ggml_backend_dev_t device, const char * params) {
    GGML_UNUSED(params);
    xdna_shared & shared = ggml_xdna_shared();
    if (!shared.usable) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        std::string                 error;
        if (!shared.settings.emulate && !ggml_xdna_open_runner(shared, error)) {
            GGML_LOG_ERROR("%s: cannot use the NPU: %s\n", XDNA_NAME, error.c_str());
            return nullptr;
        }
        shared.backends++;
    }

    struct ggml_backend_i interface = {};
    interface.get_name              = ggml_xdna_backend_name;
    interface.free                  = ggml_xdna_backend_free;
    interface.graph_compute         = ggml_xdna_graph_compute;

    ggml_backend_t backend = new ggml_backend;
    backend->guid          = ggml_xdna_guid();
    backend->iface         = interface;
    backend->device        = device;
    backend->context       = new xdna_backend;
    return backend;
}

bool ggml_xdna_device_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * node) {
    GGML_UNUSED(device);
    if (ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr) {
        return false;
    }
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_MUL_MAT:
            return ggml_xdna_mul_mat_taken(ggml_xdna_shared(), node);
        case GGML_OP_MUL_MAT_ID:
            return ggml_xdna_moe_taken(ggml_xdna_shared(), node);
        case GGML_OP_GLU:
            return !ggml_xdna_shared().settings.no_glu && ggml_xdna_glu_taken(node);
        case GGML_OP_ADD:
            return (!ggml_xdna_shared().settings.no_fuse && ggml_xdna_add_taken(ggml_xdna_shared(), node)) ||
                   ggml_xdna_linear_taken(ggml_xdna_shared(), node) || ggml_xdna_gate_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_moe_tail_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_CONCAT:
            return !ggml_xdna_shared().settings.no_fuse && ggml_xdna_concat_taken(ggml_xdna_shared(), node);
        case GGML_OP_GET_ROWS:
            return (!ggml_xdna_shared().settings.no_fuse && ggml_xdna_rows_taken(node)) ||
                   ggml_xdna_state_op_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_RMS_NORM:
            return (!ggml_xdna_shared().settings.no_fuse && ggml_xdna_rms_norm_taken(node)) ||
                   ggml_xdna_linear_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_gated_taken(ggml_xdna_shared(), node) || ggml_xdna_l2_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_MUL:
            return (!ggml_xdna_shared().settings.no_fuse && ggml_xdna_norm_weights_of(node) != nullptr) ||
                   ggml_xdna_linear_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_gated_taken(ggml_xdna_shared(), node) || ggml_xdna_gate_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_moe_tail_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_shared_gate_op_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_attn_gate_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_GATED_DELTA_NET:
            return ggml_xdna_gdn_taken(ggml_xdna_shared(), node) || ggml_xdna_linear_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_xdna_attn_taken(ggml_xdna_shared(), node) || ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        // the other operations of a layer of linear attention while a token is generated
        case GGML_OP_CPY:
            return ggml_xdna_linear_taken(ggml_xdna_shared(), node) || ggml_xdna_conv_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_state_op_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_SSM_CONV:
            return ggml_xdna_linear_taken(ggml_xdna_shared(), node) || ggml_xdna_conv_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_SCALE:
            return ggml_xdna_linear_taken(ggml_xdna_shared(), node) || ggml_xdna_l2_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_moe_amax_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_state_op_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_UNARY:
            return ggml_xdna_linear_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_gated_taken(ggml_xdna_shared(), node) || ggml_xdna_gate_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_conv_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_shared_gate_op_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_moe_amax_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_attn_gate_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_LOG:
        case GGML_OP_POOL_1D:
        case GGML_OP_CLAMP:
        case GGML_OP_DIV:
            return ggml_xdna_moe_amax_taken(ggml_xdna_shared(), node) ||
                   ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ROPE:
        case GGML_OP_SET_ROWS:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
            return ggml_xdna_full_op_taken(ggml_xdna_shared(), node);
        default:
            return false;
    }
}

// its buffers are host memory, and so are the ones it can work with
bool ggml_xdna_device_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t type) {
    GGML_UNUSED(device);
    return ggml_backend_buft_is_host(type);
}

ggml_backend_buffer_type_t ggml_xdna_device_buffer_type(ggml_backend_dev_t device) {
    GGML_UNUSED(device);
    return ggml_xdna_buffer_type();
}

ggml_backend_dev_t ggml_xdna_device() {
    static struct ggml_backend_device device = [] {
        struct ggml_backend_device new_obj = {};
        new_obj.iface.get_name             = ggml_xdna_device_name;
        new_obj.iface.get_description      = ggml_xdna_device_description;
        new_obj.iface.get_memory           = ggml_xdna_device_memory;
        new_obj.iface.get_type             = ggml_xdna_device_type;
        new_obj.iface.get_props            = ggml_xdna_device_props;
        new_obj.iface.init_backend         = ggml_xdna_device_init;
        new_obj.iface.get_buffer_type      = ggml_xdna_device_buffer_type;
        new_obj.iface.supports_op          = ggml_xdna_device_supports_op;
        new_obj.iface.supports_buft        = ggml_xdna_device_supports_buft;
        new_obj.iface.buffer_from_host_ptr = ggml_xdna_device_buffer_from_host_ptr;
        new_obj.reg                        = ggml_backend_xdna_reg();
        return new_obj;
    }();
    return &device;
}

ggml_backend_buffer_type_t ggml_xdna_buffer_type() {
    static struct ggml_backend_buffer_type type = [] {
        struct ggml_backend_buffer_type new_obj = {};
        new_obj.iface.get_name                  = ggml_xdna_buffer_type_name;
        new_obj.iface.alloc_buffer              = ggml_xdna_buffer_type_alloc;
        new_obj.iface.get_alignment             = ggml_xdna_buffer_type_alignment;
        new_obj.iface.is_host                   = ggml_xdna_buffer_type_is_host;
        new_obj.device                          = ggml_xdna_device();
        return new_obj;
    }();
    return &type;
}

//
// Registry
//

const char * ggml_xdna_reg_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_XDNA_NAME;
}

size_t ggml_xdna_reg_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return ggml_xdna_shared().usable ? 1 : 0;
}

ggml_backend_dev_t ggml_xdna_reg_device(ggml_backend_reg_t reg, size_t index) {
    GGML_UNUSED(reg);
    if (index != 0 || !ggml_xdna_shared().usable) {
        return nullptr;
    }
    return ggml_xdna_device();
}

void * ggml_xdna_reg_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (std::strcmp(name, "ggml_backend_set_n_threads") == 0) {
        ggml_backend_set_n_threads_t function = ggml_xdna_set_threads;
        return reinterpret_cast<void *>(function);
    }
    return nullptr;
}

}  // namespace

ggml_backend_t ggml_backend_xdna_init(size_t device) {
    if (device != 0 || !ggml_xdna_shared().usable) {
        return nullptr;
    }
    return ggml_xdna_device_init(ggml_xdna_device(), nullptr);
}

bool ggml_backend_is_xdna(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_xdna_guid());
}

int ggml_backend_xdna_get_device_count(void) {
    return ggml_xdna_shared().usable ? 1 : 0;
}

ggml_backend_buffer_type_t ggml_backend_xdna_buffer_type(size_t device) {
    if (device != 0 || !ggml_xdna_shared().usable) {
        return nullptr;
    }
    return ggml_xdna_buffer_type();
}

ggml_backend_reg_t ggml_backend_xdna_reg(void) {
    static struct ggml_backend_reg reg = [] {
        struct ggml_backend_reg new_obj = {};
        new_obj.api_version             = GGML_BACKEND_API_VERSION;
        new_obj.iface.get_name          = ggml_xdna_reg_name;
        new_obj.iface.get_device_count  = ggml_xdna_reg_device_count;
        new_obj.iface.get_device        = ggml_xdna_reg_device;
        new_obj.iface.get_proc_address  = ggml_xdna_reg_proc_address;
        return new_obj;
    }();
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_xdna_reg)
