#include "xdna-chain.h"

#include "xdna-bfp16.h"
#include "xdna-insts.h"
#include "xdna-workers.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

const uint32_t XDNA_MANIFEST_VERSION = 9;
const uint32_t XDNA_MAX_STREAMS      = 64;
const uint32_t XDNA_BLOCK            = 8;     // values that share an exponent
const uint32_t XDNA_BLOCK_BYTES      = 9;     // and the bytes they take
const uint32_t XDNA_GROUP_OUTPUTS    = 8;     // outputs of a group of sums, and of a piece
const uint32_t XDNA_GROUPS_OUT       = 4;     // groups of a block of a stream
const uint32_t XDNA_BLOCK_OUTPUTS    = XDNA_GROUP_OUTPUTS * XDNA_GROUPS_OUT;
const uint32_t XDNA_SUPER            = 256;   // values of K of a tile, and of a block of the formats of ggml
const uint32_t XDNA_CORE_BYTES       = 4608;  // the half of an object that a core takes, as the kernel has it
const uint32_t XDNA_CHUNK            = XDNA_CORE_BYTES / sizeof(float);  // floats of X (or h) of a core in an object
const uint32_t XDNA_CHUNK_GROUPS     = XDNA_CHUNK / XDNA_BLOCK;          // and its groups of 8
const uint32_t XDNA_ROW_FLOATS  = XDNA_GROUPS_OUT * XDNA_GROUP_OUTPUTS;  // floats of an object of Y: a row of a block
    // (version 7; with version 6, the block with room
    // for 8 rows, [4 groups][8 rows][8 outputs])
const uint32_t XDNA_PARAMS_ROWS = 5;        // the parameters: a row per phase and one with the number of phases
const uint32_t XDNA_PARAMS_COLUMNS = 32;
const uint32_t XDNA_RESIDUAL_MAX   = 320;   // floats of the residual (and of h) that core 0 keeps per stream
const uint32_t XDNA_GATE_MAX       = 1024;  // and of the gate
const uint64_t XDNA_PAGE           = 4096;

// buffers of a command
const uint32_t XDNA_BUFFER_IO      = 0;
const uint32_t XDNA_BUFFER_WEIGHTS = 1;  // of the first matrix

// items of a row of the parameters (see the kernel)
const uint32_t XDNA_ITEM_PROLOGUE   = 0;
const uint32_t XDNA_ITEM_OBJECTS    = 1;
const uint32_t XDNA_ITEM_ROWS       = 2;
const uint32_t XDNA_ITEM_TILES      = 3;
const uint32_t XDNA_ITEM_EPILOGUE   = 4;
const uint32_t XDNA_ITEM_RESIDUAL   = 5;
const uint32_t XDNA_ITEM_EPS        = 6;
const uint32_t XDNA_ITEM_VALUES     = 7;
const uint32_t XDNA_ITEM_SEGMENTS   = 8;   // and 4 per segment: blocks, objects of a block, format, 0
const uint32_t XDNA_ITEM_RECURRENCE = 24;  // version 8: objects of the states of a core for the recurrence (0: none)
const uint32_t XDNA_ITEM_INVERSE    = 25;  // version 8: 1 / K, for the mean of the squares of an RMS norm (a float)
const uint32_t XDNA_ITEM_LINEAR     = 26;  // version 9: 1 in a phase of a whole layer of linear attention
const uint32_t XDNA_PROLOGUE_LINEAR = 3;   // version 9: the prologue of such a phase, copied from X[1] on
// version 9: the objects of the prologue of a phase of linear attention (the kernel says what is where): X[1] and X[2]
// from the host every token, X[3] from the matrix of the phase; in the half of every core, in bytes
const uint32_t XDNA_LINEAR_OBJECTS  = 3;
const uint32_t XDNA_LINEAR_INPUT    = 64;    // X[1], core 1: x of the 512 channels of the pair, bf16
const uint32_t XDNA_LINEAR_STATES   = 1088;  // and their 3 old states by tap, [3][512] bf16
const uint32_t XDNA_LINEAR_Z        = 256;   // X[2], core 1: z of head s + 16, then of head s, bf16 (bytes of one)
const uint32_t XDNA_LINEAR_WEIGHTS = 256;  // X[3], core 1: the weights of the gated norm, then those of the convolution
const uint32_t XDNA_LINEAR_CHANNELS = 512;  // channels of a pair
const uint32_t XDNA_LINEAR_SCALARS  = 5;    // X[1]: beta, e^g, beta e^g, E, eps of the L2 norms

// the recurrence (version 8): rows of the state of a head, and its rows and objects in the half of an object of a core
const uint32_t XDNA_RECURRENCE_DIM       = XDNA_CHAIN_RECURRENCE_DIM;
const uint32_t XDNA_RECURRENCE_ROW_BYTES = XDNA_RECURRENCE_DIM * sizeof(float);
const uint32_t XDNA_RECURRENCE_ROWS      = XDNA_CORE_BYTES / XDNA_RECURRENCE_ROW_BYTES;                            // 9
const uint32_t XDNA_RECURRENCE_OBJECTS = (XDNA_RECURRENCE_DIM + XDNA_RECURRENCE_ROWS - 1) / XDNA_RECURRENCE_ROWS;  // 15
const uint64_t XDNA_RECURRENCE_HEAD    = uint64_t(XDNA_RECURRENCE_DIM) * XDNA_RECURRENCE_ROW_BYTES;  // 64 KB
// the floats of the inputs of a head in its object: q, k, beta v, the decay e^g and beta e^g (the kernel takes delta =
// beta v[j] - beta e^g (row . k), with the row before its decay)
const uint32_t XDNA_RECURRENCE_Q       = 0;
const uint32_t XDNA_RECURRENCE_K       = 128;
const uint32_t XDNA_RECURRENCE_BETA_V  = 256;
const uint32_t XDNA_RECURRENCE_DECAY   = 384;
const uint32_t XDNA_RECURRENCE_BETA_DECAY = 385;
const uint32_t XDNA_BUFFERS_MAX           = 5;  // of a command: the one of the host, the matrices and the states

// puts a stream at its number, growing the list
bool xdna_chain_set_stream(std::vector<xdna_overlay_stream> & streams,
                           uint32_t                           number,
                           uint32_t                           column,
                           uint32_t                           channel) {
    if (number >= XDNA_MAX_STREAMS || column > 255 || channel > 255) {
        return false;
    }
    if (streams.size() <= number) {
        streams.resize(number + 1, xdna_overlay_stream{ 255, 255 });
    }
    streams[number] = { uint8_t(column), uint8_t(channel) };
    return true;
}

bool xdna_chain_complete(const std::vector<xdna_overlay_stream> & streams) {
    for (const xdna_overlay_stream & stream : streams) {
        if (stream.column == 255) {
            return false;
        }
    }
    return !streams.empty();
}

uint64_t xdna_chain_round_up(uint64_t value, uint64_t step) {
    return (value + step - 1) / step * step;
}

// bytes of a row of k values in format as the host gives it: floats for bfp16, blocks of ggml otherwise
uint64_t xdna_chain_row_bytes(uint32_t k, xdna_gemv_format format) {
    if (format == XDNA_GEMV_FORMAT_BFP16) {
        return uint64_t(k) * sizeof(float);
    }
    if (format == XDNA_GEMV_FORMAT_Q8_0) {
        return uint64_t(k) / 32 * 34;
    }
    if (format == XDNA_GEMV_FORMAT_Q5_1) {
        return uint64_t(k) / 32 * 24;
    }
    return uint64_t(k) / XDNA_SUPER * xdna_gemv_block_bytes(format);
}

// bytes of a group of 8 values of K of X in bfp16: its rows, padded to a multiple of 4
uint32_t xdna_chain_group_bytes_x(uint32_t rows) {
    return (rows * XDNA_BLOCK_BYTES + 3) / 4 * 4;
}

// the objects of a chunk of floats of every core for half values of K of a core
uint32_t xdna_chain_chunks(uint32_t half) {
    return (half + XDNA_CHUNK - 1) / XDNA_CHUNK;
}

std::string xdna_chain_phase_text(uint32_t phase) {
    return "phase " + std::to_string(phase) + " of the command";
}

bool xdna_chain_read_u32(std::istringstream & words, uint32_t & out) {
    std::string token;
    if (!(words >> token) || token.empty()) {
        return false;
    }
    uint64_t value = 0;
    for (char ch : token) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        value = value * 10 + uint64_t(ch - '0');
        if (value > UINT32_MAX) {
            return false;
        }
    }
    out = uint32_t(value);
    return true;
}

bool xdna_chain_no_extra(std::istringstream & words) {
    std::string extra;
    return !(words >> extra);
}

}  // namespace

uint32_t xdna_gemv_manifest_version(const std::string & path) {
    std::ifstream file(path);
    std::string   line;
    while (std::getline(file, line)) {
        std::istringstream words(line);
        std::string        key;
        uint32_t           version = 0;
        if ((words >> key) && key == "xdna2-gemv" && xdna_chain_read_u32(words, version) &&
            xdna_chain_no_extra(words)) {
            return version;
        }
    }
    return 0;
}

bool xdna_chain_overlay::load(const std::string & path, std::string & error) {
    std::ifstream file(path);
    if (!file) {
        error = "cannot open the manifest " + path;
        return false;
    }
    *this = xdna_chain_overlay();

    bool        has_version = false;
    std::string line;
    uint32_t    line_number = 0;
    while (std::getline(file, line)) {
        line_number++;
        std::istringstream words(line);
        std::string        key;
        if (!(words >> key) || key[0] == '#') {
            continue;
        }
        bool ok = true;
        if (key == "xdna2-gemv") {
            uint32_t version = 0;
            ok               = xdna_chain_read_u32(words, version) && xdna_chain_no_extra(words);
            if (ok && version != XDNA_MANIFEST_VERSION) {
                error = "the manifest " + path + " is of version " + std::to_string(version) +
                        ", and this build takes the " + "chained overlay of version " +
                        std::to_string(XDNA_MANIFEST_VERSION) + ": build it again (gemv_chain.py)";
                return false;
            }
            has_version = ok;
        } else if (key == "array") {
            ok = xdna_chain_read_u32(words, columns) && xdna_chain_read_u32(words, rows) &&
                 xdna_chain_read_u32(words, memory_rows) && columns <= 64 && rows <= 32 && memory_rows <= 8 &&
                 xdna_chain_no_extra(words);
        } else if (key == "kernel") {
            ok = bool(words >> kernel) && xdna_chain_no_extra(words);
        } else if (key == "object") {
            ok = xdna_chain_read_u32(words, object_bytes) && xdna_chain_read_u32(words, core_bytes) &&
                 object_bytes <= (1u << 20) && core_bytes <= (1u << 20) && xdna_chain_no_extra(words);
        } else if (key == "x") {
            ok = xdna_chain_read_u32(words, kept_x) && kept_x <= (1u << 20) && xdna_chain_no_extra(words);
        } else if (key == "segments") {
            ok = xdna_chain_read_u32(words, n_segments) && n_segments >= 1 && n_segments <= XDNA_CHAIN_SEGMENTS_MAX &&
                 xdna_chain_no_extra(words);
        } else if (key == "phases") {
            ok = xdna_chain_read_u32(words, n_phases) && n_phases >= 1 && n_phases <= XDNA_CHAIN_PHASES_MAX &&
                 xdna_chain_no_extra(words);
        } else if (key == "formats") {
            std::string name;
            while (ok && (words >> name)) {
                xdna_gemv_format format = XDNA_GEMV_FORMAT_BFP16;
                ok                      = xdna_gemv_format_from_name(name, format);
                formats |= ok ? 1u << uint32_t(format) : 0u;
            }
        } else if (key == "stream") {
            std::string name;
            uint32_t    number  = 0;
            uint32_t    column  = 0;
            uint32_t    channel = 0;
            ok = bool(words >> name) && xdna_chain_read_u32(words, number) && xdna_chain_read_u32(words, column) &&
                 xdna_chain_read_u32(words, channel) && (name == "W" || name == "Y") && xdna_chain_no_extra(words) &&
                 xdna_chain_set_stream(name == "W" ? streams_w : streams_y, number, column, channel);
        } else {
            ok = false;
        }
        if (!ok) {
            error = "line " + std::to_string(line_number) + " of the manifest " + path + " is not understood";
            return false;
        }
    }
    if (!has_version || columns == 0 || kernel.empty() || object_bytes == 0 || kept_x == 0 || n_segments == 0 ||
        n_phases == 0 || !takes(XDNA_GEMV_FORMAT_BFP16) || !xdna_chain_complete(streams_w) ||
        !xdna_chain_complete(streams_y)) {
        error = "the manifest " + path + " is not complete";
        return false;
    }
    // an object is the halves of the two cores of a pair, which the kernel takes as 4608 bytes; X has room for one
    if (streams_w.size() != streams_y.size() || core_bytes != XDNA_CORE_BYTES || object_bytes != 2 * core_bytes ||
        kept_x < core_bytes) {
        error = "the manifest " + path + " does not describe a chained overlay for generating tokens";
        return false;
    }
    return true;
}

bool xdna_chain_matrix_shape(const xdna_chain_overlay & overlay,
                             uint32_t                   k,
                             const xdna_gemv_part *     parts,
                             uint32_t                   in_parts,
                             xdna_chain_matrix &        matrix,
                             std::string &              error) {
    const uint64_t streams = overlay.n_streams();
    if (k == 0 || streams == 0) {
        error = "the matrix of weights is empty";
        return false;
    }
    if (in_parts == 0 || in_parts > XDNA_GEMV_SEGMENTS_MAX) {
        error = "a matrix of the chained overlay has 1 to " + std::to_string(XDNA_GEMV_SEGMENTS_MAX) + " segments";
        return false;
    }
    const uint64_t padded_k = xdna_chain_round_up(k, 2 * XDNA_SUPER);
    matrix                  = xdna_chain_matrix();
    matrix.k                = k;
    matrix.padded_k         = uint32_t(padded_k);
    matrix.tiles_core       = uint32_t(padded_k / (2 * XDNA_SUPER));
    matrix.n_segments       = in_parts;
    uint64_t first          = 0;
    uint64_t part_w         = 0;
    for (uint32_t i = 0; i < in_parts; i++) {
        const xdna_gemv_part & part = parts[i];
        if (!overlay.takes(part.format) || part.outputs == 0) {
            error = "the chained overlay does not take this format of weights";
            return false;
        }
        const uint32_t step_k =
            (part.format == XDNA_GEMV_FORMAT_Q8_0 || part.format == XDNA_GEMV_FORMAT_Q5_1) ? 32u : XDNA_SUPER;
        if (part.format != XDNA_GEMV_FORMAT_BFP16 && k % step_k != 0) {
            error = "weights in the formats of ggml come in blocks of 256 (or 32 for Q8_0 and Q5_1) values of K";
            return false;
        }
        // a block of a core: its 4 groups of 8 outputs by its tiles of K, a piece each; the blocks of the segment one after
        // the other, in whole halves of objects
        const uint64_t core_block = uint64_t(XDNA_GROUPS_OUT) * matrix.tiles_core * xdna_gemv_piece_bytes(part.format);
        xdna_chain_segment & segment = matrix.segments[i];
        segment.format               = part.format;
        segment.outputs              = part.outputs;
        segment.padded               = uint32_t(xdna_chain_round_up(part.outputs, streams * XDNA_BLOCK_OUTPUTS));
        segment.first                = uint32_t(first);
        segment.blocks               = uint32_t(segment.padded / (streams * XDNA_BLOCK_OUTPUTS));
        segment.core_block           = core_block;
        const uint64_t objects       = (segment.blocks * core_block + overlay.core_bytes - 1) / overlay.core_bytes;
        if (objects > 0x7fffffffu) {
            error = "the matrix of weights is too large";
            return false;
        }
        segment.objects  = uint32_t(objects);
        segment.offset_w = part_w;
        first += part.outputs;
        part_w += uint64_t(segment.objects) * overlay.object_bytes;
    }
    if (padded_k > 0x40000000u || first > 0x40000000u) {
        error = "the matrix of weights is too large";
        return false;
    }
    matrix.n       = uint32_t(first);
    matrix.part_w  = part_w;
    matrix.bytes_w = streams * part_w;
    return true;
}

bool xdna_chain_pack_stream(const xdna_chain_overlay & overlay,
                            const xdna_chain_matrix &  matrix,
                            uint32_t                   in_segment,
                            uint32_t                   stream,
                            const void *               rows,
                            uint32_t                   in_given,
                            uint8_t *                  buffer,
                            xdna_workers *             workers) {
    const xdna_chain_segment & segment     = matrix.segments[in_segment];
    const uint32_t             per_stream  = segment.padded / overlay.n_streams();
    const uint32_t             given       = std::min(in_given, per_stream);
    const uint32_t             piece_bytes = xdna_gemv_piece_bytes(segment.format);
    const uint64_t             row_bytes   = xdna_chain_row_bytes(matrix.k, segment.format);
    uint8_t *                  part        = buffer + uint64_t(stream) * matrix.part_w + segment.offset_w;
    std::atomic<bool>          finite(true);
    // the padding after the last block, in the last object: zeros, before the blocks are written
    if (segment.objects > 0) {
        std::memset(part + uint64_t(segment.objects - 1) * overlay.object_bytes, 0, overlay.object_bytes);
    }
    // One task per block of outputs of the stream; its rows count from the first output of the stream. The pieces of a
    // core for block b start at byte b * core_block of its halves of objects: two tasks may write the same object, never
    // the same bytes.
    auto block_fn = [&](uint32_t in_block) {
        alignas(64) uint8_t piece[2304];
        for (uint32_t core = 0; core < 2; core++) {
            // the pieces of this core: its half of the tiles of K, tile after tile and group of 8 outputs after group,
            // cut into halves of objects, a piece that does not fit going on in the next one
            uint64_t in_core = uint64_t(in_block) * segment.core_block;
            for (uint32_t tile = 0; tile < matrix.tiles_core; tile++) {
                for (uint32_t group = 0; group < XDNA_GROUPS_OUT; group++) {
                    const uint32_t row = in_block * XDNA_BLOCK_OUTPUTS + group * XDNA_GROUP_OUTPUTS;
                    if (!xdna_gemv_piece(segment.format, rows, given, matrix.k, row_bytes, row,
                                         core * matrix.tiles_core + tile, piece)) {
                        finite = false;
                        return;
                    }
                    for (uint32_t done = 0; done < piece_bytes;) {
                        const uint64_t object = in_core / overlay.core_bytes;
                        const uint64_t within = in_core % overlay.core_bytes;
                        const uint64_t bytes  = std::min<uint64_t>(piece_bytes - done, overlay.core_bytes - within);
                        std::memcpy(part + object * overlay.object_bytes + core * overlay.core_bytes + within,
                                    piece + done, bytes);
                        done += uint32_t(bytes);
                        in_core += bytes;
                    }
                }
            }
        }
    };
    if (workers != nullptr) {
        workers->for_each(segment.blocks, block_fn);
    } else {
        for (uint32_t block = 0; block < segment.blocks; block++) {
            block_fn(block);
        }
    }
    return finite;
}

bool xdna_chain_command_shape(const xdna_chain_overlay & overlay,
                              const xdna_chain_phase *   phases,
                              uint32_t                   in_phases,
                              const xdna_chain_matrix *  matrices,
                              uint32_t                   in_matrices,
                              xdna_chain_command &       command,
                              std::string &              error,
                              uint32_t                   states) {
    const uint64_t streams = overlay.n_streams();
    if (in_phases == 0 || in_phases > overlay.n_phases) {
        error = "the chained overlay runs 1 to " + std::to_string(overlay.n_phases) + " phases a command";
        return false;
    }
    if (in_matrices > XDNA_CHAIN_MATRICES_MAX || 1 + in_matrices + states > XDNA_BUFFERS_MAX) {
        error = "a command of the chained overlay has " + std::to_string(XDNA_CHAIN_MATRICES_MAX) +
                " matrices at most, and " + std::to_string(XDNA_BUFFERS_MAX - 1) +
                " matrices and buffers of states at most";
        return false;
    }
    command            = xdna_chain_command();
    command.n_phases   = in_phases;
    command.n_matrices = in_matrices;
    command.states     = states;
    for (uint32_t i = 0; i < in_matrices; i++) {
        command.matrices[i] = matrices[i];
    }
    const uint32_t objects_kept = overlay.kept_x / overlay.core_bytes;  // whole halves of objects of X a core keeps
    uint64_t       at           = overlay.object_bytes;                 // after the parameters
    uint64_t       y            = 0;                                    // from the start of the Y
    uint64_t       y_end        = 0;                                    // the furthest a phase may read a Y, from there
    for (uint32_t p = 0; p < in_phases; p++) {
        const xdna_chain_phase & phase = phases[p];
        xdna_chain_place &       place = command.places[p];
        command.phases[p]              = phase;
        if (phase.recurrence.linear != 0) {
            // version 9, a whole layer of linear attention: 32 heads, one per core; X[1] and X[2] of every stream from the
            // host, X[3] from the matrix of the phase (an object per stream); its outputs, [head][128] floats, in its Y
            const xdna_chain_recurrence & recurrence = phase.recurrence;
            if (recurrence.heads != XDNA_CHAIN_LINEAR_HEADS || 2 * streams != XDNA_CHAIN_LINEAR_HEADS ||
                recurrence.state >= states || recurrence.state_offset % sizeof(uint32_t) != 0 ||
                phase.matrix >= in_matrices || matrices[phase.matrix].n_segments != 0 ||
                matrices[phase.matrix].part_w != overlay.object_bytes || phase.from_phase >= 0 ||
                phase.same_x_as >= 0 || objects_kept < 1 + XDNA_LINEAR_OBJECTS + 3) {
                error = xdna_chain_phase_text(p) +
                        ": a layer of linear attention takes 32 heads on 16 streams, a buffer of states, the " +
                        "matrix of its fixed objects and its inputs from the host";
                return false;
            }
            command.phases[p].n_segments = 1;
            place.objects_x              = 1;
            place.objects_prologue       = XDNA_LINEAR_OBJECTS;
            place.offset_x               = at;
            at += streams * 2 * overlay.object_bytes;
            place.offset_y[0] = y;
            y += uint64_t(recurrence.heads) * XDNA_RECURRENCE_ROW_BYTES;
            place.bytes_y = y - place.offset_y[0];
            continue;
        }
        if (phase.recurrence.heads != 0) {
            // the recurrence: the inputs of every head of a core, an object each for its stream, kept in X; its outputs,
            // [head][128] floats, in its Y
            const xdna_chain_recurrence & recurrence = phase.recurrence;
            const uint32_t                cores      = uint32_t(streams) * 2;
            const uint32_t                per_core   = recurrence.heads / cores;
            if (recurrence.heads % cores != 0 || per_core > objects_kept || recurrence.state >= states ||
                recurrence.state_offset % sizeof(uint32_t) != 0 || phase.from_phase >= 0 || phase.same_x_as >= 0) {
                error = xdna_chain_phase_text(p) + ": the recurrence takes " + std::to_string(cores) + " to " +
                        std::to_string(cores * objects_kept) + " heads (a multiple of " + std::to_string(cores) +
                        "), a buffer of states of the command and its inputs from the host";
                return false;
            }
            command.phases[p].n_segments = 1;
            place.objects_x              = per_core;
            place.objects_prologue       = per_core;
            place.offset_x               = at;
            at += streams * per_core * overlay.object_bytes;
            place.offset_y[0] = y;
            y += uint64_t(recurrence.heads) * XDNA_RECURRENCE_ROW_BYTES;
            place.bytes_y = y - place.offset_y[0];
            continue;
        }
        if (phase.matrix >= in_matrices) {
            error = xdna_chain_phase_text(p) + " runs a matrix the command does not have";
            return false;
        }
        const xdna_chain_matrix & matrix = matrices[phase.matrix];
        if (phase.n_segments == 0 || phase.n_segments > overlay.n_segments ||
            phase.first_segment + phase.n_segments > matrix.n_segments) {
            error = xdna_chain_phase_text(p) + " runs 1 to " + std::to_string(overlay.n_segments) +
                    " segments of its matrix";
            return false;
        }
        const xdna_chain_segment & first = matrix.segments[phase.first_segment];
        const uint32_t             half  = matrix.padded_k / 2;  // values of K of a core
        place.k                          = matrix.k;
        place.padded_k                   = matrix.padded_k;
        for (uint32_t g = 0; g < phase.n_segments; g++) {
            place.blocks[g] = matrix.segments[phase.first_segment + g].blocks;
        }

        // rows and epilogues: the epilogues work on row 0, with the outputs of a stream kept by core 0
        const bool one_row = phase.prologue != XDNA_CHAIN_PROLOGUE_BFP16;
        if (phase.rows == 0 || phase.rows > XDNA_GEMV_ROWS_MAX || (one_row && phase.rows != 1) ||
            (phase.epilogue != XDNA_CHAIN_EPILOGUE_NONE && phase.rows != 1)) {
            error = xdna_chain_phase_text(p) + ": 1 to 8 rows with X in bfp16, 1 row otherwise and with an epilogue";
            return false;
        }
        const uint32_t per_stream = first.padded / uint32_t(streams);
        if (phase.epilogue == XDNA_CHAIN_EPILOGUE_RESIDUAL || phase.epilogue == XDNA_CHAIN_EPILOGUE_ADD_H) {
            if (phase.n_segments != 1 || per_stream > XDNA_RESIDUAL_MAX) {
                error = xdna_chain_phase_text(p) + ": a residual or h goes with one segment of " +
                        std::to_string(XDNA_RESIDUAL_MAX * streams) + " outputs at most";
                return false;
            }
        }
        if (phase.epilogue == XDNA_CHAIN_EPILOGUE_ADD_H) {
            // h comes from the last phase before with a residual, with the same outputs
            int32_t kept = -1;
            for (uint32_t q = 0; q < p; q++) {
                kept = phases[q].epilogue == XDNA_CHAIN_EPILOGUE_RESIDUAL ? int32_t(q) : kept;
            }
            if (kept < 0 || command.places[kept].blocks[0] != place.blocks[0]) {
                error = xdna_chain_phase_text(p) + " adds h, which no phase before with the same outputs keeps";
                return false;
            }
        }
        if (phase.epilogue == XDNA_CHAIN_EPILOGUE_SWIGLU) {
            const uint32_t gate_max = overlay.takes(XDNA_GEMV_FORMAT_Q8_0) ? 1088u : XDNA_GATE_MAX;
            if (phase.n_segments != 2 || place.blocks[0] != place.blocks[1] || per_stream > gate_max) {
                error = xdna_chain_phase_text(p) + ": the SwiGLU takes two segments of the same " +
                        std::to_string(gate_max * streams) + " outputs at most";
                return false;
            }
        }

        // the prologue: the residual, X (or h) and the weights of the norm
        const bool residual = phase.epilogue == XDNA_CHAIN_EPILOGUE_RESIDUAL;
        if (phase.prologue == XDNA_CHAIN_PROLOGUE_BFP16) {
            const uint64_t bytes_core = uint64_t(half / XDNA_BLOCK) * xdna_chain_group_bytes_x(phase.rows);
            place.objects_x           = uint32_t((bytes_core + overlay.core_bytes - 1) / overlay.core_bytes);
            if (place.objects_x > objects_kept) {
                error = std::to_string(phase.rows) + " rows of " + std::to_string(matrix.k) +
                        " values do not fit in the cores of the chained overlay";
                return false;
            }
        } else if (phase.prologue == XDNA_CHAIN_PROLOGUE_FLOATS) {
            // the core keeps its half as bfp16 of one row: 12 bytes for 8 values
            if (uint64_t(half / XDNA_BLOCK) * xdna_chain_group_bytes_x(1) > overlay.kept_x) {
                error = std::to_string(matrix.k) + " values do not fit in the cores of the chained overlay";
                return false;
            }
            place.objects_x = xdna_chain_chunks(half);
        } else if (phase.prologue == XDNA_CHAIN_PROLOGUE_NORM) {
            // the core keeps its half of h in floats; the mean of the squares counts the padded values of K too
            if (uint64_t(half) * sizeof(float) > overlay.kept_x || matrix.padded_k != matrix.k || phase.eps < 0 ||
                !std::isfinite(phase.eps)) {
                error = xdna_chain_phase_text(p) +
                        ": the norm takes K a multiple of 512 whose half fits in a core in floats";
                return false;
            }
            place.objects_x = xdna_chain_chunks(half);
        } else {
            error = xdna_chain_phase_text(p) + " has a prologue the chained overlay does not have";
            return false;
        }
        if (phase.from_phase >= 0) {
            if (phase.prologue == XDNA_CHAIN_PROLOGUE_BFP16 || uint32_t(phase.from_phase) >= p ||
                phase.from_segment >= phases[phase.from_phase].n_segments || phase.same_x_as >= 0) {
                error = xdna_chain_phase_text(p) + " takes its X from a Y that is not one of a phase before it";
                return false;
            }
            // value k of X is output k of that segment, which has to have K outputs (its padding is zeros, as is that of K)
            const xdna_chain_phase &   from   = phases[phase.from_phase];
            const xdna_chain_segment & source = matrices[from.matrix].segments[from.first_segment + phase.from_segment];
            if (source.outputs != matrix.k || source.padded < matrix.padded_k) {
                error = xdna_chain_phase_text(p) + " takes its X from a Y that does not have its K outputs";
                return false;
            }
            // the pattern reads whole chunks of both halves: past K, and so past the end of that Y (of one row: output o is
            // float o of it)
            const uint64_t base = command.places[phase.from_phase].offset_y[phase.from_segment];
            const uint64_t end  = base + (uint64_t(half) + uint64_t(place.objects_x) * XDNA_CHUNK) * sizeof(float);
            y_end               = std::max(y_end, end);
        } else if (phase.same_x_as >= 0) {
            const xdna_chain_phase & same = phases[phase.same_x_as];
            if (uint32_t(phase.same_x_as) >= p || same.from_phase >= 0 || same.prologue != phase.prologue ||
                same.rows != phase.rows || command.places[phase.same_x_as].k != matrix.k ||
                command.places[phase.same_x_as].padded_k != matrix.padded_k) {
                error = xdna_chain_phase_text(p) + " takes the X of a phase that does not have the same X";
                return false;
            }
            place.offset_x = command.places[phase.same_x_as].offset_x;
        }
        if (residual) {
            place.offset_residual = at;
            at += streams * overlay.object_bytes;
        }
        if (phase.from_phase < 0 && phase.same_x_as < 0) {
            place.offset_x = at;
            at += uint64_t(place.objects_x) * overlay.object_bytes;
        }
        uint32_t objects_norm = 0;
        if (phase.prologue == XDNA_CHAIN_PROLOGUE_NORM) {
            objects_norm      = place.objects_x;
            place.offset_norm = at;
            at += uint64_t(objects_norm) * overlay.object_bytes;
        }
        place.objects_prologue = (residual ? 1 : 0) + place.objects_x + objects_norm;

        // the Y of its segments, [segment][stream][block][row][32 outputs]
        for (uint32_t g = 0; g < phase.n_segments; g++) {
            place.offset_y[g] = y;
            y += streams * place.blocks[g] * phase.rows * XDNA_ROW_FLOATS * sizeof(float);
        }
        place.bytes_y = y - place.offset_y[0];
    }
    // the Y on pages of their own, after what the host writes
    command.bytes_in = at;
    command.offset_y = xdna_chain_round_up(at, XDNA_PAGE);
    for (uint32_t p = 0; p < in_phases; p++) {
        for (uint32_t g = 0; g < command.phases[p].n_segments; g++) {
            command.places[p].offset_y[g] += command.offset_y;
        }
    }
    command.bytes_io = command.offset_y + xdna_chain_round_up(std::max(y, y_end), XDNA_PAGE);
    if (command.bytes_io > (1ull << 32)) {
        error = "the command is too large";
        return false;
    }
    return true;
}

std::vector<uint32_t> xdna_chain_key(const xdna_chain_command & command) {
    std::vector<uint32_t> key = { command.n_phases, command.n_matrices, command.states };
    for (uint32_t p = 0; p < command.n_phases; p++) {
        const xdna_chain_phase & phase = command.phases[p];
        key.insert(key.end(), { uint32_t(phase.prologue), phase.rows, uint32_t(phase.from_phase), phase.from_segment,
                                uint32_t(phase.same_x_as), uint32_t(phase.epilogue), phase.matrix, phase.first_segment,
                                phase.n_segments, phase.recurrence.heads, phase.recurrence.state,
                                uint32_t(phase.recurrence.state_offset & 0xffffffffu),
                                uint32_t(phase.recurrence.state_offset >> 32), phase.recurrence.linear });
    }
    for (uint32_t m = 0; m < command.n_matrices; m++) {
        const xdna_chain_matrix & matrix = command.matrices[m];
        key.insert(key.end(), { matrix.k, matrix.n_segments });
        for (uint32_t g = 0; g < matrix.n_segments; g++) {
            key.insert(key.end(), { uint32_t(matrix.segments[g].format), matrix.segments[g].outputs });
        }
    }
    return key;
}

bool xdna_chain_plan(const xdna_chain_overlay & overlay,
                     const xdna_chain_command & command,
                     std::vector<uint32_t> &    instructions_arr,
                     std::string &              error,
                     bool                       early,
                     bool                       fills_first) {
    const uint32_t streams = overlay.n_streams();
    const uint64_t object  = overlay.object_bytes;
    if (command.n_phases == 0) {
        error = "the command has no phases";
        return false;
    }
    xdna_instructions           instructions;
    xdna_shim_dma               dma(instructions, overlay.columns);
    std::vector<xdna_shim_task> drains;      // not waited for yet
    std::vector<xdna_shim_task> fills;       // not given back yet
    uint32_t                    waited = 0;  // phases whose Y has been waited for

    // the transfers of a phase, in the order they are queued, and whether each one drains Y (and is waited for)
    struct xdna_planned {
        xdna_shim_transfer transfer;
        bool               drain = false;
    };

    std::vector<xdna_planned>   planned_arr;
    std::vector<xdna_shim_task> tasks;
    auto push_fn = [&](const xdna_shim_transfer & in_transfer, std::vector<xdna_shim_task> & into) {
        planned_arr.push_back({ in_transfer, &into == &drains });
        return true;
    };
    // Waits for the Y of every phase sent so far. Then every object those phases took has gone through the cores, so
    // the descriptors of their transfers are free and the queues of the channels of W are empty.
    auto wait_all_fn = [&](uint32_t phases_sent) {
        for (const xdna_shim_task & task : drains) {
            if (task.token) {
                dma.await(task);
            }
        }
        for (const xdna_shim_task & task : drains) {
            dma.release(task);
        }
        for (const xdna_shim_task & task : fills) {
            dma.release(task);
        }
        drains.clear();
        fills.clear();
        for (const xdna_overlay_stream & stream : overlay.streams_w) {
            dma.settle(stream.column, XDNA_DIRECTION_FROM_MEMORY, stream.channel);
        }
        waited = phases_sent;
    };
    auto linear_fn = [&](const xdna_overlay_stream & in_stream, xdna_direction direction, uint32_t buffer,
                         uint64_t offset, uint64_t in_bytes, bool token) {
        xdna_shim_transfer transfer;
        transfer.column    = in_stream.column;
        transfer.direction = direction;
        transfer.channel   = in_stream.channel;
        transfer.buffer    = buffer;
        transfer.offset    = offset;
        transfer.bytes     = in_bytes;
        transfer.token     = token;
        return transfer;
    };

    for (uint32_t p = 0; p < command.n_phases; p++) {
        const xdna_chain_phase &  phase  = command.phases[p];
        const xdna_chain_place &  place  = command.places[p];
        const xdna_chain_matrix & matrix = command.matrices[phase.matrix];
        const uint32_t            half   = matrix.padded_k / 2;
        // X from a Y: that Y has to be in memory
        const bool                wait   = phase.from_phase >= 0 && uint32_t(phase.from_phase) >= waited;
        planned_arr.clear();
        const bool     recurrence     = phase.recurrence.heads != 0;
        const uint32_t matrix_streams = recurrence ? 0 : streams;  // the streams that run a matrix in the phase

        if (recurrence && phase.recurrence.linear != 0) {
            // Version 9, a whole layer of linear attention: heads s (core 0) and s + 16 (core 1) on stream s. Every stream
            // drains row j of both heads one after the other back where they came from, and then the outputs of both heads
            // to their places in the Y of the phase; and takes the parameters (the first phase), X[1] and X[2] of the
            // stream from the host, X[3] from the matrix of the phase, and the objects of the states of its heads, [rows 9 o
            // to 9 o + 8 of head s | the same rows of head s + 16] for o from 0 to 14 (from row 128 on, padding read past
            // the head).
            const xdna_chain_recurrence & chain      = phase.recurrence;
            const uint32_t                states     = XDNA_BUFFER_WEIGHTS + command.n_matrices + chain.state;
            const uint32_t                head_words = uint32_t(XDNA_RECURRENCE_HEAD / sizeof(uint32_t));
            const uint32_t                pair       = streams * head_words;  // from head s to head s + 16, in words
            for (uint32_t s = 0; s < streams; s++) {
                xdna_shim_transfer rows =
                    linear_fn(overlay.streams_y[s], XDNA_DIRECTION_TO_MEMORY, states,
                              chain.state_offset + s * XDNA_RECURRENCE_HEAD, 2 * XDNA_RECURRENCE_HEAD, false);
                rows.sizes[0]   = XDNA_RECURRENCE_DIM;
                rows.sizes[1]   = 2;
                rows.strides[0] = 1;
                rows.strides[1] = pair;
                rows.strides[2] = XDNA_RECURRENCE_DIM;
                xdna_shim_transfer outputs =
                    linear_fn(overlay.streams_y[s], XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_IO,
                              place.offset_y[0] + s * XDNA_RECURRENCE_ROW_BYTES, 2 * XDNA_RECURRENCE_ROW_BYTES, true);
                outputs.sizes[0]   = XDNA_RECURRENCE_DIM;
                outputs.sizes[1]   = 2;
                outputs.strides[0] = 1;
                outputs.strides[1] = streams * XDNA_RECURRENCE_DIM;
                outputs.strides[2] = 1;
                if (!push_fn(rows, drains) || !push_fn(outputs, drains)) {
                    return false;
                }
            }
            for (uint32_t s = 0; s < streams; s++) {
                const xdna_overlay_stream & stream = overlay.streams_w[s];
                if (p == 0 &&
                    !push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, 0, object, false), fills)) {
                    return false;
                }
                xdna_shim_transfer objects = linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, states,
                                                       chain.state_offset + s * XDNA_RECURRENCE_HEAD, object, false);
                objects.sizes[0]           = XDNA_RECURRENCE_DIM;
                objects.sizes[1]           = XDNA_RECURRENCE_ROWS;
                objects.strides[0]         = 1;
                objects.strides[1]         = XDNA_RECURRENCE_DIM;
                objects.strides[2]         = pair;
                objects.iterations         = XDNA_RECURRENCE_OBJECTS;
                objects.iteration_stride   = XDNA_RECURRENCE_ROWS * XDNA_RECURRENCE_DIM;
                if (!push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO,
                                       place.offset_x + uint64_t(s) * 2 * object, 2 * object, false),
                             fills) ||
                    !push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_WEIGHTS + phase.matrix,
                                       uint64_t(s) * object, object, false),
                             fills) ||
                    !push_fn(objects, fills)) {
                    return false;
                }
            }
        } else if (recurrence) {
            // The recurrence (version 8). Every stream drains the rows of the states of its heads, row j of both heads of a
            // pair one after the other, back where they came from, and then their outputs; and takes the parameters (the
            // first phase), the inputs of its heads and the objects of their states, [rows 9 o to 9 o + 8 of head 2 s | the
            // same rows of head 2 s + 1] for o from 0 to 14 (from row 128 on, padding read past the head).
            const xdna_chain_recurrence & chain      = phase.recurrence;
            const uint32_t                per_core   = place.objects_x;
            const uint32_t                states     = XDNA_BUFFER_WEIGHTS + command.n_matrices + chain.state;
            const uint32_t                head_words = uint32_t(XDNA_RECURRENCE_HEAD / sizeof(uint32_t));
            for (uint32_t s = 0; s < streams; s++) {
                for (uint32_t h = 0; h < per_core; h++) {
                    const uint64_t     head = uint64_t(h) * 2 * streams + 2 * s;
                    xdna_shim_transfer rows =
                        linear_fn(overlay.streams_y[s], XDNA_DIRECTION_TO_MEMORY, states,
                                  chain.state_offset + head * XDNA_RECURRENCE_HEAD, 2 * XDNA_RECURRENCE_HEAD, false);
                    rows.sizes[0]   = XDNA_RECURRENCE_DIM;
                    rows.sizes[1]   = 2;
                    rows.strides[0] = 1;
                    rows.strides[1] = head_words;
                    rows.strides[2] = XDNA_RECURRENCE_DIM;
                    if (!push_fn(rows, drains) ||
                        !push_fn(linear_fn(overlay.streams_y[s], XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_IO,
                                           place.offset_y[0] + head * XDNA_RECURRENCE_ROW_BYTES,
                                           2 * XDNA_RECURRENCE_ROW_BYTES, h + 1 == per_core),
                                 drains)) {
                        return false;
                    }
                }
            }
            for (uint32_t s = 0; s < streams; s++) {
                const xdna_overlay_stream & stream = overlay.streams_w[s];
                const uint64_t              inputs = place.offset_x + uint64_t(s) * per_core * object;
                if (p == 0 && per_core == 1) {
                    // the parameters and the inputs of the stream, two objects of one descriptor
                    xdna_shim_transfer transfer =
                        linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, 0, object, false);
                    transfer.iterations       = 2;
                    transfer.iteration_stride = uint32_t(inputs / sizeof(uint32_t));
                    if (!push_fn(transfer, fills)) {
                        return false;
                    }
                } else {
                    if (p == 0 &&
                        !push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, 0, object, false),
                                 fills)) {
                        return false;
                    }
                    if (!push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, inputs,
                                           per_core * object, false),
                                 fills)) {
                        return false;
                    }
                }
                for (uint32_t h = 0; h < per_core; h++) {
                    const uint64_t     head = uint64_t(h) * 2 * streams + 2 * s;
                    xdna_shim_transfer objects =
                        linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, states,
                                  chain.state_offset + head * XDNA_RECURRENCE_HEAD, object, false);
                    objects.sizes[0]         = XDNA_RECURRENCE_DIM;
                    objects.sizes[1]         = XDNA_RECURRENCE_ROWS;
                    objects.strides[0]       = 1;
                    objects.strides[1]       = XDNA_RECURRENCE_DIM;
                    objects.strides[2]       = head_words;
                    objects.iterations       = XDNA_RECURRENCE_OBJECTS;
                    objects.iteration_stride = XDNA_RECURRENCE_ROWS * XDNA_RECURRENCE_DIM;
                    if (!push_fn(objects, fills)) {
                        return false;
                    }
                }
            }
        }

        // the Y of every stream, which are waited for: [segment][stream][block], one descriptor for two segments of the
        // same blocks, two otherwise
        for (uint32_t s = 0; s < matrix_streams; s++) {
            const xdna_overlay_stream & stream = overlay.streams_y[s];
            const uint64_t     bytes0   = uint64_t(place.blocks[0]) * phase.rows * XDNA_ROW_FLOATS * sizeof(float);
            xdna_shim_transfer transfer = linear_fn(stream, XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_IO,
                                                    place.offset_y[0] + s * bytes0, bytes0, phase.n_segments == 1);
            if (phase.n_segments == 2 && place.blocks[1] == place.blocks[0]) {
                transfer.token            = true;
                transfer.iterations       = 2;
                transfer.iteration_stride = uint32_t((place.offset_y[1] - place.offset_y[0]) / sizeof(uint32_t));
                if (!push_fn(transfer, drains)) {
                    return false;
                }
                continue;
            }
            if (!push_fn(transfer, drains)) {
                return false;
            }
            if (phase.n_segments == 2) {
                const uint64_t bytes1 = uint64_t(place.blocks[1]) * phase.rows * XDNA_ROW_FLOATS * sizeof(float);
                if (!push_fn(linear_fn(stream, XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_IO, place.offset_y[1] + s * bytes1,
                                       bytes1, true),
                             drains)) {
                    return false;
                }
            }
        }

        // the objects of every stream, in the order the cores take them: the parameters (the first phase), the residual,
        // X (or h), the weights of the norm and the weights
        const bool residual = phase.epilogue == XDNA_CHAIN_EPILOGUE_RESIDUAL;
        const bool host_x   = phase.from_phase < 0;
        for (uint32_t s = 0; s < matrix_streams; s++) {
            const xdna_overlay_stream & stream = overlay.streams_w[s];
            bool                        x_sent = false;
            if (p == 0) {
                if (residual) {
                    // the parameters and the residual of the stream, two objects of one descriptor
                    xdna_shim_transfer transfer =
                        linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, 0, object, false);
                    transfer.iterations       = 2;
                    transfer.iteration_stride = uint32_t((place.offset_residual + s * object) / sizeof(uint32_t));
                    if (!push_fn(transfer, fills)) {
                        return false;
                    }
                } else {
                    // the parameters, and X right after them when it comes from the host
                    x_sent               = host_x && place.offset_x == object;
                    const uint64_t bytes = object * (1 + (x_sent ? place.objects_x : 0));
                    if (!push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, 0, bytes, false),
                                 fills)) {
                        return false;
                    }
                }
            } else if (residual) {
                if (!push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO,
                                       place.offset_residual + s * object, object, false),
                             fills)) {
                    return false;
                }
            }
            if (!host_x) {
                // the Y of that segment, of one row: output o is float o of it. Object m is [chunk m of the first half of K |
                // chunk m of the second half], 1152 consecutive floats each (8 at a time)
                const uint64_t     base = command.places[phase.from_phase].offset_y[phase.from_segment];
                xdna_shim_transfer transfer =
                    linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, base, object, false);
                transfer.sizes[0]         = XDNA_GROUP_OUTPUTS;
                transfer.sizes[1]         = XDNA_CHUNK_GROUPS;
                transfer.strides[0]       = 1;
                transfer.strides[1]       = XDNA_GROUP_OUTPUTS;
                transfer.strides[2]       = half;
                transfer.iterations       = place.objects_x;
                transfer.iteration_stride = XDNA_CHUNK;
                if (!push_fn(transfer, fills)) {
                    return false;
                }
            } else if (!x_sent) {
                if (!push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, place.offset_x,
                                       object * place.objects_x, false),
                             fills)) {
                    return false;
                }
            }
            if (phase.prologue == XDNA_CHAIN_PROLOGUE_NORM) {
                if (!push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, place.offset_norm,
                                       object * place.objects_x, false),
                             fills)) {
                    return false;
                }
            }
            // the weights of its segments, one after the other in the part of the stream
            uint64_t bytes_w = 0;
            for (uint32_t g = 0; g < phase.n_segments; g++) {
                bytes_w += uint64_t(matrix.segments[phase.first_segment + g].objects) * object;
            }
            if (!push_fn(linear_fn(stream, XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_WEIGHTS + phase.matrix,
                                   uint64_t(s) * matrix.part_w + matrix.segments[phase.first_segment].offset_w, bytes_w,
                                   false),
                         fills)) {
                return false;
            }
        }

        // Write shim DMA descriptors before waiting for prior phases when free descriptors permit, reducing inter-phase firmware latency.
        tasks.assign(planned_arr.size(), xdna_shim_task());
        bool prepared = false;
        if (wait) {
            std::vector<uint32_t> needed(overlay.columns, 0);
            bool                  fits = early;
            for (const xdna_planned & planned : planned_arr) {
                fits = fits && planned.transfer.column < needed.size();
                if (fits) {
                    needed[planned.transfer.column]++;
                }
            }
            for (uint32_t c = 0; fits && c < needed.size(); c++) {
                fits = needed[c] <= dma.count_free_descriptors(uint8_t(c));
            }
            if (fits) {
                for (size_t i = 0; i < planned_arr.size(); i++) {
                    if (!dma.prepare(planned_arr[i].transfer, tasks[i], error)) {
                        return false;
                    }
                }
                prepared = true;
            }
            wait_all_fn(p);
        }
        // Queue input fills before output drains so cores receive input objects immediately while output blocks finish later.
        std::vector<size_t> order;
        for (int pass = 0; pass < 2; pass++) {
            for (size_t i = 0; i < planned_arr.size(); i++) {
                if (!fills_first ? pass == 0 : planned_arr[i].drain == (pass == 1)) {
                    order.push_back(i);
                }
            }
        }
        for (size_t i : order) {
            if (!prepared && !dma.prepare(planned_arr[i].transfer, tasks[i], error)) {
                return false;
            }
            dma.start(tasks[i]);
            (planned_arr[i].drain ? drains : fills).push_back(tasks[i]);
        }
    }
    wait_all_fn(command.n_phases);
    instructions_arr = instructions.finish(overlay.columns, overlay.rows, overlay.memory_rows);
    return true;
}

void xdna_chain_write_parameters(const xdna_chain_overlay & overlay,
                                 const xdna_chain_command & command,
                                 uint8_t *                  buffer) {
    int32_t params[XDNA_PARAMS_ROWS][XDNA_PARAMS_COLUMNS] = {};
    for (uint32_t p = 0; p < command.n_phases; p++) {
        const xdna_chain_phase &  phase  = command.phases[p];
        const xdna_chain_place &  place  = command.places[p];
        const xdna_chain_matrix & matrix = command.matrices[phase.matrix];
        int32_t *                 row    = params[p];
        int32_t                   eps    = 0;
        if (phase.recurrence.linear != 0) {
            // version 9: the 3 objects of a layer of linear attention, copied from X[1] on, the objects of the states of the
            // head of a core, and the convolution and the gated norm
            row[XDNA_ITEM_PROLOGUE]   = int32_t(XDNA_PROLOGUE_LINEAR);
            row[XDNA_ITEM_OBJECTS]    = int32_t(XDNA_LINEAR_OBJECTS);
            row[XDNA_ITEM_ROWS]       = 1;
            row[XDNA_ITEM_RECURRENCE] = int32_t(XDNA_RECURRENCE_OBJECTS);
            row[XDNA_ITEM_LINEAR]     = 1;
            continue;
        }
        if (phase.recurrence.heads != 0) {
            // the inputs of the heads of a core, copied as they are (the prologue of X in bfp16), and the objects of their
            // states
            row[XDNA_ITEM_PROLOGUE]   = int32_t(XDNA_CHAIN_PROLOGUE_BFP16);
            row[XDNA_ITEM_OBJECTS]    = int32_t(place.objects_prologue);
            row[XDNA_ITEM_ROWS]       = 1;
            row[XDNA_ITEM_RECURRENCE] = int32_t(place.objects_x * XDNA_RECURRENCE_OBJECTS);
            continue;
        }
        // the mean of the squares of a norm is their sum times 1 / K (K padded, as the zeros of the padding add nothing)
        const float inverse = 1.0f / float(matrix.padded_k);
        std::memcpy(&row[XDNA_ITEM_INVERSE], &inverse, sizeof(inverse));
        std::memcpy(&eps, &phase.eps, sizeof(eps));
        row[XDNA_ITEM_PROLOGUE] = int32_t(phase.prologue);
        row[XDNA_ITEM_OBJECTS]  = int32_t(place.objects_prologue);
        row[XDNA_ITEM_ROWS]     = int32_t(phase.rows);
        row[XDNA_ITEM_TILES]    = int32_t(matrix.tiles_core);
        row[XDNA_ITEM_EPILOGUE] = int32_t(phase.epilogue);
        row[XDNA_ITEM_RESIDUAL] = phase.epilogue == XDNA_CHAIN_EPILOGUE_RESIDUAL ? 1 : 0;
        row[XDNA_ITEM_EPS]      = eps;
        row[XDNA_ITEM_VALUES]   = int32_t(matrix.padded_k / 2);
        for (uint32_t g = 0; g < phase.n_segments; g++) {
            const xdna_chain_segment & segment  = matrix.segments[phase.first_segment + g];
            row[XDNA_ITEM_SEGMENTS + 4 * g]     = int32_t(segment.blocks);
            row[XDNA_ITEM_SEGMENTS + 4 * g + 1] = int32_t(segment.objects);
            row[XDNA_ITEM_SEGMENTS + 4 * g + 2] = int32_t(segment.format);
        }
    }
    params[XDNA_PARAMS_ROWS - 1][0] = int32_t(command.n_phases);
    // the same in the halves of both cores
    std::memcpy(buffer, params, sizeof(params));
    std::memcpy(buffer + overlay.core_bytes, params, sizeof(params));
}

bool xdna_chain_write_x(const xdna_chain_overlay & overlay,
                        const xdna_chain_command & command,
                        uint32_t                   in_phase,
                        const float *              x,
                        size_t                     stride,
                        uint8_t *                  buffer) {
    const xdna_chain_phase & phase  = command.phases[in_phase];
    const xdna_chain_place & place  = command.places[in_phase];
    const uint32_t           k      = place.k;
    const uint32_t           half   = place.padded_k / 2;
    uint8_t *                at     = buffer + place.offset_x;
    bool                     finite = true;
    if (phase.prologue != XDNA_CHAIN_PROLOGUE_BFP16) {
        // object m is [chunk m of the first half of K | chunk m of the second half], 1152 floats each, zeros past K
        for (uint32_t object = 0; object < place.objects_x; object++) {
            for (uint32_t core = 0; core < 2; core++) {
                float * to = reinterpret_cast<float *>(at + object * overlay.object_bytes + core * overlay.core_bytes);
                const uint64_t first = uint64_t(core) * half + uint64_t(object) * XDNA_CHUNK;
                const uint64_t end   = std::min<uint64_t>(
                    uint64_t(core) * half + std::min<uint64_t>(uint64_t(object + 1) * XDNA_CHUNK, half), k);
                const uint32_t count = end > first ? uint32_t(end - first) : 0;
                if (count > 0) {
                    std::memcpy(to, x + first, size_t(count) * sizeof(float));
                    for (uint32_t i = 0; i < count; i++) {
                        finite = finite && std::isfinite(to[i]);
                    }
                }
                std::memset(to + count, 0, size_t(XDNA_CHUNK - count) * sizeof(float));
            }
        }
        return finite;
    }
    // in bfp16: the X of every core is [K / 2 / 8 groups][rows * 9 bytes, padded to a multiple of 4], cut into halves
    // of objects; written for one core at a time and then put in its halves
    const uint32_t       group_bytes = xdna_chain_group_bytes_x(phase.rows);
    std::vector<uint8_t> core_arr(uint64_t(place.objects_x) * overlay.core_bytes);
    for (uint32_t core = 0; core < 2; core++) {
        std::fill(core_arr.begin(), core_arr.end(), uint8_t(0));
        for (uint32_t group = 0; group < half / XDNA_BLOCK; group++) {
            const uint64_t column = uint64_t(core) * half + uint64_t(group) * XDNA_BLOCK;
            uint8_t *      to     = core_arr.data() + uint64_t(group) * group_bytes;
            if (column >= k) {
                continue;  // zeros, already there
            }
            if (column + XDNA_BLOCK <= k) {
                finite = xdna_bfp16_encode_nearest(x + column, stride, phase.rows, to) && finite;
                continue;
            }
            for (uint32_t row = 0; row < phase.rows; row++) {
                float values[XDNA_BLOCK] = {};
                for (uint32_t i = 0; column + i < k; i++) {
                    values[i] = x[row * stride + column + i];
                }
                finite = xdna_bfp16_encode(values, to + row * XDNA_BLOCK_BYTES, XDNA_ROUNDING_NEAREST) && finite;
            }
        }
        for (uint32_t object = 0; object < place.objects_x; object++) {
            std::memcpy(at + object * overlay.object_bytes + core * overlay.core_bytes,
                        core_arr.data() + uint64_t(object) * overlay.core_bytes, overlay.core_bytes);
        }
    }
    return finite;
}

void xdna_chain_write_residual(const xdna_chain_overlay & overlay,
                               const xdna_chain_command & command,
                               uint32_t                   in_phase,
                               const float *              residual,
                               uint8_t *                  buffer) {
    const xdna_chain_phase &   phase      = command.phases[in_phase];
    const xdna_chain_place &   place      = command.places[in_phase];
    const xdna_chain_segment & segment    = command.matrices[phase.matrix].segments[phase.first_segment];
    const uint32_t             per_stream = segment.padded / overlay.n_streams();
    // the outputs of stream s, in the half of core 0 of its object; zeros past the last output
    for (uint32_t s = 0; s < overlay.n_streams(); s++) {
        float * to = reinterpret_cast<float *>(buffer + place.offset_residual + uint64_t(s) * overlay.object_bytes);
        const uint64_t first = uint64_t(s) * per_stream;
        const uint32_t count =
            first >= segment.outputs ? 0 : uint32_t(std::min<uint64_t>(per_stream, segment.outputs - first));
        if (count > 0) {
            std::memcpy(to, residual + first, size_t(count) * sizeof(float));
        }
        std::memset(to + count, 0, size_t(per_stream - count) * sizeof(float));
    }
}

void xdna_chain_write_norm(const xdna_chain_overlay & overlay,
                           const xdna_chain_command & command,
                           uint32_t                   phase,
                           const float *              weights,
                           uint8_t *                  buffer) {
    const xdna_chain_place & place = command.places[phase];
    const uint32_t           half  = place.padded_k / 2;
    // as X in floats: object m is [chunk m of the first half | chunk m of the second half], zeros past the half
    for (uint32_t object = 0; object < place.objects_x; object++) {
        for (uint32_t core = 0; core < 2; core++) {
            float *        to = reinterpret_cast<float *>(buffer + place.offset_norm + object * overlay.object_bytes +
                                                          core * overlay.core_bytes);
            const uint64_t in_half = uint64_t(object) * XDNA_CHUNK;
            const uint32_t count   = in_half >= half ? 0 : uint32_t(std::min<uint64_t>(XDNA_CHUNK, half - in_half));
            if (count > 0) {
                std::memcpy(to, weights + uint64_t(core) * half + in_half, size_t(count) * sizeof(float));
            }
            std::memset(to + count, 0, size_t(XDNA_CHUNK - count) * sizeof(float));
        }
    }
}

bool xdna_chain_write_recurrence(const xdna_chain_overlay &       overlay,
                                 const xdna_chain_command &       command,
                                 uint32_t                         phase,
                                 const xdna_chain_recurrence_io & io,
                                 uint8_t *                        buffer) {
    const xdna_chain_place & place    = command.places[phase];
    const uint32_t           streams  = overlay.n_streams();
    const uint32_t           per_core = place.objects_x;
    const size_t             bytes    = XDNA_RECURRENCE_DIM * sizeof(float);
    if (io.q == nullptr || io.k == nullptr || io.v == nullptr || io.decay == nullptr || io.beta == nullptr ||
        io.heads_qk == 0) {
        return false;
    }
    bool finite = true;
    // head 32 h + 2 s + c in the half of core c of object h of stream s
    for (uint32_t s = 0; s < streams; s++) {
        for (uint32_t h = 0; h < per_core; h++) {
            for (uint32_t c = 0; c < 2; c++) {
                const uint64_t head = uint64_t(h) * 2 * streams + 2 * s + c;
                float *        to   = reinterpret_cast<float *>(buffer + place.offset_x +
                                                                (uint64_t(s) * per_core + h) * overlay.object_bytes +
                                                                uint64_t(c) * overlay.core_bytes);
                std::memcpy(to + XDNA_RECURRENCE_Q, io.q + (head % io.heads_qk) * io.stride_q, bytes);
                std::memcpy(to + XDNA_RECURRENCE_K, io.k + (head % io.heads_qk) * io.stride_k, bytes);
                const float   beta = io.beta[head];
                const float * v    = io.v + head * io.stride_v;
                for (uint32_t i = 0; i < XDNA_RECURRENCE_DIM; i++) {
                    to[XDNA_RECURRENCE_BETA_V + i] = beta * v[i];
                }
                to[XDNA_RECURRENCE_DECAY]      = io.decay[head];
                to[XDNA_RECURRENCE_BETA_DECAY] = beta * io.decay[head];
                finite =
                    finite && std::isfinite(to[XDNA_RECURRENCE_DECAY]) && std::isfinite(to[XDNA_RECURRENCE_BETA_DECAY]);
            }
        }
    }
    return finite;
}

namespace {

// The channel of the convolution that core 1 of stream s takes as its channel c of 512: q and k of the head of keys s,
// v of head s and v of head s + 16
inline uint32_t xdna_chain_linear_channel(uint32_t stream, uint32_t channel) {
    const uint32_t part = channel / XDNA_RECURRENCE_DIM;
    const uint32_t at   = channel % XDNA_RECURRENCE_DIM;
    const uint32_t keys = XDNA_CHAIN_LINEAR_KEYS * XDNA_RECURRENCE_DIM;
    switch (part) {
        case 0:
            return stream * XDNA_RECURRENCE_DIM + at;
        case 1:
            return keys + stream * XDNA_RECURRENCE_DIM + at;
        case 2:
            return 2 * keys + stream * XDNA_RECURRENCE_DIM + at;
        default:
            return 2 * keys + (stream + XDNA_CHAIN_LINEAR_KEYS) * XDNA_RECURRENCE_DIM + at;
    }
}

}  // namespace

bool xdna_chain_write_linear(const xdna_chain_overlay &   overlay,
                             const xdna_chain_command &   command,
                             uint32_t                     phase,
                             const xdna_chain_linear_io & io,
                             uint8_t *                    buffer) {
    const xdna_chain_place & place   = command.places[phase];
    const uint32_t           streams = overlay.n_streams();
    if (io.input == nullptr || io.stride < XDNA_CHAIN_LINEAR_CHANNELS || io.z == nullptr || io.decay == nullptr ||
        io.beta == nullptr) {
        return false;
    }
    // E of the gated norm: the outputs of the recurrence lack the 1 / sqrt(128) of ggml (see the kernel)
    const float eps_gated = io.eps_gated * float(XDNA_RECURRENCE_DIM * XDNA_RECURRENCE_DIM);
    bool        finite    = std::isfinite(eps_gated) && std::isfinite(io.eps_l2);
    for (uint32_t s = 0; s < streams; s++) {
        uint8_t * object1 = buffer + place.offset_x + uint64_t(s) * 2 * overlay.object_bytes;
        uint8_t * object2 = object1 + overlay.object_bytes;
        for (uint32_t c = 0; c < 2; c++) {
            // the scalars of the head of the core
            const uint32_t head                = s + c * streams;
            float scalars[XDNA_LINEAR_SCALARS] = { io.beta[head], io.decay[head], io.beta[head] * io.decay[head],
                                                   eps_gated, io.eps_l2 };
            for (float value : scalars) {
                finite = finite && std::isfinite(value);
            }
            std::memcpy(object1 + uint64_t(c) * overlay.core_bytes, scalars, sizeof(scalars));
        }
        // core 1: x of the channels of the pair, their old states by tap, and z of heads s + 16 and s
        uint16_t *    input  = reinterpret_cast<uint16_t *>(object1 + overlay.core_bytes + XDNA_LINEAR_INPUT);
        uint16_t *    states = reinterpret_cast<uint16_t *>(object1 + overlay.core_bytes + XDNA_LINEAR_STATES);
        const float * token  = io.input + (XDNA_CHAIN_LINEAR_TAPS - 1) * io.stride;
        for (uint32_t i = 0; i < XDNA_LINEAR_CHANNELS; i++) {
            const uint32_t channel = xdna_chain_linear_channel(s, i);
            const float    x       = token[channel];
            finite                 = finite && std::isfinite(x);
            input[i]               = xdna_bf16_from_float(x);
            for (uint32_t t = 0; t + 1 < XDNA_CHAIN_LINEAR_TAPS; t++) {
                const float state                    = io.input[t * io.stride + channel];
                finite                               = finite && std::isfinite(state);
                states[t * XDNA_LINEAR_CHANNELS + i] = xdna_bf16_from_float(state);
            }
        }
        uint16_t * z = reinterpret_cast<uint16_t *>(object2 + overlay.core_bytes);
        for (uint32_t i = 0; i < XDNA_RECURRENCE_DIM; i++) {
            const float near         = io.z[uint64_t(s + streams) * XDNA_RECURRENCE_DIM + i];
            const float far          = io.z[uint64_t(s) * XDNA_RECURRENCE_DIM + i];
            finite                   = finite && std::isfinite(near) && std::isfinite(far);
            z[i]                     = xdna_bf16_from_float(near);
            z[XDNA_LINEAR_Z / 2 + i] = xdna_bf16_from_float(far);
        }
    }
    return finite;
}

void xdna_chain_linear_matrix(const xdna_chain_overlay & overlay, xdna_chain_matrix & matrix) {
    matrix         = xdna_chain_matrix();
    matrix.part_w  = overlay.object_bytes;
    matrix.bytes_w = uint64_t(overlay.n_streams()) * overlay.object_bytes;
}

bool xdna_chain_pack_linear(const xdna_chain_overlay & overlay,
                            const float *              conv,
                            const float *              in_norm,
                            uint8_t *                  buffer) {
    const uint32_t streams = overlay.n_streams();
    std::memset(buffer, 0, uint64_t(streams) * overlay.object_bytes);
    // the weights of the gated norm times sqrt(128) (see the kernel)
    const float root   = std::sqrt(float(XDNA_RECURRENCE_DIM));
    bool        finite = true;
    for (uint32_t s = 0; s < streams; s++) {
        uint16_t * norm =
            reinterpret_cast<uint16_t *>(buffer + uint64_t(s) * overlay.object_bytes + overlay.core_bytes);
        uint16_t * weights = norm + XDNA_LINEAR_WEIGHTS / 2;
        for (uint32_t i = 0; i < XDNA_RECURRENCE_DIM; i++) {
            finite  = finite && std::isfinite(in_norm[i]);
            norm[i] = xdna_bf16_from_float(in_norm[i] * root);
        }
        for (uint32_t i = 0; i < XDNA_LINEAR_CHANNELS; i++) {
            const uint32_t channel = xdna_chain_linear_channel(s, i);
            for (uint32_t t = 0; t < XDNA_CHAIN_LINEAR_TAPS; t++) {
                const float weight                    = conv[uint64_t(channel) * XDNA_CHAIN_LINEAR_TAPS + t];
                finite                                = finite && std::isfinite(weight);
                weights[t * XDNA_LINEAR_CHANNELS + i] = xdna_bf16_from_float(weight);
            }
        }
    }
    return finite;
}

void xdna_chain_read_recurrence(const xdna_chain_command & command,
                                uint32_t                   in_phase,
                                const uint8_t *            buffer,
                                float *                    outputs,
                                float                      scale) {
    const xdna_chain_phase & phase = command.phases[in_phase];
    const float *            from  = reinterpret_cast<const float *>(buffer + command.places[in_phase].offset_y[0]);
    const uint64_t           count = uint64_t(phase.recurrence.heads) * XDNA_RECURRENCE_DIM;
    for (uint64_t i = 0; i < count; i++) {
        outputs[i] = from[i] * scale;
    }
}

uint32_t xdna_chain_reads(const xdna_chain_command & command, uint32_t in_phase, xdna_chain_read * reads) {
    const xdna_chain_phase &  phase  = command.phases[in_phase];
    const xdna_chain_place &  place  = command.places[in_phase];
    const xdna_chain_matrix & matrix = command.matrices[phase.matrix];
    if (phase.recurrence.heads != 0) {
        // the outputs of the recurrence, [head][128]
        reads[0].offset  = place.offset_y[0];
        reads[0].records = 1;
        reads[0].bytes   = place.bytes_y;
        reads[0].stride  = place.bytes_y;
        return 1;
    }
    // as xdna_chain_read_y goes: the blocks up to the last given output of every segment, all their rows, in one piece
    for (uint32_t g = 0; g < phase.n_segments; g++) {
        const xdna_chain_segment & segment = matrix.segments[phase.first_segment + g];
        reads[g].offset                    = place.offset_y[g];
        reads[g].records                   = 1;
        reads[g].bytes = uint64_t((segment.outputs + XDNA_ROW_FLOATS - 1) / XDNA_ROW_FLOATS) * phase.rows *
                         XDNA_ROW_FLOATS * sizeof(float);
        reads[g].stride = reads[g].bytes;
    }
    return phase.n_segments;
}

void xdna_chain_read_y(const xdna_chain_overlay & overlay,
                       const xdna_chain_command & command,
                       uint32_t                   in_phase,
                       const uint8_t *            buffer,
                       const xdna_gemm_target *   targets,
                       uint32_t                   in_targets) {
    const xdna_chain_phase &  phase  = command.phases[in_phase];
    const xdna_chain_place &  place  = command.places[in_phase];
    const xdna_chain_matrix & matrix = command.matrices[phase.matrix];
    (void) overlay;
    // A segment is [block][row][32 outputs], the blocks of all its streams one after the other (stream s makes the
    // blocks s * B to (s + 1) * B - 1), so output o of it is at float (o / 32 * rows + row) * 32 + o % 32: with one row,
    // at float o, and what a target takes of the segment is copied at once. Version 6 had room for 8 rows in every block,
    // [4 groups][8 rows][8 outputs]: with one row 7 of every 8 floats were sent for nothing, and the 8 that are read came
    // a cache line in four.
    for (uint32_t g = 0; g < phase.n_segments; g++) {
        const xdna_chain_segment & segment = matrix.segments[phase.first_segment + g];
        const float *              base    = reinterpret_cast<const float *>(buffer + place.offset_y[g]);
        const uint32_t             rows    = phase.rows;
        for (uint32_t t = 0; t < in_targets; t++) {
            const xdna_gemm_target & into = targets[t];
            // the outputs of the segment that the target takes, in the numbering of the targets
            const uint64_t           lo   = std::max<uint64_t>(into.first, segment.first);
            const uint64_t           hi =
                std::min<uint64_t>(uint64_t(into.first) + into.count, uint64_t(segment.first) + segment.outputs);
            if (lo >= hi) {
                continue;
            }
            if (rows == 1) {
                std::memcpy(into.data + (lo - into.first), base + (lo - segment.first),
                            size_t(hi - lo) * sizeof(float));
                continue;
            }
            // several rows: block by block, every row of what the target takes of the block at once
            for (uint64_t out = lo; out < hi;) {
                const uint64_t in    = out - segment.first;
                const uint64_t block = in / XDNA_ROW_FLOATS;
                const uint64_t end   = std::min<uint64_t>(hi, uint64_t(segment.first) + (block + 1) * XDNA_ROW_FLOATS);
                for (uint32_t r = 0; r < rows; r++) {
                    std::memcpy(into.data + r * into.stride + (out - into.first),
                                base + (block * rows + r) * XDNA_ROW_FLOATS + in % XDNA_ROW_FLOATS,
                                size_t(end - out) * sizeof(float));
                }
                out = end;
            }
        }
    }
}
