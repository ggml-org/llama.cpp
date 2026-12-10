#include "xdna-moe.h"

#include "xdna-bfp16.h"
#include "xdna-insts.h"
#include "xdna-workers.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#    include <immintrin.h>
#endif

namespace {

constexpr uint32_t XDNA_MANIFEST_VERSION    = 1;
constexpr uint32_t XDNA_STREAMS_EXPECTED    = 16;
constexpr uint32_t XDNA_CORE_BYTES_EXPECTED = 4608;
constexpr uint32_t XDNA_BLOCK               = 8;
constexpr uint32_t XDNA_BLOCK_BYTES         = 9;
constexpr uint32_t XDNA_GROUP_BYTES         = XDNA_BLOCK * XDNA_BLOCK_BYTES;  // 72 bytes (4608 = 64 * 72)
constexpr uint32_t XDNA_GROUPS_OUT          = 4;
constexpr uint32_t XDNA_BLOCK_OUTPUTS       = 32;
constexpr uint32_t XDNA_GROUP_OUTPUTS       = 8;
constexpr uint32_t XDNA_SUPER               = 256;
constexpr uint32_t XDNA_TILE_BYTES_X        = 32 * XDNA_GROUP_BYTES;  // 2304 bytes per row-group and tile of K
constexpr uint32_t XDNA_PARAMS_WORDS        = 16;
constexpr uint32_t XDNA_PARAMS_HEADER_BYTES = XDNA_PARAMS_WORDS * sizeof(int32_t);
constexpr uint64_t XDNA_PAGE_BYTES          = 4096;

constexpr uint32_t XDNA_BUFFER_IO = 0;
constexpr uint32_t XDNA_BUFFER_W  = 1;

constexpr uint32_t XDNA_PARAM_CHUNKS      = 0;
constexpr uint32_t XDNA_PARAM_TILES       = 1;
constexpr uint32_t XDNA_PARAM_SWIGLU      = 2;
constexpr uint32_t XDNA_PARAM_BLOCKS0     = 3;
constexpr uint32_t XDNA_PARAM_OBJECTS0    = 4;
constexpr uint32_t XDNA_PARAM_FORMAT0     = 5;
constexpr uint32_t XDNA_PARAM_BLOCKS1     = 6;
constexpr uint32_t XDNA_PARAM_OBJECTS1    = 7;
constexpr uint32_t XDNA_PARAM_FORMAT1     = 8;
constexpr uint32_t XDNA_PARAM_TAIL_GROUPS = 9;
constexpr uint32_t XDNA_PARAM_TAIL_SUBS   = 10;

uint64_t xdna_moe_round_up(uint64_t value, uint64_t step) {
    return (value + step - 1) / step * step;
}

bool xdna_moe_set_stream(std::vector<xdna_overlay_stream> & streams,
                         uint32_t                           number,
                         uint32_t                           column,
                         uint32_t                           channel) {
    if (number >= XDNA_STREAMS_EXPECTED || column > 255 || channel > 255) {
        return false;
    }
    if (streams.size() <= number) {
        streams.resize(number + 1, xdna_overlay_stream{ 255, 255 });
    }
    streams[number] = { uint8_t(column), uint8_t(channel) };
    return true;
}

bool xdna_moe_complete(const std::vector<xdna_overlay_stream> & streams) {
    if (streams.size() != XDNA_STREAMS_EXPECTED) {
        return false;
    }
    for (const xdna_overlay_stream & stream : streams) {
        if (stream.column == 255) {
            return false;
        }
    }
    return true;
}

uint8_t * xdna_moe_group_ptr_x(uint8_t *                chunk_x,
                               const xdna_moe_overlay & overlay,
                               uint32_t                 core,
                               uint32_t                 row_groups,
                               uint32_t                 local_group_k,
                               uint32_t                 rg) {
    const uint64_t core_offset = (uint64_t(local_group_k) * row_groups + rg) * XDNA_GROUP_BYTES;
    const uint64_t object      = core_offset / overlay.core_bytes;
    const uint64_t within      = core_offset % overlay.core_bytes;
    return chunk_x + object * overlay.object_bytes + uint64_t(core) * overlay.core_bytes + within;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2,fma"))) void xdna_moe_scale_write_avx2(const float * src,
                                                                   float *       dst,
                                                                   uint32_t      count,
                                                                   float         in_scale,
                                                                   bool          accumulate) {
    const __m256 scale = _mm256_set1_ps(in_scale);
    uint32_t     i     = 0;
    if (accumulate) {
        for (; i + 8 <= count; i += 8) {
            const __m256 prev = _mm256_loadu_ps(dst + i);
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), scale, prev));
        }
    } else if (in_scale == 1.0f) {
        std::memcpy(dst, src, size_t(count) * sizeof(float));
        return;
    } else {
        for (; i + 8 <= count; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), scale));
        }
    }
    for (; i < count; i++) {
        if (accumulate) {
            dst[i] += in_scale * src[i];
        } else {
            dst[i] = in_scale * src[i];
        }
    }
}

__attribute__((target("avx2,fma"))) void xdna_moe_add_copy_avx2(const float * src,
                                                                const float * also,
                                                                float *       dst,
                                                                uint32_t      count) {
    uint32_t i = 0;
    for (; i + 8 <= count; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(src + i), _mm256_loadu_ps(also + i)));
    }
    for (; i < count; i++) {
        dst[i] = src[i] + also[i];
    }
}

__attribute__((target("avx2"))) void xdna_moe_norm_row_avx2(const float * src,
                                                            const float * weights,
                                                            float *       dst,
                                                            uint32_t      count,
                                                            float         in_scale) {
    const __m256 scale = _mm256_set1_ps(in_scale);
    uint32_t     i     = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 normed = _mm256_mul_ps(_mm256_loadu_ps(src + i), scale);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(normed, _mm256_loadu_ps(weights + i)));
    }
    for (; i < count; i++) {
        dst[i] = (src[i] * in_scale) * weights[i];
    }
}

#endif

void xdna_moe_add_copy(const float * src, const float * also, float * dst, uint32_t count) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (has_avx2_fma) {
        xdna_moe_add_copy_avx2(src, also, dst, count);
        return;
    }
#endif
    for (uint32_t i = 0; i < count; i++) {
        dst[i] = src[i] + also[i];
    }
}

void xdna_moe_norm_row(const float * src, const float * weights, float * dst, uint32_t count, float scale) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
    if (has_avx2) {
        xdna_moe_norm_row_avx2(src, weights, dst, count, scale);
        return;
    }
#endif
    for (uint32_t i = 0; i < count; i++) {
        dst[i] = (src[i] * scale) * weights[i];
    }
}

void xdna_moe_scale_write(const float * src, float * dst, uint32_t count, float scale, bool accumulate) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (has_avx2_fma) {
        xdna_moe_scale_write_avx2(src, dst, count, scale, accumulate);
        return;
    }
#endif
    if (!accumulate && scale == 1.0f) {
        std::memcpy(dst, src, size_t(count) * sizeof(float));
        return;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (accumulate) {
            dst[i] += scale * src[i];
        } else {
            dst[i] = scale * src[i];
        }
    }
}

bool xdna_moe_read_u32(std::istringstream & words, uint32_t & out) {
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

bool xdna_moe_no_extra(std::istringstream & words) {
    std::string extra;
    return !(words >> extra);
}

}  // namespace

bool xdna_moe_overlay::load(const std::string & path, std::string & error) {
    std::ifstream file(path);
    if (!file) {
        error = "cannot open the manifest " + path;
        return false;
    }
    *this            = xdna_moe_overlay();
    bool        seen = false;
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
        if (key == "xdna2-moe") {
            uint32_t version = 0;
            ok   = xdna_moe_read_u32(words, version) && version == XDNA_MANIFEST_VERSION && xdna_moe_no_extra(words);
            seen = ok;
        } else if (key == "array") {
            ok = xdna_moe_read_u32(words, columns) && xdna_moe_read_u32(words, rows) &&
                 xdna_moe_read_u32(words, memory_rows) && columns <= 64 && rows <= 32 && memory_rows <= 8 &&
                 xdna_moe_no_extra(words);
        } else if (key == "kernel") {
            ok = bool(words >> kernel) && xdna_moe_no_extra(words);
        } else if (key == "object") {
            ok = xdna_moe_read_u32(words, object_bytes) && xdna_moe_read_u32(words, core_bytes) &&
                 object_bytes <= (1u << 20) && core_bytes <= (1u << 20) && xdna_moe_no_extra(words);
        } else if (key == "x") {
            ok = xdna_moe_read_u32(words, kept_x) && xdna_moe_read_u32(words, room_x) && kept_x <= (1u << 20) &&
                 room_x <= (1u << 20) && xdna_moe_no_extra(words);
        } else if (key == "rows") {
            ok = xdna_moe_read_u32(words, rows_max) && rows_max <= 65536 && xdna_moe_no_extra(words);
        } else if (key == "chunks") {
            ok = xdna_moe_read_u32(words, chunks_max) && chunks_max <= 65536 && xdna_moe_no_extra(words);
        } else if (key == "segments") {
            ok = xdna_moe_read_u32(words, n_segments) && n_segments >= 1 && n_segments <= XDNA_MOE_SEGMENTS_MAX &&
                 xdna_moe_no_extra(words);
        } else if (key == "chain") {
            ok = xdna_moe_read_u32(words, chain_floats) && chain_floats <= (1u << 20) && xdna_moe_no_extra(words);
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
            ok = bool(words >> name) && xdna_moe_read_u32(words, number) && xdna_moe_read_u32(words, column) &&
                 xdna_moe_read_u32(words, channel) && (name == "W" || name == "Y") && xdna_moe_no_extra(words) &&
                 xdna_moe_set_stream(name == "W" ? streams_w : streams_y, number, column, channel);
        } else {
            ok = false;
        }
        if (!ok) {
            error = "line " + std::to_string(line_number) + " of the manifest " + path + " is not understood";
            return false;
        }
    }
    if (!seen || columns == 0 || kernel.empty() || core_bytes != XDNA_CORE_BYTES_EXPECTED ||
        object_bytes != 2 * XDNA_CORE_BYTES_EXPECTED || room_x < XDNA_TILE_BYTES_X || kept_x != room_x + core_bytes ||
        rows_max == 0 || rows_max % XDNA_BLOCK != 0 || chunks_max == 0 ||
        chunks_max > (core_bytes - XDNA_PARAMS_HEADER_BYTES) / sizeof(uint32_t) || n_segments == 0 ||
        chain_floats < XDNA_BLOCK_OUTPUTS || !takes(XDNA_GEMV_FORMAT_BFP16) || !xdna_moe_complete(streams_w) ||
        !xdna_moe_complete(streams_y)) {
        error = "the manifest " + path + " does not describe a complete mixture-of-experts overlay";
        return false;
    }
    return true;
}

uint32_t xdna_moe_max_rows(const xdna_moe_overlay & overlay, const xdna_moe_matrix & matrix) {
    if (matrix.tiles_core == 0 || matrix.blocks_emit == 0 || matrix.padded_k == 0) {
        return 0;
    }
    const uint64_t row_group_bytes = uint64_t(matrix.padded_k / (2 * XDNA_BLOCK)) * XDNA_GROUP_BYTES;
    const uint32_t max_groups =
        uint32_t(std::min<uint64_t>(overlay.rows_max / XDNA_BLOCK, overlay.room_x / row_group_bytes));
    uint32_t max_rows = max_groups * XDNA_BLOCK;
    if (matrix.swiglu) {
        const uint32_t by_chain = overlay.chain_floats / (matrix.blocks_emit * XDNA_BLOCK_OUTPUTS);
        max_rows                = std::min(max_rows, by_chain);
    }
    return max_rows;
}

bool xdna_moe_matrix_shape(const xdna_moe_overlay & overlay,
                           uint32_t                 experts,
                           uint32_t                 k,
                           const xdna_gemv_part *   parts,
                           uint32_t                 in_parts,
                           bool                     swiglu,
                           xdna_moe_matrix &        matrix,
                           std::string &            error) {
    const uint64_t streams = overlay.n_streams();
    if (experts == 0 || k == 0 || streams == 0) {
        error = "the expert matrix is empty";
        return false;
    }
    if ((swiglu && in_parts != 2) || (!swiglu && in_parts != 1) || in_parts > overlay.n_segments) {
        error = "the mixture-of-experts overlay takes 1 segment, or 2 segments fused with SwiGLU";
        return false;
    }
    if (swiglu && parts[0].outputs != parts[1].outputs) {
        error = "the gate and up segments of a SwiGLU must have the same outputs";
        return false;
    }
    bool can_symmetric_sub_tiles = k % 128 == 0 && k % (2 * XDNA_SUPER) != 0;
    for (uint32_t i = 0; can_symmetric_sub_tiles && i < in_parts; i++) {
        can_symmetric_sub_tiles  = parts[i].format == XDNA_GEMV_FORMAT_Q8_0 || parts[i].format == XDNA_GEMV_FORMAT_Q5_1;
        const uint32_t half_try  = k / 2;
        const uint32_t tiles_try = (half_try + XDNA_SUPER - 1) / XDNA_SUPER;
        const uint32_t subs_try  = (half_try - (tiles_try - 1) * XDNA_SUPER) / 32;
        const uint64_t piece_pair = uint64_t(tiles_try - 1) * xdna_gemv_piece_bytes(parts[i].format) +
                                    xdna_gemv_sub_piece_bytes(parts[i].format, subs_try);
        if (parts[i].outputs > streams * XDNA_BLOCK_OUTPUTS &&
            uint64_t(XDNA_GROUPS_OUT) * piece_pair < overlay.core_bytes) {
            can_symmetric_sub_tiles = false;
        }
    }
    const uint64_t padded_k = can_symmetric_sub_tiles ? uint64_t(k) : xdna_moe_round_up(k, 2 * XDNA_SUPER);
    const uint32_t half_k   = uint32_t(padded_k / 2);
    matrix                  = xdna_moe_matrix();
    matrix.experts          = experts;
    matrix.k                = k;
    matrix.padded_k         = uint32_t(padded_k);
    matrix.tiles_core       = (half_k + XDNA_SUPER - 1) / XDNA_SUPER;
    matrix.tail_subs        = can_symmetric_sub_tiles ? (half_k - (matrix.tiles_core - 1) * XDNA_SUPER) / 32 : 8u;
    matrix.n_segments       = in_parts;
    matrix.swiglu           = swiglu;
    uint64_t expert_bytes   = 0;
    for (uint32_t i = 0; i < in_parts; i++) {
        const xdna_gemv_part & part = parts[i];
        if (!overlay.takes(part.format) || part.outputs == 0) {
            error = "the mixture-of-experts overlay does not take this format of weights";
            return false;
        }
        const uint32_t step_k =
            (part.format == XDNA_GEMV_FORMAT_Q8_0 || part.format == XDNA_GEMV_FORMAT_Q5_1) ? 32u : XDNA_SUPER;
        if (part.format != XDNA_GEMV_FORMAT_BFP16 && k % step_k != 0) {
            error = "weights in the formats of ggml come in blocks of 256 (or 32 for Q8_0 and Q5_1) values of K";
            return false;
        }
        const uint32_t     full_piece = xdna_gemv_piece_bytes(part.format);
        const uint32_t     tail_piece = xdna_gemv_sub_piece_bytes(part.format, matrix.tail_subs);
        const uint64_t     group_span = uint64_t(matrix.tiles_core - 1) * full_piece + tail_piece;
        const uint64_t     core_block = uint64_t(XDNA_GROUPS_OUT) * group_span;
        xdna_moe_segment & segment    = matrix.segments[i];
        segment.format                = part.format;
        segment.outputs               = part.outputs;
        uint32_t padded               = uint32_t(xdna_moe_round_up(part.outputs, streams * XDNA_GROUP_OUTPUTS));
        uint32_t per_stream           = uint32_t(padded / streams);
        uint32_t blocks               = (per_stream + XDNA_BLOCK_OUTPUTS - 1) / XDNA_BLOCK_OUTPUTS;
        uint32_t tail_groups          = (per_stream - (blocks - 1) * XDNA_BLOCK_OUTPUTS) / XDNA_GROUP_OUTPUTS;
        // when blocks >= 2, a tail block shorter than one core half-object (4608 B) could finish inside the same object
        // where block blocks - 2 ended; pad to full blocks in that small-K case so at most one block ends per object
        if (blocks >= 2 && uint64_t(tail_groups) * group_span < overlay.core_bytes) {
            padded      = uint32_t(xdna_moe_round_up(part.outputs, streams * XDNA_BLOCK_OUTPUTS));
            per_stream  = uint32_t(padded / streams);
            blocks      = per_stream / XDNA_BLOCK_OUTPUTS;
            tail_groups = XDNA_GROUPS_OUT;
        }
        if (swiglu && i == 1 && tail_groups != matrix.segments[0].tail_groups) {
            padded                            = uint32_t(xdna_moe_round_up(part.outputs, streams * XDNA_BLOCK_OUTPUTS));
            blocks                            = uint32_t(padded / (streams * XDNA_BLOCK_OUTPUTS));
            tail_groups                       = XDNA_GROUPS_OUT;
            xdna_moe_segment & seg0           = matrix.segments[0];
            const uint64_t     old_seg0_bytes = uint64_t(seg0.objects) * overlay.object_bytes;
            seg0.padded                       = padded;
            seg0.blocks                       = blocks;
            seg0.tail_groups                  = XDNA_GROUPS_OUT;
            seg0.objects = uint32_t((uint64_t(blocks) * seg0.core_block + overlay.core_bytes - 1) / overlay.core_bytes);
            expert_bytes = expert_bytes - old_seg0_bytes + uint64_t(seg0.objects) * overlay.object_bytes;
        }
        segment.padded            = padded;
        segment.blocks            = blocks;
        segment.tail_groups       = tail_groups;
        segment.core_block        = core_block;
        const uint64_t core_tail  = uint64_t(tail_groups) * group_span;
        const uint64_t core_total = uint64_t(blocks - 1) * core_block + core_tail;
        const uint64_t objects    = (core_total + overlay.core_bytes - 1) / overlay.core_bytes;
        if (objects == 0 || objects > 0x7fffffffu) {
            error = "an expert segment is too large";
            return false;
        }
        segment.objects       = uint32_t(objects);
        segment.offset_expert = expert_bytes;
        expert_bytes += uint64_t(segment.objects) * overlay.object_bytes;
    }
    matrix.outputs          = matrix.segments[0].outputs;
    matrix.padded_out       = matrix.segments[0].padded;
    matrix.blocks_emit      = matrix.segments[0].blocks;
    matrix.tail_groups_emit = matrix.segments[0].tail_groups;
    matrix.expert_bytes     = expert_bytes;
    matrix.part_w           = uint64_t(experts) * expert_bytes;
    matrix.bytes_w          = streams * matrix.part_w;
    if (xdna_moe_max_rows(overlay, matrix) == 0) {
        error = "a row of K = " + std::to_string(k) + " does not fit in a core of the mixture-of-experts overlay";
        return false;
    }
    return true;
}

bool xdna_moe_pack_expert_segment(const xdna_moe_overlay & overlay,
                                  const xdna_moe_matrix &  matrix,
                                  uint32_t                 expert,
                                  uint32_t                 in_segment,
                                  const void *             rows,
                                  uint64_t                 row_bytes,
                                  uint8_t *                buffer) {
    if (expert >= matrix.experts || in_segment >= matrix.n_segments) {
        return false;
    }
    const xdna_moe_segment & segment    = matrix.segments[in_segment];
    const uint32_t           streams    = overlay.n_streams();
    const uint32_t           per_stream = segment.padded / streams;
    const uint32_t           half_k     = matrix.padded_k / 2;
    alignas(64) uint8_t      piece[2304];
    for (uint32_t stream = 0; stream < streams; stream++) {
        uint8_t * part =
            buffer + uint64_t(stream) * matrix.part_w + uint64_t(expert) * matrix.expert_bytes + segment.offset_expert;
        std::memset(part + uint64_t(segment.objects - 1) * overlay.object_bytes, 0, overlay.object_bytes);
        const uint64_t first = uint64_t(stream) * per_stream;
        const uint32_t given =
            first >= segment.outputs ? 0 : uint32_t(std::min<uint64_t>(per_stream, segment.outputs - first));
        const uint8_t * from =
            static_cast<const uint8_t *>(rows) + std::min<uint64_t>(first, segment.outputs) * row_bytes;
        for (uint32_t block = 0; block < segment.blocks; block++) {
            const uint32_t groups_now = (block + 1 == segment.blocks) ? segment.tail_groups : XDNA_GROUPS_OUT;
            for (uint32_t core = 0; core < 2; core++) {
                uint64_t in_core = uint64_t(block) * segment.core_block;
                for (uint32_t tile = 0; tile < matrix.tiles_core; tile++) {
                    const uint32_t subs_now    = (tile + 1 == matrix.tiles_core) ? matrix.tail_subs : 8u;
                    const uint32_t piece_bytes = xdna_gemv_sub_piece_bytes(segment.format, subs_now);
                    const uint32_t first_k     = core * half_k + tile * XDNA_SUPER;
                    for (uint32_t group = 0; group < groups_now; group++) {
                        const uint32_t row = block * XDNA_BLOCK_OUTPUTS + group * XDNA_GROUP_OUTPUTS;
                        if (!xdna_gemv_sub_piece(segment.format, from, given, matrix.k, row_bytes, row, first_k,
                                                 subs_now, piece)) {
                            return false;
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
        }
    }
    return true;
}

bool xdna_moe_command_shape(const xdna_moe_overlay & overlay,
                            const xdna_moe_matrix &  matrix,
                            const xdna_moe_chunk *   chunks,
                            uint32_t                 in_chunks,
                            xdna_moe_command &       command,
                            std::string &            error) {
    const uint32_t max_rows = xdna_moe_max_rows(overlay, matrix);
    if (in_chunks == 0 || in_chunks > overlay.chunks_max || max_rows == 0) {
        error =
            "a command of the mixture-of-experts overlay runs 1 to " + std::to_string(overlay.chunks_max) + " chunks";
        return false;
    }
    command          = xdna_moe_command();
    command.matrix   = matrix;
    command.n_chunks = in_chunks;
    command.chunks.assign(chunks, chunks + in_chunks);
    command.places.resize(in_chunks);
    uint64_t offset     = overlay.object_bytes;  // object 0 holds the parameters and the chunk table
    uint64_t total_rows = 0;
    for (uint32_t c = 0; c < in_chunks; c++) {
        const xdna_moe_chunk & chunk = chunks[c];
        if (chunk.expert >= matrix.experts || chunk.rows == 0 || chunk.rows > max_rows) {
            error = "a chunk of the mixture-of-experts command has an invalid expert or row count";
            return false;
        }
        const uint32_t row_groups   = (chunk.rows + XDNA_BLOCK - 1) / XDNA_BLOCK;
        const uint64_t core_bytes_x = uint64_t(row_groups) * (matrix.padded_k / (2 * XDNA_BLOCK)) * XDNA_GROUP_BYTES;
        const uint32_t objects_x    = uint32_t((core_bytes_x + overlay.core_bytes - 1) / overlay.core_bytes);
        command.places[c]           = { row_groups, objects_x, uint32_t(total_rows), offset };
        offset += uint64_t(objects_x) * overlay.object_bytes;
        total_rows += chunk.rows;
    }
    if (total_rows > 0x7fffffffu) {
        error = "the mixture-of-experts command has too many rows";
        return false;
    }
    command.total_rows     = uint32_t(total_rows);
    command.bytes_in       = offset;
    command.offset_y       = xdna_moe_round_up(offset, XDNA_PAGE_BYTES) + XDNA_PAGE_BYTES;
    command.stream_bytes_y = total_rows * matrix.blocks_emit * XDNA_BLOCK_OUTPUTS * sizeof(float);
    command.bytes_y        = uint64_t(overlay.n_streams()) * command.stream_bytes_y;
    command.bytes_io       = command.offset_y + command.bytes_y;
    return true;
}

bool xdna_moe_plan(const xdna_moe_overlay & overlay,
                   const xdna_moe_command & command,
                   std::vector<uint32_t> &  instructions_arr,
                   std::string &            error) {
    const uint32_t streams = overlay.n_streams();
    if (command.n_chunks == 0 || command.n_chunks > overlay.chunks_max || streams != XDNA_STREAMS_EXPECTED) {
        error = "the mixture-of-experts command is empty or invalid";
        return false;
    }
    xdna_instructions instructions;
    instructions.reserve(1024 + size_t(command.n_chunks) * streams * 68);
    xdna_shim_dma dma(instructions, overlay.columns);
    auto linear_fn = [](const xdna_overlay_stream & stream, xdna_direction direction, uint32_t buffer, uint64_t offset,
                        uint64_t bytes, bool token) {
        xdna_shim_transfer transfer;
        transfer.column    = stream.column;
        transfer.direction = direction;
        transfer.channel   = stream.channel;
        transfer.buffer    = buffer;
        transfer.offset    = offset;
        transfer.bytes     = bytes;
        transfer.token     = token;
        return transfer;
    };

    // One S2MM descriptor per stream drains all emitted rows of all chunks linearly (2 descriptors per shim column).
    xdna_shim_task task_y[XDNA_STREAMS_EXPECTED];
    for (uint32_t s = 0; s < streams; s++) {
        if (!dma.push(linear_fn(overlay.streams_y[s], XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_IO,
                                command.offset_y + uint64_t(s) * command.stream_bytes_y, command.stream_bytes_y, true),
                      task_y[s], error)) {
            return false;
        }
    }

    // Three pairs of MM2S descriptors per stream (12 descriptors per shim column; 14 of 16 in all): chunk c prepares its
    // descriptors in slot c % 3 while chunks c - 2 and c - 1 stream, then awaits chunk c - 2, frees its descriptors and
    // starts chunk c so the 4-task hardware queue never runs dry and never overflows.
    xdna_shim_task task_x[3][XDNA_STREAMS_EXPECTED];
    xdna_shim_task task_w[3][XDNA_STREAMS_EXPECTED];
    for (uint32_t c = 0; c < command.n_chunks; c++) {
        const uint32_t               slot  = c % 3;
        const xdna_moe_chunk &       chunk = command.chunks[c];
        const xdna_moe_chunk_place & place = command.places[c];
        const uint64_t               off_x = c == 0 ? 0 : place.offset_x;
        const uint64_t bytes_x = uint64_t(c == 0 ? 1 + place.objects_x : place.objects_x) * overlay.object_bytes;
        const bool     token_w = c + 2 < command.n_chunks;
        for (uint32_t s = 0; s < streams; s++) {
            const uint64_t off_w =
                uint64_t(s) * command.matrix.part_w + uint64_t(chunk.expert) * command.matrix.expert_bytes;
            if (!dma.prepare(
                    linear_fn(overlay.streams_w[s], XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_IO, off_x, bytes_x, false),
                    task_x[slot][s], error) ||
                !dma.prepare(linear_fn(overlay.streams_w[s], XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_W, off_w,
                                       command.matrix.expert_bytes, token_w),
                             task_w[slot][s], error)) {
                return false;
            }
        }
        if (c >= 2) {
            const uint32_t old = (c - 2) % 3;
            for (uint32_t s = 0; s < streams; s++) {
                dma.await(task_w[old][s]);
                dma.release(task_x[old][s]);
                dma.release(task_w[old][s]);
            }
        }
        for (uint32_t s = 0; s < streams; s++) {
            dma.start(task_x[slot][s]);
            dma.start(task_w[slot][s]);
        }
    }

    for (uint32_t s = 0; s < streams; s++) {
        dma.await(task_y[s]);
    }
    for (uint32_t s = 0; s < streams; s++) {
        dma.release(task_y[s]);
    }
    const uint32_t first_tail = command.n_chunks > 2 ? command.n_chunks - 2 : 0;
    for (uint32_t c = first_tail; c < command.n_chunks; c++) {
        const uint32_t slot = c % 3;
        for (uint32_t s = 0; s < streams; s++) {
            dma.release(task_x[slot][s]);
            dma.release(task_w[slot][s]);
        }
    }
    for (uint32_t s = 0; s < streams; s++) {
        dma.settle(overlay.streams_w[s].column, XDNA_DIRECTION_FROM_MEMORY, overlay.streams_w[s].channel);
    }
    instructions.finish_into(overlay.columns, overlay.rows, overlay.memory_rows, instructions_arr);
    return true;
}

void xdna_moe_write_parameters(const xdna_moe_overlay & overlay, const xdna_moe_command & command, uint8_t * buffer) {
    const xdna_moe_matrix & matrix                    = command.matrix;
    int32_t                 params[XDNA_PARAMS_WORDS] = {};
    params[XDNA_PARAM_CHUNKS]                         = int32_t(command.n_chunks);
    params[XDNA_PARAM_TILES]                          = int32_t(matrix.tiles_core);
    params[XDNA_PARAM_SWIGLU]                         = matrix.swiglu ? 1 : 0;
    params[XDNA_PARAM_BLOCKS0]                        = int32_t(matrix.segments[0].blocks);
    params[XDNA_PARAM_OBJECTS0]                       = int32_t(matrix.segments[0].objects);
    params[XDNA_PARAM_FORMAT0]                        = int32_t(matrix.segments[0].format);
    if (matrix.n_segments == 2) {
        params[XDNA_PARAM_BLOCKS1]  = int32_t(matrix.segments[1].blocks);
        params[XDNA_PARAM_OBJECTS1] = int32_t(matrix.segments[1].objects);
        params[XDNA_PARAM_FORMAT1]  = int32_t(matrix.segments[1].format);
    }
    params[XDNA_PARAM_TAIL_GROUPS] = int32_t(matrix.tail_groups_emit);
    params[XDNA_PARAM_TAIL_SUBS]   = int32_t(matrix.tail_subs);
    std::memset(buffer, 0, overlay.core_bytes);
    std::memcpy(buffer, params, sizeof(params));
    uint32_t * table = reinterpret_cast<uint32_t *>(buffer + XDNA_PARAMS_HEADER_BYTES);
    for (uint32_t c = 0; c < command.n_chunks; c++) {
        table[c] = (command.places[c].objects_x << 16) | command.chunks[c].rows;
    }
    std::memcpy(buffer + overlay.core_bytes, buffer, overlay.core_bytes);
}

uint64_t xdna_moe_row_encoded_bytes(const xdna_moe_matrix & matrix) {
    return uint64_t(matrix.padded_k / XDNA_BLOCK) * XDNA_BLOCK_BYTES;
}

bool xdna_moe_encode_row_bfp16(const xdna_moe_matrix & matrix,
                               const float *           row,
                               uint8_t *               encoded,
                               const float *           norm_weights,
                               float                   norm_scale) {
    const uint32_t     total_groups = matrix.padded_k / XDNA_BLOCK;
    const uint32_t     full_groups  = matrix.k / XDNA_BLOCK;
    alignas(32) float  stack_normed[4096];
    std::vector<float> heap_normed;
    const float *      src = row;
    if (norm_weights != nullptr) {
        float * norm_buf = matrix.k <= 4096 ? stack_normed : (heap_normed.resize(matrix.k), heap_normed.data());
        xdna_moe_norm_row(row, norm_weights, norm_buf, matrix.k, norm_scale);
        src = norm_buf;
    }
    if (full_groups > 0 && !xdna_bfp16_encode_nearest(src, XDNA_BLOCK, full_groups, encoded)) {
        return false;
    }
    uint32_t group = full_groups;
    if (group * XDNA_BLOCK < matrix.k) {
        float values[XDNA_BLOCK] = {};
        for (uint32_t i = 0; group * XDNA_BLOCK + i < matrix.k; i++) {
            values[i] = src[group * XDNA_BLOCK + i];
        }
        if (!xdna_bfp16_encode(values, encoded + uint64_t(group) * XDNA_BLOCK_BYTES, XDNA_ROUNDING_NEAREST)) {
            return false;
        }
        group++;
    }
    if (group < total_groups) {
        std::memset(encoded + uint64_t(group) * XDNA_BLOCK_BYTES, 0, uint64_t(total_groups - group) * XDNA_BLOCK_BYTES);
    }
    return true;
}

void xdna_moe_write_chunk_encoded_x(const xdna_moe_overlay & overlay,
                                    const xdna_moe_command & command,
                                    uint32_t                 in_chunk,
                                    const uint8_t * const *  encoded_rows,
                                    uint8_t *                buffer) {
    const xdna_moe_chunk &       chunk       = command.chunks[in_chunk];
    const xdna_moe_chunk_place & place       = command.places[in_chunk];
    const uint32_t               half_groups = command.matrix.padded_k / (2 * XDNA_BLOCK);
    uint8_t *                    chunk_x     = buffer + place.offset_x;
    // zero only the trailing padding of the last X object of the chunk
    std::memset(chunk_x + uint64_t(place.objects_x - 1) * overlay.object_bytes, 0, overlay.object_bytes);
    for (uint32_t core = 0; core < 2; core++) {
        for (uint32_t local_group = 0; local_group < half_groups; local_group++) {
            const uint64_t row_off = uint64_t(core * half_groups + local_group) * XDNA_BLOCK_BYTES;
            for (uint32_t rg = 0; rg < place.row_groups; rg++) {
                uint8_t * to = xdna_moe_group_ptr_x(chunk_x, overlay, core, place.row_groups, local_group, rg);
                for (uint32_t r = 0; r < XDNA_BLOCK; r++) {
                    const uint32_t row = rg * XDNA_BLOCK + r;
                    if (row < chunk.rows) {
                        std::memcpy(to + r * XDNA_BLOCK_BYTES, encoded_rows[row] + row_off, XDNA_BLOCK_BYTES);
                    } else {
                        std::memset(to + r * XDNA_BLOCK_BYTES, 0, XDNA_BLOCK_BYTES);
                    }
                }
            }
        }
    }
}

bool xdna_moe_write_chunk_x(const xdna_moe_overlay & overlay,
                            const xdna_moe_command & command,
                            uint32_t                 in_chunk,
                            const float * const *    rows,
                            uint8_t *                buffer) {
    const xdna_moe_chunk &       chunk       = command.chunks[in_chunk];
    const xdna_moe_chunk_place & place       = command.places[in_chunk];
    const uint32_t               k           = command.matrix.k;
    const uint32_t               half_groups = command.matrix.padded_k / (2 * XDNA_BLOCK);
    uint8_t *                    chunk_x     = buffer + place.offset_x;
    std::memset(chunk_x + uint64_t(place.objects_x - 1) * overlay.object_bytes, 0, overlay.object_bytes);
    for (uint32_t core = 0; core < 2; core++) {
        for (uint32_t local_group = 0; local_group < half_groups; local_group++) {
            const uint32_t column = (core * half_groups + local_group) * XDNA_BLOCK;
            for (uint32_t rg = 0; rg < place.row_groups; rg++) {
                uint8_t * to = xdna_moe_group_ptr_x(chunk_x, overlay, core, place.row_groups, local_group, rg);
                if (column >= k) {
                    std::memset(to, 0, XDNA_GROUP_BYTES);
                    continue;
                }
                const uint32_t valid_rows =
                    rg * XDNA_BLOCK < chunk.rows ? std::min<uint32_t>(XDNA_BLOCK, chunk.rows - rg * XDNA_BLOCK) : 0;
                for (uint32_t r = 0; r < valid_rows; r++) {
                    const float * src = rows[rg * XDNA_BLOCK + r] + column;
                    if (column + XDNA_BLOCK <= k) {
                        if (!xdna_bfp16_encode_nearest(src, XDNA_BLOCK, 1, to + r * XDNA_BLOCK_BYTES)) {
                            return false;
                        }
                    } else {
                        float tail[XDNA_BLOCK] = {};
                        for (uint32_t i = 0; column + i < k; i++) {
                            tail[i] = src[i];
                        }
                        if (!xdna_bfp16_encode(tail, to + r * XDNA_BLOCK_BYTES, XDNA_ROUNDING_NEAREST)) {
                            return false;
                        }
                    }
                }
                if (valid_rows < XDNA_BLOCK) {
                    std::memset(to + valid_rows * XDNA_BLOCK_BYTES, 0, (XDNA_BLOCK - valid_rows) * XDNA_BLOCK_BYTES);
                }
            }
        }
    }
    return true;
}

bool xdna_moe_transcode_y_to_x(const xdna_moe_overlay & overlay,
                               const xdna_moe_command & prev_command,
                               const uint8_t *          prev_buffer,
                               const xdna_moe_command & next_command,
                               uint8_t *                next_buffer,
                               const float *            row_scales,
                               xdna_workers *           workers) {
    if (prev_command.n_chunks != next_command.n_chunks || prev_command.total_rows != next_command.total_rows ||
        prev_command.matrix.outputs != next_command.matrix.k) {
        return false;
    }
    const uint32_t    streams          = overlay.n_streams();
    const uint32_t    prev_blocks      = prev_command.matrix.blocks_emit;
    const uint32_t    prev_per_stream  = prev_command.matrix.padded_out / streams;
    const uint32_t    prev_tail_groups = prev_command.matrix.tail_groups_emit;
    const uint32_t    next_k           = next_command.matrix.k;
    const uint32_t    half_groups      = next_command.matrix.padded_k / (2 * XDNA_BLOCK);
    std::atomic<bool> finite(true);

    auto chunk_fn = [&](uint32_t in_chunk) {
        const xdna_moe_chunk &       chunk   = next_command.chunks[in_chunk];
        const xdna_moe_chunk_place & place   = next_command.places[in_chunk];
        uint8_t *                    chunk_x = next_buffer + place.offset_x;
        // zero all X objects of the chunk first so any padded groups past next_k or past rows are clean zeros
        std::memset(chunk_x, 0, uint64_t(place.objects_x) * overlay.object_bytes);
        for (uint32_t s = 0; s < streams; s++) {
            const float * stream_y = reinterpret_cast<const float *>(
                prev_buffer + prev_command.offset_y + uint64_t(s) * prev_command.stream_bytes_y +
                uint64_t(place.first_row_y) * prev_blocks * XDNA_BLOCK_OUTPUTS * sizeof(float));
            for (uint32_t b = 0; b < prev_blocks; b++) {
                const float *  block_y    = stream_y + uint64_t(b) * chunk.rows * XDNA_BLOCK_OUTPUTS;
                const uint32_t groups_now = (b + 1 == prev_blocks) ? prev_tail_groups : XDNA_GROUPS_OUT;
                for (uint32_t o = 0; o < groups_now; o++) {
                    const uint32_t column = s * prev_per_stream + b * XDNA_BLOCK_OUTPUTS + o * XDNA_BLOCK;
                    if (column >= next_k) {
                        continue;
                    }
                    const uint32_t global_group = column / XDNA_BLOCK;
                    const uint32_t core         = global_group / half_groups;
                    const uint32_t local_group  = global_group % half_groups;
                    for (uint32_t rg = 0; rg < place.row_groups; rg++) {
                        const uint32_t valid_rows = std::min<uint32_t>(XDNA_BLOCK, chunk.rows - rg * XDNA_BLOCK);
                        uint8_t * to = xdna_moe_group_ptr_x(chunk_x, overlay, core, place.row_groups, local_group, rg);
                        const float * from = block_y + uint64_t(rg * XDNA_BLOCK) * XDNA_BLOCK_OUTPUTS + o * XDNA_BLOCK;
                        if (row_scales == nullptr && column + XDNA_BLOCK <= next_k) {
                            if (!xdna_bfp16_encode_nearest(from, XDNA_BLOCK_OUTPUTS, valid_rows, to)) {
                                finite = false;
                                return;
                            }
                        } else {
                            alignas(32) float scaled[XDNA_BLOCK][XDNA_BLOCK] = {};
                            const uint32_t    valid_cols = std::min<uint32_t>(XDNA_BLOCK, next_k - column);
                            for (uint32_t r = 0; r < valid_rows; r++) {
                                const float scale =
                                    row_scales != nullptr ? row_scales[place.first_row_y + rg * XDNA_BLOCK + r] : 1.0f;
                                for (uint32_t i = 0; i < valid_cols; i++) {
                                    scaled[r][i] = from[r * XDNA_BLOCK_OUTPUTS + i] * scale;
                                }
                            }
                            if (!xdna_bfp16_encode_nearest(&scaled[0][0], XDNA_BLOCK, valid_rows, to)) {
                                finite = false;
                                return;
                            }
                        }
                    }
                }
            }
        }
    };

    if (workers != nullptr && next_command.n_chunks >= 8) {
        workers->for_each(next_command.n_chunks, chunk_fn);
    } else {
        for (uint32_t c = 0; c < next_command.n_chunks; c++) {
            chunk_fn(c);
        }
    }
    return finite;
}

void xdna_moe_read_y(const xdna_moe_overlay & overlay,
                     const xdna_moe_command & command,
                     const uint8_t *          buffer,
                     const xdna_moe_row_out * rows_out,
                     xdna_workers *           workers,
                     const float *            init_src,
                     float *                  init_dst,
                     uint32_t                 init_rows,
                     uint64_t                 init_stride) {
    const uint32_t streams    = overlay.n_streams();
    const uint32_t blocks     = command.matrix.blocks_emit;
    const uint32_t outputs    = command.matrix.outputs;
    const uint32_t per_stream = command.matrix.padded_out / streams;

    auto stream_fn = [&](uint32_t stream) {
        const uint32_t stream_first = stream * per_stream;
        if (stream_first >= outputs) {
            return;
        }
        const uint32_t stream_end = std::min<uint32_t>(outputs, stream_first + per_stream);
        if (init_src != nullptr && init_dst != nullptr && init_src != init_dst) {
            const uint32_t cols = stream_end - stream_first;
            for (uint32_t r = 0; r < init_rows; r++) {
                std::memcpy(init_dst + uint64_t(r) * init_stride + stream_first,
                            init_src + uint64_t(r) * init_stride + stream_first, size_t(cols) * sizeof(float));
            }
        }
        const float * stream_y =
            reinterpret_cast<const float *>(buffer + command.offset_y + uint64_t(stream) * command.stream_bytes_y);
        for (uint32_t c = 0; c < command.n_chunks; c++) {
            const xdna_moe_chunk &       chunk   = command.chunks[c];
            const xdna_moe_chunk_place & place   = command.places[c];
            const float *                chunk_y = stream_y + uint64_t(place.first_row_y) * blocks * XDNA_BLOCK_OUTPUTS;
            for (uint32_t b = 0; b < blocks; b++) {
                const uint32_t col_first = stream_first + b * XDNA_BLOCK_OUTPUTS;
                if (col_first >= stream_end) {
                    break;
                }
                const uint32_t count   = std::min<uint32_t>(XDNA_BLOCK_OUTPUTS, stream_end - col_first);
                const float *  block_y = chunk_y + uint64_t(b) * chunk.rows * XDNA_BLOCK_OUTPUTS;
                for (uint32_t m = 0; m < chunk.rows; m++) {
                    const xdna_moe_row_out & out = rows_out[place.first_row_y + m];
                    if (out.dst == nullptr) {
                        continue;
                    }
                    xdna_moe_scale_write(block_y + uint64_t(m) * XDNA_BLOCK_OUTPUTS, out.dst + col_first, count,
                                         out.scale, out.accumulate);
                }
            }
        }
    };

    if (workers != nullptr && uint64_t(command.total_rows) * outputs >= (1u << 13)) {
        workers->for_each(streams, stream_fn);
    } else {
        for (uint32_t s = 0; s < streams; s++) {
            stream_fn(s);
        }
    }
}

void xdna_moe_read_y_targets(const xdna_moe_overlay & overlay,
                             const xdna_moe_command & command,
                             const uint8_t *          buffer,
                             const xdna_gemm_target * targets,
                             uint32_t                 in_targets,
                             xdna_workers *           workers) {
    const uint32_t streams    = overlay.n_streams();
    const uint32_t outputs    = command.matrix.outputs;
    const uint32_t per_stream = command.matrix.padded_out / streams;
    const uint32_t rows       = command.total_rows;

    auto stream_fn = [&](uint32_t stream) {
        const uint32_t stream_first = stream * per_stream;
        if (stream_first >= outputs) {
            return;
        }
        const uint32_t stream_end = std::min<uint32_t>(outputs, stream_first + per_stream);
        const float *  stream_y =
            reinterpret_cast<const float *>(buffer + command.offset_y + uint64_t(stream) * command.stream_bytes_y);
        for (uint32_t t = 0; t < in_targets; t++) {
            const xdna_gemm_target & into = targets[t];
            const uint64_t           lo   = std::max<uint64_t>(into.first, stream_first);
            const uint64_t           hi   = std::min<uint64_t>(uint64_t(into.first) + into.count, stream_end);
            if (lo >= hi || into.data == nullptr) {
                continue;
            }
            if (rows == 1) {
                const float *  src = stream_y + (lo - stream_first);
                float *        dst = into.data + (lo - into.first);
                const uint32_t n   = uint32_t(hi - lo);
                if (into.also != nullptr) {
                    xdna_moe_add_copy(src, into.also + (lo - into.first), dst, n);
                } else {
                    std::memcpy(dst, src, size_t(n) * sizeof(float));
                }
                continue;
            }
            for (uint64_t out = lo; out < hi;) {
                const uint64_t in_stream = out - stream_first;
                const uint64_t block     = in_stream / XDNA_BLOCK_OUTPUTS;
                const uint64_t within    = in_stream % XDNA_BLOCK_OUTPUTS;
                const uint64_t end       = std::min<uint64_t>(hi, stream_first + (block + 1) * XDNA_BLOCK_OUTPUTS);
                const uint32_t n         = uint32_t(end - out);
                for (uint32_t r = 0; r < rows; r++) {
                    const float *  src        = stream_y + (block * rows + r) * XDNA_BLOCK_OUTPUTS + within;
                    const uint64_t dst_offset = uint64_t(r) * into.stride + (out - into.first);
                    if (into.also != nullptr) {
                        xdna_moe_add_copy(src, into.also + dst_offset, into.data + dst_offset, n);
                    } else {
                        std::memcpy(into.data + dst_offset, src, size_t(n) * sizeof(float));
                    }
                }
                out = end;
            }
        }
    };

    if (workers != nullptr && uint64_t(rows) * outputs >= (1u << 13)) {
        workers->for_each(streams, stream_fn);
    } else {
        for (uint32_t s = 0; s < streams; s++) {
            stream_fn(s);
        }
    }
}
