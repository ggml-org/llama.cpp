#include "xdna-gemv.h"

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

const uint32_t XDNA_MANIFEST_VERSION = 4;
const uint32_t XDNA_MAX_STREAMS      = 64;
const uint32_t XDNA_MAX_SPLIT        = 4;
const uint32_t XDNA_MAX_CORES        = XDNA_MAX_STREAMS * XDNA_MAX_SPLIT;
const uint32_t XDNA_BLOCK            = 8;    // values that share an exponent
const uint32_t XDNA_BLOCK_BYTES      = 9;    // and the bytes they take
const uint32_t XDNA_GROUP_OUTPUTS    = 8;    // outputs of a group of sums, and of a piece
const uint32_t XDNA_SUPER            = 256;  // values of a block of the formats of ggml, and of a piece

// buffers of the command
const uint32_t XDNA_BUFFER_X = 0;
const uint32_t XDNA_BUFFER_W = 1;
const uint32_t XDNA_BUFFER_Y = 2;

// the value of the lock number 0 of a core tile, and bytes to the next
const uint32_t XDNA_CORE_LOCK_BASE = 0x1f000;
const uint32_t XDNA_CORE_LOCK_STEP = 0x10;

// where the parts of a piece start (see the kernel)
const uint32_t XDNA_SCALES_K    = 32;    // Q4_K, Q5_K: the 12 bytes of scales and minimums, [12][8]
const uint32_t XDNA_VALUES_K    = 128;   // Q4_K, Q5_K: the 4-bit values
const uint32_t XDNA_FIFTH_Q5_K  = 1152;  // Q5_K: the fifth bits
const uint32_t XDNA_SCALES_Q6_K = 32;    // Q6_K: the 8-bit scales, [16][8]
const uint32_t XDNA_VALUES_Q6_K = 160;   // Q6_K: the low 4 bits
const uint32_t XDNA_TOP_Q6_K    = 1184;  // Q6_K: the top 2 bits
const uint32_t XDNA_VALUES_Q8_0 = 128;   // Q8_0: the 8-bit signed values, after [8][8] bf16 scales
const uint32_t XDNA_MINS_Q5_1   = 128;   // Q5_1: [8][8] bf16 minimums, after [8][8] bf16 scales
const uint32_t XDNA_VALUES_Q5_1 = 256;   // Q5_1: the low 4 bits
const uint32_t XDNA_FIFTH_Q5_1  = 1280;  // Q5_1: the fifth bits

const char * const format_names[XDNA_GEMV_FORMATS] = { "bfp16", "q4k", "q5k", "q6k", "q8_0", "q5_1" };
const uint32_t     block_bytes[XDNA_GEMV_FORMATS]  = { 0, 144, 176, 210, 272, 192 };
const uint32_t     piece_bytes[XDNA_GEMV_FORMATS]  = { 2304, 1152, 1408, 1696, 2176, 1536 };

// puts a stream at its number, growing the list
bool xdna_gemv_set_stream(std::vector<xdna_overlay_stream> & streams,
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

bool xdna_gemv_complete(const std::vector<xdna_overlay_stream> & streams) {
    for (const xdna_overlay_stream & stream : streams) {
        if (stream.column == 255) {
            return false;
        }
    }
    return !streams.empty();
}

uint64_t xdna_gemv_round_up(uint64_t value, uint64_t step) {
    return (value + step - 1) / step * step;
}

// the groups of 8 outputs a core makes of a block
uint32_t xdna_gemv_groups_of_core(const xdna_gemv_overlay & overlay) {
    return overlay.outputs / XDNA_GROUP_OUTPUTS / overlay.split;
}

// The 256 values of 4 bits of a block of Q4_K or Q5_K, in order: byte l of the pair c of sub-blocks holds the value
// 64c + l in its low half and 64c + 32 + l in its high half.
void xdna_gemv_low_nibbles_k(const uint8_t * qs, uint8_t * values) {
    for (uint32_t c = 0; c < 4; c++) {
        for (uint32_t l = 0; l < 32; l++) {
            values[64 * c + l]      = qs[32 * c + l] & 0xf;
            values[64 * c + 32 + l] = qs[32 * c + l] >> 4;
        }
    }
}

// Writes 64 values of 4 bits per group, lane 8j + t, two per byte, the first in the low half: the group of the 8
// values of K from in_first of the 8 outputs of values.
void xdna_gemv_put_nibbles(const uint8_t (*values)[XDNA_SUPER], uint32_t in_first, uint8_t * to) {
    for (uint32_t n = 0; n < 64; n += 2) {
        const uint32_t first  = values[n / 8][in_first + n % 8];
        const uint32_t second = values[(n + 1) / 8][in_first + (n + 1) % 8];
        to[n / 2]             = uint8_t((first & 0xf) | ((second & 0xf) << 4));
    }
}

// d (and dmin) of a block of ggml at from, fp16, as bf16 to the nearest
uint16_t xdna_gemv_half_as_bf16(const uint8_t * from) {
    uint16_t half = 0;
    std::memcpy(&half, from, 2);
    return xdna_bf16_from_float(xdna_half_to_float(half));
}

// A piece of Q4_K or Q5_K from the blocks of the 8 outputs (null past the last output: zeros, d = 0).
void xdna_gemv_piece_k(const uint8_t * const * blocks, bool fifth, uint8_t * piece) {
    uint8_t  values[XDNA_GROUP_OUTPUTS][XDNA_SUPER];  // the 4-bit values of the 8 outputs, in order
    uint8_t  high[XDNA_GROUP_OUTPUTS][XDNA_SUPER];    // Q5_K: their fifth bits
    uint16_t d[XDNA_GROUP_OUTPUTS]    = {};
    uint16_t dmin[XDNA_GROUP_OUTPUTS] = {};
    // block_q4_K: d, dmin, scales [12], qs [128]; block_q5_K: d, dmin, scales [12], qh [32], qs [128]
    for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
        if (blocks[j] == nullptr) {
            std::memset(values[j], 0, sizeof(values[j]));
            std::memset(high[j], 0, sizeof(high[j]));
            continue;
        }
        const uint8_t * block = blocks[j];
        std::memcpy(&d[j], block, sizeof(uint16_t));
        std::memcpy(&dmin[j], block + 2, sizeof(uint16_t));
        for (uint32_t i = 0; i < 12; i++) {
            piece[XDNA_SCALES_K + i * XDNA_GROUP_OUTPUTS + j] = block[4 + i];
        }
        xdna_gemv_low_nibbles_k(block + (fifth ? 48 : 16), values[j]);
        if (fifth) {
            // the fifth bit of value 32s + l is bit s of qh[l]
            const uint8_t * qh = block + 16;
            for (uint32_t v = 0; v < XDNA_SUPER; v++) {
                high[j][v] = (qh[v % 32] >> (v / 32)) & 1;
            }
        }
    }
    std::memcpy(piece, d, sizeof(d));
    std::memcpy(piece + 16, dmin, sizeof(dmin));
    // the values: [sub-block of 32][group of 8 values of K][64 lanes]
    for (uint32_t group = 0; group < 32; group++) {
        xdna_gemv_put_nibbles(values, group * 8, piece + XDNA_VALUES_K + group * 32);
    }
    if (fifth) {
        // [sub-block][group][8 bytes]: bit t of byte j is the fifth bit of lane 8j + t
        for (uint32_t group = 0; group < 32; group++) {
            for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
                uint8_t byte = 0;
                for (uint32_t t = 0; t < XDNA_BLOCK; t++) {
                    byte |= uint8_t(high[j][group * 8 + t] << t);
                }
                piece[XDNA_FIFTH_Q5_K + group * 8 + j] = byte;
            }
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2"))) void xdna_gemv_pack_slice_q6_k(__m128i lo, __m128i hi, uint32_t * out) {
    const __m128i pack = _mm_set1_epi16(0x1001);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out),
                     _mm_packus_epi16(_mm_maddubs_epi16(lo, pack), _mm_maddubs_epi16(hi, pack)));
}

__attribute__((target("avx2"))) void xdna_gemv_piece_q6_k_avx2(const uint8_t * const * blocks, uint8_t * piece) {
    alignas(32) uint32_t low32[XDNA_GROUP_OUTPUTS][32];
    alignas(32) uint32_t top32[4][32];
    uint16_t             d[XDNA_GROUP_OUTPUTS] = {};
    const __m128i        mask4                 = _mm_set1_epi8(0x0f);
    const __m256i        mask2                 = _mm256_set1_epi8(0x03);
    for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
        if (blocks[j] == nullptr) {
            std::memset(low32[j], 0, sizeof(low32[j]));
            continue;
        }
        const uint8_t * block = blocks[j];
        d[j]                  = xdna_gemv_half_as_bf16(block + 208);
        for (uint32_t s = 0; s < 16; s++) {
            piece[XDNA_SCALES_Q6_K + s * XDNA_GROUP_OUTPUTS + j] = block[192 + s];
        }
        for (uint32_t h = 0; h < 2; h++) {
            const uint8_t * ql = block + 64 * h;
            const __m128i   q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql));
            const __m128i   q1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + 16));
            const __m128i   q2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + 32));
            const __m128i   q3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + 48));
            xdna_gemv_pack_slice_q6_k(_mm_and_si128(q0, mask4), _mm_and_si128(q1, mask4), &low32[j][16 * h]);
            xdna_gemv_pack_slice_q6_k(_mm_and_si128(q2, mask4), _mm_and_si128(q3, mask4), &low32[j][16 * h + 4]);
            xdna_gemv_pack_slice_q6_k(_mm_and_si128(_mm_srli_epi16(q0, 4), mask4),
                                      _mm_and_si128(_mm_srli_epi16(q1, 4), mask4), &low32[j][16 * h + 8]);
            xdna_gemv_pack_slice_q6_k(_mm_and_si128(_mm_srli_epi16(q2, 4), mask4),
                                      _mm_and_si128(_mm_srli_epi16(q3, 4), mask4), &low32[j][16 * h + 12]);
        }
    }
    for (uint32_t j = 0; j < 4; j++) {
        for (uint32_t h = 0; h < 2; h++) {
            const __m256i lo        = blocks[j] != nullptr ?
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blocks[j] + 128 + 32 * h)) :
                                          _mm256_setzero_si256();
            const __m256i hi        = blocks[j + 4] != nullptr ?
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blocks[j + 4] + 128 + 32 * h)) :
                                          _mm256_setzero_si256();
            const __m256i fields[4] = {
                _mm256_or_si256(_mm256_and_si256(lo, mask2), _mm256_slli_epi16(_mm256_and_si256(hi, mask2), 2)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), mask2),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 2), mask2), 2)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), mask2),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 4), mask2), 2)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), mask2),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 6), mask2), 2)),
            };
            for (uint32_t k = 0; k < 4; k++) {
                xdna_gemv_pack_slice_q6_k(_mm256_castsi256_si128(fields[k]), _mm256_extracti128_si256(fields[k], 1),
                                          &top32[j][16 * h + 4 * k]);
            }
        }
    }
    std::memcpy(piece, d, sizeof(d));
    for (uint32_t group = 0; group < 32; group++) {
        uint32_t out_low[XDNA_GROUP_OUTPUTS];
        uint32_t out_top[4];
        for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
            out_low[j] = low32[j][group];
        }
        for (uint32_t j = 0; j < 4; j++) {
            out_top[j] = top32[j][group];
        }
        std::memcpy(piece + XDNA_VALUES_Q6_K + group * 32, out_low, sizeof(out_low));
        std::memcpy(piece + XDNA_TOP_Q6_K + group * 16, out_top, sizeof(out_top));
    }
}

#endif

// A piece of Q6_K from the blocks of the 8 outputs (null past the last output: zeros, d = 0).
void xdna_gemv_piece_q6_k(const uint8_t * const * blocks, uint8_t * piece) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) {
        xdna_gemv_piece_q6_k_avx2(blocks, piece);
        return;
    }
#endif
    uint8_t  low_arr[XDNA_GROUP_OUTPUTS][XDNA_SUPER];  // the low 4 bits of the values of the 8 outputs, in order
    uint8_t  top[XDNA_GROUP_OUTPUTS][XDNA_SUPER];      // and their top 2 bits
    uint16_t d[XDNA_GROUP_OUTPUTS] = {};
    // block_q6_K: ql [128], qh [64], scales [16] (signed), d
    for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
        if (blocks[j] == nullptr) {
            std::memset(low_arr[j], 0, sizeof(low_arr[j]));
            std::memset(top[j], 0, sizeof(top[j]));
            continue;
        }
        const uint8_t * block = blocks[j];
        const uint8_t * ql    = block;
        const uint8_t * qh    = block + 128;
        d[j]                  = xdna_gemv_half_as_bf16(block + 208);
        for (uint32_t s = 0; s < 16; s++) {
            piece[XDNA_SCALES_Q6_K + s * XDNA_GROUP_OUTPUTS + j] = block[192 + s];
        }
        // value 128h + 32k + l: low 4 bits from ql[64h + l] (k = 0, 2) or ql[64h + 32 + l] (k = 1, 3), in the low half for
        // k < 2 and the high half for k >= 2; top 2 bits from qh[32h + l], 2k bits up
        for (uint32_t h = 0; h < 2; h++) {
            for (uint32_t k = 0; k < 4; k++) {
                for (uint32_t l = 0; l < 32; l++) {
                    const uint32_t v    = 128 * h + 32 * k + l;
                    const uint8_t  byte = ql[64 * h + (k % 2) * 32 + l];
                    low_arr[j][v]       = k < 2 ? (byte & 0xf) : (byte >> 4);
                    top[j][v]           = (qh[32 * h + l] >> (2 * k)) & 3;
                }
            }
        }
    }
    std::memcpy(piece, d, sizeof(d));
    // the low 4 bits: [sub-block of 16][group of 8 values of K][64 lanes]
    for (uint32_t group = 0; group < 32; group++) {
        xdna_gemv_put_nibbles(low_arr, group * 8, piece + XDNA_VALUES_Q6_K + group * 32);
    }
    // the top 2 bits: [sub-block][group][16 bytes], field k of a group (two per byte, the first in the low half) the
    // bits of lane k and, two bits up, those of lane k + 32
    for (uint32_t group = 0; group < 32; group++) {
        uint8_t * to = piece + XDNA_TOP_Q6_K + group * 16;
        for (uint32_t k = 0; k < 32; k++) {
            const uint32_t low   = top[k / 8][group * 8 + k % 8];
            const uint32_t high  = top[(k + 32) / 8][group * 8 + (k + 32) % 8];
            const uint32_t field = low | (high << 2);
            to[k / 2] |= uint8_t(k % 2 == 0 ? field : field << 4);
        }
    }
}

// A piece of Q8_0 from up to total_subs consecutive block_q8_0 structs (34 bytes = 32 values of K each, total_subs
// even in 2..8) of each of the 8 outputs.
void xdna_gemv_piece_q8_0(const uint8_t * const * blocks, uint32_t sub_blocks, uint32_t total_subs, uint8_t * piece) {
    const uint32_t pairs  = total_subs >> 1;
    uint16_t *     scales = reinterpret_cast<uint16_t *>(piece);
    uint64_t *     values = reinterpret_cast<uint64_t *>(piece + pairs * 32);
    for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
        const uint8_t * row_blocks = blocks[j];
        const uint32_t  valid_subs = row_blocks == nullptr ? 0u : std::min<uint32_t>(total_subs, sub_blocks);
        for (uint32_t sub = 0; sub < valid_subs; sub++) {
            const uint8_t * block = row_blocks + sub * 34;
            scales[sub * 8 + j]   = xdna_gemv_half_as_bf16(block);
            uint64_t runs[4];
            std::memcpy(runs, block + 2, 32);
            values[(sub * 4 + 0) * 8 + j] = runs[0];
            values[(sub * 4 + 1) * 8 + j] = runs[1];
            values[(sub * 4 + 2) * 8 + j] = runs[2];
            values[(sub * 4 + 3) * 8 + j] = runs[3];
        }
        for (uint32_t sub = valid_subs; sub < total_subs; sub++) {
            scales[sub * 8 + j]           = 0;
            values[(sub * 4 + 0) * 8 + j] = 0;
            values[(sub * 4 + 1) * 8 + j] = 0;
            values[(sub * 4 + 2) * 8 + j] = 0;
            values[(sub * 4 + 3) * 8 + j] = 0;
        }
    }
}

// A piece of Q5_1 from up to total_subs consecutive block_q5_1 structs (24 bytes = 32 values of K each, total_subs
// even in 2..8) of each of the 8 outputs.
void xdna_gemv_piece_q5_1(const uint8_t * const * blocks, uint32_t sub_blocks, uint32_t total_subs, uint8_t * piece) {
    const uint32_t pairs                                  = total_subs >> 1;
    const uint32_t values_off                             = pairs * 64;
    const uint32_t fifth_off                              = values_off + total_subs * 128;
    uint16_t *     scales                                 = reinterpret_cast<uint16_t *>(piece);
    uint16_t *     mins                                   = reinterpret_cast<uint16_t *>(piece + pairs * 32);
    uint8_t        values[XDNA_GROUP_OUTPUTS][XDNA_SUPER] = {};
    for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
        const uint8_t * row_blocks = blocks[j];
        const uint32_t  valid_subs = row_blocks == nullptr ? 0u : std::min<uint32_t>(total_subs, sub_blocks);
        for (uint32_t sub = 0; sub < valid_subs; sub++) {
            const uint8_t * block = row_blocks + sub * 24;
            scales[sub * 8 + j]   = xdna_gemv_half_as_bf16(block);
            mins[sub * 8 + j]     = xdna_gemv_half_as_bf16(block + 2);
            for (uint32_t g = 0; g < 4; g++) {
                piece[fifth_off + (sub * 4 + g) * 8 + j] = block[4 + g];
            }
            for (uint32_t l = 0; l < 16; l++) {
                const uint8_t byte           = block[8 + l];
                values[j][sub * 32 + l]      = byte & 0xf;
                values[j][sub * 32 + 16 + l] = byte >> 4;
            }
        }
    }
    for (uint32_t group = 0; group < total_subs * 4; group++) {
        xdna_gemv_put_nibbles(values, group * 8, piece + values_off + group * 32);
    }
}

bool xdna_gemv_read_u32(std::istringstream & words, uint32_t & out) {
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

bool xdna_gemv_no_extra(std::istringstream & words) {
    std::string extra;
    return !(words >> extra);
}

}  // namespace

uint32_t xdna_gemv_block_bytes(xdna_gemv_format format) {
    return uint32_t(format) < XDNA_GEMV_FORMATS ? block_bytes[uint32_t(format)] : 0;
}

uint32_t xdna_gemv_piece_bytes(xdna_gemv_format format) {
    return uint32_t(format) < XDNA_GEMV_FORMATS ? piece_bytes[uint32_t(format)] : 0;
}

uint32_t xdna_gemv_sub_piece_bytes(xdna_gemv_format format, uint32_t subs) {
    if (subs >= 8 || (format != XDNA_GEMV_FORMAT_Q8_0 && format != XDNA_GEMV_FORMAT_Q5_1)) {
        return xdna_gemv_piece_bytes(format);
    }
    if (format == XDNA_GEMV_FORMAT_Q8_0) {
        return (subs >> 1) * 32 + subs * 256;
    }
    return (subs >> 1) * 64 + subs * 160;
}

const char * xdna_gemv_format_name(xdna_gemv_format format) {
    return uint32_t(format) < XDNA_GEMV_FORMATS ? format_names[uint32_t(format)] : "?";
}

bool xdna_gemv_format_from_name(const std::string & name, xdna_gemv_format & format) {
    for (uint32_t i = 0; i < XDNA_GEMV_FORMATS; i++) {
        if (name == format_names[i]) {
            format = xdna_gemv_format(i);
            return true;
        }
    }
    return false;
}

bool xdna_gemv_overlay::load(const std::string & path, std::string & error) {
    std::ifstream file(path);
    if (!file) {
        error = "cannot open the manifest " + path;
        return false;
    }
    *this = xdna_gemv_overlay();
    std::vector<bool> core_seen;

    bool        has_version = false;
    bool        has_split   = false;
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
            ok = xdna_gemv_read_u32(words, version) && version == XDNA_MANIFEST_VERSION && xdna_gemv_no_extra(words);
            has_version = ok;
        } else if (key == "array") {
            ok = xdna_gemv_read_u32(words, columns) && xdna_gemv_read_u32(words, rows) &&
                 xdna_gemv_read_u32(words, memory_rows) && columns <= 64 && rows <= 32 && memory_rows <= 8 &&
                 xdna_gemv_no_extra(words);
        } else if (key == "kernel") {
            ok = bool(words >> kernel) && xdna_gemv_no_extra(words);
        } else if (key == "object") {
            ok = xdna_gemv_read_u32(words, object_bytes) && xdna_gemv_read_u32(words, outputs) &&
                 xdna_gemv_read_u32(words, tile_k) && xdna_gemv_read_u32(words, objects_x) &&
                 object_bytes <= (1u << 20) && outputs <= 65536 && tile_k <= 65536 && objects_x <= 65536 &&
                 xdna_gemv_no_extra(words);
        } else if (key == "split") {
            ok = xdna_gemv_read_u32(words, split) && split >= 1 && split <= XDNA_MAX_SPLIT && xdna_gemv_no_extra(words);
            has_split = ok;
        } else if (key == "segments") {
            ok = xdna_gemv_read_u32(words, n_segments) && n_segments >= 1 && n_segments <= XDNA_GEMV_SEGMENTS_MAX &&
                 xdna_gemv_no_extra(words);
        } else if (key == "formats") {
            std::string name;
            while (ok && (words >> name)) {
                xdna_gemv_format format = XDNA_GEMV_FORMAT_BFP16;
                ok                      = xdna_gemv_format_from_name(name, format);
                formats |= ok ? 1u << uint32_t(format) : 0u;
            }
        } else if (key == "core") {
            uint32_t          number      = 0;
            uint32_t          tile_column = 0;
            uint32_t          tile_row    = 0;
            xdna_overlay_core core;
            ok = xdna_gemv_read_u32(words, number) && xdna_gemv_read_u32(words, tile_column) &&
                 xdna_gemv_read_u32(words, tile_row) && xdna_gemv_read_u32(words, core.parameters) &&
                 xdna_gemv_read_u32(words, core.lock) && number < XDNA_MAX_CORES && tile_column < 256 &&
                 tile_row < 256 && xdna_gemv_no_extra(words);
            if (ok) {
                core.tile_column = uint8_t(tile_column);
                core.tile_row    = uint8_t(tile_row);
                if (cores.size() <= number) {
                    cores.resize(number + 1);
                    core_seen.resize(number + 1, false);
                }
                cores[number]     = core;
                core_seen[number] = true;
            }
        } else if (key == "stream") {
            std::string name;
            uint32_t    number  = 0;
            uint32_t    column  = 0;
            uint32_t    channel = 0;
            ok = bool(words >> name) && xdna_gemv_read_u32(words, number) && xdna_gemv_read_u32(words, column) &&
                 xdna_gemv_read_u32(words, channel) && (name == "W" || name == "Y") && xdna_gemv_no_extra(words) &&
                 xdna_gemv_set_stream(name == "W" ? streams_w : streams_y, number, column, channel);
        } else {
            ok = false;
        }
        if (!ok) {
            error = "line " + std::to_string(line_number) + " of the manifest " + path + " is not understood";
            return false;
        }
    }

    bool cores_complete = !core_seen.empty();
    for (bool seen : core_seen) {
        cores_complete = cores_complete && seen;
    }
    if (!has_version || !has_split || n_segments == 0 || columns == 0 || kernel.empty() || object_bytes == 0 ||
        outputs == 0 || tile_k == 0 || objects_x == 0 || !takes(XDNA_GEMV_FORMAT_BFP16) || !cores_complete ||
        !xdna_gemv_complete(streams_w) || !xdna_gemv_complete(streams_y)) {
        error = "the manifest " + path + " is not complete";
        return false;
    }
    // a block of a stream is outputs outputs, in groups of 8 shared out evenly between the cores of the stream, and a
    // tile of bfp16 of a block fills an object; pieces of every format are whole multiples of 32 bytes
    if (streams_w.size() != streams_y.size() || cores.size() != streams_w.size() * split ||
        outputs % (XDNA_GROUP_OUTPUTS * split) != 0 || tile_k != XDNA_SUPER ||
        uint64_t(outputs) * tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES != object_bytes ||
        object_bytes % (32 * split) != 0) {
        error = "the manifest " + path + " does not describe an overlay for generating tokens";
        return false;
    }
    return true;
}

bool xdna_gemv_shape_fn(const xdna_gemv_overlay & overlay,
                        uint32_t                  rows,
                        uint32_t                  k,
                        const xdna_gemv_part *    parts,
                        uint32_t                  in_parts,
                        xdna_gemv_shape &         shape,
                        std::string &             error) {
    const uint64_t streams = overlay.n_streams();
    if (rows == 0 || rows > XDNA_GEMV_ROWS_MAX || k == 0 || streams == 0) {
        error = "the overlay for generating tokens multiplies 1 to " + std::to_string(XDNA_GEMV_ROWS_MAX) + " rows";
        return false;
    }
    if (in_parts == 0 || in_parts > overlay.n_segments) {
        error = "the overlay for generating tokens takes 1 to " + std::to_string(overlay.n_segments) + " segments";
        return false;
    }
    const uint64_t padded_k    = xdna_gemv_round_up(k, overlay.tile_k);
    const uint32_t group_x     = (rows * XDNA_BLOCK_BYTES + 3) / 4 * 4;
    const uint64_t object_core = overlay.object_bytes / overlay.split;  // an object of a core
    const uint64_t objects_x   = (padded_k / XDNA_BLOCK * group_x + object_core - 1) / object_core;
    if (objects_x > overlay.objects_x) {
        error = std::to_string(rows) + " rows of " + std::to_string(k) + " values do not fit in a core of the overlay";
        return false;
    }
    shape            = xdna_gemv_shape();
    shape.rows       = rows;
    shape.k          = k;
    shape.padded_k   = uint32_t(padded_k);
    shape.tiles_k    = uint32_t(padded_k / overlay.tile_k);
    shape.group_x    = group_x;
    shape.objects_x  = uint32_t(objects_x);
    shape.n_segments = in_parts;
    uint64_t first   = 0;
    uint64_t blocks  = 0;
    uint64_t part_w  = 0;
    for (uint32_t i = 0; i < in_parts; i++) {
        const xdna_gemv_part & part = parts[i];
        if (!overlay.takes(part.format) || part.outputs == 0) {
            error = "the overlay for generating tokens does not take this format of weights";
            return false;
        }
        const uint32_t step_k =
            (part.format == XDNA_GEMV_FORMAT_Q8_0 || part.format == XDNA_GEMV_FORMAT_Q5_1) ? 32u : XDNA_SUPER;
        if (part.format != XDNA_GEMV_FORMAT_BFP16 && k % step_k != 0) {
            error = "weights in the formats of ggml come in blocks of 256 (or 32 for Q8_0 and Q5_1) values of K";
            return false;
        }
        // a block of a core: its groups of 8 outputs by the tiles of K, a piece each, in whole objects of a core
        const uint64_t block_bytes =
            uint64_t(xdna_gemv_groups_of_core(overlay)) * shape.tiles_k * xdna_gemv_piece_bytes(part.format);
        xdna_gemv_segment & segment = shape.segments[i];
        segment.format              = part.format;
        segment.outputs             = part.outputs;
        segment.padded              = uint32_t(xdna_gemv_round_up(part.outputs, streams * overlay.outputs));
        segment.first               = uint32_t(first);
        segment.blocks              = uint32_t(segment.padded / (streams * overlay.outputs));
        segment.objects             = uint32_t((block_bytes + object_core - 1) / object_core);
        segment.first_block         = uint32_t(blocks);
        segment.offset_w            = part_w;
        first += part.outputs;
        blocks += segment.blocks;
        part_w += uint64_t(segment.blocks) * segment.objects * overlay.object_bytes;
    }
    if (padded_k > 0xffffffffu || first > 0xffffffffu || blocks * overlay.outputs * streams > 0xffffffffu) {
        error = "the multiplication is too large";
        return false;
    }
    shape.n        = uint32_t(first);
    shape.blocks_y = uint32_t(blocks);
    shape.part_w   = part_w;
    // every object of X of a core goes as many times as a stream feeds cores: an object of a stream
    shape.bytes_x  = objects_x * overlay.object_bytes;
    shape.bytes_w  = streams * part_w;
    shape.bytes_y  = streams * blocks * overlay.outputs * XDNA_GEMV_ROWS_MAX * sizeof(float);
    return true;
}

bool xdna_gemv_shape_fn(const xdna_gemv_overlay & overlay,
                        uint32_t                  rows,
                        uint32_t                  k,
                        uint32_t                  n,
                        xdna_gemv_format          format,
                        xdna_gemv_shape &         shape,
                        std::string &             error) {
    const xdna_gemv_part part = { format, n };
    return xdna_gemv_shape_fn(overlay, rows, k, &part, 1, shape, error);
}

bool xdna_gemv_plan(const xdna_gemv_overlay & overlay,
                    const xdna_gemv_shape &   shape,
                    std::vector<uint32_t> &   instructions_arr,
                    std::string &             error) {
    const uint32_t streams = overlay.n_streams();
    if (shape.n_segments == 0 || shape.n_segments > overlay.n_segments || shape.tiles_k == 0 || shape.objects_x == 0) {
        error = "the shape of the multiplication is empty";
        return false;
    }
    const uint64_t part_y = uint64_t(shape.blocks_y) * overlay.outputs * XDNA_GEMV_ROWS_MAX * sizeof(float);

    xdna_instructions     instructions;
    // Every core gets its parameters and then the lock that lets it start: objects of X after the first, rows, and
    // for every segment its blocks, objects of a block after the first, tiles of K and format (zeros past the last).
    // The cores of a stream take a part of every object of it, so they all get the same parameters. They go in one
    // block write per core: one operation instead of one per word (mlir-aie writes them word by word), since every
    // operation of a stream costs the firmware time in every command.
    std::vector<uint32_t> parameters(2 + 4 * size_t(overlay.n_segments), 0);
    parameters[0] = shape.objects_x - 1;
    parameters[1] = shape.rows;
    for (uint32_t i = 0; i < shape.n_segments; i++) {
        const xdna_gemv_segment & segment = shape.segments[i];
        parameters[2 + 4 * i]             = segment.blocks;
        parameters[2 + 4 * i + 1]         = segment.objects - 1;
        parameters[2 + 4 * i + 2]         = shape.tiles_k;
        parameters[2 + 4 * i + 3]         = uint32_t(segment.format);
    }
    for (const xdna_overlay_core & core : overlay.cores) {
        const xdna_tile tile = { core.tile_column, core.tile_row };
        instructions.block_write(tile, core.parameters, parameters.data(), parameters.size());
        instructions.write_reg(tile, XDNA_CORE_LOCK_BASE + core.lock * XDNA_CORE_LOCK_STEP, 1);
    }

    xdna_shim_dma               dma(instructions, overlay.columns);
    std::vector<xdna_shim_task> tasks;
    auto push_fn = [&](const xdna_overlay_stream & in_stream, xdna_direction direction, uint32_t buffer,
                       uint64_t offset, uint64_t bytes, bool token) {
        xdna_shim_transfer transfer;
        transfer.column    = in_stream.column;
        transfer.direction = direction;
        transfer.channel   = in_stream.channel;
        transfer.buffer    = buffer;
        transfer.offset    = offset;
        transfer.bytes     = bytes;
        transfer.repeat    = 1;
        transfer.token     = token;
        xdna_shim_task task;
        if (!dma.push(transfer, task, error)) {
            return false;
        }
        tasks.push_back(task);
        return true;
    };
    // the sums of every stream, which are waited for, and then X and the weights of every stream
    for (uint32_t stream = 0; stream < streams; stream++) {
        if (!push_fn(overlay.streams_y[stream], XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_Y, stream * part_y, part_y,
                     true)) {
            return false;
        }
    }
    for (uint32_t stream = 0; stream < streams; stream++) {
        if (!push_fn(overlay.streams_w[stream], XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_X, 0, shape.bytes_x, false) ||
            !push_fn(overlay.streams_w[stream], XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_W, stream * shape.part_w,
                     shape.part_w, false)) {
            return false;
        }
    }
    for (const xdna_shim_task & task : tasks) {
        if (task.token) {
            dma.await(task);
        }
    }
    for (const xdna_shim_task & task : tasks) {
        dma.release(task);
    }
    instructions_arr = instructions.finish(overlay.columns, overlay.rows, overlay.memory_rows);
    return true;
}

uint64_t xdna_gemv_row_bytes(const xdna_gemv_shape & shape, xdna_gemv_format format) {
    if (format == XDNA_GEMV_FORMAT_BFP16) {
        return uint64_t(shape.k) * sizeof(float);
    }
    if (format == XDNA_GEMV_FORMAT_Q8_0) {
        return uint64_t(shape.k) / 32 * 34;
    }
    if (format == XDNA_GEMV_FORMAT_Q5_1) {
        return uint64_t(shape.k) / 32 * 24;
    }
    return uint64_t(shape.k) / XDNA_SUPER * xdna_gemv_block_bytes(format);
}

bool xdna_gemv_piece(xdna_gemv_format format,
                     const void *     rows,
                     uint32_t         given,
                     uint32_t         k,
                     uint64_t         row_bytes,
                     uint32_t         row,
                     uint32_t         tile,
                     uint8_t *        piece) {
    const uint32_t piece_bytes = xdna_gemv_piece_bytes(format);
    std::memset(piece, 0, piece_bytes);
    if (uint64_t(tile) * XDNA_SUPER >= k) {
        return true;  // a tile past the values of K: zeros, which add nothing
    }
    if (format == XDNA_GEMV_FORMAT_BFP16) {
        return xdna_pack_tile_rows(static_cast<const float *>(rows), given, k, row, uint64_t(tile) * XDNA_SUPER,
                                   XDNA_GROUP_OUTPUTS, XDNA_SUPER, piece, XDNA_ROUNDING_NEAREST) != nullptr;
    }
    const uint8_t * blocks[XDNA_GROUP_OUTPUTS];
    for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
        blocks[j] = row + j < given ? static_cast<const uint8_t *>(rows) + uint64_t(row + j) * row_bytes +
                                          uint64_t(tile) * xdna_gemv_block_bytes(format) :
                                      nullptr;
    }
    if (format == XDNA_GEMV_FORMAT_Q6_K) {
        xdna_gemv_piece_q6_k(blocks, piece);
    } else if (format == XDNA_GEMV_FORMAT_Q8_0) {
        const uint32_t sub_blocks = uint32_t(std::min<uint64_t>(8, (uint64_t(k) - uint64_t(tile) * XDNA_SUPER) / 32));
        xdna_gemv_piece_q8_0(blocks, sub_blocks, 8, piece);
    } else if (format == XDNA_GEMV_FORMAT_Q5_1) {
        const uint32_t sub_blocks = uint32_t(std::min<uint64_t>(8, (uint64_t(k) - uint64_t(tile) * XDNA_SUPER) / 32));
        xdna_gemv_piece_q5_1(blocks, sub_blocks, 8, piece);
    } else {
        xdna_gemv_piece_k(blocks, format == XDNA_GEMV_FORMAT_Q5_K, piece);
    }
    return true;
}

bool xdna_gemv_sub_piece(xdna_gemv_format format,
                         const void *     rows,
                         uint32_t         given,
                         uint32_t         k,
                         uint64_t         row_bytes,
                         uint32_t         row,
                         uint32_t         first_k,
                         uint32_t         subs,
                         uint8_t *        piece) {
    if (subs == 8 && first_k % XDNA_SUPER == 0) {
        return xdna_gemv_piece(format, rows, given, k, row_bytes, row, first_k / XDNA_SUPER, piece);
    }
    const uint32_t piece_bytes = xdna_gemv_sub_piece_bytes(format, subs);
    std::memset(piece, 0, piece_bytes);
    if (first_k >= k || (format != XDNA_GEMV_FORMAT_Q8_0 && format != XDNA_GEMV_FORMAT_Q5_1)) {
        return format == XDNA_GEMV_FORMAT_Q8_0 || format == XDNA_GEMV_FORMAT_Q5_1;
    }
    const uint64_t  col_byte_off = uint64_t(first_k / 32) * (format == XDNA_GEMV_FORMAT_Q8_0 ? 34u : 24u);
    const uint8_t * blocks[XDNA_GROUP_OUTPUTS];
    for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
        blocks[j] = row + j < given ?
                        static_cast<const uint8_t *>(rows) + uint64_t(row + j) * row_bytes + col_byte_off :
                        nullptr;
    }
    const uint32_t sub_blocks = uint32_t(std::min<uint64_t>(subs, (uint64_t(k) - first_k) / 32));
    if (format == XDNA_GEMV_FORMAT_Q8_0) {
        xdna_gemv_piece_q8_0(blocks, sub_blocks, subs, piece);
    } else {
        xdna_gemv_piece_q5_1(blocks, sub_blocks, subs, piece);
    }
    return true;
}

bool xdna_gemv_pack_stream(const xdna_gemv_overlay & overlay,
                           const xdna_gemv_shape &   shape,
                           uint32_t                  in_segment,
                           uint32_t                  stream,
                           const void *              rows,
                           uint32_t                  in_given,
                           uint8_t *                 buffer,
                           xdna_workers *            workers) {
    const xdna_gemv_segment & segment    = shape.segments[in_segment];
    const uint32_t            per_stream = xdna_gemv_outputs_per_stream(overlay, shape, in_segment);
    const uint32_t            given      = std::min(in_given, per_stream);
    const uint32_t            groups = xdna_gemv_groups_of_core(overlay);  // groups of 8 outputs of a core in a block
    const uint64_t            object_core = overlay.object_bytes / overlay.split;
    const uint32_t            piece_bytes = xdna_gemv_piece_bytes(segment.format);
    const uint64_t            row_bytes   = xdna_gemv_row_bytes(shape, segment.format);
    const uint64_t            block_bytes = uint64_t(segment.objects) * overlay.object_bytes;
    uint8_t *                 part        = buffer + uint64_t(stream) * shape.part_w + segment.offset_w;
    std::atomic<bool>         finite(true);
    // one task per block of outputs of the stream; its rows count from the first output of the stream
    auto                      block_fn = [&](uint32_t in_block) {
        uint8_t * at = part + uint64_t(in_block) * block_bytes;
        std::memset(at, 0, block_bytes);  // the padding of the last object of every core
        alignas(64) uint8_t piece[2304];
        for (uint32_t core = 0; core < overlay.split; core++) {
            // the stream of pieces of this core: [tile][group of 8 outputs][piece], cut into objects of a core that
            // alternate with those of the other cores of the stream
            uint64_t in_core = 0;
            for (uint32_t tile = 0; tile < shape.tiles_k; tile++) {
                for (uint32_t group = 0; group < groups; group++) {
                    const uint32_t row = in_block * overlay.outputs + (core * groups + group) * XDNA_GROUP_OUTPUTS;
                    std::memset(piece, 0, piece_bytes);
                    if (segment.format == XDNA_GEMV_FORMAT_BFP16) {
                        if (xdna_pack_tile_rows(static_cast<const float *>(rows), given, shape.k, row,
                                                                     uint64_t(tile) * XDNA_SUPER, XDNA_GROUP_OUTPUTS, XDNA_SUPER, piece,
                                                                     XDNA_ROUNDING_NEAREST) == nullptr) {
                            finite = false;
                            return;
                        }
                    } else if (uint64_t(tile) * XDNA_SUPER < shape.k) {
                        const uint8_t * blocks[XDNA_GROUP_OUTPUTS];
                        for (uint32_t j = 0; j < XDNA_GROUP_OUTPUTS; j++) {
                            blocks[j] = row + j < given ?
                                                                 static_cast<const uint8_t *>(rows) + uint64_t(row + j) * row_bytes +
                                                uint64_t(tile) * xdna_gemv_block_bytes(segment.format) :
                                                                 nullptr;
                        }
                        if (segment.format == XDNA_GEMV_FORMAT_Q6_K) {
                            xdna_gemv_piece_q6_k(blocks, piece);
                        } else if (segment.format == XDNA_GEMV_FORMAT_Q8_0) {
                            const uint32_t sub_blocks =
                                uint32_t(std::min<uint64_t>(8, (uint64_t(shape.k) - uint64_t(tile) * XDNA_SUPER) / 32));
                            xdna_gemv_piece_q8_0(blocks, sub_blocks, 8, piece);
                        } else if (segment.format == XDNA_GEMV_FORMAT_Q5_1) {
                            const uint32_t sub_blocks =
                                uint32_t(std::min<uint64_t>(8, (uint64_t(shape.k) - uint64_t(tile) * XDNA_SUPER) / 32));
                            xdna_gemv_piece_q5_1(blocks, sub_blocks, 8, piece);
                        } else {
                            xdna_gemv_piece_k(blocks, segment.format == XDNA_GEMV_FORMAT_Q5_K, piece);
                        }
                    }
                    // the piece, across objects of the core where it does not fit in one
                    for (uint32_t done = 0; done < piece_bytes;) {
                        const uint64_t object = in_core / object_core;
                        const uint64_t within = in_core % object_core;
                        const uint64_t bytes = std::min<uint64_t>(piece_bytes - done, object_core - within);
                        std::memcpy(at + object * overlay.object_bytes + core * object_core + within, piece + done,
                                                         bytes);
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

bool xdna_gemv_pack_w(const xdna_gemv_overlay & overlay,
                      const xdna_gemv_shape &   shape,
                      const void *              rows,
                      uint8_t *                 buffer,
                      xdna_workers *            workers) {
    const xdna_gemv_segment & segment    = shape.segments[0];
    const uint32_t            per_stream = xdna_gemv_outputs_per_stream(overlay, shape, 0);
    const uint64_t            row_bytes  = xdna_gemv_row_bytes(shape, segment.format);
    bool                      finite     = true;
    for (uint32_t stream = 0; stream < overlay.n_streams(); stream++) {
        const uint64_t first = uint64_t(stream) * per_stream;
        const uint32_t given =
            first >= segment.outputs ? 0 : uint32_t(std::min<uint64_t>(per_stream, segment.outputs - first));
        const uint8_t * from =
            static_cast<const uint8_t *>(rows) + std::min<uint64_t>(first, segment.outputs) * row_bytes;
        finite = xdna_gemv_pack_stream(overlay, shape, 0, stream, from, given, buffer, workers) && finite;
    }
    return finite;
}

bool xdna_gemv_pack_x(const xdna_gemv_overlay & overlay,
                      const xdna_gemv_shape &   shape,
                      const float *             x,
                      size_t                    stride,
                      uint8_t *                 buffer) {
    // [K / 8][rows * 9 bytes, padded to a multiple of 4]: every group of 8 values of K holds that group of every row,
    // the rows one after another; after the last group, zeros up to the whole objects of a core. Written first one
    // object after another, and then every object of a core copied to its place as many times as a stream feeds cores.
    std::memset(buffer, 0, shape.bytes_x);
    const uint32_t groups = shape.padded_k / XDNA_BLOCK;
    bool           finite = true;
    for (uint32_t group = 0; group < groups; group++) {
        const uint64_t column = uint64_t(group) * XDNA_BLOCK;
        uint8_t *      at     = buffer + uint64_t(group) * shape.group_x;
        if (column >= shape.k) {
            continue;  // zeros, already there
        }
        if (column + XDNA_BLOCK <= shape.k) {
            finite = xdna_bfp16_encode_nearest(x + column, stride, shape.rows, at) && finite;
            continue;
        }
        for (uint32_t row = 0; row < shape.rows; row++) {
            float values[XDNA_BLOCK] = {};
            for (uint32_t i = 0; column + i < shape.k; i++) {
                values[i] = x[row * stride + column + i];
            }
            finite = xdna_bfp16_encode(values, at + row * XDNA_BLOCK_BYTES, XDNA_ROUNDING_NEAREST) && finite;
        }
    }
    // From the last object to the first: the copies of an object start at or past where it is written, and past every
    // object before it, so nothing is overwritten before it is copied; its own place goes last.
    if (overlay.split > 1) {
        const uint64_t object_core = overlay.object_bytes / overlay.split;
        for (uint32_t object = shape.objects_x; object-- > 0;) {
            const uint8_t * from = buffer + uint64_t(object) * object_core;
            for (uint32_t copy = overlay.split; copy-- > 0;) {
                std::memmove(buffer + (uint64_t(object) * overlay.split + copy) * object_core, from, object_core);
            }
        }
    }
    return finite;
}

void xdna_gemv_unpack_y(const xdna_gemv_overlay & overlay,
                        const xdna_gemv_shape &   shape,
                        const float *             buffer,
                        const xdna_gemm_target *  targets,
                        uint32_t                  in_targets,
                        xdna_workers *            workers) {
    const uint32_t streams         = overlay.n_streams();
    const uint32_t groups_of_block = overlay.outputs / XDNA_GROUP_OUTPUTS;
    // The buffer goes in its own order: [stream][segment][block][group of 8 outputs][8 rows][8 outputs], so every row
    // of a group is 8 consecutive outputs, which mostly fall in one target and are copied at once. One task per stream.
    auto           stream_fn       = [&](uint32_t in_stream) {
        for (uint32_t index = 0; index < shape.n_segments; index++) {
            const xdna_gemv_segment & segment    = shape.segments[index];
            const uint32_t            per_stream = segment.padded / streams;
            const uint32_t            groups = segment.blocks * groups_of_block;  // groups of 8 of the stream
            uint32_t                  target = 0;
            for (uint32_t group = 0; group < groups; group++) {
                const uint32_t in_segment = in_stream * per_stream + group * XDNA_GROUP_OUTPUTS;
                if (in_segment >= segment.outputs) {
                    break;
                }
                const uint32_t first = segment.first + in_segment;  // its first output in the numbering of the targets
                const uint32_t valid = std::min<uint32_t>(XDNA_GROUP_OUTPUTS, segment.outputs - in_segment);
                const float *  from  = buffer + (uint64_t(in_stream) * shape.blocks_y * groups_of_block +
                                               uint64_t(segment.first_block) * groups_of_block + group) *
                                                  XDNA_GEMV_ROWS_MAX * XDNA_GROUP_OUTPUTS;
                // the targets are sorted: the first that may take this group
                while (target < in_targets && targets[target].first + targets[target].count <= first) {
                    target++;
                }
                if (target < in_targets && valid == XDNA_GROUP_OUTPUTS && first >= targets[target].first &&
                    first + XDNA_GROUP_OUTPUTS <= targets[target].first + targets[target].count) {
                    const xdna_gemm_target & into = targets[target];
                    float *                  to   = into.data + (first - into.first);
                    for (uint32_t row = 0; row < shape.rows; row++) {
                        std::memcpy(to + row * into.stride, from + row * XDNA_GROUP_OUTPUTS,
                                                    XDNA_GROUP_OUTPUTS * sizeof(float));
                    }
                    continue;
                }
                // a group across two targets, or the last one of the segment: output by output
                for (uint32_t column = 0; column < valid; column++) {
                    const uint32_t output = first + column;
                    for (uint32_t t = target; t < in_targets && targets[t].first <= output; t++) {
                        if (output - targets[t].first < targets[t].count) {
                            for (uint32_t row = 0; row < shape.rows; row++) {
                                targets[t].data[row * targets[t].stride + (output - targets[t].first)] =
                                    from[row * XDNA_GROUP_OUTPUTS + column];
                            }
                            break;
                        }
                    }
                }
            }
        }
    };
    // threads only where there is enough to share: the large matrices, as the one of the logits
    if (workers != nullptr && uint64_t(shape.blocks_y) * overlay.outputs * streams >= (1u << 16)) {
        workers->for_each(streams, stream_fn);
    } else {
        for (uint32_t stream = 0; stream < streams; stream++) {
            stream_fn(stream);
        }
    }
}
