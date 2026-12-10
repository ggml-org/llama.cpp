#include "xdna-gdnp.h"

#include "xdna-bfp16.h"
#include "xdna-gemm.h"
#include "xdna-glu.h"
#include "xdna-workers.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>

#if defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace {

const uint32_t XDNA_ROWS    = 4;
const uint32_t XDNA_COLUMNS = 8;

// the objects of a chunk (kernels/xdna2-gdn-prompt.cc), in bytes: the first one
const uint32_t XDNA_AT_Q       = XDNA_GDN_CHUNK * XDNA_GDN_DIM * 2;
const uint32_t XDNA_AT_GAMMA   = 2 * XDNA_AT_Q;
const uint32_t XDNA_GAMMA_HEAD = 3 * 64 * 2;
// and the second one
const uint32_t XDNA_AT_BETA    = 2 * XDNA_GDN_DIM * XDNA_GDN_CHUNK * 2;
const uint32_t XDNA_AT_E       = XDNA_AT_BETA + 2 * XDNA_GDN_CHUNK * 4;
const uint32_t XDNA_AT_G       = XDNA_AT_E + 2 * XDNA_GDN_CHUNK * 4;
const uint32_t XDNA_AT_DECAY   = XDNA_AT_G + 2 * XDNA_GDN_CHUNK * 4;

void xdna_gdnp_for_each(xdna_workers * workers, uint32_t count, const std::function<void(uint32_t)> & task) {
    if (workers != nullptr) {
        workers->for_each(count, task);
        return;
    }
    for (uint32_t i = 0; i < count; i++) {
        task(i);
    }
}

// the head of keys of row row of round round, and the block of 8 value indices of the core of column column of it
inline uint32_t xdna_gdnp_key_head(uint32_t round, uint32_t row) {
    return 2 * round + row / 2;
}

inline uint32_t xdna_gdnp_block_j(uint32_t row, uint32_t column) {
    return 8 * (row % 2) + column;
}

#if defined(__x86_64__)
const bool XDNA_HAS_AVX2 = __builtin_cpu_supports("avx2") != 0;

// Round 8 float lanes to nearest-even bf16.
__attribute__((target("avx2"))) inline __m128i xdna_gdnp_bf16x8(__m256 values) {
    __m256i       bits = _mm256_castps_si256(values);
    const __m256i odd  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    bits = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), odd)), 16);
    return _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
}

// k and q of a chunk in groups [2 blocks of t][16 blocks of d][8 t][8 d]: every row of 8 values is a store of 16 bytes
__attribute__((target("avx2"))) void xdna_gdnp_pack_kq_avx2(const xdna_gdn_io & io,
                                                            uint32_t            key,
                                                            uint32_t            first,
                                                            const float *       in_rms_q,
                                                            const float *       in_rms_k,
                                                            uint16_t *          k,
                                                            uint16_t *          q) {
    const __m256 scale = _mm256_set1_ps(io.scale);
    const __m256 norm  = _mm256_set1_ps(io.norm_scale);
    for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
        const float * row_k = io.k + size_t(first + t) * io.k_token + size_t(key) * io.k_head;
        const float * row_q = io.q + size_t(first + t) * io.q_token + size_t(key) * io.q_head;
        if (in_rms_q != nullptr) {
            // the L2 norms, (x * scale of the RMS_NORM) * the factor of the SCALE, and q then times scale
            const __m256 rms_k = _mm256_set1_ps(in_rms_k[t]);
            const __m256 rms_q = _mm256_set1_ps(in_rms_q[t]);
            for (uint32_t db = 0; db < XDNA_GDN_DIM / 8; db++) {
                const uint32_t at = (((t / 8) * 16 + db) * 8 + t % 8) * 8;
                _mm_storeu_si128(
                    reinterpret_cast<__m128i *>(k + at),
                    xdna_gdnp_bf16x8(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(row_k + 8 * db), rms_k), norm)));
                _mm_storeu_si128(
                    reinterpret_cast<__m128i *>(q + at),
                    xdna_gdnp_bf16x8(_mm256_mul_ps(
                        _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(row_q + 8 * db), rms_q), norm), scale)));
            }
            continue;
        }
        for (uint32_t db = 0; db < XDNA_GDN_DIM / 8; db++) {
            const uint32_t at = (((t / 8) * 16 + db) * 8 + t % 8) * 8;
            _mm_storeu_si128(reinterpret_cast<__m128i *>(k + at), xdna_gdnp_bf16x8(_mm256_loadu_ps(row_k + 8 * db)));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(q + at),
                             xdna_gdnp_bf16x8(_mm256_mul_ps(_mm256_loadu_ps(row_q + 8 * db), scale)));
        }
    }
}

__attribute__((target("avx2"))) void xdna_gdnp_pack_single_kq_avx2(const float * rows,
                                                                   const float * in_rms,
                                                                   float         norm_scale,
                                                                   float         extra_scale,
                                                                   bool          use_extra,
                                                                   uint16_t *    out) {
    const __m256 norm  = _mm256_set1_ps(norm_scale);
    const __m256 extra = _mm256_set1_ps(extra_scale);
    for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
        const float * row = rows + size_t(t) * XDNA_GDN_DIM;
        if (in_rms != nullptr) {
            const __m256 rms = _mm256_set1_ps(in_rms[t]);
            for (uint32_t db = 0; db < XDNA_GDN_DIM / 8; db++) {
                const uint32_t at     = (((t / 8) * 16 + db) * 8 + t % 8) * 8;
                __m256         scaled = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(row + 8 * db), rms), norm);
                if (use_extra) {
                    scaled = _mm256_mul_ps(scaled, extra);
                }
                _mm_storeu_si128(reinterpret_cast<__m128i *>(out + at), xdna_gdnp_bf16x8(scaled));
            }
            continue;
        }
        for (uint32_t db = 0; db < XDNA_GDN_DIM / 8; db++) {
            const uint32_t at     = (((t / 8) * 16 + db) * 8 + t % 8) * 8;
            __m256         values = _mm256_loadu_ps(row + 8 * db);
            if (use_extra) {
                values = _mm256_mul_ps(values, extra);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + at), xdna_gdnp_bf16x8(values));
        }
    }
}

// v^T of a chunk and a head in groups [16 blocks of j][2 blocks of t][8 j][8 t]: every group is 8 rows of 8 tokens,
// transposed in registers
__attribute__((target("avx2"))) void xdna_gdnp_pack_v_rows_avx2(const float * base, size_t token_stride, uint16_t * v) {
    for (uint32_t tb = 0; tb < 2; tb++) {
        const float * rows[8];
        for (uint32_t i = 0; i < 8; i++) {
            rows[i] = base + size_t(8 * tb + i) * token_stride;
        }
        for (uint32_t jb = 0; jb < XDNA_GDN_DIM / 8; jb++) {
            // rows: tokens; columns: j
            const __m256 v0      = _mm256_loadu_ps(rows[0] + 8 * jb);
            const __m256 v1      = _mm256_loadu_ps(rows[1] + 8 * jb);
            const __m256 v2      = _mm256_loadu_ps(rows[2] + 8 * jb);
            const __m256 v3      = _mm256_loadu_ps(rows[3] + 8 * jb);
            const __m256 v4      = _mm256_loadu_ps(rows[4] + 8 * jb);
            const __m256 v5      = _mm256_loadu_ps(rows[5] + 8 * jb);
            const __m256 v6      = _mm256_loadu_ps(rows[6] + 8 * jb);
            const __m256 v7      = _mm256_loadu_ps(rows[7] + 8 * jb);
            const __m256 t0      = _mm256_unpacklo_ps(v0, v1);
            const __m256 t1      = _mm256_unpackhi_ps(v0, v1);
            const __m256 t2      = _mm256_unpacklo_ps(v2, v3);
            const __m256 t3      = _mm256_unpackhi_ps(v2, v3);
            const __m256 t4      = _mm256_unpacklo_ps(v4, v5);
            const __m256 t5      = _mm256_unpackhi_ps(v4, v5);
            const __m256 t6      = _mm256_unpacklo_ps(v6, v7);
            const __m256 t7      = _mm256_unpackhi_ps(v6, v7);
            const __m256 s0      = _mm256_shuffle_ps(t0, t2, 0x44);
            const __m256 s1      = _mm256_shuffle_ps(t0, t2, 0xee);
            const __m256 s2      = _mm256_shuffle_ps(t1, t3, 0x44);
            const __m256 s3      = _mm256_shuffle_ps(t1, t3, 0xee);
            const __m256 s4      = _mm256_shuffle_ps(t4, t6, 0x44);
            const __m256 s5      = _mm256_shuffle_ps(t4, t6, 0xee);
            const __m256 s6      = _mm256_shuffle_ps(t5, t7, 0x44);
            const __m256 s7      = _mm256_shuffle_ps(t5, t7, 0xee);
            // rows: j; columns: tokens
            const __m256 cols[8] = {
                _mm256_permute2f128_ps(s0, s4, 0x20), _mm256_permute2f128_ps(s1, s5, 0x20),
                _mm256_permute2f128_ps(s2, s6, 0x20), _mm256_permute2f128_ps(s3, s7, 0x20),
                _mm256_permute2f128_ps(s0, s4, 0x31), _mm256_permute2f128_ps(s1, s5, 0x31),
                _mm256_permute2f128_ps(s2, s6, 0x31), _mm256_permute2f128_ps(s3, s7, 0x31),
            };
            uint16_t * group = v + (jb * 2 + tb) * 64;
            for (uint32_t i = 0; i < 8; i++) {
                _mm_storeu_si128(reinterpret_cast<__m128i *>(group + 8 * i), xdna_gdnp_bf16x8(cols[i]));
            }
        }
    }
}

// a row of the outputs, 16 runs of 8 floats (from[b] + at for run b) one after the other into to,
// aligned to 32 bytes, past the cache: a whole row is whole lines, and nothing reads it soon
__attribute__((target("avx2"))) inline void xdna_gdnp_row_of16(float * to, const float * const * from, size_t at) {
    for (uint32_t b = 0; b < 16; b++) {
        _mm256_stream_ps(to + 8 * b, _mm256_loadu_ps(from[b] + at));
    }
}
#endif

// the chunk chunk of the head of keys key and value-head pair pass pass (out of ratio value heads per key head)
void xdna_gdnp_pack_chunk(const xdna_gdn_io & io,
                          uint32_t            key,
                          uint32_t            pass,
                          uint32_t            ratio,
                          uint32_t            chunk,
                          uint8_t *           objects) {
    uint8_t *      in0   = objects;
    uint8_t *      in1   = objects + XDNA_GDN_TILE;
    const uint32_t first = chunk * XDNA_GDN_CHUNK;
    // the tokens of the chunk that exist; the ones after them are empty (see xdna-gdnp.h)
    const uint32_t real  = first >= io.tokens ? 0 : std::min<uint32_t>(XDNA_GDN_CHUNK, io.tokens - first);
    if (!io.prepacked_kqv) {
        // k and q in groups [2 blocks of t][16 blocks of d][8 t][8 d], q scaled
        uint16_t * k                           = reinterpret_cast<uint16_t *>(in0);
        uint16_t * q                           = reinterpret_cast<uint16_t *>(in0 + XDNA_AT_Q);
        float      local_rms_q[XDNA_GDN_CHUNK] = {};
        float      local_rms_k[XDNA_GDN_CHUNK] = {};
        if (io.l2_in_pack && real > 0) {
            xdna_rms_scales(io.q + size_t(first) * io.q_token + size_t(key) * io.q_head, real, XDNA_GDN_DIM, io.q_token,
                            io.l2_eps, local_rms_q);
            xdna_rms_scales(io.k + size_t(first) * io.k_token + size_t(key) * io.k_head, real, XDNA_GDN_DIM, io.k_token,
                            io.l2_eps, local_rms_k);
        }
        const float * rms_q = io.l2_in_pack         ? local_rms_q :
                              io.q_norms != nullptr ? io.q_norms + size_t(key) * io.tokens + first :
                                                      nullptr;
        const float * rms_k = io.l2_in_pack         ? local_rms_k :
                              io.k_norms != nullptr ? io.k_norms + size_t(key) * io.tokens + first :
                                                      nullptr;
#if defined(__x86_64__)
        if (XDNA_HAS_AVX2 && real == XDNA_GDN_CHUNK) {
            xdna_gdnp_pack_kq_avx2(io, key, first, rms_q, rms_k, k, q);
        } else
#endif
            for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
                const uint32_t tb = t / 8;
                if (t >= real) {
                    for (uint32_t db = 0; db < XDNA_GDN_DIM / 8; db++) {
                        const uint32_t at = ((tb * 16 + db) * 8 + t % 8) * 8;
                        std::memset(k + at, 0, 8 * sizeof(uint16_t));
                        std::memset(q + at, 0, 8 * sizeof(uint16_t));
                    }
                    continue;
                }
                const float * row_k   = io.k + size_t(first + t) * io.k_token + size_t(key) * io.k_head;
                const float * row_q   = io.q + size_t(first + t) * io.q_token + size_t(key) * io.q_head;
                const float   scale_k = rms_k != nullptr ? rms_k[t] : 1.0f;
                const float   scale_q = rms_q != nullptr ? rms_q[t] : 1.0f;
                for (uint32_t d = 0; d < XDNA_GDN_DIM; d++) {
                    const uint32_t at = ((tb * 16 + d / 8) * 8 + t % 8) * 8 + d % 8;
                    if (rms_q != nullptr) {
                        const float k2 = (row_k[d] * scale_k) * io.norm_scale;
                        const float q2 = (row_q[d] * scale_q) * io.norm_scale;
                        k[at]          = xdna_bf16_from_float(k2);
                        q[at]          = xdna_bf16_from_float(q2 * io.scale);
                        continue;
                    }
                    k[at] = xdna_bf16_from_float(row_k[d]);
                    q[at] = xdna_bf16_from_float(row_q[d] * io.scale);
                }
            }
    }
    for (uint32_t p = 0; p < 2; p++) {
        const uint32_t slot = 2 * pass + p;
        if (slot >= ratio) {
            float * beta = reinterpret_cast<float *>(in1 + XDNA_AT_BETA) + p * XDNA_GDN_CHUNK;
            float * e    = reinterpret_cast<float *>(in1 + XDNA_AT_E) + p * XDNA_GDN_CHUNK;
            float * g    = reinterpret_cast<float *>(in1 + XDNA_AT_G) + p * XDNA_GDN_CHUNK;
            for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
                beta[t] = 0.0f;
                e[t]    = 1.0f;
                g[t]    = 1.0f;
            }
            reinterpret_cast<float *>(in1 + XDNA_AT_DECAY)[p] = 1.0f;
            uint16_t * gamma = reinterpret_cast<uint16_t *>(in0 + XDNA_AT_GAMMA + p * XDNA_GAMMA_HEAD);
            std::memset(gamma, 0, XDNA_GAMMA_HEAD);
            uint16_t * v = reinterpret_cast<uint16_t *>(in1) + p * XDNA_GDN_DIM * XDNA_GDN_CHUNK;
            std::memset(v, 0, size_t(XDNA_GDN_DIM) * XDNA_GDN_CHUNK * sizeof(uint16_t));
            continue;
        }
        const uint32_t head = key + slot * io.key_heads;
        // e^g of every token (1 for an empty one), and from them by products Gamma, E, G and the decay
        double         exp_arr[XDNA_GDN_CHUNK];
        for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
            exp_arr[t] = t < real ? std::exp(double(io.g[size_t(first + t) * io.value_heads + head])) : 1.0;
        }
        float * beta   = reinterpret_cast<float *>(in1 + XDNA_AT_BETA) + p * XDNA_GDN_CHUNK;
        float * e      = reinterpret_cast<float *>(in1 + XDNA_AT_E) + p * XDNA_GDN_CHUNK;
        float * g      = reinterpret_cast<float *>(in1 + XDNA_AT_G) + p * XDNA_GDN_CHUNK;
        double  so_far = 1.0;
        for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
            so_far *= exp_arr[t];
            e[t]    = float(so_far);
            beta[t] = t < real ? io.beta[size_t(first + t) * io.value_heads + head] : 0.0f;
        }
        reinterpret_cast<float *>(in1 + XDNA_AT_DECAY)[p] = float(so_far);
        double after                                      = 1.0;
        for (uint32_t t = XDNA_GDN_CHUNK; t-- > 0;) {
            g[t] = float(after);
            after *= exp_arr[t];
        }
        // Gamma[t][t'] = the product of e^g of the tokens t' + 1 to t, in the groups 00, 10 and 11, zero above the
        // diagonal
        uint16_t * gamma = reinterpret_cast<uint16_t *>(in0 + XDNA_AT_GAMMA + p * XDNA_GAMMA_HEAD);
        std::memset(gamma, 0, XDNA_GAMMA_HEAD);
        for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
            double value = 1.0;
            for (uint32_t u = t + 1; u-- > 0;) {
                const uint32_t group                    = t < 8 ? 0 : (u < 8 ? 1 : 2);
                gamma[group * 64 + (t % 8) * 8 + u % 8] = xdna_bf16_from_float(float(value));
                value *= exp_arr[u];
            }
        }
        if (io.prepacked_kqv) {
            continue;
        }
        // v^T in groups [16 blocks of j][2 blocks of t][8 j][8 t]
        uint16_t * v = reinterpret_cast<uint16_t *>(in1) + p * XDNA_GDN_DIM * XDNA_GDN_CHUNK;
#if defined(__x86_64__)
        if (XDNA_HAS_AVX2 && real == XDNA_GDN_CHUNK) {
            xdna_gdnp_pack_v_rows_avx2(io.v + size_t(first) * io.v_token + size_t(head) * io.v_head, io.v_token, v);
            continue;
        }
#endif
        for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
            const uint32_t tb = t / 8;
            if (t >= real) {
                for (uint32_t j = 0; j < XDNA_GDN_DIM; j++) {
                    v[((j / 8 * 2 + tb) * 8 + j % 8) * 8 + t % 8] = 0;
                }
                continue;
            }
            const float * row_v = io.v + size_t(first + t) * io.v_token + size_t(head) * io.v_head;
            for (uint32_t j = 0; j < XDNA_GDN_DIM; j++) {
                v[((j / 8 * 2 + tb) * 8 + j % 8) * 8 + t % 8] = xdna_bf16_from_float(row_v[j]);
            }
        }
    }
}

}  // namespace

bool xdna_gdn_shape(const xdna_gdn_io & io, uint32_t & rounds, uint32_t & groups) {
    const uint32_t group_tokens = XDNA_GDN_CHUNKS_OUT * XDNA_GDN_CHUNK;
    if (io.tokens == 0 || io.key_heads == 0 || io.key_heads % 2 != 0 || io.value_heads < io.key_heads ||
        io.value_heads % io.key_heads != 0 || io.value_heads > 4 * io.key_heads) {
        return false;
    }
    const uint32_t ratio  = io.value_heads / io.key_heads;
    const uint32_t passes = (ratio + 1) / 2;
    rounds                = (io.key_heads / 2) * passes;
    groups                = (io.tokens + group_tokens - 1) / group_tokens;
    return true;
}

void xdna_gdn_pack_conv_head_chunk(const xdna_gdn_prepack & prepack,
                                   uint32_t                 channel_head,
                                   uint32_t                 chunk,
                                   const float *            rows,
                                   bool                     zero_tail) {
    if (prepack.b == nullptr || prepack.parts == 0 || prepack.key_heads == 0 || prepack.tokens == 0) {
        return;
    }
    const uint32_t key_rounds   = prepack.key_heads / 2;
    const uint32_t ratio        = prepack.value_heads / prepack.key_heads;
    const uint32_t passes       = (ratio + 1) / 2;
    const uint32_t rounds       = key_rounds * passes;
    const uint32_t rounds_part  = rounds / prepack.parts;
    const uint32_t group_tokens = XDNA_GDN_CHUNKS_OUT * XDNA_GDN_CHUNK;
    const uint32_t groups       = (prepack.tokens + group_tokens - 1) / group_tokens;
    const uint32_t n_chunks     = groups * XDNA_GDN_CHUNKS_OUT;
    const uint32_t first        = chunk * XDNA_GDN_CHUNK;
    const uint32_t real = first >= prepack.tokens ? 0 : std::min<uint32_t>(XDNA_GDN_CHUNK, prepack.tokens - first);
    auto           objects_of_fn = [&](uint32_t in_abs_round, uint32_t key_parity, uint32_t in_chk) -> uint8_t * {
        const uint32_t part     = in_abs_round / rounds_part;
        const uint32_t slot_key = 2 * (in_abs_round % rounds_part) + key_parity;
        return prepack.b + uint64_t(part) * prepack.part_bytes_b +
               (uint64_t(slot_key) * n_chunks + in_chk) * 2 * XDNA_GDN_TILE;
    };
    if (channel_head < 2 * prepack.key_heads) {
        const bool     is_q                    = channel_head < prepack.key_heads;
        const uint32_t key                     = is_q ? channel_head : channel_head - prepack.key_heads;
        const uint32_t offset                  = is_q ? XDNA_AT_Q : 0;
        float          rms_arr[XDNA_GDN_CHUNK] = {};
        if (prepack.has_l2 && real > 0) {
            xdna_rms_scales(rows, real, XDNA_GDN_DIM, XDNA_GDN_DIM, prepack.l2_eps, rms_arr);
        }
        const float * rms  = prepack.has_l2 ? rms_arr : nullptr;
        uint8_t *     obj0 = objects_of_fn(key / 2, key % 2, chunk) + offset;
        uint16_t *    out0 = reinterpret_cast<uint16_t *>(obj0);
#if defined(__x86_64__)
        if (XDNA_HAS_AVX2 && real == XDNA_GDN_CHUNK) {
            xdna_gdnp_pack_single_kq_avx2(rows, rms, prepack.norm_scale, prepack.scale, is_q, out0);
        } else
#endif
            for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
                const uint32_t tb = t / 8;
                if (t >= real) {
                    for (uint32_t db = 0; db < XDNA_GDN_DIM / 8; db++) {
                        const uint32_t at = ((tb * 16 + db) * 8 + t % 8) * 8;
                        std::memset(out0 + at, 0, 8 * sizeof(uint16_t));
                    }
                    continue;
                }
                const float * row   = rows + size_t(t) * XDNA_GDN_DIM;
                const float   scale = rms != nullptr ? rms[t] : 1.0f;
                for (uint32_t d = 0; d < XDNA_GDN_DIM; d++) {
                    const uint32_t at  = ((tb * 16 + d / 8) * 8 + t % 8) * 8 + d % 8;
                    float          val = rms != nullptr ? (row[d] * scale) * prepack.norm_scale : row[d];
                    if (is_q) {
                        val *= prepack.scale;
                    }
                    out0[at] = xdna_bf16_from_float(val);
                }
            }
        for (uint32_t pass = 1; pass < passes; pass++) {
            std::memcpy(objects_of_fn(pass * key_rounds + key / 2, key % 2, chunk) + offset, obj0, XDNA_AT_Q);
        }
        if (zero_tail) {
            for (uint32_t chk = chunk + 1; chk < n_chunks; chk++) {
                for (uint32_t pass = 0; pass < passes; pass++) {
                    std::memset(objects_of_fn(pass * key_rounds + key / 2, key % 2, chk) + offset, 0, XDNA_AT_Q);
                }
            }
        }
        return;
    }
    const uint32_t head = channel_head - 2 * prepack.key_heads;
    if (head >= prepack.value_heads) {
        return;
    }
    const uint32_t key       = head % prepack.key_heads;
    const uint32_t slot      = head / prepack.key_heads;
    const uint32_t pass      = slot / 2;
    const uint32_t p         = slot % 2;
    const uint32_t abs_round = pass * key_rounds + key / 2;
    uint16_t *     v         = reinterpret_cast<uint16_t *>(objects_of_fn(abs_round, key % 2, chunk) + XDNA_GDN_TILE) +
                   p * XDNA_GDN_DIM * XDNA_GDN_CHUNK;
#if defined(__x86_64__)
    if (XDNA_HAS_AVX2 && real == XDNA_GDN_CHUNK) {
        xdna_gdnp_pack_v_rows_avx2(rows, XDNA_GDN_DIM, v);
    } else
#endif
        for (uint32_t t = 0; t < XDNA_GDN_CHUNK; t++) {
            const uint32_t tb = t / 8;
            if (t >= real) {
                for (uint32_t j = 0; j < XDNA_GDN_DIM; j++) {
                    v[((j / 8 * 2 + tb) * 8 + j % 8) * 8 + t % 8] = 0;
                }
                continue;
            }
            const float * row_v = rows + size_t(t) * XDNA_GDN_DIM;
            for (uint32_t j = 0; j < XDNA_GDN_DIM; j++) {
                v[((j / 8 * 2 + tb) * 8 + j % 8) * 8 + t % 8] = xdna_bf16_from_float(row_v[j]);
            }
        }
    if (zero_tail) {
        for (uint32_t chk = chunk + 1; chk < n_chunks; chk++) {
            uint16_t * v_tail = reinterpret_cast<uint16_t *>(objects_of_fn(abs_round, key % 2, chk) + XDNA_GDN_TILE) +
                                p * XDNA_GDN_DIM * XDNA_GDN_CHUNK;
            std::memset(v_tail, 0, size_t(XDNA_GDN_DIM) * XDNA_GDN_CHUNK * sizeof(uint16_t));
        }
    }
}

void xdna_gdn_pack(const xdna_gdn_io &    io,
                   uint32_t               first_round,
                   uint32_t               in_rounds,
                   uint8_t *              a,
                   uint8_t *              b,
                   xdna_workers *         workers,
                   const xdna_gdn_flush & flush) {
    uint32_t rounds = 0;
    uint32_t groups = 0;
    if (!xdna_gdn_shape(io, rounds, groups) || in_rounds == 0 || first_round + in_rounds > rounds) {
        return;
    }
    const uint32_t key_rounds = io.key_heads / 2;
    const uint32_t ratio      = io.value_heads / io.key_heads;
    const uint32_t n_chunks   = groups * XDNA_GDN_CHUNKS_OUT;
    // the chunks of every head of keys of the part: [slot of round][chunk][2 objects]
    xdna_gdnp_for_each(workers, 2 * in_rounds * n_chunks, [&](uint32_t task) {
        const uint32_t slot_key  = task / n_chunks;
        const uint32_t chunk     = task % n_chunks;
        const uint32_t abs_round = first_round + slot_key / 2;
        const uint32_t pass      = abs_round / key_rounds;
        const uint32_t key       = 2 * (abs_round % key_rounds) + (slot_key % 2);
        uint8_t *      objects   = b + (uint64_t(slot_key) * n_chunks + chunk) * 2 * XDNA_GDN_TILE;
        xdna_gdnp_pack_chunk(io, key, pass, ratio, chunk, objects);
        if (flush) {
            flush(objects, 2 * XDNA_GDN_TILE);
        }
    });
    // the bands: [column][round][the states of the 4 rows, then 2 objects of work], a state [2 heads][8 j][128]
    xdna_gdnp_for_each(workers, XDNA_COLUMNS * in_rounds, [&](uint32_t task) {
        const uint32_t column = task / in_rounds;
        const uint32_t round  = first_round + task % in_rounds;
        const uint32_t pass   = round / key_rounds;
        uint8_t *      band   = a + uint64_t(task) * XDNA_GDN_BAND * XDNA_GDN_TILE;
        for (uint32_t row = 0; row < XDNA_ROWS; row++) {
            const uint32_t key   = xdna_gdnp_key_head(round % key_rounds, row);
            const uint32_t block = xdna_gdnp_block_j(row, column);
            for (uint32_t p = 0; p < 2; p++) {
                const uint32_t slot = 2 * pass + p;
                if (slot >= ratio) {
                    std::memset(band + row * XDNA_GDN_TILE + p * 4096, 0, 4096);
                    continue;
                }
                const uint32_t head = key + slot * io.key_heads;
                std::memcpy(band + row * XDNA_GDN_TILE + p * 4096,
                            io.state_in + (size_t(head) * XDNA_GDN_DIM + 8 * block) * XDNA_GDN_DIM, 4096);
            }
        }
        if (flush) {
            flush(band, XDNA_ROWS * XDNA_GDN_TILE);
        }
    });
}

bool xdna_gdn_unpack(const xdna_gdn_io &    io,
                     uint32_t               first_round,
                     uint32_t               in_rounds,
                     const uint8_t *        c,
                     xdna_workers *         workers,
                     const xdna_gdn_flush & flush) {
    uint32_t rounds = 0;
    uint32_t groups = 0;
    if (!xdna_gdn_shape(io, rounds, groups) || in_rounds == 0 || first_round + in_rounds > rounds) {
        return true;
    }
    const uint32_t key_rounds   = io.key_heads / 2;
    const uint32_t ratio        = io.value_heads / io.key_heads;
    const uint32_t group_tokens = XDNA_GDN_CHUNKS_OUT * XDNA_GDN_CHUNK;
    const uint32_t out_tasks    = in_rounds * groups * 4;
    const auto     joined_fn    = [&](uint32_t in_column, uint32_t in_round, uint32_t in_group) {
        return c + ((uint64_t(in_column) * in_rounds + (in_round - first_round)) * (groups + 1) + in_group) *
                       XDNA_ROWS * XDNA_GDN_OBJECT_C;
    };
    std::atomic<bool> finite(true);
    xdna_gdnp_for_each(workers, out_tasks + XDNA_COLUMNS * in_rounds, [&](uint32_t task) {
        if (task >= out_tasks) {
            // the states of a column and a round
            const uint32_t  column = (task - out_tasks) / in_rounds;
            const uint32_t  round  = first_round + (task - out_tasks) % in_rounds;
            const uint32_t  pass   = round / key_rounds;
            const uint8_t * joined = joined_fn(column, round, groups);
            if (flush) {
                flush(joined, XDNA_ROWS * XDNA_GDN_OBJECT_C);
            }
            for (uint32_t row = 0; row < XDNA_ROWS; row++) {
                const float *  object = reinterpret_cast<const float *>(joined + row * XDNA_GDN_OBJECT_C);
                const uint32_t key    = xdna_gdnp_key_head(round % key_rounds, row);
                const uint32_t block  = xdna_gdnp_block_j(row, column);
                for (uint32_t cur_p = 0; cur_p < 2; cur_p++) {
                    const uint32_t slot = 2 * pass + cur_p;
                    if (slot >= ratio) {
                        continue;
                    }
                    const uint32_t head = key + slot * io.key_heads;
                    std::memcpy(io.state_out + (size_t(head) * XDNA_GDN_DIM + 8 * block) * XDNA_GDN_DIM,
                                object + cur_p * 1024, 4096);
                }
            }
            return;
        }
        const uint32_t cur_p = task % 2;
        const uint32_t pair  = (task / 2) % 2;  // rows 2 pair and 2 pair + 1 of C: a head of keys
        const uint32_t group = (task / 4) % groups;
        const uint32_t round = first_round + task / (4 * groups);
        const uint32_t pass  = round / key_rounds;
        const uint32_t slot  = 2 * pass + cur_p;
        if (slot >= ratio) {
            return;
        }
        const uint32_t head = xdna_gdnp_key_head(round % key_rounds, 2 * pair) + slot * io.key_heads;
        // the 16 blocks of 8 values of a row: block j from the object of its column and row, its half of the value head
        const float *  from[16];
        for (uint32_t column = 0; column < XDNA_COLUMNS; column++) {
            for (uint32_t half = 0; half < 2; half++) {
                const uint32_t row = 2 * pair + half;
                const float *  object =
                    reinterpret_cast<const float *>(joined_fn(column, round, group) + row * XDNA_GDN_OBJECT_C) +
                    size_t(cur_p) * group_tokens * 8;
                if (flush) {
                    flush(object, size_t(group_tokens) * 8 * sizeof(float));
                }
                from[xdna_gdnp_block_j(row, column)] = object;
            }
        }
        if (io.gated != nullptr) {
            const xdna_gdn_gated &       gated = *io.gated;
            const xdna_gdn_gated_piece * piece = nullptr;
            for (uint32_t p = 0; p < gated.n_pieces; p++) {
                if (head >= gated.pieces[p].first_head && head - gated.pieces[p].first_head < gated.pieces[p].heads) {
                    piece = &gated.pieces[p];
                    break;
                }
            }
            if (piece == nullptr || piece->buffer_a == nullptr) {
                finite = false;
                return;
            }
            constexpr uint32_t tile_m     = 64;
            constexpr uint64_t tile_bytes = XDNA_GDN_TILE;
            const uint32_t     tile       = head - piece->first_head;
            const uint64_t     band_bytes = uint64_t(piece->heads) * tile_bytes;
            const uint32_t     bands      = piece->padded_m / tile_m;
            alignas(32) float  tile_o[tile_m * XDNA_GDN_DIM];
            alignas(32) float  tile_arr[tile_m * XDNA_GDN_DIM];
            alignas(32) float  normed[XDNA_GDN_DIM];
            float              scales[tile_m];
            for (uint32_t sub = 0; sub < 2; sub++) {
                const uint32_t band = 2 * group + sub;
                if (band >= bands) {
                    break;
                }
                uint8_t *      dst  = piece->buffer_a + uint64_t(band) * band_bytes + uint64_t(tile) * tile_bytes;
                const uint64_t row0 = uint64_t(band) * tile_m;
                if (row0 >= io.tokens) {
                    std::memset(dst, 0, tile_bytes);
                    if (flush) {
                        flush(dst, tile_bytes);
                    }
                    continue;
                }
                const uint32_t rows = std::min<uint32_t>(tile_m, io.tokens - uint32_t(row0));
                for (uint32_t r = 0; r < rows; r++) {
                    const size_t at  = size_t(sub * tile_m + r) * 8;
                    float *      row = tile_o + size_t(r) * XDNA_GDN_DIM;
                    for (uint32_t b = 0; b < 16; b++) {
                        std::memcpy(row + 8 * b, from[b] + at, 32);
                    }
                }
                xdna_rms_scales(tile_o, rows, XDNA_GDN_DIM, XDNA_GDN_DIM, gated.eps, scales);
                const uint64_t col = uint64_t(head) * XDNA_GDN_DIM;
                for (uint32_t r = 0; r < rows; r++) {
                    const float * x     = tile_o + size_t(r) * XDNA_GDN_DIM;
                    const float   scale = scales[r];
                    for (uint32_t i = 0; i < XDNA_GDN_DIM; i++) {
                        normed[i] = x[i] * scale * gated.weights[i];
                    }
                    const float * row_z = gated.z + (row0 + r) * gated.stride_z + col;
                    float *       out   = tile_arr + size_t(r) * XDNA_GDN_DIM;
                    if (gated.sigmoid) {
                        xdna_sigmoid_mul(row_z, normed, out, XDNA_GDN_DIM, 0, XDNA_GDN_DIM);
                    } else {
                        xdna_swiglu(row_z, normed, out, XDNA_GDN_DIM, 0, XDNA_GDN_DIM);
                    }
                }
                if (xdna_pack_tile_a(tile_arr, rows, tile_m, XDNA_GDN_DIM, dst, gated.rounding, gated.steps3) ==
                    nullptr) {
                    finite = false;
                }
                if (flush) {
                    flush(dst, tile_bytes);
                }
            }
            if (group + 1 == groups) {
                for (uint32_t band = 2 * groups; band < bands; band++) {
                    uint8_t * dst = piece->buffer_a + uint64_t(band) * band_bytes + uint64_t(tile) * tile_bytes;
                    std::memset(dst, 0, tile_bytes);
                    if (flush) {
                        flush(dst, tile_bytes);
                    }
                }
            }
            return;
        }
        for (uint32_t t = 0; t < group_tokens; t++) {
            const size_t token = size_t(group) * group_tokens + t;
            if (token >= io.tokens) {
                break;
            }
            float * to = io.out + (token * io.value_heads + head) * XDNA_GDN_DIM;
#if defined(__x86_64__)
            if (XDNA_HAS_AVX2 && reinterpret_cast<uintptr_t>(to) % 32 == 0) {
                xdna_gdnp_row_of16(to, from, size_t(t) * 8);
                continue;
            }
#endif
            for (uint32_t b = 0; b < 16; b++) {
                std::memcpy(to + 8 * b, from[b] + size_t(t) * 8, 32);
            }
        }
#if defined(__x86_64__)
        // what went past the cache is in memory before anyone reads it
        _mm_sfence();
#endif
    });
    return finite.load();
}
