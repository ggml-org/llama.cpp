#include "server-mongrelkv.h"

#include "vendor/hash/hash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace {

constexpr uint8_t  MONGRELKV_MAGIC[4]         = {'M', 'K', 'K', 'V'};
constexpr uint8_t  MONGRELKV_CHSP_MAGIC[4]    = {'C', 'H', 'S', 'P'};
constexpr uint8_t  MONGRELKV_MHSP_MAGIC[4]    = {'M', 'H', 'S', 'P'};
constexpr uint16_t MONGRELKV_VERSION_V1       = 1u;
constexpr uint16_t MONGRELKV_VERSION_V2       = 2u;
constexpr uint8_t  MONGRELKV_QUANT_MIXED_V2   = 0xFFu;

constexpr uint16_t MONGRELKV_HYBRID_FLAG_THINKING   = 0x0001u;
constexpr uint16_t MONGRELKV_HYBRID_FLAG_QUANT_MASK = 0x000Eu;
constexpr uint16_t MONGRELKV_HYBRID_FLAG_INT8_G32   = 0x0002u;
constexpr uint16_t MONGRELKV_HYBRID_FLAG_BF16       = 0x0004u;
constexpr size_t   MONGRELKV_HYBRID_REC_GROUP       = 32u;
constexpr int64_t  MONGRELKV_ROPE_MAX_DELTA_POS     = 9007199254740991LL; // 2^53 - 1 (exact FP64 integer bound)

// Portable IEEE-754 round-ties-to-even independent of ambient FPU rounding mode.
// Caller must clamp x to a small finite range before calling.
inline long round_ties_to_even_f32(float x) {
    const float f    = std::floor(x);
    const float diff = x - f;
    if (diff < 0.5f) {
        return static_cast<long>(f);
    }
    if (diff > 0.5f) {
        return static_cast<long>(f) + 1L;
    }
    const long lf = static_cast<long>(f);
    return (lf % 2L) == 0L ? lf : (lf + 1L);
}

inline uint16_t read_u16_le(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t read_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

inline int32_t read_i32_le(const uint8_t * p) {
    const uint32_t u = read_u32_le(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float read_f32_le(const uint8_t * p) {
    const uint32_t u = read_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void write_u16_le(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void write_u32_le(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void write_i32_le(std::vector<uint8_t> & out, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    write_u32_le(out, u);
}

inline void write_f32_le(std::vector<uint8_t> & out, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    write_u32_le(out, u);
}

inline bool add_overflow(size_t a, size_t b, size_t & out) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return true;
    }
    out = a + b;
    return false;
}

inline bool mul_overflow(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return true;
    }
    out = a * b;
    return false;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_byte_len(const std::initializer_list<uint64_t> & factors, size_t ceiling, size_t & out) {
    uint64_t total = 1u;
    for (uint64_t f : factors) {
        if (!checked_mul_u64(total, f, total)) {
            return false;
        }
    }
    if (total > static_cast<uint64_t>(ceiling) || total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    out = static_cast<size_t>(total);
    return true;
}

const uint16_t k_scope_full_0_23[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};
const uint16_t k_scope_top_17_23[]     = { 17, 18, 19, 20, 21, 22, 23 };
const uint16_t k_scope_donor_22_23[]   = { 22, 23 };
const uint16_t k_scope_donor_23_only[] = { 23 };
const uint16_t k_scope_fa_5_11_17_23[] = { 5, 11, 17, 23 };
const uint16_t k_scope_fa_plus_22[]    = { 5, 11, 17, 22, 23 };
const uint16_t k_scope_fa_plus_top17[] = { 5, 11, 17, 18, 19, 20, 21, 22, 23 };
const uint16_t k_scope_top_11_23[]     = { 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 };

bool scope_layers(uint8_t scope_id, const uint16_t *& out_ids, size_t & out_n) {
    switch (scope_id) {
        case MONGRELKV_SCOPE_FULL_0_23:
            out_ids = k_scope_full_0_23;
            out_n   = sizeof(k_scope_full_0_23) / sizeof(k_scope_full_0_23[0]);
            return true;
        case MONGRELKV_SCOPE_TOP_17_23:
            out_ids = k_scope_top_17_23;
            out_n   = sizeof(k_scope_top_17_23) / sizeof(k_scope_top_17_23[0]);
            return true;
        case MONGRELKV_SCOPE_DONOR_22_23:
            out_ids = k_scope_donor_22_23;
            out_n   = sizeof(k_scope_donor_22_23) / sizeof(k_scope_donor_22_23[0]);
            return true;
        case MONGRELKV_SCOPE_DONOR_23_ONLY:
            out_ids = k_scope_donor_23_only;
            out_n   = sizeof(k_scope_donor_23_only) / sizeof(k_scope_donor_23_only[0]);
            return true;
        case MONGRELKV_SCOPE_FA_5_11_17_23:
            out_ids = k_scope_fa_5_11_17_23;
            out_n   = sizeof(k_scope_fa_5_11_17_23) / sizeof(k_scope_fa_5_11_17_23[0]);
            return true;
        case MONGRELKV_SCOPE_FA_PLUS_22:
            out_ids = k_scope_fa_plus_22;
            out_n   = sizeof(k_scope_fa_plus_22) / sizeof(k_scope_fa_plus_22[0]);
            return true;
        case MONGRELKV_SCOPE_FA_PLUS_TOP17:
            out_ids = k_scope_fa_plus_top17;
            out_n   = sizeof(k_scope_fa_plus_top17) / sizeof(k_scope_fa_plus_top17[0]);
            return true;
        case MONGRELKV_SCOPE_TOP_11_23:
            out_ids = k_scope_top_11_23;
            out_n   = sizeof(k_scope_top_11_23) / sizeof(k_scope_top_11_23[0]);
            return true;
        default:
            return false;
    }
}

uint8_t quant_group_size(mongrelkv_quant q) {
    return q == MONGRELKV_QUANT_BF16 ? 0u : 32u;
}

bool quant_from_v1(uint8_t v, mongrelkv_quant & out) {
    switch (v) {
        case 0: out = MONGRELKV_QUANT_BF16;     return true;
        case 1: out = MONGRELKV_QUANT_INT8_G32; return true;
        case 2: out = MONGRELKV_QUANT_INT4_G32; return true;
        default: return false;
    }
}

bool quant_from_v2(uint8_t v, mongrelkv_quant & out) {
    switch (v) {
        case 1: out = MONGRELKV_QUANT_BF16;     return true;
        case 2: out = MONGRELKV_QUANT_INT8_G32; return true;
        case 3: out = MONGRELKV_QUANT_INT4_G32; return true;
        default: return false;
    }
}

bool expected_layer_lengths(
        mongrelkv_quant q,
        uint32_t n_tokens,
        uint16_t n_kv_heads,
        uint16_t head_dim,
        size_t & out_data_len,
        size_t & out_scales_len) {
    if (n_tokens == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
        return false;
    }
    size_t th = 0;
    size_t elems = 0;
    if (mul_overflow(n_tokens, n_kv_heads, th) || mul_overflow(th, head_dim, elems)) {
        return false;
    }
    switch (q) {
        case MONGRELKV_QUANT_BF16:
            if (mul_overflow(elems, 2u, out_data_len)) {
                return false;
            }
            out_scales_len = 0;
            return true;
        case MONGRELKV_QUANT_INT8_G32:
            if ((head_dim % 32u) != 0) {
                return false;
            }
            out_data_len = elems;
            return !mul_overflow(elems / 32u, 2u, out_scales_len);
        case MONGRELKV_QUANT_INT4_G32:
            if ((head_dim % 32u) != 0 || (elems % 2u) != 0) {
                return false;
            }
            out_data_len = elems / 2u;
            return !mul_overflow(elems / 32u, 2u, out_scales_len);
        default:
            return false;
    }
}

bool is_safe_id_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') ||
           (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') ||
           c == '_' || c == '-' || c == '.' || c == ':';
}

bool validate_bounded_id(const std::string & s, size_t max_len) {
    if (s.empty() || s.size() > max_len) {
        return false;
    }
    if (s == "." || s == ".." || s.find("..") != std::string::npos) {
        return false;
    }
    for (unsigned char c : s) {
        if (!is_safe_id_char(c)) {
            return false;
        }
    }
    return true;
}

bool dequant_tensor_to_f32(
        const uint8_t * data,
        const uint8_t * scales_f16,
        mongrelkv_quant q,
        size_t total_elems,
        uint16_t layer_id,
        std::vector<float> & out,
        std::string & err) {
    out.resize(total_elems);
    if (q == MONGRELKV_QUANT_BF16) {
        for (size_t i = 0; i < total_elems; ++i) {
            const uint16_t bits = read_u16_le(data + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite BF16 value";
                return false;
            }
            out[i] = mongrelkv_bf16_to_f32(bits);
        }
        return true;
    }
    if (q == MONGRELKV_QUANT_INT8_G32) {
        const size_t n_groups = total_elems / 32u;
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t sb = read_u16_le(scales_f16 + g * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite FP16 scale";
                return false;
            }
            if ((sb & 0x8000u) != 0u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains negative FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const auto * src = reinterpret_cast<const int8_t *>(data + g * 32u);
            float * dst = out.data() + g * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t qi = src[j];
                if (qi == std::numeric_limits<int8_t>::min()) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-canonical int8 code -128";
                    return false;
                }
                if (sb == 0u && qi != 0) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " has zero FP16 scale with non-zero int8 code";
                    return false;
                }
                const float v = static_cast<float>(qi) * sc;
                if (!std::isfinite(v)) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " non-finite int8_g32 output";
                    return false;
                }
                dst[j] = v;
            }
        }
        return true;
    }
    if (q == MONGRELKV_QUANT_INT4_G32) {
        const size_t n_groups = total_elems / 32u;
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t sb = read_u16_le(scales_f16 + g * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const uint8_t * src = data + g * 16u;
            float * dst = out.data() + g * 32u;
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t packed = src[j];
                const int lo_u = static_cast<int>(packed & 0x0Fu);
                const int hi_u = static_cast<int>((packed >> 4) & 0x0Fu);
                const int lo = lo_u >= 8 ? lo_u - 16 : lo_u;
                const int hi = hi_u >= 8 ? hi_u - 16 : hi_u;
                const float v0 = static_cast<float>(lo) * sc;
                const float v1 = static_cast<float>(hi) * sc;
                if (!std::isfinite(v0) || !std::isfinite(v1)) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " non-finite int4_g32 output";
                    return false;
                }
                dst[j * 2u]      = v0;
                dst[j * 2u + 1u] = v1;
            }
        }
        return true;
    }
    err = "MongrelKV unknown quantization kind";
    return false;
}

bool encode_tensor_from_f32(
        const float * src,
        size_t total_elems,
        mongrelkv_quant q,
        std::vector<uint8_t> & out_data,
        std::vector<uint8_t> & out_scales,
        std::string & err) {
    out_data.clear();
    out_scales.clear();
    for (size_t i = 0; i < total_elems; ++i) {
        if (!std::isfinite(src[i])) {
            err = "MongrelKV encode input contains non-finite float";
            return false;
        }
    }

    if (q == MONGRELKV_QUANT_BF16) {
        out_data.reserve(total_elems * 2u);
        for (size_t i = 0; i < total_elems; ++i) {
            const uint16_t bits = mongrelkv_f32_to_bf16_bits(src[i]);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "MongrelKV bf16 encode overflowed to Inf/NaN";
                return false;
            }
            write_u16_le(out_data, bits);
        }
        return true;
    }

    if ((total_elems % 32u) != 0) {
        err = "MongrelKV group-32 encode requires element count divisible by 32";
        return false;
    }

    const size_t n_groups = total_elems / 32u;
    out_scales.reserve(n_groups * 2u);

    if (q == MONGRELKV_QUANT_INT8_G32) {
        out_data.reserve(total_elems);
        for (size_t g = 0; g < n_groups; ++g) {
            const float * grp = src + g * 32u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                amax = std::max(amax, std::fabs(grp[j]));
            }
            const float sc_raw = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            uint16_t sb = mongrelkv_f32_to_f16_bits(sc_raw);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV int8_g32 scale overflowed FP16";
                return false;
            }
            if (amax > 0.0f && (sb & 0x7FFFu) == 0u) {
                sb = 0x0001u;
            }
            write_u16_le(out_scales, sb);
            const float sc = mongrelkv_f16_to_f32(sb);
            const float s_eff = sc > 0.0f ? sc : 1.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const float scaled = std::clamp(grp[j] / s_eff, -127.0f, 127.0f);
                const long qv = std::clamp<long>(round_ties_to_even_f32(scaled), -127L, 127L);
                out_data.push_back(static_cast<uint8_t>(static_cast<int8_t>(qv)));
            }
        }
        return true;
    }

    if (q == MONGRELKV_QUANT_INT4_G32) {
        out_data.reserve(total_elems / 2u);
        for (size_t g = 0; g < n_groups; ++g) {
            const float * grp = src + g * 32u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                amax = std::max(amax, std::fabs(grp[j]));
            }
            const float sc_raw = amax > 0.0f ? (amax / 7.0f) : 1.0f;
            uint16_t sb = mongrelkv_f32_to_f16_bits(sc_raw);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV int4_g32 scale overflowed FP16";
                return false;
            }
            if (amax > 0.0f && (sb & 0x7FFFu) == 0u) {
                sb = 0x0001u;
            }
            write_u16_le(out_scales, sb);
            const float sc = mongrelkv_f16_to_f32(sb);
            const float s_eff = sc > 0.0f ? sc : 1.0f;
            for (size_t j = 0; j < 16u; ++j) {
                const float s0 = std::clamp(grp[j * 2u]      / s_eff, -8.0f, 7.0f);
                const float s1 = std::clamp(grp[j * 2u + 1u] / s_eff, -8.0f, 7.0f);
                const long q0 = std::clamp<long>(round_ties_to_even_f32(s0), -8L, 7L);
                const long q1 = std::clamp<long>(round_ties_to_even_f32(s1), -8L, 7L);
                const uint8_t lo = static_cast<uint8_t>(static_cast<int>(q0)) & 0x0Fu;
                const uint8_t hi = static_cast<uint8_t>(static_cast<int>(q1)) & 0x0Fu;
                out_data.push_back(static_cast<uint8_t>(lo | (hi << 4)));
            }
        }
        return true;
    }

    err = "MongrelKV unsupported encode quantization kind";
    return false;
}

// ---------------------------------------------------------------------------
// Hybrid (CHSP / MHSP) shared codec helpers
// ---------------------------------------------------------------------------

bool hybrid_rec_encoded_bytes(size_t n_elems, mongrelkv_hybrid_rec_quant q, size_t & out_bytes) {
    switch (q) {
        case MONGRELKV_REC_FP32:
            return checked_byte_len({static_cast<uint64_t>(n_elems), 4u}, MONGRELKV_MAX_BLOB_BYTES, out_bytes);
        case MONGRELKV_REC_BF16:
            return checked_byte_len({static_cast<uint64_t>(n_elems), 2u}, MONGRELKV_MAX_BLOB_BYTES, out_bytes);
        case MONGRELKV_REC_INT8_G32: {
            const uint64_t n = static_cast<uint64_t>(n_elems);
            const uint64_t n_groups = (n + MONGRELKV_HYBRID_REC_GROUP - 1u) / MONGRELKV_HYBRID_REC_GROUP;
            uint64_t sb = 0;
            if (!checked_mul_u64(n_groups, 2u, sb)) {
                return false;
            }
            if (n > std::numeric_limits<uint64_t>::max() - sb) {
                return false;
            }
            const uint64_t total = sb + n;
            if (total > static_cast<uint64_t>(MONGRELKV_MAX_BLOB_BYTES)) {
                return false;
            }
            out_bytes = static_cast<size_t>(total);
            return true;
        }
        default:
            return false;
    }
}

bool hybrid_kv_head_bytes(mongrelkv_hybrid_kv_type kv_type, uint32_t head_dim, size_t & out_bytes) {
    if (head_dim == 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
        return false;
    }
    if (kv_type == MONGRELKV_HYBRID_KV_F16) {
        return checked_byte_len({static_cast<uint64_t>(head_dim), 2u}, MONGRELKV_MAX_BLOB_BYTES, out_bytes);
    }
    if (kv_type == MONGRELKV_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0) {
            return false;
        }
        return checked_byte_len({static_cast<uint64_t>(head_dim / 32u), 34u}, MONGRELKV_MAX_BLOB_BYTES, out_bytes);
    }
    return false;
}

bool hybrid_kv_tensor_bytes(
        mongrelkv_hybrid_kv_type kv_type,
        uint32_t n_pos,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        size_t & out_bytes) {
    size_t hb = 0;
    if (!hybrid_kv_head_bytes(kv_type, head_dim, hb)) {
        return false;
    }
    return checked_byte_len(
            {static_cast<uint64_t>(n_pos), static_cast<uint64_t>(n_kv_heads), static_cast<uint64_t>(hb)},
            MONGRELKV_MAX_BLOB_BYTES, out_bytes);
}

bool validate_f32_wire_slice(const uint8_t * data, size_t n_elems, const char * what, std::string & err) {
    for (size_t i = 0; i < n_elems; ++i) {
        const float v = read_f32_le(data + i * 4u);
        if (!std::isfinite(v)) {
            err = std::string(what) + " contains non-finite FP32 value";
            return false;
        }
    }
    return true;
}

bool decode_f32_wire_slice(const uint8_t * data, size_t n_elems, std::vector<float> & out, const char * what, std::string & err) {
    out.resize(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        const float v = read_f32_le(data + i * 4u);
        if (!std::isfinite(v)) {
            err = std::string(what) + " contains non-finite FP32 value";
            return false;
        }
        out[i] = v;
    }
    return true;
}

bool encode_f32_wire_slice(const std::vector<float> & src, std::vector<uint8_t> & out, const char * what, std::string & err) {
    for (float v : src) {
        if (!std::isfinite(v)) {
            err = std::string(what) + " contains non-finite FP32 value";
            return false;
        }
        write_f32_le(out, v);
    }
    return true;
}

bool validate_hybrid_kv_wire(
        const uint8_t * data,
        size_t n_elems,
        mongrelkv_hybrid_kv_type kv_type,
        const char * what,
        std::string & err) {
    if (kv_type == MONGRELKV_HYBRID_KV_F16) {
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(data + i * 2u);
            if ((bits & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite FP16 KV value";
                return false;
            }
        }
        return true;
    }
    if (kv_type == MONGRELKV_HYBRID_KV_Q8_0) {
        const size_t n_blocks = n_elems / 32u;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint16_t sb = read_u16_le(data + b * 34u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite Q8_0 FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const auto * q = reinterpret_cast<const int8_t *>(data + b * 34u + 2u);
            for (size_t j = 0; j < 32u; ++j) {
                if (!std::isfinite(static_cast<float>(q[j]) * sc)) {
                    err = std::string(what) + " contains non-finite Q8_0 decoded value";
                    return false;
                }
            }
        }
        return true;
    }
    err = std::string(what) + " unsupported hybrid KV type";
    return false;
}

bool decode_hybrid_kv_to_f32(
        const uint8_t * data,
        size_t n_elems,
        mongrelkv_hybrid_kv_type kv_type,
        std::vector<float> & out,
        const char * what,
        std::string & err) {
    out.resize(n_elems);
    if (kv_type == MONGRELKV_HYBRID_KV_F16) {
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(data + i * 2u);
            if ((bits & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite FP16 KV value";
                return false;
            }
            out[i] = mongrelkv_f16_to_f32(bits);
        }
        return true;
    }
    if (kv_type == MONGRELKV_HYBRID_KV_Q8_0) {
        const size_t n_blocks = n_elems / 32u;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint16_t sb = read_u16_le(data + b * 34u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite Q8_0 FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const auto * q = reinterpret_cast<const int8_t *>(data + b * 34u + 2u);
            float * dst = out.data() + b * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = static_cast<float>(q[j]) * sc;
                if (!std::isfinite(v)) {
                    err = std::string(what) + " contains non-finite Q8_0 decoded value";
                    return false;
                }
                dst[j] = v;
            }
        }
        return true;
    }
    err = std::string(what) + " unsupported hybrid KV type";
    return false;
}

bool encode_hybrid_kv_from_f32(
        const float * src,
        size_t n_elems,
        mongrelkv_hybrid_kv_type kv_type,
        std::vector<uint8_t> & out,
        const char * what,
        std::string & err) {
    for (size_t i = 0; i < n_elems; ++i) {
        if (!std::isfinite(src[i])) {
            err = std::string(what) + " contains non-finite FP32 value";
            return false;
        }
    }
    if (kv_type == MONGRELKV_HYBRID_KV_F16) {
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = mongrelkv_f32_to_f16_bits(src[i]);
            if ((bits & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " FP16 KV overflowed to Inf/NaN";
                return false;
            }
            write_u16_le(out, bits);
        }
        return true;
    }
    if (kv_type == MONGRELKV_HYBRID_KV_Q8_0) {
        if ((n_elems % 32u) != 0) {
            err = std::string(what) + " Q8_0 element count must be divisible by 32";
            return false;
        }
        const size_t n_blocks = n_elems / 32u;
        for (size_t b = 0; b < n_blocks; ++b) {
            const float * grp = src + b * 32u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                amax = std::max(amax, std::fabs(grp[j]));
            }
            uint16_t sb = 0u;
            int8_t codes[32] = {};
            if (amax > 0.0f) {
                sb = mongrelkv_f32_to_f16_bits(amax / 127.0f);
                if ((sb & 0x7C00u) == 0x7C00u) {
                    err = std::string(what) + " Q8_0 FP16 scale overflowed";
                    return false;
                }
                if ((sb & 0x7FFFu) == 0u) {
                    sb = 0x0001u;
                }
                const float sc = mongrelkv_f16_to_f32(sb);
                bool any_nz = false;
                for (size_t j = 0; j < 32u; ++j) {
                    const float scaled = sc > 0.0f ? std::clamp(grp[j] / sc, -127.0f, 127.0f) : 0.0f;
                    const long qv = std::clamp<long>(round_ties_to_even_f32(scaled), -127L, 127L);
                    codes[j] = static_cast<int8_t>(qv);
                    if (qv != 0) {
                        any_nz = true;
                    }
                }
                if (!any_nz) {
                    sb = 0u;
                }
            }
            write_u16_le(out, sb);
            for (size_t j = 0; j < 32u; ++j) {
                out.push_back(static_cast<uint8_t>(codes[j]));
            }
        }
        return true;
    }
    err = std::string(what) + " unsupported hybrid KV type";
    return false;
}

bool parse_hybrid_envelope(
        const uint8_t * data,
        size_t len,
        const uint8_t expected_magic[4],
        mongrelkv_hybrid_envelope & out,
        std::string & err) {
    out = {};
    if (!data || len < MONGRELKV_HYBRID_ENVELOPE_BYTES) {
        err = "hybrid-state page truncated before 152-byte envelope";
        return false;
    }
    if (len > MONGRELKV_MAX_BLOB_BYTES) {
        err = "hybrid-state page exceeds 256 MiB limit";
        return false;
    }
    if (std::memcmp(data, expected_magic, 4) != 0) {
        err = "hybrid-state page magic mismatch";
        return false;
    }
    std::memcpy(out.magic, data, 4);
    out.version       = read_u16_le(data + 4);
    out.flags         = read_u16_le(data + 6);
    out.header_bytes  = read_u32_le(data + 8);
    out.payload_bytes = read_u32_le(data + 12);
    out.n_pos         = read_u32_le(data + 16);
    out.tmax          = read_u32_le(data + 20);
    std::memcpy(out.model_fingerprint.data(),     data + 24,  32);
    std::memcpy(out.tokenizer_fingerprint.data(), data + 56,  32);
    std::memcpy(out.adapter_fingerprint.data(),   data + 88,  32);
    std::memcpy(out.prefix_token_sha256.data(),   data + 120, 32);

    if ((out.flags & MONGRELKV_HYBRID_FLAG_THINKING) != 0u) {
        err = "hybrid-state page enable_thinking flag bit must be 0";
        return false;
    }
    if (out.version == MONGRELKV_VERSION_V1) {
        if (out.flags != 0u) {
            err = "hybrid-state v1 page reserved flag bits must be 0";
            return false;
        }
        out.rec_quant = MONGRELKV_REC_FP32;
    } else if (out.version == MONGRELKV_VERSION_V2) {
        if ((out.flags & ~(MONGRELKV_HYBRID_FLAG_THINKING | MONGRELKV_HYBRID_FLAG_QUANT_MASK)) != 0u) {
            err = "hybrid-state v2 page reserved flag bits must be 0";
            return false;
        }
        const uint16_t qf = out.flags & MONGRELKV_HYBRID_FLAG_QUANT_MASK;
        if (qf == MONGRELKV_HYBRID_FLAG_INT8_G32) {
            out.rec_quant = MONGRELKV_REC_INT8_G32;
        } else if (qf == MONGRELKV_HYBRID_FLAG_BF16) {
            out.rec_quant = MONGRELKV_REC_BF16;
        } else {
            err = "hybrid-state v2 page requires a valid recurrent quantization flag";
            return false;
        }
    } else {
        err = "unsupported hybrid-state page version " + std::to_string(out.version);
        return false;
    }

    if (out.header_bytes < MONGRELKV_HYBRID_ENVELOPE_BYTES) {
        err = "hybrid-state header_bytes smaller than 152-byte envelope";
        return false;
    }
    if (out.n_pos == 0u || out.tmax == 0u || out.n_pos > out.tmax) {
        err = "hybrid-state invalid n_pos / tmax range";
        return false;
    }
    size_t declared_total = 0;
    if (add_overflow(out.header_bytes, out.payload_bytes, declared_total) || declared_total != len) {
        err = "hybrid-state declared size mismatch";
        return false;
    }
    return true;
}

void write_hybrid_envelope(std::vector<uint8_t> & out, const mongrelkv_hybrid_envelope & env) {
    out.insert(out.end(), env.magic, env.magic + 4);
    write_u16_le(out, env.version);
    write_u16_le(out, env.flags);
    write_u32_le(out, env.header_bytes);
    write_u32_le(out, env.payload_bytes);
    write_u32_le(out, env.n_pos);
    write_u32_le(out, env.tmax);
    out.insert(out.end(), env.model_fingerprint.begin(),     env.model_fingerprint.end());
    out.insert(out.end(), env.tokenizer_fingerprint.begin(), env.tokenizer_fingerprint.end());
    out.insert(out.end(), env.adapter_fingerprint.begin(),   env.adapter_fingerprint.end());
    out.insert(out.end(), env.prefix_token_sha256.begin(),   env.prefix_token_sha256.end());
}

bool hybrid_rec_wire_version_flags(mongrelkv_hybrid_rec_quant q, uint16_t & ver, uint16_t & flags) {
    switch (q) {
        case MONGRELKV_REC_FP32:
            ver   = MONGRELKV_VERSION_V1;
            flags = 0u;
            return true;
        case MONGRELKV_REC_INT8_G32:
            ver   = MONGRELKV_VERSION_V2;
            flags = MONGRELKV_HYBRID_FLAG_INT8_G32;
            return true;
        case MONGRELKV_REC_BF16:
            ver   = MONGRELKV_VERSION_V2;
            flags = MONGRELKV_HYBRID_FLAG_BF16;
            return true;
        default:
            return false;
    }
}

bool validate_chsp_metadata(
        const std::string & pc,
        const std::string & lp,
        uint32_t n_mamba,
        uint32_t n_attn,
        std::string & err) {
    for (unsigned char c : pc) {
        if (c < 0x20u || c > 0x7Eu) {
            err = "CHSP position_contract contains non-printable ASCII or NUL byte";
            return false;
        }
    }
    if (!lp.empty()) {
        uint32_t cnt_m = 0, cnt_a = 0;
        for (char c : lp) {
            if (c == 'M') {
                ++cnt_m;
            } else if (c == 'A' || c == '*') {
                ++cnt_a;
            } else if (c == 'E' || c == '-') {
                // MoE / MLP layer marker
            } else {
                err = "CHSP layer_pattern contains invalid layer marker";
                return false;
            }
        }
        if (cnt_m != n_mamba || cnt_a != n_attn) {
            err = "CHSP layer_pattern counts do not match header n_mamba/n_attn";
            return false;
        }
    }
    return true;
}

bool chsp_header_geometry(
        const mongrelkv_chsp_header & h,
        uint32_t n_pos,
        size_t & out_conv_el,
        size_t & out_ssm_el,
        size_t & out_attn_bytes,
        size_t & out_attn_f32_pair_bytes,
        std::string & err) {
    if (h.last_hidden_valid != 1u) {
        err = "CHSP last_hidden_valid must be 1";
        return false;
    }
    if (h.hidden == 0u || h.head_dim == 0u || h.n_kv_heads == 0u || h.ssm_conv_kernel == 0u) {
        err = "CHSP invalid zero geometry dimension";
        return false;
    }
    if (h.n_mamba > 65536u || h.n_attn > 65536u) {
        err = "CHSP layer count exceeds limit";
        return false;
    }
    if (h.rope_dim != 0u && ((h.rope_dim % 2u) != 0u || h.rope_dim > h.head_dim)) {
        err = "CHSP invalid rope_dim";
        return false;
    }
    if (h.n_mamba > 0u) {
        uint64_t exp_inner = 0;
        if (h.ssm_n_heads == 0u || h.ssm_head_dim == 0u || h.ssm_state_size == 0u ||
            !checked_mul_u64(h.ssm_n_heads, h.ssm_head_dim, exp_inner) ||
            exp_inner != static_cast<uint64_t>(h.ssm_inner_size)) {
            err = "CHSP ssm_inner_size does not match ssm_n_heads * ssm_head_dim";
            return false;
        }
    }
    if (h.kv_type != MONGRELKV_HYBRID_KV_F16 && h.kv_type != MONGRELKV_HYBRID_KV_Q8_0) {
        err = "CHSP unsupported kv_type (only F16 and Q8_0 are allowed)";
        return false;
    }
    if (!hybrid_kv_tensor_bytes(h.kv_type, n_pos, h.n_kv_heads, h.head_dim, out_attn_bytes)) {
        err = "CHSP attention KV tensor size invalid or overflow";
        return false;
    }
    if (!checked_byte_len({2u, n_pos, h.n_kv_heads, h.head_dim, 4u}, MONGRELKV_MAX_DECODED_BYTES, out_attn_f32_pair_bytes)) {
        err = "CHSP expanded attention KV size exceeds decoded ceiling";
        return false;
    }
    uint64_t groups = 0, conv_dim = 0;
    if (!checked_mul_u64(h.ssm_n_groups, h.ssm_state_size, groups) ||
        !checked_mul_u64(groups, 2u, groups) ||
        groups > std::numeric_limits<uint64_t>::max() - h.ssm_inner_size) {
        err = "CHSP conv_dim overflow";
        return false;
    }
    conv_dim = static_cast<uint64_t>(h.ssm_inner_size) + groups;
    if (!checked_byte_len({static_cast<uint64_t>(h.ssm_conv_kernel - 1u), conv_dim}, MONGRELKV_MAX_BLOB_BYTES, out_conv_el)) {
        err = "CHSP conv element count overflow";
        return false;
    }
    if (!checked_byte_len({h.ssm_n_heads, h.ssm_head_dim, h.ssm_state_size}, MONGRELKV_MAX_BLOB_BYTES, out_ssm_el)) {
        err = "CHSP ssm element count overflow";
        return false;
    }
    return true;
}

bool mhsp_header_geometry(
        const mongrelkv_mhsp_header & h,
        uint32_t n_pos,
        size_t & out_kv_bytes,
        size_t & out_kv_f32_pair_bytes,
        size_t & out_ring_el,
        size_t & out_conv_el,
        size_t & out_state_el,
        size_t & out_ple_el,
        size_t & out_nextn_el,
        std::string & err) {
    if (h.enable_thinking != 0u) {
        err = "MHSP enable_thinking must be 0";
        return false;
    }
    if (h.reserved != 0u) {
        err = "MHSP header reserved byte must be 0";
        return false;
    }
    if (h.has_mtp > 1u) {
        err = "MHSP has_mtp must be 0 or 1";
        return false;
    }
    if (static_cast<uint64_t>(h.n_qsa) + static_cast<uint64_t>(h.n_gdn) != static_cast<uint64_t>(h.n_layers)) {
        err = "MHSP header n_qsa + n_gdn must equal n_layers";
        return false;
    }
    if (h.n_layers > (h.has_mtp != 0u ? 65535u : 65536u)) {
        err = "MHSP header n_layers exceeds u16 layer table capacity";
        return false;
    }
    if (h.n_layers > 0u && h.ple_index >= h.n_layers) {
        err = "MHSP header ple_index out of range";
        return false;
    }
    if (h.ple_ngram > 64u) {
        err = "MHSP header ple_ngram exceeds 64";
        return false;
    }
    if (h.hidden == 0u || h.head_dim == 0u || h.n_kv_heads == 0u || h.vocab == 0u ||
        h.gdn_dconv == 0u || h.ple_conv_k == 0u) {
        err = "MHSP invalid zero geometry dimension";
        return false;
    }
    if (h.kv_type != MONGRELKV_HYBRID_KV_F16 && h.kv_type != MONGRELKV_HYBRID_KV_Q8_0) {
        err = "MHSP unsupported kv_type (only F16 and Q8_0 are allowed)";
        return false;
    }
    if (!hybrid_kv_tensor_bytes(h.kv_type, n_pos, h.n_kv_heads, h.head_dim, out_kv_bytes)) {
        err = "MHSP QSA KV tensor size invalid or overflow";
        return false;
    }
    if (!checked_byte_len({2u, n_pos, h.n_kv_heads, h.head_dim, 4u}, MONGRELKV_MAX_DECODED_BYTES, out_kv_f32_pair_bytes)) {
        err = "MHSP expanded QSA KV size exceeds decoded ceiling";
        return false;
    }
    if (!checked_byte_len({MONGRELKV_MHSP_INDEXER_RING_ENTRIES, h.idx_hd}, MONGRELKV_MAX_BLOB_BYTES, out_ring_el)) {
        err = "MHSP indexer ring size overflow";
        return false;
    }
    uint64_t keys_c = 0, vals_c = 0;
    if (!checked_mul_u64(h.gdn_nk, h.gdn_dk, keys_c) ||
        !checked_mul_u64(keys_c, 2u, keys_c) ||
        !checked_mul_u64(h.gdn_nv, h.gdn_dv, vals_c) ||
        vals_c > std::numeric_limits<uint64_t>::max() - keys_c) {
        err = "MHSP gdn_c overflow";
        return false;
    }
    const uint64_t gdn_c = keys_c + vals_c;
    if (!checked_byte_len({static_cast<uint64_t>(h.gdn_dconv - 1u), gdn_c}, MONGRELKV_MAX_BLOB_BYTES, out_conv_el)) {
        err = "MHSP GDN conv element count overflow";
        return false;
    }
    if (!checked_byte_len({h.gdn_nv, h.gdn_dk, h.gdn_dv}, MONGRELKV_MAX_BLOB_BYTES, out_state_el)) {
        err = "MHSP GDN state element count overflow";
        return false;
    }
    if (!checked_byte_len({static_cast<uint64_t>(h.ple_conv_k - 1u), h.ple_ngram, h.hc, h.hidden}, MONGRELKV_MAX_BLOB_BYTES, out_ple_el)) {
        err = "MHSP PLE conv element count overflow";
        return false;
    }
    if (!checked_byte_len({h.hc, h.hidden}, MONGRELKV_MAX_BLOB_BYTES, out_nextn_el)) {
        err = "MHSP last_h_nextn element count overflow";
        return false;
    }
    return true;
}

bool validate_chsp_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const mongrelkv_chsp_parsed & parsed,
        std::vector<uint16_t> & out_attn_layers,
        std::vector<uint16_t> & out_recr_layers,
        std::string & err) {
    out_attn_layers.clear();
    out_recr_layers.clear();
    if (!model) {
        err = "model not loaded";
        return false;
    }
    if (mem && (!llama_memory_supports_hybrid_state(mem) || llama_memory_has_idx_cache(mem))) {
        err = "loaded memory backend does not accept CHSP (Cascade 3) hybrid state";
        return false;
    }
    if (llama_model_has_ple(model)) {
        err = "CHSP pages are incompatible with PLE-enabled models";
        return false;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    if (n_layer <= 0) {
        err = "invalid model layer count";
        return false;
    }
    mongrelkv_get_model_layers(model, out_attn_layers, out_recr_layers);
    if (out_attn_layers.empty() || out_recr_layers.empty()) {
        err = "loaded model is not a hybrid attention+recurrent model for CHSP";
        return false;
    }
    const auto & h = parsed.header;
    if (h.n_attn != out_attn_layers.size() || h.n_mamba != out_recr_layers.size()) {
        err = "CHSP layer counts (mamba=" + std::to_string(h.n_mamba) + ", attn=" + std::to_string(h.n_attn) +
              ") mismatch loaded model (recr=" + std::to_string(out_recr_layers.size()) +
              ", attn=" + std::to_string(out_attn_layers.size()) + ")";
        return false;
    }
    if (!h.layer_pattern.empty()) {
        if (h.layer_pattern.size() != static_cast<size_t>(n_layer)) {
            err = "CHSP layer_pattern length does not match loaded model n_layer";
            return false;
        }
        for (int32_t il = 0; il < n_layer; ++il) {
            const char c = h.layer_pattern[static_cast<size_t>(il)];
            const bool is_r = llama_model_is_recurrent_layer(model, il);
            const bool is_a = llama_model_has_kv_layer(model, il);
            if (c == 'M' && !is_r) {
                err = "CHSP layer_pattern expects Mamba layer at " + std::to_string(il);
                return false;
            }
            if ((c == '*' || c == 'A') && !is_a) {
                err = "CHSP layer_pattern expects attention layer at " + std::to_string(il);
                return false;
            }
            if ((c == 'E' || c == '-') && (is_r || is_a)) {
                err = "CHSP layer_pattern expects non-memory layer at " + std::to_string(il);
                return false;
            }
        }
    }
    if (static_cast<uint32_t>(llama_model_n_embd(model)) != h.hidden) {
        err = "CHSP hidden size mismatches loaded model";
        return false;
    }
    const uint32_t model_r = llama_model_n_embd_r(model);
    const uint32_t model_s = llama_model_n_embd_s(model);
    if (parsed.mamba_layers[0].conv_elems != model_r || parsed.mamba_layers[0].ssm_elems != model_s) {
        err = "CHSP Mamba recurrent state dimensions mismatch loaded model";
        return false;
    }
    if (llama_model_ssm_d_conv(model) != h.ssm_conv_kernel ||
        llama_model_ssm_d_inner(model) != h.ssm_inner_size ||
        llama_model_ssm_d_state(model) != h.ssm_state_size ||
        llama_model_ssm_dt_rank(model) != h.ssm_n_heads ||
        llama_model_ssm_n_group(model) != h.ssm_n_groups) {
        err = "CHSP SSM hyperparameters mismatch loaded model";
        return false;
    }
    for (uint16_t il : out_attn_layers) {
        if (llama_model_is_swa_layer(model, il)) {
            err = "CHSP attention layer " + std::to_string(il) + " cannot be SWA";
            return false;
        }
        if (llama_model_n_head_kv_layer(model, il) != h.n_kv_heads ||
            llama_model_n_embd_head_k_layer(model, il) != h.head_dim) {
            err = "CHSP attention KV geometry mismatches loaded model at layer " + std::to_string(il);
            return false;
        }
        if (llama_model_n_rot_layer(model, il) != h.rope_dim) {
            err = "CHSP rope_dim mismatches loaded model at layer " + std::to_string(il);
            return false;
        }
    }
    return true;
}

bool validate_mhsp_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const mongrelkv_mhsp_parsed & parsed,
        int32_t & out_ple_layer,
        std::string & err) {
    out_ple_layer = -1;
    if (!model) {
        err = "model not loaded";
        return false;
    }
    if (mem && !llama_memory_supports_hybrid_state(mem)) {
        err = "loaded memory backend does not accept MHSP (Qwen4) hybrid state";
        return false;
    }
    const auto & h = parsed.header;
    if (h.has_mtp != 0u) {
        err = "MHSP pages with has_mtp != 0 are rejected fail-closed";
        return false;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    if (n_layer <= 0 || h.n_layers != static_cast<uint32_t>(n_layer)) {
        err = "MHSP n_layers mismatches loaded model";
        return false;
    }
    if (static_cast<uint32_t>(llama_model_n_embd(model)) != h.hidden) {
        err = "MHSP hidden size mismatches loaded model";
        return false;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (vocab && static_cast<uint32_t>(llama_vocab_n_tokens(vocab)) != h.vocab) {
        err = "MHSP vocab size mismatches loaded model";
        return false;
    }

    std::vector<uint16_t> model_attn, model_recr;
    mongrelkv_get_model_layers(model, model_attn, model_recr);
    if (model_attn.empty() || model_recr.empty()) {
        err = "loaded model is not a hybrid QSA+GDN model for MHSP";
        return false;
    }
    if (h.n_qsa != model_attn.size() || h.n_gdn != model_recr.size()) {
        err = "MHSP n_qsa/n_gdn counts mismatch loaded model";
        return false;
    }

    const uint32_t model_r      = llama_model_n_embd_r(model);
    const uint32_t model_s      = llama_model_n_embd_s(model);
    const uint32_t model_idx_hd = llama_model_indexer_head_size(model);
    const uint32_t model_kpool  = llama_model_indexer_kpool(model);
    const bool     has_idx      = mem ? llama_memory_has_idx_cache(mem) : (model_idx_hd > 0u);
    const bool     has_ple      = llama_model_has_ple(model);

    if (llama_model_ssm_d_conv(model) != h.gdn_dconv ||
        llama_model_ssm_d_state(model) != h.gdn_dk ||
        llama_model_ssm_dt_rank(model) != h.gdn_nv ||
        llama_model_ssm_n_group(model) != h.gdn_nk) {
        err = "MHSP GDN hyperparameters mismatch loaded model";
        return false;
    }
    if (h.gdn_nk == 0u || h.gdn_nv == 0u || (h.gdn_nv % h.gdn_nk) != 0u) {
        err = "MHSP GDN head counts invalid for V-head permutation";
        return false;
    }
    if (static_cast<uint64_t>(h.gdn_nv) * static_cast<uint64_t>(h.gdn_dv) != static_cast<uint64_t>(llama_model_ssm_d_inner(model))) {
        err = "MHSP gdn_nv * gdn_dv mismatches loaded model ssm_d_inner";
        return false;
    }
    if (has_idx && (model_idx_hd != h.idx_hd || model_kpool != h.idx_kpool)) {
        err = "MHSP QSA indexer geometry mismatches loaded model";
        return false;
    }
    if (has_ple) {
        if (llama_model_hc_mult(model) != h.hc ||
            llama_model_ple_ngram_size(model) != h.ple_ngram ||
            llama_model_ple_conv_kernel(model) != h.ple_conv_k ||
            llama_model_ple_conv_state_size(model) != parsed.ple_conv_elems) {
            err = "MHSP PLE geometry mismatches loaded model";
            return false;
        }
        for (int32_t il = 0; il < n_layer; ++il) {
            if (llama_model_is_ple_layer(model, il)) {
                if (out_ple_layer >= 0) {
                    err = "loaded model declares multiple PLE layers";
                    return false;
                }
                out_ple_layer = il;
            }
        }
        if (out_ple_layer < 0 || !llama_model_is_recurrent_layer(model, out_ple_layer) ||
            static_cast<uint32_t>(out_ple_layer) != h.ple_index) {
            err = "MHSP ple_index mismatches loaded model PLE layer";
            return false;
        }
    }

    uint32_t seen_qsa = 0, seen_gdn = 0;
    for (const auto & lv : parsed.layers) {
        const int32_t il = static_cast<int32_t>(lv.row.layer_id);
        if (lv.row.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
            if (!llama_model_has_kv_layer(model, il) || llama_model_is_swa_layer(model, il)) {
                err = "MHSP QSA layer " + std::to_string(il) + " is not a full attention layer in loaded model";
                return false;
            }
            if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_KV) == 0u) {
                err = "MHSP QSA layer " + std::to_string(il) + " missing KV payload";
                return false;
            }
            if (has_idx) {
                if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) == 0u) {
                    err = "MHSP QSA layer " + std::to_string(il) + " missing required indexer payload";
                    return false;
                }
                if (lv.row.pool_stride != model_kpool) {
                    err = "MHSP QSA layer " + std::to_string(il) + " pool_stride mismatches model indexer_kpool";
                    return false;
                }
            }
            if (llama_model_n_head_kv_layer(model, il) != h.n_kv_heads ||
                llama_model_n_embd_head_k_layer(model, il) != h.head_dim) {
                err = "MHSP QSA layer " + std::to_string(il) + " KV geometry mismatches loaded model";
                return false;
            }
            ++seen_qsa;
        } else if (lv.row.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            if (!llama_model_is_recurrent_layer(model, il)) {
                err = "MHSP GDN layer " + std::to_string(il) + " is not a recurrent layer in loaded model";
                return false;
            }
            if ((lv.row.presence & (MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN)) !=
                (MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN)) {
                err = "MHSP GDN layer " + std::to_string(il) + " missing conv or state payload";
                return false;
            }
            if (lv.gdn_conv_elems != model_r || lv.gdn_state_elems != model_s) {
                err = "MHSP GDN layer " + std::to_string(il) + " recurrent state dims mismatch loaded model";
                return false;
            }
            ++seen_gdn;
        } else {
            err = "MHSP unsupported layer_type in model validation";
            return false;
        }
    }
    if (seen_qsa != model_attn.size() || seen_gdn != model_recr.size()) {
        err = "MHSP layer coverage incomplete for loaded model";
        return false;
    }
    return true;
}

} // namespace

const char * mongrelkv_format_name(mongrelkv_page_format fmt) {
    switch (fmt) {
        case MONGRELKV_FORMAT_MKKV: return "mkkv";
        case MONGRELKV_FORMAT_CHSP: return "chsp";
        case MONGRELKV_FORMAT_MHSP: return "mhsp";
        default:                    return "unknown";
    }
}

bool mongrelkv_detect_format(const uint8_t * data, size_t len, mongrelkv_page_format & out) {
    if (!data || len < 4u) {
        return false;
    }
    if (std::memcmp(data, MONGRELKV_MAGIC, 4) == 0) {
        out = MONGRELKV_FORMAT_MKKV;
        return true;
    }
    if (std::memcmp(data, MONGRELKV_CHSP_MAGIC, 4) == 0) {
        out = MONGRELKV_FORMAT_CHSP;
        return true;
    }
    if (std::memcmp(data, MONGRELKV_MHSP_MAGIC, 4) == 0) {
        out = MONGRELKV_FORMAT_MHSP;
        return true;
    }
    return false;
}

bool mongrelkv_is_global_layer(uint16_t layer_id) {
    return layer_id == 5 || layer_id == 11 || layer_id == 17 ||
           layer_id == 23 || layer_id == 29 || layer_id == 35 || layer_id == 41;
}

bool mongrelkv_is_global_layer(const struct llama_model * model, int32_t layer_id) {
    if (!model || layer_id < 0 || layer_id >= llama_model_n_layer(model)) {
        return false;
    }
    return llama_model_has_kv_layer(model, layer_id) && !llama_model_is_swa_layer(model, layer_id);
}

void mongrelkv_get_model_layers(
        const struct llama_model * model,
        std::vector<uint16_t> & out_attn_layers,
        std::vector<uint16_t> & out_recr_layers) {
    out_attn_layers.clear();
    out_recr_layers.clear();
    if (!model) {
        return;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    for (int32_t il = 0; il < n_layer; ++il) {
        if (llama_model_has_kv_layer(model, il)) {
            out_attn_layers.push_back(static_cast<uint16_t>(il));
        }
        if (llama_model_is_recurrent_layer(model, il)) {
            out_recr_layers.push_back(static_cast<uint16_t>(il));
        }
    }
}

std::string mongrelkv_model_format_name(const struct llama_model * model, llama_memory_t mem) {
    if (!model) {
        return "";
    }
    std::vector<uint16_t> attn_layers, recr_layers;
    mongrelkv_get_model_layers(model, attn_layers, recr_layers);
    if (recr_layers.empty()) {
        return "mkkv";
    }
    const bool is_qwen4_like =
            llama_model_has_ple(model) ||
            llama_model_indexer_head_size(model) > 0u ||
            (mem && llama_memory_has_idx_cache(mem));
    return is_qwen4_like ? "mhsp" : "chsp";
}

bool mongrelkv_scope_has_local(uint8_t scope_id) {
    const uint16_t * ids = nullptr;
    size_t n = 0;
    if (!scope_layers(scope_id, ids, n)) {
        return true;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!mongrelkv_is_global_layer(ids[i])) {
            return true;
        }
    }
    return false;
}

bool mongrelkv_validate_handle(const std::string & handle) {
    return validate_bounded_id(handle, MONGRELKV_MAX_HANDLE_LEN);
}

bool mongrelkv_validate_tenant(const std::string & tenant) {
    return validate_bounded_id(tenant, MONGRELKV_MAX_TENANT_LEN);
}

float mongrelkv_bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t mongrelkv_f32_to_bf16_bits(float val) {
    uint32_t u = 0;
    std::memcpy(&u, &val, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0) {
            return static_cast<uint16_t>((u >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

float mongrelkv_f16_to_f32(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    uint32_t exp  = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t mongrelkv_f32_to_f16_bits(float val) {
    uint32_t u = 0;
    std::memcpy(&u, &val, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;

    if (((u >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x00800000u;
        const uint32_t shift     = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky    = mant & (round_bit - 1u);
        uint32_t half_m = mant >> shift;
        if ((mant & round_bit) && (sticky || (half_m & 1u))) {
            ++half_m;
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(half_m));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky    = mant & 0x00000FFFu;
    uint32_t half_m = mant >> 13;
    if ((mant & round_bit) && (sticky || (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x0400u) {
            half_m = 0;
            ++exp;
            if (exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(half_m));
}

bool mongrelkv_quantize_group32_inplace(
        float * data,
        size_t total_elems,
        uint32_t head_dim,
        int bits,
        std::string & err) {
    if (!data && total_elems > 0) {
        err = "null pointer in mongrelkv_quantize_group32_inplace";
        return false;
    }
    if ((bits != 4 && bits != 8) || head_dim == 0 || (head_dim % 32u) != 0 || (total_elems % 32u) != 0) {
        err = "unaligned KV or unsupported precision for group32 quantization";
        return false;
    }
    const long qmax = (1L << (bits - 1)) - 1L;
    const size_t n_groups = total_elems / 32u;
    for (size_t g = 0; g < n_groups; ++g) {
        float * grp = data + g * 32u;
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            if (!std::isfinite(grp[j])) {
                err = "non-finite value in group32 quantization";
                return false;
            }
            amax = std::max(amax, std::fabs(grp[j]));
        }
        const float scale = std::max(amax, 1e-8f) / static_cast<float>(qmax);
        const float qmax_f = static_cast<float>(qmax);
        for (size_t j = 0; j < 32u; ++j) {
            const float scaled = std::clamp(grp[j] / scale, -qmax_f, qmax_f);
            const long q = std::clamp<long>(round_ties_to_even_f32(scaled), -qmax, qmax);
            grp[j] = static_cast<float>(q) * scale;
        }
    }
    return true;
}

bool mongrelkv_encode_recurrent_state(
        const float * src,
        size_t n_elems,
        mongrelkv_hybrid_rec_quant quant,
        std::vector<uint8_t> & out,
        std::string & err) {
    if (!src && n_elems > 0) {
        err = "null pointer in recurrent state encode";
        return false;
    }
    for (size_t i = 0; i < n_elems; ++i) {
        if (!std::isfinite(src[i])) {
            err = "recurrent state encode input contains non-finite float";
            return false;
        }
    }
    if (quant == MONGRELKV_REC_FP32) {
        for (size_t i = 0; i < n_elems; ++i) {
            write_f32_le(out, src[i]);
        }
        return true;
    }
    if (quant == MONGRELKV_REC_BF16) {
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = mongrelkv_f32_to_bf16_bits(src[i]);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "recurrent state BF16 encode overflowed to Inf/NaN";
                return false;
            }
            write_u16_le(out, bits);
        }
        return true;
    }
    if (quant == MONGRELKV_REC_INT8_G32) {
        size_t cursor = 0;
        while (cursor < n_elems) {
            const size_t glen = std::min(MONGRELKV_HYBRID_REC_GROUP, n_elems - cursor);
            const float * grp = src + cursor;
            float amax = 0.0f;
            for (size_t j = 0; j < glen; ++j) {
                amax = std::max(amax, std::fabs(grp[j]));
            }
            uint16_t sb = 0u;
            int8_t codes[MONGRELKV_HYBRID_REC_GROUP] = {};
            if (amax > 0.0f) {
                sb = mongrelkv_f32_to_f16_bits(amax / 127.0f);
                if ((sb & 0x7C00u) == 0x7C00u) {
                    err = "recurrent state int8_g32 FP16 scale overflowed";
                    return false;
                }
                if ((sb & 0x7FFFu) == 0u) {
                    sb = 0x0001u; // clamp to min positive FP16 subnormal (2^-24)
                }
                const float sc = mongrelkv_f16_to_f32(sb);
                bool any_nz = false;
                for (size_t j = 0; j < glen; ++j) {
                    const float scaled = sc > 0.0f ? std::clamp(grp[j] / sc, -127.0f, 127.0f) : 0.0f;
                    const long qv = std::clamp<long>(round_ties_to_even_f32(scaled), -127L, 127L);
                    codes[j] = static_cast<int8_t>(qv);
                    if (qv != 0) {
                        any_nz = true;
                    }
                }
                if (!any_nz) {
                    sb = 0u;
                }
            }
            write_u16_le(out, sb);
            for (size_t j = 0; j < glen; ++j) {
                out.push_back(static_cast<uint8_t>(codes[j]));
            }
            cursor += glen;
        }
        return true;
    }
    err = "unsupported recurrent quantization kind";
    return false;
}

bool mongrelkv_decode_recurrent_state(
        const uint8_t * data,
        size_t len,
        size_t n_elems,
        mongrelkv_hybrid_rec_quant quant,
        std::vector<float> & out,
        std::string & err) {
    size_t exp_bytes = 0;
    if (!hybrid_rec_encoded_bytes(n_elems, quant, exp_bytes) || exp_bytes != len) {
        err = "recurrent state byte length mismatch";
        return false;
    }
    out.resize(n_elems);
    if (quant == MONGRELKV_REC_FP32) {
        return decode_f32_wire_slice(data, n_elems, out, "recurrent FP32 state", err);
    }
    if (quant == MONGRELKV_REC_BF16) {
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(data + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "recurrent state contains non-finite BF16 value";
                return false;
            }
            out[i] = mongrelkv_bf16_to_f32(bits);
        }
        return true;
    }
    if (quant == MONGRELKV_REC_INT8_G32) {
        size_t bpos = 0;
        size_t epos = 0;
        while (epos < n_elems) {
            const size_t glen = std::min(MONGRELKV_HYBRID_REC_GROUP, n_elems - epos);
            const uint16_t sb = read_u16_le(data + bpos);
            bpos += 2u;
            if ((sb & 0x8000u) != 0u) {
                err = "recurrent int8_g32 contains negative FP16 scale";
                return false;
            }
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "recurrent int8_g32 contains non-finite FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            if (!std::isfinite(sc)) {
                err = "recurrent int8_g32 scale non-finite";
                return false;
            }
            for (size_t j = 0; j < glen; ++j) {
                const int8_t q = static_cast<int8_t>(data[bpos + j]);
                if (q == -128) {
                    err = "recurrent int8_g32 contains non-canonical -128 code";
                    return false;
                }
                if (sb == 0u && q != 0) {
                    err = "recurrent int8_g32 has zero scale with non-zero code";
                    return false;
                }
                const float v = static_cast<float>(q) * sc;
                if (!std::isfinite(v)) {
                    err = "recurrent int8_g32 decoded non-finite float";
                    return false;
                }
                out[epos + j] = v;
            }
            bpos += glen;
            epos += glen;
        }
        return true;
    }
    err = "unsupported recurrent quantization kind";
    return false;
}

bool mongrelkv_gdn_permute_v_heads(
        const float * src,
        float * dst,
        uint32_t gdn_nk,
        uint32_t gdn_nv,
        uint32_t gdn_dk,
        uint32_t gdn_dv,
        bool hf_to_gguf,
        std::string & err) {
    if (!src || !dst || gdn_nk == 0u || gdn_nv == 0u || gdn_dk == 0u || gdn_dv == 0u || (gdn_nv % gdn_nk) != 0u) {
        err = "invalid GDN head geometry for V-head permutation";
        return false;
    }
    const uint32_t ratio = gdn_nv / gdn_nk;
    const size_t head_elems = static_cast<size_t>(gdn_dv) * static_cast<size_t>(gdn_dk);
    if (ratio == 1u) {
        if (src != dst) {
            std::memcpy(dst, src, static_cast<size_t>(gdn_nv) * head_elems * sizeof(float));
        }
        return true;
    }
    for (uint32_t qh = 0; qh < gdn_nk; ++qh) {
        for (uint32_t v = 0; v < ratio; ++v) {
            const size_t hf_idx   = static_cast<size_t>(qh) * ratio + v;
            const size_t gguf_idx = static_cast<size_t>(v) * gdn_nk + qh;
            const size_t src_idx  = hf_to_gguf ? hf_idx : gguf_idx;
            const size_t dst_idx  = hf_to_gguf ? gguf_idx : hf_idx;
            std::memcpy(dst + dst_idx * head_elems, src + src_idx * head_elems, head_elems * sizeof(float));
        }
    }
    return true;
}

bool mongrelkv_gdn_permute_conv_v_channels(
        const float * src,
        float * dst,
        uint32_t gdn_dconv,
        uint32_t gdn_nk,
        uint32_t gdn_nv,
        uint32_t gdn_dk,
        uint32_t gdn_dv,
        bool hf_to_gguf,
        std::string & err) {
    if (!src || !dst || gdn_dconv == 0u || gdn_nk == 0u || gdn_nv == 0u ||
        gdn_dk == 0u || gdn_dv == 0u || (gdn_nv % gdn_nk) != 0u) {
        err = "invalid GDN conv geometry for V-channel permutation";
        return false;
    }
    const size_t n_taps = static_cast<size_t>(gdn_dconv - 1u);
    if (n_taps == 0u) {
        return true;
    }
    uint64_t qk_u64 = 0, v_u64 = 0;
    if (!checked_mul_u64(gdn_nk, gdn_dk, qk_u64) ||
        !checked_mul_u64(qk_u64, 2u, qk_u64) ||
        !checked_mul_u64(gdn_nv, gdn_dv, v_u64) ||
        v_u64 > std::numeric_limits<uint64_t>::max() - qk_u64) {
        err = "GDN conv channel dimension overflow";
        return false;
    }
    const size_t qk_dim   = static_cast<size_t>(qk_u64);
    const size_t v_dim    = static_cast<size_t>(v_u64);
    const size_t conv_dim = qk_dim + v_dim;
    const uint32_t ratio  = gdn_nv / gdn_nk;

    if (ratio == 1u) {
        if (src != dst) {
            std::memcpy(dst, src, n_taps * conv_dim * sizeof(float));
        }
        return true;
    }

    std::vector<float> v_scratch;
    if (src == dst) {
        v_scratch.resize(v_dim);
    }
    for (size_t tap = 0; tap < n_taps; ++tap) {
        const float * s_row = src + tap * conv_dim;
        float *       d_row = dst + tap * conv_dim;
        if (s_row != d_row) {
            std::memcpy(d_row, s_row, qk_dim * sizeof(float));
        }
        const float * s_v = s_row + qk_dim;
        if (src == dst) {
            std::memcpy(v_scratch.data(), s_v, v_dim * sizeof(float));
            s_v = v_scratch.data();
        }
        float * d_v = d_row + qk_dim;
        for (uint32_t qh = 0; qh < gdn_nk; ++qh) {
            for (uint32_t v = 0; v < ratio; ++v) {
                const size_t hf_idx   = static_cast<size_t>(qh) * ratio + v;
                const size_t gguf_idx = static_cast<size_t>(v) * gdn_nk + qh;
                const size_t src_idx  = hf_to_gguf ? hf_idx : gguf_idx;
                const size_t dst_idx  = hf_to_gguf ? gguf_idx : hf_idx;
                std::memcpy(d_v + dst_idx * gdn_dv, s_v + src_idx * gdn_dv, static_cast<size_t>(gdn_dv) * sizeof(float));
            }
        }
    }
    return true;
}

bool mongrelkv_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_parsed & out,
        std::string & err) {
    out = {};
    if (!data) {
        err = "MongrelKV buffer is null";
        return false;
    }
    if (len > MONGRELKV_MAX_BLOB_BYTES) {
        err = "MongrelKV blob exceeds 256 MiB limit";
        return false;
    }
    if (len < MONGRELKV_HEADER_BYTES) {
        err = "MongrelKV blob truncated before 20-byte header";
        return false;
    }
    if (std::memcmp(data, MONGRELKV_MAGIC, 4) != 0) {
        err = "MongrelKV magic mismatch (expected 'MKKV')";
        return false;
    }

    const uint16_t version    = read_u16_le(data + 4);
    const uint8_t  scope_id   = data[6];
    const uint8_t  quant_byte = data[7];
    const uint16_t group_size = read_u16_le(data + 8);
    const uint16_t n_kv_heads = read_u16_le(data + 10);
    const uint32_t n_tokens   = read_u32_le(data + 12);
    const uint16_t n_layers   = read_u16_le(data + 16);
    const uint16_t flags      = read_u16_le(data + 18);

    if (flags != 0) {
        err = "MongrelKV unsupported non-zero flags";
        return false;
    }
    if (n_tokens == 0) {
        err = "MongrelKV n_tokens must be >= 1";
        return false;
    }
    if (n_kv_heads == 0) {
        err = "MongrelKV n_kv_heads must be >= 1";
        return false;
    }

    const uint16_t * exp_ids = nullptr;
    size_t exp_n_layers = 0;
    if (!scope_layers(scope_id, exp_ids, exp_n_layers)) {
        err = "MongrelKV unknown scope_id " + std::to_string(scope_id);
        return false;
    }
    if (static_cast<size_t>(n_layers) != exp_n_layers || exp_n_layers > MONGRELKV_MAX_LAYERS) {
        err = "MongrelKV n_layers (" + std::to_string(n_layers) + ") does not match scope " + std::to_string(scope_id);
        return false;
    }

    bool is_v2 = false;
    mongrelkv_quant page_quant = MONGRELKV_QUANT_BF16;
    if (version == MONGRELKV_VERSION_V1) {
        if (!quant_from_v1(quant_byte, page_quant)) {
            err = "MongrelKV v1 unknown quant_id " + std::to_string(quant_byte);
            return false;
        }
        if (group_size != quant_group_size(page_quant)) {
            err = "MongrelKV v1 group_size mismatch";
            return false;
        }
    } else if (version == MONGRELKV_VERSION_V2) {
        is_v2 = true;
        if (quant_byte != MONGRELKV_QUANT_MIXED_V2) {
            err = "MongrelKV v2 header quant_id must be 0xFF";
            return false;
        }
        if (group_size != 0) {
            err = "MongrelKV v2 header group_size must be 0";
            return false;
        }
    } else {
        err = "MongrelKV unsupported version " + std::to_string(version);
        return false;
    }

    out.layers.resize(exp_n_layers);
    size_t pos = MONGRELKV_HEADER_BYTES;
    const size_t desc_sz = is_v2 ? MONGRELKV_V2_DESC_BYTES : MONGRELKV_V1_DESC_BYTES;
    size_t expanded_fp32_bytes = 0;

    for (size_t i = 0; i < exp_n_layers; ++i) {
        size_t desc_end = 0;
        if (add_overflow(pos, desc_sz, desc_end) || desc_end > len) {
            err = "MongrelKV truncated layer descriptor at index " + std::to_string(i);
            return false;
        }
        const uint8_t * d = data + pos;
        const uint16_t layer_id = read_u16_le(d);
        const uint16_t head_dim = read_u16_le(d + 2);
        if (layer_id != exp_ids[i]) {
            err = "MongrelKV layer[" + std::to_string(i) + "] id mismatch";
            return false;
        }
        const bool exp_global = mongrelkv_is_global_layer(layer_id);
        if (head_dim == 0 || (head_dim % 2u) != 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " invalid head_dim";
            return false;
        }

        mongrelkv_quant lq = page_quant;
        uint8_t lgs = 0;
        size_t k_len = 0, v_len = 0, ks_len = 0, vs_len = 0;

        if (!is_v2) {
            if (d[4] > 1u || (d[4] == 1u) != exp_global) {
                err = "MongrelKV v1 layer " + std::to_string(layer_id) + " invalid is_global flag";
                return false;
            }
            if (d[5] != 0u) {
                err = "MongrelKV v1 layer " + std::to_string(layer_id) + " non-zero reserved byte";
                return false;
            }
            lgs    = quant_group_size(lq);
            k_len  = read_u32_le(d + 6);
            v_len  = read_u32_le(d + 10);
            ks_len = read_u32_le(d + 14);
            vs_len = read_u32_le(d + 18);
        } else {
            if (!quant_from_v2(d[4], lq)) {
                err = "MongrelKV v2 layer " + std::to_string(layer_id) + " invalid layer_quant_id";
                return false;
            }
            lgs = d[5];
            if (lgs != quant_group_size(lq)) {
                err = "MongrelKV v2 layer " + std::to_string(layer_id) + " layer_group_size mismatch";
                return false;
            }
            if (d[6] != 0u || d[7] != 0u) {
                err = "MongrelKV v2 layer " + std::to_string(layer_id) + " non-zero reserved bytes";
                return false;
            }
            k_len  = read_u32_le(d + 8);
            v_len  = read_u32_le(d + 12);
            ks_len = read_u32_le(d + 16);
            vs_len = read_u32_le(d + 20);
        }

        size_t exp_data_len = 0, exp_scales_len = 0;
        if (!expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim, exp_data_len, exp_scales_len)) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " dimension overflow";
            return false;
        }
        if (k_len != exp_data_len || v_len != exp_data_len || ks_len != exp_scales_len || vs_len != exp_scales_len) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " byte length mismatch";
            return false;
        }

        // Decompression-bomb guard: total expanded FP32 K+V bytes must fit in MONGRELKV_MAX_DECODED_BYTES (256 MiB).
        size_t layer_fp32_bytes = 0;
        if (!checked_byte_len({n_tokens, n_kv_heads, head_dim, 2u * sizeof(float)},
                              MONGRELKV_MAX_DECODED_BYTES, layer_fp32_bytes) ||
            add_overflow(expanded_fp32_bytes, layer_fp32_bytes, expanded_fp32_bytes) ||
            expanded_fp32_bytes > MONGRELKV_MAX_DECODED_BYTES) {
            err = "MongrelKV expanded FP32 K+V size exceeds 256 MiB decoded memory budget";
            return false;
        }

        pos = desc_end;
        size_t p_end = 0;

        if (add_overflow(pos, k_len, p_end) || p_end > len) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " truncated k_data";
            return false;
        }
        const uint8_t * k_ptr = data + pos;
        pos = p_end;

        if (add_overflow(pos, v_len, p_end) || p_end > len) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " truncated v_data";
            return false;
        }
        const uint8_t * v_ptr = data + pos;
        pos = p_end;

        if (add_overflow(pos, ks_len, p_end) || p_end > len) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " truncated k_scales";
            return false;
        }
        const uint8_t * ks_ptr = data + pos;
        pos = p_end;

        if (add_overflow(pos, vs_len, p_end) || p_end > len) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " truncated v_scales";
            return false;
        }
        const uint8_t * vs_ptr = data + pos;
        pos = p_end;

        auto & lv = out.layers[i];
        lv.layer_id     = layer_id;
        lv.head_dim     = head_dim;
        lv.is_global    = exp_global;
        lv.quant        = lq;
        lv.group_size   = lgs;
        lv.k_data       = k_ptr;
        lv.k_len        = k_len;
        lv.v_data       = v_ptr;
        lv.v_len        = v_len;
        lv.k_scales_f16 = ks_ptr;
        lv.k_scales_len = ks_len;
        lv.v_scales_f16 = vs_ptr;
        lv.v_scales_len = vs_len;
    }

    if (pos != len) {
        err = "MongrelKV blob has " + std::to_string(len - pos) + " trailing byte(s)";
        return false;
    }

    out.version     = version;
    out.is_mixed_v2 = is_v2;
    out.scope_id    = scope_id;
    out.page_quant  = page_quant;
    out.group_size  = group_size;
    out.n_kv_heads  = n_kv_heads;
    out.n_tokens    = n_tokens;
    out.n_layers    = n_layers;
    return true;
}

bool mongrelkv_dequant_layer(
        const mongrelkv_layer_view & lv,
        uint32_t n_tokens,
        uint16_t n_kv_heads,
        std::vector<float> & k_out,
        std::vector<float> & v_out,
        std::string & err) {
    size_t th = 0, elems = 0;
    if (mul_overflow(n_tokens, n_kv_heads, th) || mul_overflow(th, lv.head_dim, elems)) {
        err = "MongrelKV element count overflow";
        return false;
    }
    if (!dequant_tensor_to_f32(lv.k_data, lv.k_scales_f16, lv.quant, elems, lv.layer_id, k_out, err)) {
        return false;
    }
    if (!dequant_tensor_to_f32(lv.v_data, lv.v_scales_f16, lv.quant, elems, lv.layer_id, v_out, err)) {
        return false;
    }
    return true;
}

bool mongrelkv_validate_numeric(
        const mongrelkv_parsed & parsed,
        std::string & err) {
    for (const auto & lv : parsed.layers) {
        size_t th = 0, elems = 0;
        if (mul_overflow(parsed.n_tokens, parsed.n_kv_heads, th) || mul_overflow(th, lv.head_dim, elems)) {
            err = "MongrelKV element count overflow";
            return false;
        }
        if (lv.quant == MONGRELKV_QUANT_BF16) {
            for (size_t i = 0; i < elems; ++i) {
                if ((read_u16_le(lv.k_data + i * 2u) & 0x7F80u) == 0x7F80u ||
                    (read_u16_le(lv.v_data + i * 2u) & 0x7F80u) == 0x7F80u) {
                    err = "MongrelKV layer " + std::to_string(lv.layer_id) + " contains non-finite BF16 value";
                    return false;
                }
            }
        } else if (lv.quant == MONGRELKV_QUANT_INT8_G32) {
            const size_t n_groups = elems / 32u;
            const auto validate_i8_tensor = [&](const uint8_t * qdata, const uint8_t * scales) -> bool {
                for (size_t g = 0; g < n_groups; ++g) {
                    const uint16_t sb = read_u16_le(scales + g * 2u);
                    if ((sb & 0x7C00u) == 0x7C00u) {
                        err = "MongrelKV layer " + std::to_string(lv.layer_id) + " contains non-finite FP16 scale";
                        return false;
                    }
                    if ((sb & 0x8000u) != 0u) {
                        err = "MongrelKV layer " + std::to_string(lv.layer_id) + " contains negative FP16 scale";
                        return false;
                    }
                    const auto * grp = reinterpret_cast<const int8_t *>(qdata + g * 32u);
                    for (size_t j = 0; j < 32u; ++j) {
                        if (grp[j] == std::numeric_limits<int8_t>::min()) {
                            err = "MongrelKV layer " + std::to_string(lv.layer_id) + " contains non-canonical int8 code -128";
                            return false;
                        }
                        if (sb == 0u && grp[j] != 0) {
                            err = "MongrelKV layer " + std::to_string(lv.layer_id) + " has zero FP16 scale with non-zero int8 code";
                            return false;
                        }
                    }
                }
                return true;
            };
            if (!validate_i8_tensor(lv.k_data, lv.k_scales_f16) ||
                !validate_i8_tensor(lv.v_data, lv.v_scales_f16)) {
                return false;
            }
        } else {
            const size_t n_groups = elems / 32u;
            for (size_t g = 0; g < n_groups; ++g) {
                if ((read_u16_le(lv.k_scales_f16 + g * 2u) & 0x7C00u) == 0x7C00u ||
                    (read_u16_le(lv.v_scales_f16 + g * 2u) & 0x7C00u) == 0x7C00u) {
                    err = "MongrelKV layer " + std::to_string(lv.layer_id) + " contains non-finite FP16 scale";
                    return false;
                }
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CHSP v1 / v2 (Cascade 3) parse / validate / encode
// ---------------------------------------------------------------------------

bool mongrelkv_chsp_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_chsp_parsed & out,
        std::string & err) {
    out = {};
    if (!parse_hybrid_envelope(data, len, MONGRELKV_CHSP_MAGIC, out.envelope, err)) {
        return false;
    }
    const size_t fh_len = static_cast<size_t>(out.envelope.header_bytes) - MONGRELKV_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MONGRELKV_CHSP_FIXED_HEADER_BYTES) {
        err = "CHSP family header truncated";
        return false;
    }
    const uint8_t * fh = data + MONGRELKV_HYBRID_ENVELOPE_BYTES;
    auto & h = out.header;
    h.hidden          = read_u32_le(fh + 0);
    h.n_mamba         = read_u32_le(fh + 4);
    h.n_attn          = read_u32_le(fh + 8);
    h.n_heads         = read_u32_le(fh + 12);
    h.n_kv_heads      = read_u32_le(fh + 16);
    h.head_dim        = read_u32_le(fh + 20);
    h.rope_dim        = read_u32_le(fh + 24);
    h.ssm_conv_kernel = read_u32_le(fh + 28);
    h.ssm_inner_size  = read_u32_le(fh + 32);
    h.ssm_n_groups    = read_u32_le(fh + 36);
    h.ssm_state_size  = read_u32_le(fh + 40);
    h.ssm_n_heads     = read_u32_le(fh + 44);
    h.ssm_head_dim    = read_u32_le(fh + 48);
    const uint8_t kv_u8 = fh[52];
    if (kv_u8 != MONGRELKV_HYBRID_KV_F16 && kv_u8 != MONGRELKV_HYBRID_KV_Q8_0) {
        err = "CHSP unsupported kv_type " + std::to_string(kv_u8);
        return false;
    }
    h.kv_type           = static_cast<mongrelkv_hybrid_kv_type>(kv_u8);
    h.last_hidden_valid = fh[53];
    const uint16_t pc_len = read_u16_le(fh + 54);
    const uint16_t lp_len = read_u16_le(fh + 56);
    if (MONGRELKV_CHSP_FIXED_HEADER_BYTES + pc_len + lp_len != fh_len) {
        err = "CHSP family header length mismatch";
        return false;
    }
    h.position_contract.assign(reinterpret_cast<const char *>(fh + 58), pc_len);
    h.layer_pattern.assign(reinterpret_cast<const char *>(fh + 58 + pc_len), lp_len);
    if (!validate_chsp_metadata(h.position_contract, h.layer_pattern, h.n_mamba, h.n_attn, err)) {
        return false;
    }

    size_t conv_el = 0, ssm_el = 0, attn_bytes = 0, attn_f32_pair = 0;
    if (!chsp_header_geometry(h, out.envelope.n_pos, conv_el, ssm_el, attn_bytes, attn_f32_pair, err)) {
        return false;
    }

    size_t conv_bytes = 0, ssm_bytes = 0, mamba_layer_b = 0;
    size_t total_mamba = 0, total_attn = 0, last_hidden_b = 0, exp_payload = 0;
    if (!checked_byte_len({conv_el, 4u}, MONGRELKV_MAX_BLOB_BYTES, conv_bytes) ||
        !hybrid_rec_encoded_bytes(ssm_el, out.envelope.rec_quant, ssm_bytes) ||
        add_overflow(conv_bytes, ssm_bytes, mamba_layer_b) ||
        !checked_byte_len({h.n_mamba, mamba_layer_b}, MONGRELKV_MAX_BLOB_BYTES, total_mamba) ||
        !checked_byte_len({h.n_attn, 2u, attn_bytes}, MONGRELKV_MAX_BLOB_BYTES, total_attn) ||
        !checked_byte_len({h.hidden, 4u}, MONGRELKV_MAX_BLOB_BYTES, last_hidden_b) ||
        add_overflow(total_mamba, total_attn, exp_payload) ||
        add_overflow(exp_payload, last_hidden_b, exp_payload)) {
        err = "CHSP payload byte size overflow";
        return false;
    }
    if (exp_payload != static_cast<size_t>(out.envelope.payload_bytes)) {
        err = "CHSP payload size mismatch";
        return false;
    }

    // Decompression-bomb guard: expanded FP32 working size must fit in MONGRELKV_MAX_DECODED_BYTES.
    size_t exp_mamba_layer = 0, exp_total_mamba = 0, exp_total_attn = 0, exp_total = 0;
    if (!checked_byte_len({conv_el + ssm_el, 4u}, MONGRELKV_MAX_DECODED_BYTES, exp_mamba_layer) ||
        !checked_byte_len({h.n_mamba, exp_mamba_layer}, MONGRELKV_MAX_DECODED_BYTES, exp_total_mamba) ||
        !checked_byte_len({h.n_attn, attn_f32_pair}, MONGRELKV_MAX_DECODED_BYTES, exp_total_attn) ||
        add_overflow(out.envelope.header_bytes, exp_total_mamba, exp_total) ||
        add_overflow(exp_total, exp_total_attn, exp_total) ||
        add_overflow(exp_total, last_hidden_b, exp_total) ||
        exp_total > MONGRELKV_MAX_DECODED_BYTES) {
        err = "CHSP expanded FP32 size exceeds decoded memory budget";
        return false;
    }
    out.expanded_bytes = exp_total;

    const uint8_t * payload = data + out.envelope.header_bytes;
    size_t pos = 0;
    out.mamba_layers.resize(h.n_mamba);
    for (uint32_t i = 0; i < h.n_mamba; ++i) {
        auto & ml = out.mamba_layers[i];
        ml.conv_bytes = payload + pos;
        ml.conv_len   = conv_bytes;
        ml.conv_elems = conv_el;
        pos += conv_bytes;
        ml.ssm_bytes  = payload + pos;
        ml.ssm_len    = ssm_bytes;
        ml.ssm_elems  = ssm_el;
        pos += ssm_bytes;
    }
    out.attn_layers.resize(h.n_attn);
    for (uint32_t i = 0; i < h.n_attn; ++i) {
        auto & al = out.attn_layers[i];
        al.k_bytes = payload + pos;
        pos += attn_bytes;
        al.v_bytes = payload + pos;
        pos += attn_bytes;
        al.kv_len  = attn_bytes;
    }
    out.last_hidden_bytes = payload + pos;
    out.last_hidden_elems = h.hidden;
    pos += last_hidden_b;
    if (pos != static_cast<size_t>(out.envelope.payload_bytes)) {
        err = "CHSP trailing payload bytes";
        return false;
    }
    return true;
}

bool mongrelkv_chsp_validate_numeric(const mongrelkv_chsp_parsed & parsed, std::string & err) {
    std::vector<float> tmp;
    for (const auto & ml : parsed.mamba_layers) {
        if (!validate_f32_wire_slice(ml.conv_bytes, ml.conv_elems, "CHSP conv_state", err)) {
            return false;
        }
        if (!mongrelkv_decode_recurrent_state(ml.ssm_bytes, ml.ssm_len, ml.ssm_elems, parsed.envelope.rec_quant, tmp, err)) {
            return false;
        }
    }
    const size_t attn_elems =
            static_cast<size_t>(parsed.envelope.n_pos) *
            static_cast<size_t>(parsed.header.n_kv_heads) *
            static_cast<size_t>(parsed.header.head_dim);
    for (const auto & al : parsed.attn_layers) {
        if (!validate_hybrid_kv_wire(al.k_bytes, attn_elems, parsed.header.kv_type, "CHSP attn K", err) ||
            !validate_hybrid_kv_wire(al.v_bytes, attn_elems, parsed.header.kv_type, "CHSP attn V", err)) {
            return false;
        }
    }
    if (!validate_f32_wire_slice(parsed.last_hidden_bytes, parsed.last_hidden_elems, "CHSP last_hidden", err)) {
        return false;
    }
    return true;
}

bool mongrelkv_chsp_encode(
        const mongrelkv_chsp_encode_input & inp,
        std::vector<uint8_t> & out_blob,
        std::string & err) {
    out_blob.clear();
    uint16_t ver = 0, flags = 0;
    if (!hybrid_rec_wire_version_flags(inp.rec_quant, ver, flags)) {
        err = "CHSP invalid recurrent quantization kind";
        return false;
    }
    if (inp.envelope.n_pos == 0u || inp.envelope.tmax == 0u || inp.envelope.n_pos > inp.envelope.tmax) {
        err = "CHSP invalid n_pos / tmax";
        return false;
    }
    if (inp.header.position_contract.size() > std::numeric_limits<uint16_t>::max() ||
        inp.header.layer_pattern.size() > std::numeric_limits<uint16_t>::max()) {
        err = "CHSP metadata string exceeds u16 length";
        return false;
    }
    if (!validate_chsp_metadata(inp.header.position_contract, inp.header.layer_pattern, inp.header.n_mamba, inp.header.n_attn, err)) {
        return false;
    }
    size_t conv_el = 0, ssm_el = 0, attn_bytes = 0, attn_f32_pair = 0;
    if (!chsp_header_geometry(inp.header, inp.envelope.n_pos, conv_el, ssm_el, attn_bytes, attn_f32_pair, err)) {
        return false;
    }
    if (inp.mamba_conv_f32.size() != inp.header.n_mamba ||
        inp.mamba_ssm_f32.size()  != inp.header.n_mamba ||
        inp.attn_k_f32.size()     != inp.header.n_attn  ||
        inp.attn_v_f32.size()     != inp.header.n_attn  ||
        inp.last_hidden_f32.size() != inp.header.hidden) {
        err = "CHSP encode input vector counts mismatch header";
        return false;
    }

    // Enforce unified 256 MiB expanded FP32 ceiling upfront before encoding payload.
    const size_t fh_len = MONGRELKV_CHSP_FIXED_HEADER_BYTES +
                          inp.header.position_contract.size() +
                          inp.header.layer_pattern.size();
    size_t hdr_bytes_est = 0, last_hidden_b = 0;
    size_t exp_mamba_layer = 0, exp_total_mamba = 0, exp_total_attn = 0, exp_total = 0;
    if (add_overflow(MONGRELKV_HYBRID_ENVELOPE_BYTES, fh_len, hdr_bytes_est) ||
        !checked_byte_len({inp.header.hidden, 4u}, MONGRELKV_MAX_DECODED_BYTES, last_hidden_b) ||
        !checked_byte_len({conv_el + ssm_el, 4u}, MONGRELKV_MAX_DECODED_BYTES, exp_mamba_layer) ||
        !checked_byte_len({inp.header.n_mamba, exp_mamba_layer}, MONGRELKV_MAX_DECODED_BYTES, exp_total_mamba) ||
        !checked_byte_len({inp.header.n_attn, attn_f32_pair}, MONGRELKV_MAX_DECODED_BYTES, exp_total_attn) ||
        add_overflow(hdr_bytes_est, exp_total_mamba, exp_total) ||
        add_overflow(exp_total, exp_total_attn, exp_total) ||
        add_overflow(exp_total, last_hidden_b, exp_total) ||
        exp_total > MONGRELKV_MAX_DECODED_BYTES) {
        err = "CHSP expanded FP32 size exceeds decoded memory budget";
        return false;
    }

    std::vector<uint8_t> fh;
    const auto & h = inp.header;
    write_u32_le(fh, h.hidden);
    write_u32_le(fh, h.n_mamba);
    write_u32_le(fh, h.n_attn);
    write_u32_le(fh, h.n_heads);
    write_u32_le(fh, h.n_kv_heads);
    write_u32_le(fh, h.head_dim);
    write_u32_le(fh, h.rope_dim);
    write_u32_le(fh, h.ssm_conv_kernel);
    write_u32_le(fh, h.ssm_inner_size);
    write_u32_le(fh, h.ssm_n_groups);
    write_u32_le(fh, h.ssm_state_size);
    write_u32_le(fh, h.ssm_n_heads);
    write_u32_le(fh, h.ssm_head_dim);
    fh.push_back(static_cast<uint8_t>(h.kv_type));
    fh.push_back(h.last_hidden_valid);
    write_u16_le(fh, static_cast<uint16_t>(h.position_contract.size()));
    write_u16_le(fh, static_cast<uint16_t>(h.layer_pattern.size()));
    fh.insert(fh.end(), h.position_contract.begin(), h.position_contract.end());
    fh.insert(fh.end(), h.layer_pattern.begin(), h.layer_pattern.end());

    std::vector<uint8_t> payload;
    for (uint32_t i = 0; i < h.n_mamba; ++i) {
        if (inp.mamba_conv_f32[i].size() != conv_el || inp.mamba_ssm_f32[i].size() != ssm_el) {
            err = "CHSP encode mamba layer element count mismatch";
            return false;
        }
        if (!encode_f32_wire_slice(inp.mamba_conv_f32[i], payload, "CHSP conv_state", err) ||
            !mongrelkv_encode_recurrent_state(inp.mamba_ssm_f32[i].data(), ssm_el, inp.rec_quant, payload, err)) {
            return false;
        }
    }
    const size_t attn_elems =
            static_cast<size_t>(inp.envelope.n_pos) *
            static_cast<size_t>(h.n_kv_heads) *
            static_cast<size_t>(h.head_dim);
    for (uint32_t i = 0; i < h.n_attn; ++i) {
        if (inp.attn_k_f32[i].size() != attn_elems || inp.attn_v_f32[i].size() != attn_elems) {
            err = "CHSP encode attention KV element count mismatch";
            return false;
        }
        if (!encode_hybrid_kv_from_f32(inp.attn_k_f32[i].data(), attn_elems, h.kv_type, payload, "CHSP attn K", err) ||
            !encode_hybrid_kv_from_f32(inp.attn_v_f32[i].data(), attn_elems, h.kv_type, payload, "CHSP attn V", err)) {
            return false;
        }
    }
    if (!encode_f32_wire_slice(inp.last_hidden_f32, payload, "CHSP last_hidden", err)) {
        return false;
    }

    size_t header_bytes = 0, total = 0;
    if (add_overflow(MONGRELKV_HYBRID_ENVELOPE_BYTES, fh.size(), header_bytes) ||
        add_overflow(header_bytes, payload.size(), total) ||
        total > MONGRELKV_MAX_BLOB_BYTES) {
        err = "CHSP encoded page exceeds 256 MiB limit";
        return false;
    }

    mongrelkv_hybrid_envelope env = inp.envelope;
    std::memcpy(env.magic, MONGRELKV_CHSP_MAGIC, 4);
    env.version       = ver;
    env.flags         = flags;
    env.header_bytes  = static_cast<uint32_t>(header_bytes);
    env.payload_bytes = static_cast<uint32_t>(payload.size());
    env.rec_quant     = inp.rec_quant;

    out_blob.reserve(total);
    write_hybrid_envelope(out_blob, env);
    out_blob.insert(out_blob.end(), fh.begin(), fh.end());
    out_blob.insert(out_blob.end(), payload.begin(), payload.end());
    return true;
}

// ---------------------------------------------------------------------------
// MHSP v1 / v2 (Qwen4) parse / validate / encode
// ---------------------------------------------------------------------------

bool mongrelkv_mhsp_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_mhsp_parsed & out,
        std::string & err) {
    out = {};
    if (!parse_hybrid_envelope(data, len, MONGRELKV_MHSP_MAGIC, out.envelope, err)) {
        return false;
    }
    const size_t fh_len = static_cast<size_t>(out.envelope.header_bytes) - MONGRELKV_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MONGRELKV_MHSP_FIXED_HEADER_BYTES) {
        err = "MHSP family header must be exactly 76 bytes";
        return false;
    }
    const uint8_t * fh = data + MONGRELKV_HYBRID_ENVELOPE_BYTES;
    auto & h = out.header;
    h.hidden          = read_u32_le(fh + 0);
    h.n_layers        = read_u32_le(fh + 4);
    h.n_qsa           = read_u32_le(fh + 8);
    h.n_gdn           = read_u32_le(fh + 12);
    h.n_kv_heads      = read_u32_le(fh + 16);
    h.head_dim        = read_u32_le(fh + 20);
    h.idx_hd          = read_u32_le(fh + 24);
    h.idx_kpool       = read_u32_le(fh + 28);
    h.ple_index       = read_u32_le(fh + 32);
    h.hc              = read_u32_le(fh + 36);
    h.gdn_nk          = read_u32_le(fh + 40);
    h.gdn_nv          = read_u32_le(fh + 44);
    h.gdn_dk          = read_u32_le(fh + 48);
    h.gdn_dv          = read_u32_le(fh + 52);
    h.gdn_dconv       = read_u32_le(fh + 56);
    h.ple_conv_k      = read_u32_le(fh + 60);
    h.ple_ngram       = read_u32_le(fh + 64);
    h.vocab           = read_u32_le(fh + 68);
    const uint8_t kv_u8 = fh[72];
    if (kv_u8 != MONGRELKV_HYBRID_KV_F16 && kv_u8 != MONGRELKV_HYBRID_KV_Q8_0) {
        err = "MHSP unsupported kv_type " + std::to_string(kv_u8);
        return false;
    }
    h.kv_type         = static_cast<mongrelkv_hybrid_kv_type>(kv_u8);
    h.has_mtp         = fh[73];
    h.enable_thinking = fh[74];
    h.reserved        = fh[75];

    size_t kv_bytes = 0, kv_f32_pair = 0, ring_el = 0, conv_el = 0, state_el = 0, ple_el = 0, nextn_el = 0;
    if (!mhsp_header_geometry(h, out.envelope.n_pos, kv_bytes, kv_f32_pair, ring_el, conv_el, state_el, ple_el, nextn_el, err)) {
        return false;
    }

    const uint64_t exp_rows_u64 = static_cast<uint64_t>(h.n_layers) + static_cast<uint64_t>(h.has_mtp);
    const size_t payload_len = static_cast<size_t>(out.envelope.payload_bytes);
    if (exp_rows_u64 > payload_len / MONGRELKV_MHSP_LAYER_ROW_BYTES) {
        err = "MHSP layer row table exceeds payload size";
        return false;
    }
    const size_t exp_rows = static_cast<size_t>(exp_rows_u64);
    const uint8_t * payload = data + out.envelope.header_bytes;
    size_t pos = 0;

    out.layers.resize(exp_rows);
    uint32_t qsa_rows = 0, gdn_rows = 0, mtp_rows = 0;
    std::set<uint16_t> seen_ids;
    for (size_t i = 0; i < exp_rows; ++i) {
        auto & r = out.layers[i].row;
        r.layer_id    = read_u16_le(payload + pos + 0);
        r.layer_type  = payload[pos + 2];
        r.presence    = payload[pos + 3];
        r.pool_stride = read_u32_le(payload + pos + 4);
        r.n_pool      = read_u32_le(payload + pos + 8);
        r.reserved    = read_u32_le(payload + pos + 12);
        pos += MONGRELKV_MHSP_LAYER_ROW_BYTES;

        if (r.reserved != 0u) {
            err = "MHSP layer row reserved field must be 0";
            return false;
        }
        if ((r.presence & ~0x0Fu) != 0u) {
            err = "MHSP layer row unknown presence bits";
            return false;
        }
        if (r.pool_stride == 0u || r.n_pool != out.envelope.n_pos / r.pool_stride) {
            err = "MHSP layer row invalid pool_stride or n_pool";
            return false;
        }
        if ((r.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) != 0u) {
            if (r.pool_stride > 64u || r.pool_stride != h.idx_kpool) {
                err = "MHSP indexer layer pool_stride must be in 1..64 and equal header.idx_kpool";
                return false;
            }
        }
        if (r.layer_type == MONGRELKV_MHSP_LAYER_QSA || r.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            if (r.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
                ++qsa_rows;
                if ((r.presence & ~(MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER)) != 0u) {
                    err = "MHSP QSA layer has disallowed presence bits";
                    return false;
                }
            } else {
                ++gdn_rows;
                if ((r.presence & ~(MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN)) != 0u) {
                    err = "MHSP GDN layer has disallowed presence bits";
                    return false;
                }
            }
            if (static_cast<uint32_t>(r.layer_id) >= h.n_layers) {
                err = "MHSP layer_id out of range";
                return false;
            }
            if (!seen_ids.insert(r.layer_id).second) {
                err = "MHSP duplicate layer_id in table";
                return false;
            }
        } else if (r.layer_type == MONGRELKV_MHSP_LAYER_MTP) {
            ++mtp_rows;
            if ((r.presence & ~MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
                err = "MHSP MTP layer has disallowed presence bits";
                return false;
            }
            if (static_cast<uint32_t>(r.layer_id) != h.n_layers) {
                err = "MHSP MTP layer_id must equal n_layers";
                return false;
            }
        } else {
            err = "MHSP unknown layer_type " + std::to_string(r.layer_type);
            return false;
        }
    }
    if (qsa_rows != h.n_qsa || gdn_rows != h.n_gdn || mtp_rows != static_cast<uint32_t>(h.has_mtp)) {
        err = "MHSP layer row counts mismatch header";
        return false;
    }

    size_t conv_bytes = 0, state_wire_bytes = 0, state_f32_bytes = 0, ring_bytes = 0;
    size_t ple_bytes = 0, tok_bytes = 0, nextn_bytes = 0;
    if (!checked_byte_len({conv_el, 4u}, MONGRELKV_MAX_BLOB_BYTES, conv_bytes) ||
        !hybrid_rec_encoded_bytes(state_el, out.envelope.rec_quant, state_wire_bytes) ||
        !checked_byte_len({state_el, 4u}, MONGRELKV_MAX_DECODED_BYTES, state_f32_bytes) ||
        !checked_byte_len({ring_el, 4u}, MONGRELKV_MAX_BLOB_BYTES, ring_bytes) ||
        !checked_byte_len({ple_el, 4u}, MONGRELKV_MAX_BLOB_BYTES, ple_bytes) ||
        !checked_byte_len({out.envelope.n_pos, 4u}, MONGRELKV_MAX_BLOB_BYTES, tok_bytes) ||
        !checked_byte_len({nextn_el, 4u}, MONGRELKV_MAX_BLOB_BYTES, nextn_bytes)) {
        err = "MHSP payload section size overflow";
        return false;
    }

    // Section 1: KV tensors
    size_t n_kv_rows = 0, n_gdn_state_rows = 0;
    for (auto & lv : out.layers) {
        if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
            size_t end_k = 0, end_v = 0;
            if (add_overflow(pos, kv_bytes, end_k) || add_overflow(end_k, kv_bytes, end_v) || end_v > payload_len) {
                err = "MHSP truncated KV section";
                return false;
            }
            lv.k_bytes = payload + pos;
            lv.v_bytes = payload + end_k;
            lv.kv_len  = kv_bytes;
            pos = end_v;
            ++n_kv_rows;
        }
    }
    // Section 2: Indexer (ring + pooled)
    for (auto & lv : out.layers) {
        if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t pooled_el = 0, pooled_bytes = 0, end_r = 0, end_p = 0;
            if (!checked_byte_len({lv.row.n_pool, h.idx_hd}, MONGRELKV_MAX_BLOB_BYTES, pooled_el) ||
                !checked_byte_len({pooled_el, 4u}, MONGRELKV_MAX_BLOB_BYTES, pooled_bytes) ||
                add_overflow(pos, ring_bytes, end_r) ||
                add_overflow(end_r, pooled_bytes, end_p) ||
                end_p > payload_len) {
                err = "MHSP truncated indexer section";
                return false;
            }
            lv.idx_ring_bytes   = payload + pos;
            lv.idx_ring_elems   = ring_el;
            lv.idx_pooled_bytes = payload + end_r;
            lv.idx_pooled_elems = pooled_el;
            pos = end_p;
        }
    }
    // Section 3: GDN (conv + recurrent state)
    for (auto & lv : out.layers) {
        if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_CONV) != 0u) {
            size_t end_c = 0;
            if (add_overflow(pos, conv_bytes, end_c) || end_c > payload_len) {
                err = "MHSP truncated GDN conv section";
                return false;
            }
            lv.gdn_conv_bytes = payload + pos;
            lv.gdn_conv_elems = conv_el;
            pos = end_c;
        }
        if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_GDN) != 0u) {
            size_t end_s = 0;
            if (add_overflow(pos, state_wire_bytes, end_s) || end_s > payload_len) {
                err = "MHSP truncated GDN state section";
                return false;
            }
            lv.gdn_state_bytes = payload + pos;
            lv.gdn_state_len   = state_wire_bytes;
            lv.gdn_state_elems = state_el;
            pos = end_s;
            ++n_gdn_state_rows;
        }
    }
    // Section 4: ple_conv, tok_hist, last_h_nextn
    size_t end_ple = 0, end_tok = 0, end_nextn = 0;
    if (add_overflow(pos, ple_bytes, end_ple) ||
        add_overflow(end_ple, tok_bytes, end_tok) ||
        add_overflow(end_tok, nextn_bytes, end_nextn) ||
        end_nextn != payload_len) {
        err = "MHSP truncated or trailing tail sections";
        return false;
    }
    out.ple_conv_bytes     = payload + pos;
    out.ple_conv_elems     = ple_el;
    out.tok_hist_bytes     = payload + end_ple;
    out.tok_hist_len       = out.envelope.n_pos;
    out.last_h_nextn_bytes = payload + end_tok;
    out.last_h_nextn_elems = nextn_el;

    // Validate tok_hist range and normative prefix_token_sha256 == SHA256(le32(tok_hist))
    for (uint32_t i = 0; i < out.envelope.n_pos; ++i) {
        const int32_t tok = read_i32_le(out.tok_hist_bytes + static_cast<size_t>(i) * 4u);
        if (tok < 0 || static_cast<uint64_t>(tok) >= static_cast<uint64_t>(h.vocab)) {
            err = "MHSP tok_hist token out of vocabulary range";
            return false;
        }
    }
    const auto tok_sha = hash_sha256(out.tok_hist_bytes, tok_bytes);
    if (tok_sha != out.envelope.prefix_token_sha256) {
        err = "MHSP prefix_token_sha256 does not match SHA256(tok_hist)";
        return false;
    }

    // Decompression-bomb guard: expanded FP32 size must fit in MONGRELKV_MAX_DECODED_BYTES
    size_t exp_total = len;
    if (n_gdn_state_rows > 0u && state_f32_bytes > state_wire_bytes) {
        size_t extra = 0;
        if (mul_overflow(state_f32_bytes - state_wire_bytes, n_gdn_state_rows, extra) ||
            add_overflow(exp_total, extra, exp_total)) {
            err = "MHSP expanded GDN size overflow";
            return false;
        }
    }
    if (n_kv_rows > 0u && kv_f32_pair > 2u * kv_bytes) {
        size_t extra = 0;
        if (mul_overflow(kv_f32_pair - 2u * kv_bytes, n_kv_rows, extra) ||
            add_overflow(exp_total, extra, exp_total)) {
            err = "MHSP expanded KV size overflow";
            return false;
        }
    }
    if (exp_total > MONGRELKV_MAX_DECODED_BYTES) {
        err = "MHSP expanded FP32 size exceeds decoded memory budget";
        return false;
    }
    out.expanded_bytes = exp_total;
    return true;
}

bool mongrelkv_mhsp_validate_numeric(const mongrelkv_mhsp_parsed & parsed, std::string & err) {
    const size_t kv_elems =
            static_cast<size_t>(parsed.envelope.n_pos) *
            static_cast<size_t>(parsed.header.n_kv_heads) *
            static_cast<size_t>(parsed.header.head_dim);
    std::vector<float> tmp;
    for (const auto & lv : parsed.layers) {
        if (lv.k_bytes) {
            if (!validate_hybrid_kv_wire(lv.k_bytes, kv_elems, parsed.header.kv_type, "MHSP QSA K", err) ||
                !validate_hybrid_kv_wire(lv.v_bytes, kv_elems, parsed.header.kv_type, "MHSP QSA V", err)) {
                return false;
            }
        }
        if (lv.idx_ring_bytes) {
            if (!validate_f32_wire_slice(lv.idx_ring_bytes, lv.idx_ring_elems, "MHSP indexer ring", err) ||
                !validate_f32_wire_slice(lv.idx_pooled_bytes, lv.idx_pooled_elems, "MHSP indexer pooled", err)) {
                return false;
            }
        }
        if (lv.gdn_conv_bytes) {
            if (!validate_f32_wire_slice(lv.gdn_conv_bytes, lv.gdn_conv_elems, "MHSP GDN conv", err)) {
                return false;
            }
        }
        if (lv.gdn_state_bytes) {
            if (!mongrelkv_decode_recurrent_state(
                    lv.gdn_state_bytes, lv.gdn_state_len, lv.gdn_state_elems,
                    parsed.envelope.rec_quant, tmp, err)) {
                return false;
            }
        }
    }
    if (!validate_f32_wire_slice(parsed.ple_conv_bytes, parsed.ple_conv_elems, "MHSP ple_conv", err) ||
        !validate_f32_wire_slice(parsed.last_h_nextn_bytes, parsed.last_h_nextn_elems, "MHSP last_h_nextn", err)) {
        return false;
    }
    return true;
}

bool mongrelkv_mhsp_encode(
        const mongrelkv_mhsp_encode_input & inp,
        std::vector<uint8_t> & out_blob,
        std::string & err) {
    out_blob.clear();
    uint16_t ver = 0, flags = 0;
    if (!hybrid_rec_wire_version_flags(inp.rec_quant, ver, flags)) {
        err = "MHSP invalid recurrent quantization kind";
        return false;
    }
    if (inp.envelope.n_pos == 0u || inp.envelope.tmax == 0u || inp.envelope.n_pos > inp.envelope.tmax) {
        err = "MHSP invalid n_pos / tmax";
        return false;
    }
    size_t kv_bytes = 0, kv_f32_pair = 0, ring_el = 0, conv_el = 0, state_el = 0, ple_el = 0, nextn_el = 0;
    if (!mhsp_header_geometry(inp.header, inp.envelope.n_pos, kv_bytes, kv_f32_pair, ring_el, conv_el, state_el, ple_el, nextn_el, err)) {
        return false;
    }
    const auto & h = inp.header;
    if (inp.layers.size() != static_cast<size_t>(h.n_layers) + static_cast<size_t>(h.has_mtp) ||
        inp.ple_conv_f32.size() != ple_el ||
        inp.tok_hist.size() != inp.envelope.n_pos ||
        inp.last_h_nextn_f32.size() != nextn_el) {
        err = "MHSP encode input sizes mismatch header";
        return false;
    }

    // Validate layer rows identically to mongrelkv_mhsp_parse so encode never emits invalid wire tables.
    uint32_t qsa_rows = 0, gdn_rows = 0, mtp_rows = 0;
    size_t n_kv_rows = 0, n_gdn_state_rows = 0;
    std::set<uint16_t> seen_ids;
    for (const auto & l : inp.layers) {
        const auto & r = l.row;
        if (r.reserved != 0u) {
            err = "MHSP encode layer row reserved field must be 0";
            return false;
        }
        if ((r.presence & ~0x0Fu) != 0u) {
            err = "MHSP encode layer row unknown presence bits";
            return false;
        }
        if (r.pool_stride == 0u || r.n_pool != inp.envelope.n_pos / r.pool_stride) {
            err = "MHSP encode layer row invalid pool_stride or n_pool";
            return false;
        }
        if ((r.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) != 0u) {
            if (r.pool_stride > 64u || r.pool_stride != h.idx_kpool) {
                err = "MHSP encode indexer layer pool_stride must be in 1..64 and equal header.idx_kpool";
                return false;
            }
        }
        if (r.layer_type == MONGRELKV_MHSP_LAYER_QSA || r.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            if (r.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
                ++qsa_rows;
                if ((r.presence & ~(MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER)) != 0u) {
                    err = "MHSP encode QSA layer has disallowed presence bits";
                    return false;
                }
            } else {
                ++gdn_rows;
                if ((r.presence & ~(MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN)) != 0u) {
                    err = "MHSP encode GDN layer has disallowed presence bits";
                    return false;
                }
            }
            if (static_cast<uint32_t>(r.layer_id) >= h.n_layers) {
                err = "MHSP encode layer_id out of range";
                return false;
            }
            if (!seen_ids.insert(r.layer_id).second) {
                err = "MHSP encode duplicate layer_id in table";
                return false;
            }
        } else if (r.layer_type == MONGRELKV_MHSP_LAYER_MTP) {
            ++mtp_rows;
            if ((r.presence & ~MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
                err = "MHSP encode MTP layer has disallowed presence bits";
                return false;
            }
            if (static_cast<uint32_t>(r.layer_id) != h.n_layers) {
                err = "MHSP encode MTP layer_id must equal n_layers";
                return false;
            }
        } else {
            err = "MHSP encode unknown layer_type " + std::to_string(r.layer_type);
            return false;
        }
        if ((r.presence & MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
            ++n_kv_rows;
        }
        if ((r.presence & MONGRELKV_MHSP_PRESENCE_GDN) != 0u) {
            ++n_gdn_state_rows;
        }
    }
    if (qsa_rows != h.n_qsa || gdn_rows != h.n_gdn || mtp_rows != static_cast<uint32_t>(h.has_mtp)) {
        err = "MHSP encode layer row counts mismatch header";
        return false;
    }

    size_t state_wire_bytes = 0, state_f32_bytes = 0;
    if (!hybrid_rec_encoded_bytes(state_el, inp.rec_quant, state_wire_bytes) ||
        !checked_byte_len({state_el, 4u}, MONGRELKV_MAX_DECODED_BYTES, state_f32_bytes)) {
        err = "MHSP encode GDN state size overflow";
        return false;
    }

    std::vector<uint8_t> fh;
    fh.reserve(MONGRELKV_MHSP_FIXED_HEADER_BYTES);
    write_u32_le(fh, h.hidden);
    write_u32_le(fh, h.n_layers);
    write_u32_le(fh, h.n_qsa);
    write_u32_le(fh, h.n_gdn);
    write_u32_le(fh, h.n_kv_heads);
    write_u32_le(fh, h.head_dim);
    write_u32_le(fh, h.idx_hd);
    write_u32_le(fh, h.idx_kpool);
    write_u32_le(fh, h.ple_index);
    write_u32_le(fh, h.hc);
    write_u32_le(fh, h.gdn_nk);
    write_u32_le(fh, h.gdn_nv);
    write_u32_le(fh, h.gdn_dk);
    write_u32_le(fh, h.gdn_dv);
    write_u32_le(fh, h.gdn_dconv);
    write_u32_le(fh, h.ple_conv_k);
    write_u32_le(fh, h.ple_ngram);
    write_u32_le(fh, h.vocab);
    fh.push_back(static_cast<uint8_t>(h.kv_type));
    fh.push_back(h.has_mtp);
    fh.push_back(h.enable_thinking);
    fh.push_back(h.reserved);

    std::vector<uint8_t> payload;
    for (const auto & l : inp.layers) {
        write_u16_le(payload, l.row.layer_id);
        payload.push_back(l.row.layer_type);
        payload.push_back(l.row.presence);
        write_u32_le(payload, l.row.pool_stride);
        write_u32_le(payload, l.row.n_pool);
        write_u32_le(payload, l.row.reserved);
    }

    const size_t kv_elems =
            static_cast<size_t>(inp.envelope.n_pos) *
            static_cast<size_t>(h.n_kv_heads) *
            static_cast<size_t>(h.head_dim);
    for (const auto & l : inp.layers) {
        if ((l.row.presence & MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
            if (l.k_f32.size() != kv_elems || l.v_f32.size() != kv_elems) {
                err = "MHSP encode KV element count mismatch";
                return false;
            }
            if (!encode_hybrid_kv_from_f32(l.k_f32.data(), kv_elems, h.kv_type, payload, "MHSP QSA K", err) ||
                !encode_hybrid_kv_from_f32(l.v_f32.data(), kv_elems, h.kv_type, payload, "MHSP QSA V", err)) {
                return false;
            }
        }
    }
    for (const auto & l : inp.layers) {
        if ((l.row.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) != 0u) {
            const size_t pooled_el = static_cast<size_t>(l.row.n_pool) * static_cast<size_t>(h.idx_hd);
            if (l.idx_ring_f32.size() != ring_el || l.idx_pooled_f32.size() != pooled_el) {
                err = "MHSP encode indexer element count mismatch";
                return false;
            }
            if (!encode_f32_wire_slice(l.idx_ring_f32, payload, "MHSP indexer ring", err) ||
                !encode_f32_wire_slice(l.idx_pooled_f32, payload, "MHSP indexer pooled", err)) {
                return false;
            }
        }
    }
    for (const auto & l : inp.layers) {
        if ((l.row.presence & MONGRELKV_MHSP_PRESENCE_CONV) != 0u) {
            if (l.gdn_conv_f32.size() != conv_el) {
                err = "MHSP encode GDN conv element count mismatch";
                return false;
            }
            if (!encode_f32_wire_slice(l.gdn_conv_f32, payload, "MHSP GDN conv", err)) {
                return false;
            }
        }
        if ((l.row.presence & MONGRELKV_MHSP_PRESENCE_GDN) != 0u) {
            if (l.gdn_state_f32.size() != state_el) {
                err = "MHSP encode GDN state element count mismatch";
                return false;
            }
            if (!mongrelkv_encode_recurrent_state(l.gdn_state_f32.data(), state_el, inp.rec_quant, payload, err)) {
                return false;
            }
        }
    }
    if (!encode_f32_wire_slice(inp.ple_conv_f32, payload, "MHSP ple_conv", err)) {
        return false;
    }
    const size_t tok_off = payload.size();
    for (int32_t tok : inp.tok_hist) {
        if (tok < 0 || static_cast<uint64_t>(tok) >= static_cast<uint64_t>(h.vocab)) {
            err = "MHSP encode tok_hist token out of vocab range";
            return false;
        }
        write_i32_le(payload, tok);
    }
    const auto tok_sha = hash_sha256(payload.data() + tok_off, inp.tok_hist.size() * 4u);
    if (!encode_f32_wire_slice(inp.last_h_nextn_f32, payload, "MHSP last_h_nextn", err)) {
        return false;
    }

    size_t header_bytes = 0, total = 0;
    if (add_overflow(MONGRELKV_HYBRID_ENVELOPE_BYTES, fh.size(), header_bytes) ||
        add_overflow(header_bytes, payload.size(), total) ||
        total > MONGRELKV_MAX_BLOB_BYTES) {
        err = "MHSP encoded page exceeds 256 MiB limit";
        return false;
    }
    size_t exp_total = total;
    if (n_gdn_state_rows > 0u && state_f32_bytes > state_wire_bytes) {
        size_t extra = 0;
        if (mul_overflow(state_f32_bytes - state_wire_bytes, n_gdn_state_rows, extra) ||
            add_overflow(exp_total, extra, exp_total)) {
            err = "MHSP expanded GDN size overflow";
            return false;
        }
    }
    if (n_kv_rows > 0u && kv_f32_pair > 2u * kv_bytes) {
        size_t extra = 0;
        if (mul_overflow(kv_f32_pair - 2u * kv_bytes, n_kv_rows, extra) ||
            add_overflow(exp_total, extra, exp_total)) {
            err = "MHSP expanded KV size overflow";
            return false;
        }
    }
    if (exp_total > MONGRELKV_MAX_DECODED_BYTES) {
        err = "MHSP expanded FP32 size exceeds decoded memory budget";
        return false;
    }

    mongrelkv_hybrid_envelope env = inp.envelope;
    std::memcpy(env.magic, MONGRELKV_MHSP_MAGIC, 4);
    env.version             = ver;
    env.flags               = flags;
    env.header_bytes        = static_cast<uint32_t>(header_bytes);
    env.payload_bytes       = static_cast<uint32_t>(payload.size());
    env.prefix_token_sha256 = tok_sha;
    env.rec_quant           = inp.rec_quant;

    out_blob.reserve(total);
    write_hybrid_envelope(out_blob, env);
    out_blob.insert(out_blob.end(), fh.begin(), fh.end());
    out_blob.insert(out_blob.end(), payload.begin(), payload.end());
    return true;
}

bool mongrelkv_rebase_rope_f32(
        float * keys,
        size_t n_vecs,
        uint32_t head_dim,
        uint32_t rope_dim,
        double rope_base,
        const float * freq_factors,
        uint32_t n_freq_factors,
        int64_t delta_pos,
        std::string & err,
        int32_t rope_type,
        double freq_scale) {
    if ((!keys && n_vecs > 0) || head_dim == 0 || (head_dim % 2u) != 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
        err = "invalid head_dim for RoPE rebase";
        return false;
    }
    if (delta_pos < -MONGRELKV_ROPE_MAX_DELTA_POS || delta_pos > MONGRELKV_ROPE_MAX_DELTA_POS) {
        err = "delta_pos exceeds exact FP64 integer range (+/- 2^53 - 1)";
        return false;
    }
    size_t total_elems = 0;
    if (mul_overflow(n_vecs, static_cast<size_t>(head_dim), total_elems)) {
        err = "RoPE rebase element count overflow";
        return false;
    }
    if (rope_type != LLAMA_ROPE_TYPE_NEOX && rope_type != LLAMA_ROPE_TYPE_NORM) {
        err = "unsupported rope_type for RoPE rebase (only NEOX and NORM are supported)";
        return false;
    }
    if ((rope_dim % 2u) != 0 || rope_dim > head_dim) {
        err = "invalid rope_dim for RoPE rebase";
        return false;
    }
    if (!std::isfinite(rope_base) || rope_base <= 1.0) {
        err = "invalid rope_base for RoPE rebase";
        return false;
    }
    if (!std::isfinite(freq_scale) || freq_scale <= 0.0) {
        err = "invalid freq_scale for RoPE rebase";
        return false;
    }

    const uint32_t pairs = rope_dim / 2u;
    if (rope_dim > 0u) {
        if (freq_factors != nullptr) {
            if (n_freq_factors < pairs) {
                err = "freq_factors shorter than rope_dim/2";
                return false;
            }
            for (uint32_t j = 0; j < pairs; ++j) {
                const float f = freq_factors[j];
                if (!std::isfinite(f) || f <= 0.0f) {
                    err = "non-finite or non-positive RoPE freq_factor";
                    return false;
                }
            }
        }
    } else if (freq_factors != nullptr && n_freq_factors > 0u) {
        err = "freq_factors must be empty when rope_dim == 0";
        return false;
    }

    const double dp_scaled = static_cast<double>(delta_pos) * freq_scale;
    if (!std::isfinite(dp_scaled)) {
        err = "delta_pos * freq_scale overflowed to non-finite";
        return false;
    }

    // Validate finiteness across all input elements BEFORE any NoPE early return or mutation.
    for (size_t i = 0; i < total_elems; ++i) {
        if (!std::isfinite(keys[i])) {
            err = "non-finite input value in RoPE rebase keys";
            return false;
        }
    }

    if (delta_pos == 0 || rope_dim == 0 || n_vecs == 0) {
        return true;
    }

    std::vector<double> cos_t(pairs, 1.0);
    std::vector<double> sin_t(pairs, 0.0);
    std::vector<uint8_t> active(pairs, 0);

    const double denom = static_cast<double>(rope_dim);

    for (uint32_t j = 0; j < pairs; ++j) {
        double factor = 1.0;
        if (freq_factors != nullptr) {
            const float f = freq_factors[j];
            if (f >= 1e20f) {
                continue;
            }
            factor = static_cast<double>(f);
        }
        const double exponent = -(2.0 * static_cast<double>(j)) / denom;
        const double theta = (dp_scaled * std::pow(rope_base, exponent)) / factor;
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        if (!std::isfinite(theta) || !std::isfinite(c) || !std::isfinite(s)) {
            err = "non-finite angle in RoPE rebase";
            return false;
        }
        cos_t[j]  = c;
        sin_t[j]  = s;
        active[j] = 1;
    }

    const double flt_max = static_cast<double>(std::numeric_limits<float>::max());

    // Phase 1: verify every rotated FP64 output fits in [-FLT_MAX, FLT_MAX] before mutating keys.
    for (size_t v = 0; v < n_vecs; ++v) {
        const float * k = keys + v * static_cast<size_t>(head_dim);
        for (uint32_t j = 0; j < pairs; ++j) {
            if (!active[j]) {
                continue;
            }
            const uint32_t i0 = (rope_type == LLAMA_ROPE_TYPE_NEOX) ? j : (j * 2u);
            const uint32_t i1 = (rope_type == LLAMA_ROPE_TYPE_NEOX) ? (j + pairs) : (i0 + 1u);
            const double x0 = static_cast<double>(k[i0]);
            const double x1 = static_cast<double>(k[i1]);
            const double y0 = x0 * cos_t[j] - x1 * sin_t[j];
            const double y1 = x0 * sin_t[j] + x1 * cos_t[j];
            if (!std::isfinite(y0) || std::fabs(y0) > flt_max ||
                !std::isfinite(y1) || std::fabs(y1) > flt_max) {
                err = "RoPE rebase rotated output overflowed FP32 range";
                return false;
            }
        }
    }

    // Phase 2: commit rotations atomically in-place.
    if (rope_type == LLAMA_ROPE_TYPE_NEOX) {
        for (size_t v = 0; v < n_vecs; ++v) {
            float * k = keys + v * static_cast<size_t>(head_dim);
            for (uint32_t j = 0; j < pairs; ++j) {
                if (!active[j]) {
                    continue;
                }
                const double x0 = static_cast<double>(k[j]);
                const double x1 = static_cast<double>(k[j + pairs]);
                const double c  = cos_t[j];
                const double s  = sin_t[j];
                k[j]         = static_cast<float>(x0 * c - x1 * s);
                k[j + pairs] = static_cast<float>(x0 * s + x1 * c);
            }
        }
    } else {
        for (size_t v = 0; v < n_vecs; ++v) {
            float * k = keys + v * static_cast<size_t>(head_dim);
            for (uint32_t j = 0; j < pairs; ++j) {
                if (!active[j]) {
                    continue;
                }
                const uint32_t i0 = j * 2u;
                const double x0 = static_cast<double>(k[i0]);
                const double x1 = static_cast<double>(k[i0 + 1u]);
                const double c  = cos_t[j];
                const double s  = sin_t[j];
                k[i0]      = static_cast<float>(x0 * c - x1 * s);
                k[i0 + 1u] = static_cast<float>(x0 * s + x1 * c);
            }
        }
    }
    return true;
}

size_t mongrelkv_parse_cache_bytes_env(const char * env, size_t default_bytes) {
    if (!env || env[0] == '\0') {
        return default_bytes;
    }
    uint64_t val = 0;
    for (const char * p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return default_bytes;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
            return default_bytes;
        }
        val = val * 10ULL + d;
    }
    if (val == 0) {
        return default_bytes;
    }
    if (val > static_cast<uint64_t>(MONGRELKV_MAX_CACHE_BYTES)) {
        return MONGRELKV_MAX_CACHE_BYTES;
    }
    return static_cast<size_t>(val);
}

bool mongrelkv_inline_budget::try_acquire(size_t bytes, std::shared_ptr<void> & out_lease) {
    out_lease.reset();
    if (bytes == 0) {
        return true;
    }
    if (bytes > max_bytes_) {
        return false;
    }
    size_t cur = cur_bytes_->load(std::memory_order_relaxed);
    while (true) {
        if (cur > max_bytes_ - bytes) {
            return false;
        }
        if (cur_bytes_->compare_exchange_weak(cur, cur + bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
    auto counter = cur_bytes_;
    out_lease = std::shared_ptr<void>(
            static_cast<void *>(nullptr),
            [counter, bytes](void *) {
                counter->fetch_sub(bytes, std::memory_order_release);
            });
    return true;
}

size_t mongrelkv_decoded_bytes(const mongrelkv_parsed & parsed) {
    size_t total = 0;
    for (const auto & lv : parsed.layers) {
        size_t th = 0, elems = 0, layer_bytes = 0;
        if (mul_overflow(parsed.n_tokens, parsed.n_kv_heads, th) ||
            mul_overflow(th, lv.head_dim, elems) ||
            mul_overflow(elems, 2u * sizeof(float), layer_bytes) ||
            total > std::numeric_limits<size_t>::max() - layer_bytes) {
            return std::numeric_limits<size_t>::max();
        }
        total += layer_bytes;
    }
    return total;
}

bool mongrelkv_encode_v2(
        uint8_t scope_id,
        uint16_t n_kv_heads,
        uint32_t n_tokens,
        const std::vector<mongrelkv_layer_encode_input> & layers,
        std::vector<uint8_t> & out_blob,
        std::string & err) {
    out_blob.clear();
    bool ok = false;
    struct clear_on_error_guard {
        std::vector<uint8_t> & buf;
        bool & ok;
        ~clear_on_error_guard() {
            if (!ok) {
                buf.clear();
            }
        }
    } guard { out_blob, ok };

    const uint16_t * exp_ids = nullptr;
    size_t exp_n_layers = 0;
    if (!scope_layers(scope_id, exp_ids, exp_n_layers)) {
        err = "unknown scope_id for MongrelKV v2 encode";
        return false;
    }
    if (n_kv_heads == 0 || n_tokens == 0 || layers.size() != exp_n_layers) {
        err = "invalid geometry or layer count for MongrelKV v2 encode";
        return false;
    }

    size_t total_wire_bytes = MONGRELKV_HEADER_BYTES;
    size_t total_decoded_bytes = 0;
    std::vector<size_t> exp_data_lens(exp_n_layers, 0);
    std::vector<size_t> exp_scales_lens(exp_n_layers, 0);
    for (size_t i = 0; i < exp_n_layers; ++i) {
        const auto & inp = layers[i];
        if (inp.layer_id != exp_ids[i] || !inp.k_f32 || !inp.v_f32) {
            err = "MongrelKV v2 encode layer mismatch or null pointer";
            return false;
        }
        size_t exp_data_len = 0, exp_scales_len = 0;
        if (!expected_layer_lengths(inp.quant, n_tokens, n_kv_heads, inp.head_dim, exp_data_len, exp_scales_len)) {
            err = "MongrelKV v2 encode invalid per-head geometry for quantization format";
            return false;
        }
        if (exp_data_len > std::numeric_limits<uint32_t>::max() ||
            exp_scales_len > std::numeric_limits<uint32_t>::max()) {
            err = "MongrelKV v2 layer exceeds 4 GiB descriptor limit";
            return false;
        }
        size_t kv_data_bytes = 0, kv_scale_bytes = 0, layer_wire_bytes = 0;
        if (mul_overflow(exp_data_len, 2u, kv_data_bytes) ||
            mul_overflow(exp_scales_len, 2u, kv_scale_bytes) ||
            add_overflow(MONGRELKV_V2_DESC_BYTES, kv_data_bytes, layer_wire_bytes) ||
            add_overflow(layer_wire_bytes, kv_scale_bytes, layer_wire_bytes) ||
            add_overflow(total_wire_bytes, layer_wire_bytes, total_wire_bytes)) {
            err = "MongrelKV v2 encoded blob size overflow";
            return false;
        }
        if (total_wire_bytes > MONGRELKV_MAX_BLOB_BYTES) {
            err = "MongrelKV v2 encoded blob exceeds 256 MiB limit";
            return false;
        }
        size_t layer_fp32_bytes = 0;
        if (!checked_byte_len({n_tokens, n_kv_heads, inp.head_dim, 2u * sizeof(float)},
                              MONGRELKV_MAX_DECODED_BYTES, layer_fp32_bytes) ||
            add_overflow(total_decoded_bytes, layer_fp32_bytes, total_decoded_bytes) ||
            total_decoded_bytes > MONGRELKV_MAX_DECODED_BYTES) {
            err = "MongrelKV v2 expanded FP32 K+V size exceeds 256 MiB decoded memory budget";
            return false;
        }
        exp_data_lens[i]   = exp_data_len;
        exp_scales_lens[i] = exp_scales_len;
    }

    out_blob.reserve(total_wire_bytes);
    out_blob.insert(out_blob.end(), MONGRELKV_MAGIC, MONGRELKV_MAGIC + 4);
    write_u16_le(out_blob, MONGRELKV_VERSION_V2);
    out_blob.push_back(scope_id);
    out_blob.push_back(MONGRELKV_QUANT_MIXED_V2);
    write_u16_le(out_blob, 0u);
    write_u16_le(out_blob, n_kv_heads);
    write_u32_le(out_blob, n_tokens);
    write_u16_le(out_blob, static_cast<uint16_t>(exp_n_layers));
    write_u16_le(out_blob, 0u);

    std::vector<uint8_t> k_data, v_data, k_scales, v_scales;

    for (size_t i = 0; i < exp_n_layers; ++i) {
        const auto & inp = layers[i];
        size_t th = 0, elems = 0;
        if (mul_overflow(n_tokens, n_kv_heads, th) || mul_overflow(th, inp.head_dim, elems)) {
            err = "MongrelKV v2 encode element overflow";
            return false;
        }
        if (!encode_tensor_from_f32(inp.k_f32, elems, inp.quant, k_data, k_scales, err) ||
            !encode_tensor_from_f32(inp.v_f32, elems, inp.quant, v_data, v_scales, err)) {
            return false;
        }
        if (k_data.size() != exp_data_lens[i] || v_data.size() != exp_data_lens[i] ||
            k_scales.size() != exp_scales_lens[i] || v_scales.size() != exp_scales_lens[i]) {
            err = "MongrelKV v2 encoded byte lengths mismatch canonical wire geometry";
            return false;
        }

        write_u16_le(out_blob, inp.layer_id);
        write_u16_le(out_blob, inp.head_dim);
        out_blob.push_back(static_cast<uint8_t>(inp.quant));
        out_blob.push_back(quant_group_size(inp.quant));
        out_blob.push_back(0u);
        out_blob.push_back(0u);
        write_u32_le(out_blob, static_cast<uint32_t>(k_data.size()));
        write_u32_le(out_blob, static_cast<uint32_t>(v_data.size()));
        write_u32_le(out_blob, static_cast<uint32_t>(k_scales.size()));
        write_u32_le(out_blob, static_cast<uint32_t>(v_scales.size()));

        out_blob.insert(out_blob.end(), k_data.begin(), k_data.end());
        out_blob.insert(out_blob.end(), v_data.begin(), v_data.end());
        out_blob.insert(out_blob.end(), k_scales.begin(), k_scales.end());
        out_blob.insert(out_blob.end(), v_scales.begin(), v_scales.end());

        if (out_blob.size() > MONGRELKV_MAX_BLOB_BYTES) {
            err = "MongrelKV v2 encoded blob exceeds 256 MiB limit";
            return false;
        }
    }

    ok = true;
    return true;
}

bool mongrelkv_model_is_compatible(const struct llama_model * model) {
    if (!model) {
        return false;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    if (n_layer <= 0) {
        return false;
    }

    std::vector<uint16_t> attn_layers, recr_layers;
    mongrelkv_get_model_layers(model, attn_layers, recr_layers);
    if (attn_layers.empty()) {
        return false;
    }

    // Hybrid models (Cascade 3 CHSP / Qwen4 MHSP): dynamic metadata compatibility check.
    if (!recr_layers.empty()) {
        if (llama_model_n_embd_r(model) == 0u ||
            llama_model_n_embd_s(model) == 0u ||
            llama_model_ssm_d_conv(model) < 2u) {
            return false;
        }
        uint32_t common_n_kv = 0;
        uint32_t common_hd   = 0;
        for (uint16_t il : attn_layers) {
            if (llama_model_is_swa_layer(model, il)) {
                return false;
            }
            const uint32_t n_kv = llama_model_n_head_kv_layer(model, il);
            const uint32_t hd   = llama_model_n_embd_head_k_layer(model, il);
            if (n_kv == 0u || hd == 0u || hd > MONGRELKV_MAX_HEAD_DIM || (hd % 32u) != 0u) {
                return false;
            }
            if (common_n_kv == 0u) {
                common_n_kv = n_kv;
                common_hd   = hd;
            } else if (common_n_kv != n_kv || common_hd != hd) {
                return false;
            }
        }
        if (llama_model_has_ple(model)) {
            if (llama_model_ple_conv_state_size(model) == 0u ||
                llama_model_hc_mult(model) == 0u ||
                llama_model_ple_conv_kernel(model) < 2u ||
                llama_model_ple_ngram_size(model) == 0u) {
                return false;
            }
            int ple_count = 0;
            for (int32_t il = 0; il < n_layer; ++il) {
                if (llama_model_is_ple_layer(model, il)) {
                    if (!llama_model_is_recurrent_layer(model, il)) {
                        return false;
                    }
                    ++ple_count;
                }
            }
            if (ple_count != 1) {
                return false;
            }
        }
        return true;
    }

    // Pure-attention models (Bolt MKKV v1/v2): preserve exact Bolt scope compatibility.
    uint32_t n_model_global = 0;
    uint32_t n_model_swa    = 0;
    for (uint16_t il : attn_layers) {
        if (llama_model_is_swa_layer(model, il)) {
            ++n_model_swa;
        } else {
            ++n_model_global;
        }
    }
    if (n_model_global == 0 && n_model_swa == 0) {
        return false;
    }
    for (uint8_t scope_id = 0; scope_id <= MONGRELKV_SCOPE_TOP_11_23; ++scope_id) {
        const uint16_t * ids = nullptr;
        size_t n_ids = 0;
        if (!scope_layers(scope_id, ids, n_ids) || n_ids == 0) {
            continue;
        }
        bool ok = true;
        uint32_t n_scope_global = 0;
        uint32_t n_scope_swa    = 0;
        uint32_t scope_n_kv     = 0;
        for (size_t i = 0; i < n_ids; ++i) {
            const int32_t il = static_cast<int32_t>(ids[i]);
            if (il >= n_layer || !llama_model_has_kv_layer(model, il)) {
                ok = false;
                break;
            }
            const bool model_is_global = !llama_model_is_swa_layer(model, il);
            if (model_is_global != mongrelkv_is_global_layer(ids[i])) {
                ok = false;
                break;
            }
            const uint32_t n_kv = llama_model_n_head_kv_layer(model, il);
            const uint32_t hd   = llama_model_n_embd_head_k_layer(model, il);
            if (n_kv == 0 || hd == 0 || hd > MONGRELKV_MAX_HEAD_DIM || (hd % 32u) != 0) {
                ok = false;
                break;
            }
            if (scope_n_kv == 0) {
                scope_n_kv = n_kv;
            } else if (scope_n_kv != n_kv) {
                ok = false;
                break;
            }
            if (model_is_global) {
                ++n_scope_global;
            } else {
                ++n_scope_swa;
            }
        }
        if (!ok) {
            continue;
        }
        if ((n_scope_global == 0 || n_scope_global == n_model_global) &&
            (n_scope_swa    == 0 || n_scope_swa    == n_model_swa)) {
            return true;
        }
    }
    return false;
}

bool mongrelkv_validate_blob_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const uint8_t * blob,
        size_t blob_len,
        mongrelkv_page_summary & out_summary,
        std::string & err) {
    out_summary = {};
    if (!model) {
        err = "model not loaded";
        return false;
    }
    mongrelkv_page_format fmt = MONGRELKV_FORMAT_MKKV;
    if (!mongrelkv_detect_format(blob, blob_len, fmt)) {
        err = "unrecognized MongrelKV magic (expected 'MKKV', 'CHSP', or 'MHSP')";
        return false;
    }

    if (fmt == MONGRELKV_FORMAT_MKKV) {
        if (mem && llama_memory_supports_hybrid_state(mem)) {
            err = "MKKV attention-only pages cannot be used with hybrid recurrent models (use CHSP or MHSP)";
            return false;
        }
        mongrelkv_parsed parsed;
        if (!mongrelkv_parse(blob, blob_len, parsed, err)) {
            return false;
        }
        uint32_t n_model_global = 0;
        uint32_t n_model_swa    = 0;
        const int32_t n_layer   = llama_model_n_layer(model);
        for (int32_t il = 0; il < n_layer; ++il) {
            if (llama_model_is_recurrent_layer(model, il)) {
                err = "MKKV attention-only pages cannot be used with hybrid recurrent models";
                return false;
            }
            if (!llama_model_has_kv_layer(model, il)) {
                continue;
            }
            if (llama_model_is_swa_layer(model, il)) {
                ++n_model_swa;
            } else {
                ++n_model_global;
            }
        }
        uint32_t n_page_global = 0;
        uint32_t n_page_swa    = 0;
        for (const auto & lv : parsed.layers) {
            const int32_t il = static_cast<int32_t>(lv.layer_id);
            if (!llama_model_has_kv_layer(model, il)) {
                err = "MongrelKV layer " + std::to_string(il) + " does not own KV cache in loaded model";
                return false;
            }
            const bool model_is_global = !llama_model_is_swa_layer(model, il);
            if (model_is_global != lv.is_global) {
                err = "MongrelKV layer " + std::to_string(il) + " global/SWA kind mismatches loaded model";
                return false;
            }
            if (parsed.n_kv_heads != llama_model_n_head_kv_layer(model, il) ||
                lv.head_dim != llama_model_n_embd_head_k_layer(model, il)) {
                err = "MongrelKV layer " + std::to_string(il) + " head geometry mismatches loaded model";
                return false;
            }
            if (model_is_global) {
                ++n_page_global;
            } else {
                ++n_page_swa;
            }
        }
        if ((n_page_global != 0 && n_page_global != n_model_global) ||
            (n_page_swa    != 0 && n_page_swa    != n_model_swa)) {
            err = "MongrelKV page must cover all layers of each targeted global/SWA KV sub-cache";
            return false;
        }
        if (n_page_global == 0) {
            err = "MongrelKV SWA-only pages are unsupported; global KV layers are required";
            return false;
        }
        const size_t dec_bytes = mongrelkv_decoded_bytes(parsed);
        if (dec_bytes > MONGRELKV_MAX_DECODED_BYTES) {
            err = "MongrelKV decoded F32 working size exceeds maximum decoded memory budget";
            return false;
        }
        out_summary.format        = MONGRELKV_FORMAT_MKKV;
        out_summary.scope_id      = parsed.scope_id;
        out_summary.n_kv_heads    = parsed.n_kv_heads;
        out_summary.n_tokens      = parsed.n_tokens;
        out_summary.n_layers      = parsed.n_layers;
        out_summary.has_local     = mongrelkv_scope_has_local(parsed.scope_id);
        out_summary.has_recurrent = false;
        out_summary.decoded_bytes = dec_bytes;
        return true;
    }

    if (fmt == MONGRELKV_FORMAT_CHSP) {
        mongrelkv_chsp_parsed parsed;
        if (!mongrelkv_chsp_parse(blob, blob_len, parsed, err)) {
            return false;
        }
        std::vector<uint16_t> attn_l, recr_l;
        if (!validate_chsp_for_model(model, mem, parsed, attn_l, recr_l, err)) {
            return false;
        }
        out_summary.format        = MONGRELKV_FORMAT_CHSP;
        out_summary.scope_id      = 0;
        out_summary.n_kv_heads    = static_cast<uint16_t>(parsed.header.n_kv_heads);
        out_summary.n_tokens      = parsed.envelope.n_pos;
        out_summary.n_layers      = static_cast<uint16_t>(parsed.header.n_mamba + parsed.header.n_attn);
        out_summary.has_local     = false;
        out_summary.has_recurrent = true;
        out_summary.decoded_bytes = parsed.expanded_bytes;
        return true;
    }

    // MONGRELKV_FORMAT_MHSP
    mongrelkv_mhsp_parsed parsed;
    if (!mongrelkv_mhsp_parse(blob, blob_len, parsed, err)) {
        return false;
    }
    int32_t ple_layer = -1;
    if (!validate_mhsp_for_model(model, mem, parsed, ple_layer, err)) {
        return false;
    }
    out_summary.format        = MONGRELKV_FORMAT_MHSP;
    out_summary.scope_id      = 0;
    out_summary.n_kv_heads    = static_cast<uint16_t>(parsed.header.n_kv_heads);
    out_summary.n_tokens      = parsed.envelope.n_pos;
    out_summary.n_layers      = static_cast<uint16_t>(parsed.header.n_layers);
    out_summary.has_local     = false;
    out_summary.has_recurrent = true;
    out_summary.decoded_bytes = parsed.expanded_bytes;
    return true;
}

bool mongrelkv_inject_into_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        const uint8_t * blob,
        size_t blob_len,
        int32_t pos_offset,
        mongrelkv_inject_stats * out_stats,
        std::string & err,
        bool * out_kv_full) {
    if (out_kv_full) {
        *out_kv_full = false;
    }
    if (out_stats) {
        *out_stats = {};
    }
    if (!model || !ctx || !blob || blob_len == 0) {
        err = "invalid arguments to mongrelkv_inject_into_context";
        return false;
    }
    if (pos_offset < 0) {
        err = "mongrel_kv_pos_offset must be >= 0";
        return false;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!llama_memory_supports_sparse_kv(mem)) {
        err = "model memory backend does not support sparse KV injection";
        return false;
    }

    mongrelkv_page_format fmt = MONGRELKV_FORMAT_MKKV;
    if (!mongrelkv_detect_format(blob, blob_len, fmt)) {
        err = "unrecognized MongrelKV magic (expected 'MKKV', 'CHSP', or 'MHSP')";
        return false;
    }

    // -----------------------------------------------------------------------
    // 1. Bolt / pure-attention MKKV v1/v2 path (100% preserved)
    // -----------------------------------------------------------------------
    if (fmt == MONGRELKV_FORMAT_MKKV) {
        if (llama_memory_supports_hybrid_state(mem)) {
            err = "MKKV attention-only pages cannot be injected into hybrid recurrent models";
            return false;
        }
        mongrelkv_parsed parsed;
        if (!mongrelkv_parse(blob, blob_len, parsed, err)) {
            return false;
        }
        if (pos_offset > 0 && mongrelkv_scope_has_local(parsed.scope_id)) {
            err = "non-zero mongrel_kv_pos_offset is unsupported for scopes containing local SWA layers";
            return false;
        }
        const size_t decoded_bytes = mongrelkv_decoded_bytes(parsed);
        if (decoded_bytes > MONGRELKV_MAX_DECODED_BYTES) {
            err = "MongrelKV decoded F32 working size exceeds maximum decoded memory budget";
            return false;
        }

        std::vector<std::vector<float>> k_bufs(parsed.n_layers);
        std::vector<std::vector<float>> v_bufs(parsed.n_layers);
        std::vector<llama_kv_layer_view> views(parsed.n_layers);
        std::vector<float> rope_factors;

        double dequant_ms = 0.0;
        const size_t n_vecs = static_cast<size_t>(parsed.n_tokens) * static_cast<size_t>(parsed.n_kv_heads);

        for (size_t i = 0; i < parsed.n_layers; ++i) {
            const auto & lv = parsed.layers[i];
            const int32_t il = static_cast<int32_t>(lv.layer_id);

            if (!llama_model_has_kv_layer(model, il)) {
                err = "MongrelKV layer " + std::to_string(il) + " does not own KV cache in loaded model";
                return false;
            }
            const bool model_is_global = !llama_model_is_swa_layer(model, il);
            if (model_is_global != lv.is_global) {
                err = "MongrelKV layer " + std::to_string(il) + " global/SWA type mismatches loaded model";
                return false;
            }
            const uint32_t model_n_kv = llama_model_n_head_kv_layer(model, il);
            const uint32_t model_hd   = llama_model_n_embd_head_k_layer(model, il);
            if (parsed.n_kv_heads != model_n_kv || lv.head_dim != model_hd) {
                err = "MongrelKV layer " + std::to_string(il) + " geometry mismatches loaded model";
                return false;
            }

            const auto t_dq0 = std::chrono::steady_clock::now();
            if (!mongrelkv_dequant_layer(lv, parsed.n_tokens, parsed.n_kv_heads, k_bufs[i], v_bufs[i], err)) {
                return false;
            }
            if (pos_offset > 0) {
                float    freq_base  = 0.0f;
                float    freq_scale = 0.0f;
                uint32_t n_rot      = 0;
                int32_t  n_offs     = 0;
                int32_t  rope_type  = 0;
                float    ext_factor = 0.0f;
                bool     has_k_norm_after_rope = false;
                uint32_t n_factors  = 0;
                rope_factors.assign(lv.head_dim / 2u, 1.0f);
                if (!llama_context_get_rope_params_layer(
                        ctx, il,
                        &freq_base, &freq_scale, &n_rot, &n_offs, &rope_type, &ext_factor,
                        &has_k_norm_after_rope,
                        rope_factors.data(), static_cast<uint32_t>(rope_factors.size()), &n_factors)) {
                    err = "failed to query effective runtime RoPE parameters for layer " + std::to_string(il);
                    return false;
                }
                if (has_k_norm_after_rope) {
                    err = "non-zero mongrel_kv_pos_offset is unsupported when post-RoPE K-norm is active on layer " + std::to_string(il);
                    return false;
                }
                if (n_offs != 0) {
                    err = "non-zero mongrel_kv_pos_offset is unsupported for non-zero RoPE channel offset";
                    return false;
                }
                if (std::fabs(ext_factor) > 1e-6f) {
                    err = "non-zero mongrel_kv_pos_offset is unsupported when YaRN ext_factor is active";
                    return false;
                }
                if (n_rot == 0 && rope_type == LLAMA_ROPE_TYPE_NONE) {
                    // Pure-NoPE layer: position-invariant.
                } else {
                    if (rope_type != LLAMA_ROPE_TYPE_NEOX && rope_type != LLAMA_ROPE_TYPE_NORM) {
                        err = "non-zero mongrel_kv_pos_offset is unsupported for this RoPE layout type";
                        return false;
                    }
                    if (n_rot == 0 || n_rot > lv.head_dim || (n_rot % 2u) != 0) {
                        err = "invalid effective n_rot for RoPE rebase on layer " + std::to_string(il);
                        return false;
                    }
                    if (!mongrelkv_rebase_rope_f32(
                            k_bufs[i].data(), n_vecs, lv.head_dim,
                            n_rot,
                            static_cast<double>(freq_base),
                            n_factors > 0 ? rope_factors.data() : nullptr,
                            n_factors,
                            static_cast<int64_t>(pos_offset),
                            err,
                            rope_type,
                            static_cast<double>(freq_scale))) {
                        return false;
                    }
                }
            }
            const auto t_dq1 = std::chrono::steady_clock::now();
            dequant_ms += std::chrono::duration<double, std::milli>(t_dq1 - t_dq0).count();

            views[i].layer_idx  = lv.layer_id;
            views[i].n_kv_heads = parsed.n_kv_heads;
            views[i].head_dim   = lv.head_dim;
            views[i].k_f32      = k_bufs[i].data();
            views[i].v_f32      = v_bufs[i].data();
        }

        const auto t_inj0 = std::chrono::steady_clock::now();
        if (llama_context_memory_update(ctx, false) < 0) {
            err = "failed to flush pending memory updates before sparse KV injection";
            return false;
        }
        llama_synchronize(ctx);
        const int32_t inj_rc = llama_memory_seq_inject_sparse_kv(
                mem, seq_id, pos_offset, parsed.n_tokens,
                views.data(), static_cast<uint32_t>(views.size()));
        if (inj_rc != 0) {
            if (inj_rc == -2) {
                if (out_kv_full) {
                    *out_kv_full = true;
                }
                err = "KV cache temporarily full during sparse KV injection";
            } else {
                err = "failed to inject sparse KV state into llama memory";
            }
            return false;
        }

        const auto t_inj1 = std::chrono::steady_clock::now();
        if (out_stats) {
            out_stats->n_tokens   = parsed.n_tokens;
            out_stats->n_layers   = parsed.n_layers;
            out_stats->dequant_ms = dequant_ms;
            out_stats->inject_ms  = std::chrono::duration<double, std::milli>(t_inj1 - t_inj0).count();
        }
        return true;
    }

    // Hybrid pages (CHSP / MHSP) strictly require pos_offset == 0 and hybrid memory backend.
    if (pos_offset != 0) {
        err = "non-zero mongrel_kv_pos_offset is unsupported for hybrid recurrent state pages (CHSP/MHSP)";
        return false;
    }
    if (!llama_memory_supports_hybrid_state(mem)) {
        err = "loaded memory backend does not support hybrid recurrent state injection";
        return false;
    }

    // -----------------------------------------------------------------------
    // 2. Cascade 3 (nemotron_h_moe) CHSP v1/v2 path
    // -----------------------------------------------------------------------
    if (fmt == MONGRELKV_FORMAT_CHSP) {
        mongrelkv_chsp_parsed parsed;
        if (!mongrelkv_chsp_parse(blob, blob_len, parsed, err)) {
            return false;
        }
        std::vector<uint16_t> attn_l, recr_l;
        if (!validate_chsp_for_model(model, mem, parsed, attn_l, recr_l, err)) {
            return false;
        }

        const auto t_dq0 = std::chrono::steady_clock::now();
        const size_t attn_elems =
                static_cast<size_t>(parsed.envelope.n_pos) *
                static_cast<size_t>(parsed.header.n_kv_heads) *
                static_cast<size_t>(parsed.header.head_dim);

        std::vector<std::vector<float>> k_bufs(attn_l.size());
        std::vector<std::vector<float>> v_bufs(attn_l.size());
        std::vector<llama_kv_layer_view> kv_views(attn_l.size());
        for (size_t i = 0; i < attn_l.size(); ++i) {
            if (!decode_hybrid_kv_to_f32(parsed.attn_layers[i].k_bytes, attn_elems, parsed.header.kv_type, k_bufs[i], "CHSP attn K", err) ||
                !decode_hybrid_kv_to_f32(parsed.attn_layers[i].v_bytes, attn_elems, parsed.header.kv_type, v_bufs[i], "CHSP attn V", err)) {
                return false;
            }
            kv_views[i].layer_idx  = attn_l[i];
            kv_views[i].n_kv_heads = parsed.header.n_kv_heads;
            kv_views[i].head_dim   = parsed.header.head_dim;
            kv_views[i].k_f32      = k_bufs[i].data();
            kv_views[i].v_f32      = v_bufs[i].data();
        }

        std::vector<std::vector<float>> r_bufs(recr_l.size());
        std::vector<std::vector<float>> s_bufs(recr_l.size());
        std::vector<llama_recurrent_layer_view> recr_views(recr_l.size());
        for (size_t i = 0; i < recr_l.size(); ++i) {
            const auto & ml = parsed.mamba_layers[i];
            if (!decode_f32_wire_slice(ml.conv_bytes, ml.conv_elems, r_bufs[i], "CHSP conv_state", err) ||
                !mongrelkv_decode_recurrent_state(ml.ssm_bytes, ml.ssm_len, ml.ssm_elems, parsed.envelope.rec_quant, s_bufs[i], err)) {
                return false;
            }
            recr_views[i].layer_idx = recr_l[i];
            recr_views[i].r_elems   = static_cast<uint32_t>(ml.conv_elems);
            recr_views[i].s_elems   = static_cast<uint32_t>(ml.ssm_elems);
            recr_views[i].p_elems   = 0u;
            recr_views[i].r_f32     = r_bufs[i].data();
            recr_views[i].s_f32     = s_bufs[i].data();
            recr_views[i].p_f32     = nullptr;
        }
        if (!validate_f32_wire_slice(parsed.last_hidden_bytes, parsed.last_hidden_elems, "CHSP last_hidden", err)) {
            return false;
        }
        const auto t_dq1 = std::chrono::steady_clock::now();

        llama_hybrid_state_view state = {};
        state.kv_layers     = kv_views.data();
        state.n_kv_layers   = static_cast<uint32_t>(kv_views.size());
        state.recr_layers   = recr_views.data();
        state.n_recr_layers = static_cast<uint32_t>(recr_views.size());
        state.idx_layers    = nullptr;
        state.n_idx_layers  = 0u;
        state.tok_hist      = nullptr;
        state.n_tok_hist    = 0u;

        const auto t_inj0 = std::chrono::steady_clock::now();
        if (llama_context_memory_update(ctx, false) < 0) {
            err = "failed to flush pending memory updates before CHSP injection";
            return false;
        }
        llama_synchronize(ctx);
        const int32_t rc = llama_memory_seq_inject_hybrid_state(
                mem, seq_id, 0, parsed.envelope.n_pos, &state);
        if (rc != 0) {
            if (rc == -2) {
                if (out_kv_full) {
                    *out_kv_full = true;
                }
                err = "hybrid memory cache temporarily full during CHSP injection";
            } else {
                err = "failed to inject CHSP hybrid state into llama memory";
            }
            return false;
        }
        const auto t_inj1 = std::chrono::steady_clock::now();
        if (out_stats) {
            out_stats->n_tokens   = parsed.envelope.n_pos;
            out_stats->n_layers   = static_cast<uint32_t>(attn_l.size() + recr_l.size());
            out_stats->dequant_ms = std::chrono::duration<double, std::milli>(t_dq1 - t_dq0).count();
            out_stats->inject_ms  = std::chrono::duration<double, std::milli>(t_inj1 - t_inj0).count();
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // 3. Qwen4 (qwen4exp) MHSP v1/v2 path
    // -----------------------------------------------------------------------
    mongrelkv_mhsp_parsed parsed;
    if (!mongrelkv_mhsp_parse(blob, blob_len, parsed, err)) {
        return false;
    }
    int32_t ple_layer = -1;
    if (!validate_mhsp_for_model(model, mem, parsed, ple_layer, err)) {
        return false;
    }

    const auto t_dq0 = std::chrono::steady_clock::now();
    const bool has_idx = llama_memory_has_idx_cache(mem);
    const bool has_ple = llama_model_has_ple(model);
    const auto & h = parsed.header;
    const size_t kv_elems =
            static_cast<size_t>(parsed.envelope.n_pos) *
            static_cast<size_t>(h.n_kv_heads) *
            static_cast<size_t>(h.head_dim);

    std::vector<std::vector<float>> k_bufs, v_bufs;
    std::vector<llama_kv_layer_view> kv_views;
    std::vector<std::vector<float>> idx_ring_bufs, idx_pooled_bufs;
    std::vector<llama_idx_layer_view> idx_views;
    std::vector<std::vector<float>> r_bufs, s_bufs;
    std::vector<llama_recurrent_layer_view> recr_views;
    std::vector<float> ple_buf;
    std::vector<llama_token> tok_hist_buf;

    if (has_ple) {
        if (!decode_f32_wire_slice(parsed.ple_conv_bytes, parsed.ple_conv_elems, ple_buf, "MHSP ple_conv", err)) {
            return false;
        }
        tok_hist_buf.resize(parsed.envelope.n_pos);
        for (uint32_t i = 0; i < parsed.envelope.n_pos; ++i) {
            tok_hist_buf[i] = static_cast<llama_token>(read_i32_le(parsed.tok_hist_bytes + static_cast<size_t>(i) * 4u));
        }
    } else {
        if (!validate_f32_wire_slice(parsed.ple_conv_bytes, parsed.ple_conv_elems, "MHSP ple_conv", err)) {
            return false;
        }
    }
    if (!validate_f32_wire_slice(parsed.last_h_nextn_bytes, parsed.last_h_nextn_elems, "MHSP last_h_nextn", err)) {
        return false;
    }

    k_bufs.reserve(h.n_qsa);
    v_bufs.reserve(h.n_qsa);
    kv_views.reserve(h.n_qsa);
    if (has_idx) {
        idx_ring_bufs.reserve(h.n_qsa);
        idx_pooled_bufs.reserve(h.n_qsa);
        idx_views.reserve(h.n_qsa);
    }
    r_bufs.reserve(h.n_gdn);
    s_bufs.reserve(h.n_gdn);
    recr_views.reserve(h.n_gdn);

    std::vector<float> r_hf_tmp;
    std::vector<float> s_hf_tmp;
    for (const auto & lv : parsed.layers) {
        if (lv.row.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
            k_bufs.emplace_back();
            v_bufs.emplace_back();
            if (!decode_hybrid_kv_to_f32(lv.k_bytes, kv_elems, h.kv_type, k_bufs.back(), "MHSP QSA K", err) ||
                !decode_hybrid_kv_to_f32(lv.v_bytes, kv_elems, h.kv_type, v_bufs.back(), "MHSP QSA V", err)) {
                return false;
            }
            llama_kv_layer_view kv = {};
            kv.layer_idx  = lv.row.layer_id;
            kv.n_kv_heads = h.n_kv_heads;
            kv.head_dim   = h.head_dim;
            kv.k_f32      = k_bufs.back().data();
            kv.v_f32      = v_bufs.back().data();
            kv_views.push_back(kv);

            if (has_idx) {
                idx_ring_bufs.emplace_back();
                idx_pooled_bufs.emplace_back();
                if (!decode_f32_wire_slice(lv.idx_ring_bytes, lv.idx_ring_elems, idx_ring_bufs.back(), "MHSP indexer ring", err) ||
                    !decode_f32_wire_slice(lv.idx_pooled_bytes, lv.idx_pooled_elems, idx_pooled_bufs.back(), "MHSP indexer pooled", err)) {
                    return false;
                }
                llama_idx_layer_view iv = {};
                iv.layer_idx  = lv.row.layer_id;
                iv.idx_dim    = h.idx_hd;
                iv.kpool      = lv.row.pool_stride;
                iv.n_pool     = lv.row.n_pool;
                iv.k_raw_f32  = nullptr;
                iv.ring_f32   = idx_ring_bufs.back().data();
                iv.pooled_f32 = lv.row.n_pool > 0u ? idx_pooled_bufs.back().data() : nullptr;
                idx_views.push_back(iv);
            }
        } else if (lv.row.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            r_bufs.emplace_back();
            s_bufs.emplace_back();
            if (!decode_f32_wire_slice(lv.gdn_conv_bytes, lv.gdn_conv_elems, r_hf_tmp, "MHSP GDN conv", err) ||
                !mongrelkv_decode_recurrent_state(
                        lv.gdn_state_bytes, lv.gdn_state_len, lv.gdn_state_elems,
                        parsed.envelope.rec_quant, s_hf_tmp, err)) {
                return false;
            }
            // Permute HF-grouped V-heads -> GGUF-tiled V-heads expected by ggml_ssm_conv & ggml_gated_delta_net_ext.
            r_bufs.back().resize(r_hf_tmp.size());
            s_bufs.back().resize(s_hf_tmp.size());
            if (!mongrelkv_gdn_permute_conv_v_channels(
                    r_hf_tmp.data(), r_bufs.back().data(),
                    h.gdn_dconv, h.gdn_nk, h.gdn_nv, h.gdn_dk, h.gdn_dv, /*hf_to_gguf=*/true, err) ||
                !mongrelkv_gdn_permute_v_heads(
                    s_hf_tmp.data(), s_bufs.back().data(),
                    h.gdn_nk, h.gdn_nv, h.gdn_dk, h.gdn_dv, /*hf_to_gguf=*/true, err)) {
                return false;
            }
            const bool is_ple = has_ple && (static_cast<int32_t>(lv.row.layer_id) == ple_layer);
            llama_recurrent_layer_view rv = {};
            rv.layer_idx = lv.row.layer_id;
            rv.r_elems   = static_cast<uint32_t>(r_bufs.back().size());
            rv.s_elems   = static_cast<uint32_t>(s_bufs.back().size());
            rv.p_elems   = is_ple ? static_cast<uint32_t>(ple_buf.size()) : 0u;
            rv.r_f32     = r_bufs.back().data();
            rv.s_f32     = s_bufs.back().data();
            rv.p_f32     = is_ple ? ple_buf.data() : nullptr;
            recr_views.push_back(rv);
        }
    }
    const auto t_dq1 = std::chrono::steady_clock::now();

    llama_hybrid_state_view state = {};
    state.kv_layers     = kv_views.data();
    state.n_kv_layers   = static_cast<uint32_t>(kv_views.size());
    state.recr_layers   = recr_views.data();
    state.n_recr_layers = static_cast<uint32_t>(recr_views.size());
    state.idx_layers    = has_idx ? idx_views.data() : nullptr;
    state.n_idx_layers  = has_idx ? static_cast<uint32_t>(idx_views.size()) : 0u;
    state.tok_hist      = has_ple ? tok_hist_buf.data() : nullptr;
    state.n_tok_hist    = has_ple ? static_cast<uint32_t>(tok_hist_buf.size()) : 0u;

    const auto t_inj0 = std::chrono::steady_clock::now();
    if (llama_context_memory_update(ctx, false) < 0) {
        err = "failed to flush pending memory updates before MHSP injection";
        return false;
    }
    llama_synchronize(ctx);
    const int32_t rc = llama_memory_seq_inject_hybrid_state(
            mem, seq_id, 0, parsed.envelope.n_pos, &state);
    if (rc != 0) {
        if (rc == -2) {
            if (out_kv_full) {
                *out_kv_full = true;
            }
            err = "hybrid memory cache temporarily full during MHSP injection";
        } else {
            err = "failed to inject MHSP hybrid state into llama memory";
        }
        return false;
    }
    const auto t_inj1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->n_tokens   = parsed.envelope.n_pos;
        out_stats->n_layers   = static_cast<uint32_t>(kv_views.size() + recr_views.size());
        out_stats->dequant_ms = std::chrono::duration<double, std::milli>(t_dq1 - t_dq0).count();
        out_stats->inject_ms  = std::chrono::duration<double, std::milli>(t_inj1 - t_inj0).count();
    }
    return true;
}

bool mongrelkv_extract_from_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        std::vector<uint8_t> & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err) {
    out_blob.clear();
    if (out_summary) {
        *out_summary = {};
    }
    if (!model || !ctx || n_tokens == 0u) {
        err = "invalid arguments to mongrelkv_extract_from_context";
        return false;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    if (!llama_memory_supports_sparse_kv(mem)) {
        err = "model memory backend does not support sparse KV extraction";
        return false;
    }

    if (llama_context_memory_update(ctx, false) < 0) {
        err = "failed to flush pending memory updates before extraction";
        return false;
    }
    llama_synchronize(ctx);

    // -----------------------------------------------------------------------
    // 1. Pure-attention Bolt MKKV v2 extraction
    // -----------------------------------------------------------------------
    if (!llama_memory_supports_hybrid_state(mem)) {
        const uint16_t lids[4] = {5, 11, 17, 23};
        const uint32_t n_kv_heads_u32 = llama_model_n_head_kv_layer(model, lids[0]);
        const uint32_t head_dim_u32   = llama_model_n_embd_head_k_layer(model, lids[0]);
        if (n_kv_heads_u32 == 0u || n_kv_heads_u32 > std::numeric_limits<uint16_t>::max() ||
            head_dim_u32 == 0u   || head_dim_u32 > MONGRELKV_MAX_HEAD_DIM) {
            err = "model layer geometry incompatible with Bolt MKKV extraction";
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            const int32_t il = static_cast<int32_t>(lids[i]);
            if (!llama_model_has_kv_layer(model, il) || llama_model_is_swa_layer(model, il) ||
                llama_model_n_head_kv_layer(model, il) != n_kv_heads_u32 ||
                llama_model_n_embd_head_k_layer(model, il) != head_dim_u32) {
                err = "model global KV layer " + std::to_string(il) + " incompatible with Bolt fa_5_11_17_23 extraction";
                return false;
            }
        }
        const uint16_t n_kv_heads = static_cast<uint16_t>(n_kv_heads_u32);
        const uint16_t head_dim   = static_cast<uint16_t>(head_dim_u32);
        size_t th = 0, elems = 0;
        if (mul_overflow(n_tokens, n_kv_heads, th) || mul_overflow(th, head_dim, elems)) {
            err = "MKKV extraction element count overflow";
            return false;
        }

        std::vector<std::vector<float>> k_bufs(4, std::vector<float>(elems));
        std::vector<std::vector<float>> v_bufs(4, std::vector<float>(elems));
        std::vector<llama_kv_layer_mut_view> mviews(4);
        for (int i = 0; i < 4; ++i) {
            mviews[i] = {lids[i], n_kv_heads, head_dim, k_bufs[i].data(), v_bufs[i].data()};
        }
        if (llama_memory_seq_extract_sparse_kv(mem, seq_id, 0, n_tokens, mviews.data(), 4) != 0) {
            err = "llama_memory_seq_extract_sparse_kv failed";
            return false;
        }
        std::vector<mongrelkv_layer_encode_input> enc(4);
        for (int i = 0; i < 4; ++i) {
            mongrelkv_quant q = MONGRELKV_QUANT_INT4_G32;
            if (quant_preset == "bf16") {
                q = MONGRELKV_QUANT_BF16;
            } else if (quant_preset == "int8") {
                q = MONGRELKV_QUANT_INT8_G32;
            } else if (quant_preset == "int4") {
                q = MONGRELKV_QUANT_INT4_G32;
            } else if (quant_preset.empty() || quant_preset == "l23q8_restq4") {
                q = (lids[i] == 23) ? MONGRELKV_QUANT_INT8_G32 : MONGRELKV_QUANT_INT4_G32;
            } else {
                err = "unknown Bolt MKKV quant preset: " + quant_preset;
                return false;
            }
            enc[i] = {lids[i], head_dim, q, k_bufs[i].data(), v_bufs[i].data()};
        }
        if (!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, out_blob, err)) {
            return false;
        }
        if (out_summary) {
            out_summary->format        = MONGRELKV_FORMAT_MKKV;
            out_summary->scope_id      = MONGRELKV_SCOPE_FA_5_11_17_23;
            out_summary->n_kv_heads    = n_kv_heads;
            out_summary->n_tokens      = n_tokens;
            out_summary->n_layers      = 4;
            out_summary->has_local     = false;
            out_summary->has_recurrent = false;
        }
        return true;
    }

    if (!prefix_tokens.empty() && prefix_tokens.size() != n_tokens) {
        err = "prefix_tokens length must equal n_tokens when provided for hybrid extraction";
        return false;
    }

    std::vector<uint16_t> attn_l, recr_l;
    mongrelkv_get_model_layers(model, attn_l, recr_l);
    if (attn_l.empty() || recr_l.empty()) {
        err = "hybrid model missing attention or recurrent layers";
        return false;
    }

    const std::string fmt_name = mongrelkv_model_format_name(model, mem);
    const uint32_t n_kv_heads  = llama_model_n_head_kv_layer(model, attn_l[0]);
    const uint32_t head_dim    = llama_model_n_embd_head_k_layer(model, attn_l[0]);
    size_t kv_th = 0, kv_elems = 0;
    if (n_kv_heads == 0u || head_dim == 0u || head_dim > MONGRELKV_MAX_HEAD_DIM ||
        mul_overflow(n_tokens, n_kv_heads, kv_th) || mul_overflow(kv_th, head_dim, kv_elems)) {
        err = "hybrid extraction KV geometry invalid or overflow";
        return false;
    }
    const uint32_t r_elems     = llama_model_n_embd_r(model);
    const uint32_t s_elems     = llama_model_n_embd_s(model);
    const uint32_t n_ctx       = llama_n_ctx(ctx);
    const uint32_t tmax        = std::max(n_tokens, n_ctx);

    // -----------------------------------------------------------------------
    // 2. Cascade 3 (nemotron_h_moe) CHSP v1/v2 extraction
    // -----------------------------------------------------------------------
    if (fmt_name == "chsp") {
        bool apply_k8v4_l5k4v8 = false;
        mongrelkv_hybrid_kv_type   kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
        mongrelkv_hybrid_rec_quant rec_quant = MONGRELKV_REC_FP32;
        if (quant_preset.empty() || quant_preset == "chsp_k8v4_l5k4v8") {
            apply_k8v4_l5k4v8 = true;
            kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
            rec_quant = MONGRELKV_REC_FP32;
        } else if (quant_preset == "chsp_k8v4_l5k4v8_rec8") {
            apply_k8v4_l5k4v8 = true;
            kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
            rec_quant = MONGRELKV_REC_INT8_G32;
        } else if (quant_preset == "chsp_v1" || quant_preset == "f16") {
            kv_type   = MONGRELKV_HYBRID_KV_F16;
            rec_quant = MONGRELKV_REC_FP32;
        } else if (quant_preset == "chsp_v2_int8") {
            kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
            rec_quant = MONGRELKV_REC_INT8_G32;
        } else if (quant_preset == "chsp_v2_bf16") {
            kv_type   = MONGRELKV_HYBRID_KV_F16;
            rec_quant = MONGRELKV_REC_BF16;
        } else {
            err = "unknown Cascade 3 CHSP quant preset: " + quant_preset;
            return false;
        }

        mongrelkv_chsp_encode_input enc;
        enc.rec_quant             = rec_quant;
        enc.envelope.n_pos        = n_tokens;
        enc.envelope.tmax         = tmax;
        if (!prefix_tokens.empty()) {
            std::vector<uint8_t> tok_le;
            tok_le.reserve(prefix_tokens.size() * 4u);
            for (llama_token t : prefix_tokens) {
                write_i32_le(tok_le, static_cast<int32_t>(t));
            }
            enc.envelope.prefix_token_sha256 = hash_sha256(tok_le.data(), tok_le.size());
        }

        const uint32_t ssm_inner  = llama_model_ssm_d_inner(model);
        const uint32_t ssm_n_head = llama_model_ssm_dt_rank(model);
        enc.header.hidden            = static_cast<uint32_t>(llama_model_n_embd(model));
        enc.header.n_mamba           = static_cast<uint32_t>(recr_l.size());
        enc.header.n_attn            = static_cast<uint32_t>(attn_l.size());
        enc.header.n_heads           = static_cast<uint32_t>(llama_model_n_head(model));
        enc.header.n_kv_heads        = n_kv_heads;
        enc.header.head_dim          = head_dim;
        enc.header.rope_dim          = llama_model_n_rot_layer(model, attn_l[0]);
        enc.header.ssm_conv_kernel   = llama_model_ssm_d_conv(model);
        enc.header.ssm_inner_size    = ssm_inner;
        enc.header.ssm_n_groups      = llama_model_ssm_n_group(model);
        enc.header.ssm_state_size    = llama_model_ssm_d_state(model);
        enc.header.ssm_n_heads       = ssm_n_head;
        enc.header.ssm_head_dim      = ssm_n_head > 0u ? (ssm_inner / ssm_n_head) : 0u;
        enc.header.kv_type           = kv_type;
        enc.header.last_hidden_valid = 1u;
        enc.header.position_contract = enc.header.rope_dim == 0u ? "pure_nope" : "rope";
        const int32_t n_layer = llama_model_n_layer(model);
        enc.header.layer_pattern.reserve(static_cast<size_t>(n_layer));
        for (int32_t il = 0; il < n_layer; ++il) {
            if (llama_model_is_recurrent_layer(model, il)) {
                enc.header.layer_pattern.push_back('M');
            } else if (llama_model_has_kv_layer(model, il)) {
                enc.header.layer_pattern.push_back('*');
            } else {
                enc.header.layer_pattern.push_back('E');
            }
        }

        enc.mamba_conv_f32.assign(recr_l.size(), std::vector<float>(r_elems, 0.0f));
        enc.mamba_ssm_f32.assign(recr_l.size(),  std::vector<float>(s_elems, 0.0f));
        enc.attn_k_f32.assign(attn_l.size(),     std::vector<float>(kv_elems, 0.0f));
        enc.attn_v_f32.assign(attn_l.size(),     std::vector<float>(kv_elems, 0.0f));
        enc.last_hidden_f32.assign(enc.header.hidden, 0.0f);

        std::vector<llama_kv_layer_mut_view> kv_views(attn_l.size());
        for (size_t i = 0; i < attn_l.size(); ++i) {
            kv_views[i] = {attn_l[i], n_kv_heads, head_dim, enc.attn_k_f32[i].data(), enc.attn_v_f32[i].data()};
        }
        std::vector<llama_recurrent_layer_mut_view> recr_views(recr_l.size());
        for (size_t i = 0; i < recr_l.size(); ++i) {
            recr_views[i] = {recr_l[i], r_elems, s_elems, 0u, enc.mamba_conv_f32[i].data(), enc.mamba_ssm_f32[i].data(), nullptr};
        }

        llama_hybrid_state_mut_view mstate = {};
        mstate.kv_layers     = kv_views.data();
        mstate.n_kv_layers   = static_cast<uint32_t>(kv_views.size());
        mstate.recr_layers   = recr_views.data();
        mstate.n_recr_layers = static_cast<uint32_t>(recr_views.size());

        if (llama_memory_seq_extract_hybrid_state(mem, seq_id, 0, n_tokens, &mstate) != 0) {
            err = "llama_memory_seq_extract_hybrid_state failed for CHSP";
            return false;
        }
        if (apply_k8v4_l5k4v8) {
            for (size_t i = 0; i < attn_l.size(); ++i) {
                const int k_bits = (attn_l[i] == 5u) ? 4 : 8;
                const int v_bits = (attn_l[i] == 5u) ? 8 : 4;
                if (!mongrelkv_quantize_group32_inplace(enc.attn_k_f32[i].data(), kv_elems, head_dim, k_bits, err) ||
                    !mongrelkv_quantize_group32_inplace(enc.attn_v_f32[i].data(), kv_elems, head_dim, v_bits, err)) {
                    return false;
                }
            }
        }
        if (!mongrelkv_chsp_encode(enc, out_blob, err)) {
            return false;
        }
        if (out_summary) {
            out_summary->format        = MONGRELKV_FORMAT_CHSP;
            out_summary->n_kv_heads    = static_cast<uint16_t>(n_kv_heads);
            out_summary->n_tokens      = n_tokens;
            out_summary->n_layers      = static_cast<uint16_t>(attn_l.size() + recr_l.size());
            out_summary->has_local     = false;
            out_summary->has_recurrent = true;
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // 3. Qwen4 (qwen4exp) MHSP v1/v2 extraction
    // -----------------------------------------------------------------------
    bool apply_k4v8_l35q8 = false;
    mongrelkv_hybrid_kv_type   kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
    mongrelkv_hybrid_rec_quant rec_quant = MONGRELKV_REC_INT8_G32;
    if (quant_preset.empty() || quant_preset == "mhsp_v2_k4v8_l35q8_rec8") {
        apply_k4v8_l35q8 = true;
        kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
        rec_quant = MONGRELKV_REC_INT8_G32;
    } else if (quant_preset == "mhsp_v1" || quant_preset == "f16") {
        kv_type   = MONGRELKV_HYBRID_KV_F16;
        rec_quant = MONGRELKV_REC_FP32;
    } else if (quant_preset == "mhsp_v2_int8") {
        kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
        rec_quant = MONGRELKV_REC_INT8_G32;
    } else if (quant_preset == "mhsp_v2_bf16") {
        kv_type   = MONGRELKV_HYBRID_KV_F16;
        rec_quant = MONGRELKV_REC_BF16;
    } else {
        err = "unknown Qwen4 MHSP quant preset: " + quant_preset;
        return false;
    }

    const bool     has_idx   = llama_memory_has_idx_cache(mem);
    const bool     has_ple   = llama_model_has_ple(model);
    const uint32_t idx_hd    = llama_model_indexer_head_size(model);
    const uint32_t idx_kpool = std::max<uint32_t>(1u, llama_model_indexer_kpool(model));
    const uint32_t n_pool    = n_tokens / idx_kpool;
    const uint32_t gdn_nk    = llama_model_ssm_n_group(model);
    const uint32_t gdn_nv    = llama_model_ssm_dt_rank(model);
    const uint32_t gdn_dk    = llama_model_ssm_d_state(model);
    const uint32_t gdn_inner = llama_model_ssm_d_inner(model);
    const uint32_t gdn_dv    = gdn_nv > 0u ? (gdn_inner / gdn_nv) : 0u;
    const uint32_t gdn_dconv = llama_model_ssm_d_conv(model);
    const uint32_t hc        = std::max<uint32_t>(1u, llama_model_hc_mult(model));
    const uint32_t ple_k     = std::max<uint32_t>(2u, llama_model_ple_conv_kernel(model));
    const uint32_t ple_ngram = std::max<uint32_t>(1u, llama_model_ple_ngram_size(model));
    const uint32_t hidden    = static_cast<uint32_t>(llama_model_n_embd(model));
    const uint32_t n_layer   = static_cast<uint32_t>(llama_model_n_layer(model));
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const uint32_t vocab_sz  = vocab ? static_cast<uint32_t>(llama_vocab_n_tokens(vocab)) : 0u;

    int32_t ple_layer = -1;
    if (has_ple) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (llama_model_is_ple_layer(model, static_cast<int32_t>(il))) {
                ple_layer = static_cast<int32_t>(il);
                break;
            }
        }
        if (ple_layer < 0) {
            err = "model has PLE enabled but no PLE layer index was reported";
            return false;
        }
    }

    mongrelkv_mhsp_encode_input enc;
    enc.rec_quant              = rec_quant;
    enc.envelope.n_pos         = n_tokens;
    enc.envelope.tmax          = tmax;
    enc.header.hidden          = hidden;
    enc.header.n_layers        = n_layer;
    enc.header.n_qsa           = static_cast<uint32_t>(attn_l.size());
    enc.header.n_gdn           = static_cast<uint32_t>(recr_l.size());
    enc.header.n_kv_heads      = n_kv_heads;
    enc.header.head_dim        = head_dim;
    enc.header.idx_hd          = idx_hd;
    enc.header.idx_kpool       = idx_kpool;
    enc.header.ple_index       = ple_layer >= 0 ? static_cast<uint32_t>(ple_layer) : 0u;
    enc.header.hc              = hc;
    enc.header.gdn_nk          = gdn_nk;
    enc.header.gdn_nv          = gdn_nv;
    enc.header.gdn_dk          = gdn_dk;
    enc.header.gdn_dv          = gdn_dv;
    enc.header.gdn_dconv       = gdn_dconv;
    enc.header.ple_conv_k      = ple_k;
    enc.header.ple_ngram       = ple_ngram;
    enc.header.vocab           = vocab_sz;
    enc.header.kv_type         = kv_type;
    enc.header.has_mtp         = 0u;
    enc.header.enable_thinking = 0u;
    enc.header.reserved        = 0u;

    const size_t ple_elems = has_ple
            ? static_cast<size_t>(llama_model_ple_conv_state_size(model))
            : static_cast<size_t>(ple_k - 1u) * ple_ngram * hc * hidden;
    enc.ple_conv_f32.assign(ple_elems, 0.0f);
    enc.last_h_nextn_f32.assign(static_cast<size_t>(hc) * hidden, 0.0f);
    enc.layers.resize(n_layer);

    std::vector<llama_kv_layer_mut_view> kv_views;
    std::vector<llama_idx_layer_mut_view> idx_views;
    std::vector<llama_recurrent_layer_mut_view> recr_views;
    std::vector<std::vector<float>> gguf_r_bufs;
    std::vector<std::vector<float>> gguf_s_bufs;
    gguf_r_bufs.reserve(recr_l.size());
    gguf_s_bufs.reserve(recr_l.size());

    for (uint32_t il = 0; il < n_layer; ++il) {
        auto & le = enc.layers[il];
        le.row.layer_id = static_cast<uint16_t>(il);
        le.row.reserved = 0u;
        if (llama_model_has_kv_layer(model, static_cast<int32_t>(il))) {
            le.row.layer_type  = MONGRELKV_MHSP_LAYER_QSA;
            le.row.presence    = MONGRELKV_MHSP_PRESENCE_KV | (has_idx ? MONGRELKV_MHSP_PRESENCE_INDEXER : 0u);
            le.row.pool_stride = has_idx ? idx_kpool : 1u;
            le.row.n_pool      = n_tokens / le.row.pool_stride;
            le.k_f32.assign(kv_elems, 0.0f);
            le.v_f32.assign(kv_elems, 0.0f);
            kv_views.push_back({il, n_kv_heads, head_dim, le.k_f32.data(), le.v_f32.data()});
            if (has_idx) {
                le.idx_ring_f32.assign(MONGRELKV_MHSP_INDEXER_RING_ENTRIES * idx_hd, 0.0f);
                le.idx_pooled_f32.assign(static_cast<size_t>(n_pool) * idx_hd, 0.0f);
                idx_views.push_back({
                    il, idx_hd, idx_kpool, n_pool,
                    nullptr,
                    le.idx_ring_f32.data(),
                    n_pool > 0u ? le.idx_pooled_f32.data() : nullptr
                });
            }
        } else if (llama_model_is_recurrent_layer(model, static_cast<int32_t>(il))) {
            le.row.layer_type  = MONGRELKV_MHSP_LAYER_GDN;
            le.row.presence    = MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN;
            le.row.pool_stride = 1u;
            le.row.n_pool      = n_tokens;
            le.gdn_conv_f32.assign(r_elems, 0.0f);
            le.gdn_state_f32.assign(s_elems, 0.0f);
            gguf_r_bufs.emplace_back(r_elems, 0.0f);
            gguf_s_bufs.emplace_back(s_elems, 0.0f);
            const bool is_ple = has_ple && (static_cast<int32_t>(il) == ple_layer);
            recr_views.push_back({
                il, r_elems, s_elems,
                is_ple ? static_cast<uint32_t>(ple_elems) : 0u,
                gguf_r_bufs.back().data(),
                gguf_s_bufs.back().data(),
                is_ple ? enc.ple_conv_f32.data() : nullptr
            });
        } else {
            err = "MHSP extraction encountered layer " + std::to_string(il) + " that is neither QSA nor GDN";
            return false;
        }
    }

    std::vector<llama_token> ext_toks(n_tokens, 0);
    llama_hybrid_state_mut_view mstate = {};
    mstate.kv_layers     = kv_views.data();
    mstate.n_kv_layers   = static_cast<uint32_t>(kv_views.size());
    mstate.recr_layers   = recr_views.data();
    mstate.n_recr_layers = static_cast<uint32_t>(recr_views.size());
    mstate.idx_layers    = has_idx ? idx_views.data() : nullptr;
    mstate.n_idx_layers  = has_idx ? static_cast<uint32_t>(idx_views.size()) : 0u;
    mstate.tok_hist      = has_ple ? ext_toks.data() : nullptr;
    mstate.n_tok_hist    = has_ple ? n_tokens : 0u;

    if (llama_memory_seq_extract_hybrid_state(mem, seq_id, 0, n_tokens, &mstate) != 0) {
        err = "llama_memory_seq_extract_hybrid_state failed for MHSP";
        return false;
    }

    // Permute GGUF-tiled GDN conv V-channels & state V-heads -> canonical HF-grouped order for MHSP wire format.
    size_t gdn_i = 0;
    for (uint32_t il = 0; il < n_layer; ++il) {
        auto & le = enc.layers[il];
        if (le.row.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            if (!mongrelkv_gdn_permute_conv_v_channels(
                    gguf_r_bufs[gdn_i].data(), le.gdn_conv_f32.data(),
                    gdn_dconv, gdn_nk, gdn_nv, gdn_dk, gdn_dv, /*hf_to_gguf=*/false, err) ||
                !mongrelkv_gdn_permute_v_heads(
                    gguf_s_bufs[gdn_i].data(), le.gdn_state_f32.data(),
                    gdn_nk, gdn_nv, gdn_dk, gdn_dv, /*hf_to_gguf=*/false, err)) {
                return false;
            }
            ++gdn_i;
        } else if (le.row.layer_type == MONGRELKV_MHSP_LAYER_QSA && apply_k4v8_l35q8) {
            const int k_bits = (il == 35u) ? 8 : 4;
            const int v_bits = 8;
            if (!mongrelkv_quantize_group32_inplace(le.k_f32.data(), kv_elems, head_dim, k_bits, err) ||
                !mongrelkv_quantize_group32_inplace(le.v_f32.data(), kv_elems, head_dim, v_bits, err)) {
                return false;
            }
        }
    }

    enc.tok_hist.resize(n_tokens);
    if (prefix_tokens.size() == n_tokens) {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            enc.tok_hist[i] = static_cast<int32_t>(prefix_tokens[i]);
        }
    } else if (has_ple) {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            enc.tok_hist[i] = static_cast<int32_t>(ext_toks[i]);
        }
    } else {
        err = "MHSP extraction requires prefix_tokens (len == n_tokens) when model has no PLE token history";
        return false;
    }

    if (!mongrelkv_mhsp_encode(enc, out_blob, err)) {
        return false;
    }
    if (out_summary) {
        out_summary->format        = MONGRELKV_FORMAT_MHSP;
        out_summary->n_kv_heads    = static_cast<uint16_t>(n_kv_heads);
        out_summary->n_tokens      = n_tokens;
        out_summary->n_layers      = static_cast<uint16_t>(n_layer);
        out_summary->has_local     = false;
        out_summary->has_recurrent = true;
    }
    return true;
}

mongrelkv_page_store::mongrelkv_page_store(size_t max_bytes, size_t max_entries)
    : max_bytes_(max_bytes), max_entries_(max_entries) {}

int mongrelkv_page_store::put(
        const std::string & tenant_id,
        const std::string & requested_handle,
        std::vector<uint8_t> && blob,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err) {
    out_page.reset();
    if (!mongrelkv_validate_tenant(tenant_id)) {
        err = "invalid tenant_id";
        return 400;
    }
    if (!requested_handle.empty() && !mongrelkv_validate_handle(requested_handle)) {
        err = "invalid page_handle";
        return 400;
    }
    if (blob.empty() || blob.size() > MONGRELKV_MAX_BLOB_BYTES) {
        err = "MongrelKV blob empty or exceeds 256 MiB limit";
        return 400;
    }

    mongrelkv_page_format fmt = MONGRELKV_FORMAT_MKKV;
    if (!mongrelkv_detect_format(blob.data(), blob.size(), fmt)) {
        err = "MongrelKV magic mismatch (expected 'MKKV', 'CHSP', or 'MHSP')";
        return 400;
    }

    mongrelkv_parsed      mkkv_parsed;
    mongrelkv_chsp_parsed chsp_parsed;
    mongrelkv_mhsp_parsed mhsp_parsed;
    mongrelkv_page_summary summary;
    summary.format = fmt;

    if (fmt == MONGRELKV_FORMAT_MKKV) {
        if (!mongrelkv_parse(blob.data(), blob.size(), mkkv_parsed, err)) {
            return 400;
        }
        summary.decoded_bytes = mongrelkv_decoded_bytes(mkkv_parsed);
        if (summary.decoded_bytes > MONGRELKV_MAX_DECODED_BYTES) {
            err = "MongrelKV decoded F32 working size exceeds maximum decoded memory budget";
            return 400;
        }
        summary.scope_id      = mkkv_parsed.scope_id;
        summary.n_kv_heads    = mkkv_parsed.n_kv_heads;
        summary.n_tokens      = mkkv_parsed.n_tokens;
        summary.n_layers      = mkkv_parsed.n_layers;
        summary.has_local     = mongrelkv_scope_has_local(mkkv_parsed.scope_id);
        summary.has_recurrent = false;
    } else if (fmt == MONGRELKV_FORMAT_CHSP) {
        if (!mongrelkv_chsp_parse(blob.data(), blob.size(), chsp_parsed, err)) {
            return 400;
        }
        summary.decoded_bytes = chsp_parsed.expanded_bytes;
        summary.scope_id      = 0;
        summary.n_kv_heads    = static_cast<uint16_t>(chsp_parsed.header.n_kv_heads);
        summary.n_tokens      = chsp_parsed.envelope.n_pos;
        summary.n_layers      = static_cast<uint16_t>(chsp_parsed.header.n_mamba + chsp_parsed.header.n_attn);
        summary.has_local     = false;
        summary.has_recurrent = true;
    } else {
        if (!mongrelkv_mhsp_parse(blob.data(), blob.size(), mhsp_parsed, err)) {
            return 400;
        }
        summary.decoded_bytes = mhsp_parsed.expanded_bytes;
        summary.scope_id      = 0;
        summary.n_kv_heads    = static_cast<uint16_t>(mhsp_parsed.header.n_kv_heads);
        summary.n_tokens      = mhsp_parsed.envelope.n_pos;
        summary.n_layers      = static_cast<uint16_t>(mhsp_parsed.header.n_layers);
        summary.has_local     = false;
        summary.has_recurrent = true;
    }

    // Fast-reject 507 on a full store BEFORE expensive full-blob numeric scan + SHA-256
    // whenever the request cannot match an existing entry (preserving idempotent 200 & 409).
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const bool store_full =
                entries_.size() >= max_entries_ ||
                blob.size() > max_bytes_ ||
                cur_bytes_ > max_bytes_ - blob.size();
        if (store_full) {
            bool could_match_existing = false;
            if (!requested_handle.empty()) {
                could_match_existing = entries_.find(std::make_pair(tenant_id, requested_handle)) != entries_.end();
            } else {
                for (const auto & kv : entries_) {
                    if (kv.first.first == tenant_id && kv.second->blob.size() == blob.size()) {
                        could_match_existing = true;
                        break;
                    }
                }
            }
            if (!could_match_existing) {
                err = "MongrelKV page cache capacity exceeded";
                return 507;
            }
        }
    }

    if (fmt == MONGRELKV_FORMAT_MKKV) {
        if (!mongrelkv_validate_numeric(mkkv_parsed, err)) {
            return 400;
        }
    } else if (fmt == MONGRELKV_FORMAT_CHSP) {
        if (!mongrelkv_chsp_validate_numeric(chsp_parsed, err)) {
            return 400;
        }
    } else {
        if (!mongrelkv_mhsp_validate_numeric(mhsp_parsed, err)) {
            return 400;
        }
    }

    const std::string sha256 = hash_sha256_hex(blob.data(), blob.size());
    std::string handle = requested_handle;
    if (handle.empty()) {
        const std::string prefix = (fmt == MONGRELKV_FORMAT_CHSP) ? "chsp_" :
                                   (fmt == MONGRELKV_FORMAT_MHSP) ? "mhsp_" : "mkkv_";
        handle = prefix + sha256.substr(0, 32);
    }

    const auto key = std::make_pair(tenant_id, handle);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        if (it->second->sha256 == sha256) {
            out_page = it->second;
            return 200;
        }
        err = "page_handle already exists for tenant with different content SHA-256";
        return 409;
    }

    if (entries_.size() >= max_entries_ || blob.size() > max_bytes_ || cur_bytes_ > max_bytes_ - blob.size()) {
        err = "MongrelKV page cache capacity exceeded";
        return 507;
    }

    auto page = std::make_shared<mongrelkv_stored_page>();
    page->tenant_id     = tenant_id;
    page->handle        = handle;
    page->sha256        = sha256;
    page->format        = summary.format;
    page->scope_id      = summary.scope_id;
    page->n_kv_heads    = summary.n_kv_heads;
    page->n_tokens      = summary.n_tokens;
    page->n_layers      = summary.n_layers;
    page->has_local     = summary.has_local;
    page->has_recurrent = summary.has_recurrent;
    page->blob          = std::move(blob);

    cur_bytes_ += page->blob.size();
    entries_.emplace(key, page);
    out_page = page;
    return 200;
}

std::shared_ptr<const mongrelkv_stored_page> mongrelkv_page_store::get(
        const std::string & tenant_id,
        const std::string & handle) const {
    if (!mongrelkv_validate_tenant(tenant_id) || !mongrelkv_validate_handle(handle)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(std::make_pair(tenant_id, handle));
    return it == entries_.end() ? nullptr : it->second;
}

bool mongrelkv_page_store::erase(
        const std::string & tenant_id,
        const std::string & handle) {
    if (!mongrelkv_validate_tenant(tenant_id) || !mongrelkv_validate_handle(handle)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(std::make_pair(tenant_id, handle));
    if (it == entries_.end()) {
        return false;
    }
    cur_bytes_ -= it->second->blob.size();
    entries_.erase(it);
    return true;
}

size_t mongrelkv_page_store::total_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cur_bytes_;
}

size_t mongrelkv_page_store::entry_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}
