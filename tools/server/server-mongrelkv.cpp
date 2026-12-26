#include "server-mongrelkv.h"

#include "vendor/hash/hash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace {

constexpr uint8_t MONGRELKV_MAGIC[4]        = {'M', 'K', 'K', 'V'};
constexpr uint16_t MONGRELKV_VERSION_V1     = 1u;
constexpr uint16_t MONGRELKV_VERSION_V2     = 2u;
constexpr uint8_t  MONGRELKV_QUANT_MIXED_V2 = 0xFFu;

inline uint16_t read_u16_le(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t read_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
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
            const float sc = mongrelkv_f16_to_f32(sb);
            const auto * src = reinterpret_cast<const int8_t *>(data + g * 32u);
            float * dst = out.data() + g * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = static_cast<float>(src[j]) * sc;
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
                // Clamp non-zero underflowing scale to minimum positive FP16 subnormal (2^-24)
                sb = 0x0001u;
            }
            write_u16_le(out_scales, sb);
            const float sc = mongrelkv_f16_to_f32(sb);
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const long qv = std::lround(grp[j] * inv);
                const int8_t qc = static_cast<int8_t>(std::clamp<long>(qv, -127, 127));
                out_data.push_back(static_cast<uint8_t>(qc));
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
                // Clamp non-zero underflowing scale to minimum positive FP16 subnormal (2^-24)
                sb = 0x0001u;
            }
            write_u16_le(out_scales, sb);
            const float sc = mongrelkv_f16_to_f32(sb);
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            for (size_t j = 0; j < 16u; ++j) {
                const long q0 = std::clamp<long>(std::lround(grp[j * 2u] * inv), -7, 7);
                const long q1 = std::clamp<long>(std::lround(grp[j * 2u + 1u] * inv), -7, 7);
                const uint8_t lo = static_cast<uint8_t>(q0) & 0x0Fu;
                const uint8_t hi = static_cast<uint8_t>(q1) & 0x0Fu;
                out_data.push_back(static_cast<uint8_t>(lo | (hi << 4)));
            }
        }
        return true;
    }

    err = "MongrelKV unsupported encode quantization kind";
    return false;
}

} // namespace

bool mongrelkv_is_global_layer(uint16_t layer_id) {
    return layer_id == 5 || layer_id == 11 || layer_id == 17 ||
           layer_id == 23 || layer_id == 29 || layer_id == 35 || layer_id == 41;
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
    if (delta_pos == 0 || rope_dim == 0 || n_vecs == 0) {
        return true;
    }

    const uint32_t pairs = rope_dim / 2u;
    if (freq_factors != nullptr && n_freq_factors < pairs) {
        err = "freq_factors shorter than rope_dim/2";
        return false;
    }

    std::vector<double> cos_t(pairs, 1.0);
    std::vector<double> sin_t(pairs, 0.0);
    std::vector<uint8_t> active(pairs, 0);

    const double dp = static_cast<double>(delta_pos);
    const double denom = static_cast<double>(rope_dim);

    for (uint32_t j = 0; j < pairs; ++j) {
        double factor = 1.0;
        if (freq_factors != nullptr) {
            const float f = freq_factors[j];
            if (!std::isfinite(f) || f <= 0.0f) {
                err = "non-finite or non-positive RoPE freq_factor";
                return false;
            }
            // Gemma-4 proportional RoPE sets unrotated tail factors to 1e30 -> exact zero angle
            if (f >= 1e20f) {
                continue;
            }
            factor = static_cast<double>(f);
        }
        const double exponent = -(2.0 * static_cast<double>(j)) / denom;
        const double theta = (dp * freq_scale * std::pow(rope_base, exponent)) / factor;
        cos_t[j]  = std::cos(theta);
        sin_t[j]  = std::sin(theta);
        active[j] = 1;
    }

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

    // Pre-validate all layers and pre-sum total wire size before allocating or encoding any layer.
    size_t total_wire_bytes = MONGRELKV_HEADER_BYTES;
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
        exp_data_lens[i]   = exp_data_len;
        exp_scales_lens[i] = exp_scales_len;
    }

    out_blob.reserve(total_wire_bytes);
    out_blob.insert(out_blob.end(), MONGRELKV_MAGIC, MONGRELKV_MAGIC + 4);
    write_u16_le(out_blob, MONGRELKV_VERSION_V2);
    out_blob.push_back(scope_id);
    out_blob.push_back(MONGRELKV_QUANT_MIXED_V2);
    write_u16_le(out_blob, 0u); // v2 header group_size = 0
    write_u16_le(out_blob, n_kv_heads);
    write_u32_le(out_blob, n_tokens);
    write_u16_le(out_blob, static_cast<uint16_t>(exp_n_layers));
    write_u16_le(out_blob, 0u); // flags = 0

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
    uint32_t n_model_global = 0;
    uint32_t n_model_swa    = 0;
    for (int32_t il = 0; il < n_layer; ++il) {
        if (!llama_model_has_kv_layer(model, il)) {
            continue;
        }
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
            // Valid pure-NoPE layers (n_rot == 0, LLAMA_ROPE_TYPE_NONE) are position-invariant: zero-op pass-through!
            if (n_rot == 0 && rope_type == LLAMA_ROPE_TYPE_NONE) {
                // No rotation required for pure-NoPE layer.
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
    // Flush any deferred KV updates (e.g. concurrent slot --ctx-shift / --cache-reuse / seq_cp)
    // before synchronizing and performing direct sparse KV writes.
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

    mongrelkv_parsed parsed;
    if (!mongrelkv_parse(blob.data(), blob.size(), parsed, err)) {
        return 400;
    }
    if (mongrelkv_decoded_bytes(parsed) > MONGRELKV_MAX_DECODED_BYTES) {
        err = "MongrelKV decoded F32 working size exceeds maximum decoded memory budget";
        return 400;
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

    if (!mongrelkv_validate_numeric(parsed, err)) {
        return 400;
    }

    const std::string sha256 = hash_sha256_hex(blob.data(), blob.size());
    std::string handle = requested_handle;
    if (handle.empty()) {
        handle = "mkkv_" + sha256.substr(0, 32);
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
    page->tenant_id  = tenant_id;
    page->handle     = handle;
    page->sha256     = sha256;
    page->scope_id   = parsed.scope_id;
    page->n_kv_heads = parsed.n_kv_heads;
    page->n_tokens   = parsed.n_tokens;
    page->n_layers   = parsed.n_layers;
    page->has_local  = mongrelkv_scope_has_local(parsed.scope_id);
    page->blob       = std::move(blob);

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
