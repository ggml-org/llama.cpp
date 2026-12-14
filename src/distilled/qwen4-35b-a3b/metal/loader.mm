#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "loader.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace q4_metal {

nocache_file::~nocache_file() {
    if (fd >= 0) {
        ::close(fd);
    }
}

nocache_file::nocache_file(nocache_file && o) noexcept : fd(o.fd), path(std::move(o.path)) {
    o.fd = -1;
}

nocache_file & nocache_file::operator=(nocache_file && o) noexcept {
    if (this != &o) {
        if (fd >= 0) {
            ::close(fd);
        }
        fd   = o.fd;
        path = std::move(o.path);
        o.fd = -1;
    }
    return *this;
}

bool q4m_is_verbose() {
    auto env_pos = [](const char * name) -> bool {
        const char * v = std::getenv(name);
        return v && v[0] != '\0' && std::atoi(v) > 0;
    };
    return env_pos("GGML_METAL_VERBOSE") || env_pos("LLAMA_DISTILLED_VERBOSE") || env_pos("LLAMA_DISTILLED_PROFILE");
}

bool q4m_pread_exact(int fd, void * dst, size_t nbytes, uint64_t file_off) {
    if (fd < 0 || (!dst && nbytes > 0u)) {
        return false;
    }
    uint8_t * p = (uint8_t *) dst;
    size_t done = 0u;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, p + done, nbytes - done, (off_t) (file_off + done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        done += (size_t) r;
    }
    return true;
}

size_t q4m_dtype_row_bytes(uint32_t dtype, uint32_t ne0) {
    switch (dtype) {
        case Q4M_TYPE_F32:    return (size_t) ne0 * 4u;
        case Q4M_TYPE_F16:    return (size_t) ne0 * 2u;
        case Q4M_TYPE_BF16:   return (size_t) ne0 * 2u;
        case Q4M_TYPE_Q4_0:   return (ne0 % 32u == 0u)  ? (size_t) (ne0 / 32u)  * 18u  : 0u;
        case Q4M_TYPE_IQ4_NL: return (ne0 % 32u == 0u)  ? (size_t) (ne0 / 32u)  * 18u  : 0u;
        case Q4M_TYPE_Q8_0:   return (ne0 % 32u == 0u)  ? (size_t) (ne0 / 32u)  * 34u  : 0u;
        case Q4M_TYPE_Q6_K:   return (ne0 % 256u == 0u) ? (size_t) (ne0 / 256u) * 210u : 0u;
        default:              return 0u;
    }
}

uint32_t q4m_soa_qs_bytes(uint32_t dtype) {
    if (dtype == Q4M_TYPE_Q4_0 || dtype == Q4M_TYPE_IQ4_NL) return 16u;
    if (dtype == Q4M_TYPE_Q8_0) return 32u;
    return 0u;
}

void q4m_repack_soa_blocks(uint8_t * dst_qs, uint8_t * dst_d, const uint8_t * src, size_t n_blocks, uint32_t qs_per_block) {
    size_t b = 0;
#if defined(__aarch64__)
    if (qs_per_block == 16u) {
        for (; b + 4u <= n_blocks; b += 4u) {
            const uint8_t * s = src + b * 18u;
            uint16_t d0, d1, d2, d3;
            std::memcpy(&d0, s,      2u);
            std::memcpy(&d1, s + 18, 2u);
            std::memcpy(&d2, s + 36, 2u);
            std::memcpy(&d3, s + 54, 2u);
            const uint8x16_t q0 = vld1q_u8(s + 2);
            const uint8x16_t q1 = vld1q_u8(s + 20);
            const uint8x16_t q2 = vld1q_u8(s + 38);
            const uint8x16_t q3 = vld1q_u8(s + 56);
            uint8_t * qd = dst_qs + b * 16u;
            vst1q_u8(qd,      q0);
            vst1q_u8(qd + 16, q1);
            vst1q_u8(qd + 32, q2);
            vst1q_u8(qd + 48, q3);
            const uint64_t d4 = (uint64_t) d0 | ((uint64_t) d1 << 16) | ((uint64_t) d2 << 32) | ((uint64_t) d3 << 48);
            std::memcpy(dst_d + b * 2u, &d4, 8u);
        }
    } else if (qs_per_block == 32u) {
        for (; b + 4u <= n_blocks; b += 4u) {
            const uint8_t * s = src + b * 34u;
            uint16_t d0, d1, d2, d3;
            std::memcpy(&d0, s,       2u);
            std::memcpy(&d1, s + 34,  2u);
            std::memcpy(&d2, s + 68,  2u);
            std::memcpy(&d3, s + 102, 2u);
            uint8_t * qd = dst_qs + b * 32u;
            vst1q_u8(qd,       vld1q_u8(s + 2));
            vst1q_u8(qd + 16,  vld1q_u8(s + 18));
            vst1q_u8(qd + 32,  vld1q_u8(s + 36));
            vst1q_u8(qd + 48,  vld1q_u8(s + 52));
            vst1q_u8(qd + 64,  vld1q_u8(s + 70));
            vst1q_u8(qd + 80,  vld1q_u8(s + 86));
            vst1q_u8(qd + 96,  vld1q_u8(s + 104));
            vst1q_u8(qd + 112, vld1q_u8(s + 120));
            const uint64_t d4 = (uint64_t) d0 | ((uint64_t) d1 << 16) | ((uint64_t) d2 << 32) | ((uint64_t) d3 << 48);
            std::memcpy(dst_d + b * 2u, &d4, 8u);
        }
    }
#endif
    const size_t stride = 2u + qs_per_block;
    for (; b < n_blocks; ++b) {
        std::memcpy(dst_d  + b * 2u,           src + b * stride,      2u);
        std::memcpy(dst_qs + b * qs_per_block, src + b * stride + 2u, qs_per_block);
    }
}

void q4m_repack_tensor_to_soa(uint8_t * dst, const uint8_t * src, uint32_t dtype, uint32_t ne0, uint32_t n_rows) {
    if (const uint32_t qpb = q4m_soa_qs_bytes(dtype)) {
        const size_t n_blocks = (size_t) n_rows * (ne0 / 32u);
        const size_t qs_bytes = n_blocks * qpb;
        q4m_repack_soa_blocks(dst, dst + qs_bytes, src, n_blocks, qpb);
    } else {
        const size_t nbytes = q4m_dtype_row_bytes(dtype, ne0) * (size_t) n_rows;
        std::memcpy(dst, src, nbytes);
    }
}

struct mapped_file {
    int             fd   = -1;
    const uint8_t * data = nullptr;
    size_t          size = 0;

    mapped_file() = default;
    ~mapped_file() {
        if (data && data != MAP_FAILED) {
            munmap((void *) data, size);
        }
        if (fd >= 0) {
            close(fd);
        }
    }

    mapped_file(const mapped_file &)             = delete;
    mapped_file & operator=(const mapped_file &) = delete;

    mapped_file(mapped_file && o) noexcept : fd(o.fd), data(o.data), size(o.size) {
        o.fd   = -1;
        o.data = nullptr;
        o.size = 0;
    }

    bool open_readonly(const std::string & path, std::string & err) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "failed to open GGUF file: " + path;
            return false;
        }
        struct stat st = {};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            err = "failed to stat GGUF file: " + path;
            return false;
        }
        size = (size_t) st.st_size;
        void * p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed for GGUF file: " + path;
            return false;
        }
        data = (const uint8_t *) p;
        return true;
    }

    bool open_range_readonly(
            const std::string & path,
            uint64_t            file_off,
            size_t              nbytes,
            const uint8_t    *& out_ptr,
            std::string       & err) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "failed to open GGUF file: " + path;
            return false;
        }
        ::fcntl(fd, F_RDAHEAD, 0);
        struct stat st = {};
        if (fstat(fd, &st) != 0 || st.st_size <= 0 || nbytes == 0u ||
            file_off > (uint64_t) st.st_size || nbytes > (uint64_t) st.st_size - file_off) {
            err = "invalid range in GGUF file: " + path;
            return false;
        }
        const size_t page_sz = (size_t) getpagesize();
        const uint64_t map_off = file_off & ~((uint64_t) page_sz - 1u);
        const size_t lead = (size_t) (file_off - map_off);
        const size_t map_len = ((lead + nbytes + page_sz - 1u) & ~(page_sz - 1u));
        void * p = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, (off_t) map_off);
        if (p == MAP_FAILED) {
            err = "range mmap failed for GGUF file: " + path;
            return false;
        }
        madvise(p, map_len, MADV_RANDOM);
        data    = (const uint8_t *) p;
        size    = map_len;
        out_ptr = data + lead;
        return true;
    }
};

namespace {

constexpr uint32_t GGUF_MAGIC_LE       = 0x46554747u;
constexpr uint32_t Q4M_PAGE_ALIGN      = 16384u; // Apple Silicon 16 KB VM page size
constexpr uint32_t Q4M_REPACK_MAGIC    = 0x51344D52u; // "Q4MR"
constexpr uint32_t Q4M_REPACK_VERSION  = 1u;
constexpr uint32_t Q4M_FLAG_HAS_MTP    = 1u << 0;
constexpr uint32_t Q4M_FLAG_HAS_MTP_Q4 = 1u << 1;

constexpr const char * Q4M_SOA_LAYOUT_KEY = "distilled.layout";
constexpr const char * Q4M_SOA_LAYOUT_VAL = "metal-v1";
constexpr const char * Q4M_MANIFEST_KEY   = "distilled.manifest";

struct q4m_repack_manifest {
    uint32_t      magic                = Q4M_REPACK_MAGIC;
    uint32_t      version              = Q4M_REPACK_VERSION;
    uint32_t      struct_size          = sizeof(q4m_repack_manifest);
    uint32_t      flags                = 0;
    float         rms_eps              = Q4M_RMS_EPS;
    float         expert_weights_scale = 1.0f;
    tensor_slice  tok_embd;
    tensor_slice  output;
    hc_weights    hc_head;
    layer_weights layers[Q4M_N_LAYER];
    mtp_weights   mtp;
    ple_config    ple;
};
static_assert(std::is_trivially_copyable_v<q4m_repack_manifest>, "q4m_repack_manifest must be trivially copyable");

enum gguf_val_type : uint32_t {
    GGUF_VAL_UINT8   = 0,
    GGUF_VAL_INT8    = 1,
    GGUF_VAL_UINT16  = 2,
    GGUF_VAL_INT16   = 3,
    GGUF_VAL_UINT32  = 4,
    GGUF_VAL_INT32   = 5,
    GGUF_VAL_FLOAT32 = 6,
    GGUF_VAL_BOOL    = 7,
    GGUF_VAL_STRING  = 8,
    GGUF_VAL_ARRAY   = 9,
    GGUF_VAL_UINT64  = 10,
    GGUF_VAL_INT64   = 11,
    GGUF_VAL_FLOAT64 = 12,
};

struct byte_cursor {
    const uint8_t * ptr = nullptr;
    size_t          len = 0;
    size_t          pos = 0;

    template <typename T>
    bool read(T & out) {
        if (pos + sizeof(T) > len) {
            return false;
        }
        std::memcpy(&out, ptr + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_str(std::string & out) {
        uint64_t slen = 0;
        if (!read(slen) || slen > (len - pos)) {
            return false;
        }
        out.assign((const char *) (ptr + pos), (size_t) slen);
        pos += (size_t) slen;
        return true;
    }

    bool skip(size_t n) {
        if (n > len - pos) {
            return false;
        }
        pos += n;
        return true;
    }
};

bool skip_gguf_value(byte_cursor & cur, uint32_t vtype) {
    switch (vtype) {
        case GGUF_VAL_UINT8:
        case GGUF_VAL_INT8:
        case GGUF_VAL_BOOL:
            return cur.skip(1);
        case GGUF_VAL_UINT16:
        case GGUF_VAL_INT16:
            return cur.skip(2);
        case GGUF_VAL_UINT32:
        case GGUF_VAL_INT32:
        case GGUF_VAL_FLOAT32:
            return cur.skip(4);
        case GGUF_VAL_UINT64:
        case GGUF_VAL_INT64:
        case GGUF_VAL_FLOAT64:
            return cur.skip(8);
        case GGUF_VAL_STRING: {
            uint64_t slen = 0;
            return cur.read(slen) && cur.skip((size_t) slen);
        }
        case GGUF_VAL_ARRAY: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) {
                return false;
            }
            if (etype == GGUF_VAL_UINT8 || etype == GGUF_VAL_INT8 || etype == GGUF_VAL_BOOL) {
                return cur.skip((size_t) count);
            }
            if (etype == GGUF_VAL_UINT16 || etype == GGUF_VAL_INT16) {
                return count <= (cur.len - cur.pos) / 2 && cur.skip((size_t) count * 2u);
            }
            if (etype == GGUF_VAL_UINT32 || etype == GGUF_VAL_INT32 || etype == GGUF_VAL_FLOAT32) {
                return count <= (cur.len - cur.pos) / 4 && cur.skip((size_t) count * 4u);
            }
            if (etype == GGUF_VAL_UINT64 || etype == GGUF_VAL_INT64 || etype == GGUF_VAL_FLOAT64) {
                return count <= (cur.len - cur.pos) / 8 && cur.skip((size_t) count * 8u);
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_value(cur, etype)) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

size_t dtype_row_bytes(uint32_t dtype, uint32_t ne0) {
    return q4m_dtype_row_bytes(dtype, ne0);
}

uint32_t soa_qs_bytes(uint32_t dtype) {
    return q4m_soa_qs_bytes(dtype);
}

bool dtype_supported(uint32_t dtype) {
    switch (dtype) {
        case Q4M_TYPE_F32:
        case Q4M_TYPE_F16:
        case Q4M_TYPE_BF16:
        case Q4M_TYPE_Q4_0:
        case Q4M_TYPE_Q8_0:
        case Q4M_TYPE_Q6_K:
        case Q4M_TYPE_IQ4_NL:
            return true;
        default:
            return false;
    }
}

bool dtype_is_f32(uint32_t dtype) {
    return dtype == Q4M_TYPE_F32;
}

bool dtype_is_embd(uint32_t dtype) {
    return dtype == Q4M_TYPE_Q8_0 || dtype == Q4M_TYPE_Q6_K;
}

bool dtype_is_float_w(uint32_t dtype) {
    return dtype == Q4M_TYPE_F32 || dtype == Q4M_TYPE_BF16 || dtype == Q4M_TYPE_F16;
}

bool dtype_is_ple_conv(uint32_t dtype) {
    return dtype == Q4M_TYPE_F16 || dtype == Q4M_TYPE_F32;
}

bool dtype_is_ple_table(uint32_t dtype) {
    switch (dtype) {
        case Q4M_TYPE_IQ4_NL:
        case Q4M_TYPE_Q4_0:
        case Q4M_TYPE_Q8_0:
        case Q4M_TYPE_F16:
        case Q4M_TYPE_BF16:
        case Q4M_TYPE_F32:
            return true;
        default:
            return false;
    }
}

struct gguf_tensor_ref {
    const uint8_t * ptr      = nullptr;
    size_t          nbytes   = 0;
    uint64_t        file_off = 0;
    uint32_t        file_idx = 0;
    uint32_t        dtype    = 0;
    uint32_t        ne0      = 0;
    uint64_t        ne1      = 1;
    uint32_t        ne2      = 1;
    uint32_t        nd       = 1;
    uint64_t        dims[4]  = { 1, 1, 1, 1 };
};

struct raw_kv {
    std::string     key;
    uint32_t        vtype   = 0;
    const uint8_t * val_ptr = nullptr;
    size_t          val_len = 0;
};

struct parsed_meta {
    float                rms_eps              = Q4M_RMS_EPS;
    float                expert_weights_scale = 1.0f;
    ple_config           ple;
    std::string          soa_layout;
    std::vector<uint8_t> manifest_bytes;
};

bool parse_gguf_file(
        const mapped_file & mf,
        uint32_t file_idx,
        std::unordered_map<std::string, gguf_tensor_ref> & tensors,
        parsed_meta & meta,
        std::string & err,
        std::vector<raw_kv> * out_kvs = nullptr) {
    byte_cursor cur { mf.data, mf.size, 0 };

    uint32_t magic = 0;
    uint32_t ver   = 0;
    uint64_t n_t   = 0;
    uint64_t n_kv  = 0;
    if (!cur.read(magic) || magic != GGUF_MAGIC_LE ||
        !cur.read(ver) || ver < 2 || ver > 3 ||
        !cur.read(n_t) || !cur.read(n_kv)) {
        err = "invalid GGUF header";
        return false;
    }

    auto read_int_scalar = [&](uint32_t vt, uint64_t & out_v) -> bool {
        if (vt == GGUF_VAL_UINT32) { uint32_t v = 0; if (!cur.read(v)) return false; out_v = v; return true; }
        if (vt == GGUF_VAL_INT32)  { int32_t  v = 0; if (!cur.read(v)) return false; out_v = (uint64_t) (int64_t) v; return true; }
        if (vt == GGUF_VAL_UINT64) { return cur.read(out_v); }
        if (vt == GGUF_VAL_INT64)  { int64_t  v = 0; if (!cur.read(v)) return false; out_v = (uint64_t) v; return true; }
        return false;
    };

    uint32_t alignment = 32;
    if (out_kvs) {
        out_kvs->reserve((size_t) n_kv);
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!cur.read_str(key) || !cur.read(vtype)) {
            err = "corrupt GGUF metadata";
            return false;
        }
        const size_t val_start = cur.pos;

        uint64_t iv_tmp = 0;
        if (key == "general.alignment" && read_int_scalar(vtype, iv_tmp)) {
            if (iv_tmp == 0u || iv_tmp > UINT32_MAX || (iv_tmp & (iv_tmp - 1u)) != 0u) {
                err = "invalid GGUF alignment";
                return false;
            }
            alignment = (uint32_t) iv_tmp;
        } else if (key == Q4M_SOA_LAYOUT_KEY && vtype == GGUF_VAL_STRING) {
            if (!cur.read_str(meta.soa_layout)) { err = "truncated GGUF metadata: " + key; return false; }
        } else if (key == Q4M_MANIFEST_KEY && vtype == GGUF_VAL_ARRAY) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count) || etype != GGUF_VAL_UINT8 || count > (cur.len - cur.pos)) {
                err = "corrupt GGUF manifest: " + key;
                return false;
            }
            meta.manifest_bytes.assign(cur.ptr + cur.pos, cur.ptr + cur.pos + (size_t) count);
            cur.pos += (size_t) count;
        } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon" && vtype == GGUF_VAL_FLOAT32) {
            float v = 0.0f;
            if (!cur.read(v)) { err = "truncated GGUF metadata: " + key; return false; }
            if (v > 0.0f) meta.rms_eps = v;
        } else if (key == "qwen4exp.expert_weights_scale" && vtype == GGUF_VAL_FLOAT32) {
            float v = 0.0f;
            if (!cur.read(v)) { err = "truncated GGUF metadata: " + key; return false; }
            if (v > 0.0f) meta.expert_weights_scale = v;
        } else if (key == "qwen4exp.ple.ngram_size" && read_int_scalar(vtype, iv_tmp)) {
            meta.ple.ngram_size = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.ple.heads_per_ngram" && read_int_scalar(vtype, iv_tmp)) {
            meta.ple.heads_per_ngram = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.ple.eos_token_id" && read_int_scalar(vtype, iv_tmp)) {
            meta.ple.eos_token_id = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.embedding_length_per_layer_input" && read_int_scalar(vtype, iv_tmp)) {
            meta.ple.head_dim = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.ple.layers" && vtype == GGUF_VAL_ARRAY) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) { err = "truncated GGUF array: " + key; return false; }
            if (count > 0) {
                meta.ple.enabled = true;
            }
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t lv = 0;
                if (read_int_scalar(etype, lv)) {
                    if (k == 0) meta.ple.layer_idx = (uint32_t) lv;
                } else if (!skip_gguf_value(cur, etype)) {
                    err = "corrupt GGUF array element: " + key;
                    return false;
                }
            }
        } else if (key == "qwen4exp.ple.layer_multipliers" && vtype == GGUF_VAL_ARRAY) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) { err = "truncated GGUF array: " + key; return false; }
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t v = 0;
                if (!read_int_scalar(etype, v) && !skip_gguf_value(cur, etype)) {
                    err = "corrupt GGUF array element: " + key;
                    return false;
                }
                if (k < meta.ple.layer_multipliers.size()) {
                    meta.ple.layer_multipliers[(size_t) k] = v;
                }
            }
        } else if ((key == "qwen4exp.ple.head_offsets" || key == "qwen4exp.ple.head_vocab_sizes") && vtype == GGUF_VAL_ARRAY) {
            const bool is_off = (key == "qwen4exp.ple.head_offsets");
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) { err = "truncated GGUF array: " + key; return false; }
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t v = 0;
                if (!read_int_scalar(etype, v) && !skip_gguf_value(cur, etype)) {
                    err = "corrupt GGUF array element: " + key;
                    return false;
                }
                if (k < 32u) {
                    if (is_off) meta.ple.head_offsets[(size_t) k]     = (uint32_t) v;
                    else        meta.ple.head_vocab_sizes[(size_t) k] = (uint32_t) v;
                }
            }
        } else {
            if (!skip_gguf_value(cur, vtype)) {
                err = "unsupported GGUF metadata type for key: " + key;
                return false;
            }
        }
        if (out_kvs) {
            out_kvs->push_back({ std::move(key), vtype, mf.data + val_start, cur.pos - val_start });
        }
    }

    if (meta.ple.enabled) {
        if (meta.ple.ngram_size != Q4M_PLE_NGRAM_SIZE) {
            err = "unsupported PLE ngram_size: " + std::to_string(meta.ple.ngram_size);
            return false;
        }
        if (meta.ple.head_dim != Q4M_PLE_HEAD_DIM) {
            err = "unsupported PLE head_dim: " + std::to_string(meta.ple.head_dim);
            return false;
        }
        if (meta.ple.layer_idx >= Q4M_N_LAYER) {
            err = "invalid PLE layer_idx: " + std::to_string(meta.ple.layer_idx);
            return false;
        }
        meta.ple.n_heads = (meta.ple.ngram_size - 1u) * meta.ple.heads_per_ngram;
        if (meta.ple.n_heads != Q4M_PLE_N_HEADS) {
            err = "unsupported PLE n_heads: " + std::to_string(meta.ple.n_heads);
            return false;
        }
        for (uint32_t h = 0; h < meta.ple.n_heads; ++h) {
            if (meta.ple.head_vocab_sizes[h] == 0u) {
                err = "invalid PLE head_vocab_sizes[" + std::to_string(h) + "] == 0";
                return false;
            }
        }
    }

    struct raw_info {
        std::string name;
        uint32_t    ne0     = 0;
        uint64_t    ne1     = 1;
        uint32_t    ne2     = 1;
        uint32_t    nd      = 1;
        uint64_t    dims[4] = { 1, 1, 1, 1 };
        uint32_t    dtype   = 0;
        uint64_t    off     = 0;
    };
    std::vector<raw_info> infos;
    infos.reserve((size_t) n_t);

    for (uint64_t i = 0; i < n_t; ++i) {
        raw_info ri;
        uint32_t nd = 0;
        if (!cur.read_str(ri.name) || !cur.read(nd) || nd == 0 || nd > 4) {
            err = "corrupt GGUF tensor header";
            return false;
        }
        ri.nd = nd;
        for (uint32_t d = 0; d < nd; ++d) {
            if (!cur.read(ri.dims[d])) {
                err = "corrupt GGUF tensor dims";
                return false;
            }
        }
        if (ri.dims[0] == 0u || ri.dims[0] > UINT32_MAX) {
            err = "invalid GGUF tensor dim0: " + ri.name;
            return false;
        }
        if (ri.dims[3] != 0u && ri.dims[2] > UINT64_MAX / ri.dims[3]) {
            err = "GGUF tensor dims2/3 overflow: " + ri.name;
            return false;
        }
        const uint64_t ne2_64 = ri.dims[2] * ri.dims[3];
        if (ne2_64 > UINT32_MAX) {
            err = "GGUF tensor dim2*dim3 exceeds UINT32_MAX: " + ri.name;
            return false;
        }
        ri.ne0 = (uint32_t) ri.dims[0];
        ri.ne1 = ri.dims[1];
        ri.ne2 = (uint32_t) ne2_64;
        if (!cur.read(ri.dtype) || !cur.read(ri.off)) {
            err = "corrupt GGUF tensor type/offset";
            return false;
        }
        infos.push_back(std::move(ri));
    }

    if (cur.pos > SIZE_MAX - (size_t) (alignment - 1u)) {
        err = "GGUF data_base overflow";
        return false;
    }
    const size_t data_base = (cur.pos + alignment - 1u) & ~((size_t) alignment - 1u);
    if (data_base > mf.size) {
        err = "GGUF data_base out of bounds";
        return false;
    }
    for (const auto & ri : infos) {
        if (!dtype_supported(ri.dtype)) {
            continue;
        }
        const size_t rb = dtype_row_bytes(ri.dtype, ri.ne0);
        if (rb == 0u) {
            err = "unaligned tensor ne0 " + std::to_string(ri.ne0) + " for dtype " + std::to_string(ri.dtype) + ": " + ri.name;
            return false;
        }
        if (ri.ne2 != 0 && ri.ne1 > UINT64_MAX / ri.ne2) {
            err = "tensor dims overflow: " + ri.name;
            return false;
        }
        const uint64_t total_rows = ri.ne1 * ri.ne2;
        if (rb != 0 && total_rows > SIZE_MAX / rb) {
            err = "tensor size overflow: " + ri.name;
            return false;
        }
        const size_t nb = rb * (size_t) total_rows;
        if (ri.off > mf.size - data_base || nb > mf.size - data_base - (size_t) ri.off) {
            err = "tensor out of bounds: " + ri.name;
            return false;
        }
        gguf_tensor_ref ref;
        ref.ptr      = mf.data + data_base + (size_t) ri.off;
        ref.nbytes   = nb;
        ref.file_off = (uint64_t) data_base + ri.off;
        ref.file_idx = file_idx;
        ref.dtype    = ri.dtype;
        ref.ne0      = ri.ne0;
        ref.ne1      = ri.ne1;
        ref.ne2      = ri.ne2;
        ref.nd       = ri.nd;
        std::memcpy(ref.dims, ri.dims, sizeof(ref.dims));
        tensors[ri.name] = ref;
    }

    return true;
}

struct arena_planner {
    struct copy_op {
        size_t          dst_off;
        const uint8_t * src;
        size_t          nbytes;
        uint32_t        file_idx;
        uint64_t        file_off;
    };
    struct soa_op {
        size_t          dst_qs_off;
        size_t          dst_d_off;
        const uint8_t * src;
        size_t          n_blocks;
        uint32_t        qs_per_block; // 16 for Q4_0/IQ4_NL, 32 for Q8_0
        uint32_t        file_idx;
        uint64_t        file_off;
    };

    size_t               cursor = 0;
    std::vector<copy_op> ops;
    std::vector<soa_op>  soa_ops;

    uint64_t add_tensor(const gguf_tensor_ref & ref, tensor_slice & out) {
        cursor = q4m_align256(cursor);
        const uint64_t off = (uint64_t) cursor;
        const uint64_t total_rows = ref.ne1 * ref.ne2;
        if (const uint32_t qpb = soa_qs_bytes(ref.dtype)) {
            const size_t n_blocks = (size_t) total_rows * (ref.ne0 / 32u);
            const size_t qs_bytes = n_blocks * qpb;
            soa_ops.push_back({ cursor, cursor + qs_bytes, ref.ptr, n_blocks, qpb, ref.file_idx, ref.file_off });
            cursor += qs_bytes + n_blocks * 2u;
        } else {
            ops.push_back({ cursor, ref.ptr, ref.nbytes, ref.file_idx, ref.file_off });
            cursor += ref.nbytes;
        }
        out.off   = off;
        out.dtype = ref.dtype;
        out.ne0   = ref.ne0;
        out.ne1   = (uint32_t) total_rows;
        return off;
    }

    // Repack 3D expert tensor [K, N_rows, N_exp] with per-expert SoA layout so each expert is self-contained
    uint64_t add_expert_tensor(const gguf_tensor_ref & ref, tensor_slice & out) {
        cursor = q4m_align256(cursor);
        const uint64_t off = (uint64_t) cursor;
        const uint32_t n_exp = ref.ne2;
        const uint32_t rows_per_exp = (uint32_t) ref.ne1;
        if (const uint32_t qpb = soa_qs_bytes(ref.dtype)) {
            const size_t blk_per_exp = (size_t) rows_per_exp * (ref.ne0 / 32u);
            const size_t qs_bytes    = blk_per_exp * qpb;
            const size_t exp_bytes   = qs_bytes + blk_per_exp * 2u;
            const size_t src_exp_b   = blk_per_exp * (qpb + 2u);
            for (uint32_t e = 0; e < n_exp; ++e) {
                soa_ops.push_back({ cursor, cursor + qs_bytes, ref.ptr + e * src_exp_b, blk_per_exp, qpb,
                                    ref.file_idx, ref.file_off + (uint64_t) e * src_exp_b });
                cursor += exp_bytes;
            }
        } else {
            ops.push_back({ cursor, ref.ptr, ref.nbytes, ref.file_idx, ref.file_off });
            cursor += ref.nbytes;
        }
        out.off   = off;
        out.dtype = ref.dtype;
        out.ne0   = ref.ne0;
        out.ne1   = rows_per_exp;
        return off;
    }

    bool add_concat(
            const std::vector<const gguf_tensor_ref *> & refs,
            tensor_slice & out,
            std::string & err) {
        if (refs.empty()) {
            err = "empty concat list";
            return false;
        }
        const uint32_t dtype = refs[0]->dtype;
        const uint32_t ne0   = refs[0]->ne0;
        uint64_t total_ne1   = 0;
        for (const auto * r : refs) {
            if (r->dtype != dtype || r->ne0 != ne0) {
                err = "concat tensor dtype/ne0 mismatch";
                return false;
            }
            total_ne1 += r->ne1 * r->ne2;
        }

        cursor = q4m_align256(cursor);
        const uint64_t off = (uint64_t) cursor;

        if (const uint32_t qpb = soa_qs_bytes(dtype)) {
            const size_t total_blocks = (size_t) total_ne1 * (ne0 / 32u);
            size_t qs_cur = cursor;
            size_t d_cur  = cursor + total_blocks * qpb;
            for (const auto * r : refs) {
                const size_t nb = (size_t) (r->ne1 * r->ne2) * (ne0 / 32u);
                soa_ops.push_back({ qs_cur, d_cur, r->ptr, nb, qpb, r->file_idx, r->file_off });
                qs_cur += nb * qpb;
                d_cur  += nb * 2u;
            }
            cursor += total_blocks * (qpb + 2u);
        } else {
            for (const auto * r : refs) {
                ops.push_back({ cursor, r->ptr, r->nbytes, r->file_idx, r->file_off });
                cursor += r->nbytes;
            }
        }
        out.off   = off;
        out.dtype = dtype;
        out.ne0   = ne0;
        out.ne1   = (uint32_t) total_ne1;
        return true;
    }

    void materialize(uint8_t * dst) const {
        for (const auto & op : ops) {
            std::memcpy(dst + op.dst_off, op.src, op.nbytes);
        }
        for (const auto & op : soa_ops) {
            q4m_repack_soa_blocks(dst + op.dst_qs_off, dst + op.dst_d_off, op.src, op.n_blocks, op.qs_per_block);
        }
    }
};

struct planned_arenas {
    arena_planner embd;
    arena_planner trunk;
    arena_planner exps[Q4M_N_LAYER];
    arena_planner mtp_exp;
};

constexpr size_t Q4M_MTP_Q4_NB       = Q4M_N_EMBD / 32u;
constexpr size_t Q4M_MTP_Q4_QS_BYTES = (size_t) Q4M_N_VOCAB * Q4M_MTP_Q4_NB * 16u;
constexpr size_t Q4M_MTP_Q4_SC_BYTES = (size_t) Q4M_N_VOCAB * Q4M_MTP_Q4_NB * sizeof(uint16_t);

void build_mtp_output_q4(const uint8_t * src_base, uint8_t * dst_base) {
    const int8_t * src_qs = (const int8_t *) src_base;
    const __fp16 * src_sc = (const __fp16 *) (src_base + (size_t) Q4M_N_VOCAB * Q4M_MTP_Q4_NB * 32u);
    uint8_t      * dst_qs = dst_base;
    __fp16       * dst_sc = (__fp16 *) (dst_base + Q4M_MTP_Q4_QS_BYTES);

    dispatch_apply(Q4M_N_VOCAB, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t row) {
        const int8_t * rq8 = src_qs + row * Q4M_MTP_Q4_NB * 32u;
        const __fp16 * rs8 = src_sc + row * Q4M_MTP_Q4_NB;
        uint8_t      * wq4 = dst_qs + row * Q4M_MTP_Q4_NB * 16u;
        __fp16       * ws4 = dst_sc + row * Q4M_MTP_Q4_NB;
        for (size_t b = 0; b < Q4M_MTP_Q4_NB; ++b) {
            const int8_t * q8 = rq8 + b * 32u;
            const float d8 = (float) rs8[b];
            int amax = 0;
            int max_q = 0;
            for (int j = 0; j < 32; ++j) {
                const int v = (int) q8[j];
                const int av = v < 0 ? -v : v;
                if (av > amax) { amax = av; max_q = v; }
            }
            const float d4    = (amax > 0) ? (d8 * (float) max_q / -8.0f) : 0.0f;
            const float inv_s = (amax > 0) ? (-8.0f / (float) max_q) : 0.0f;
            ws4[b] = (__fp16) d4;
            uint8_t * q4 = wq4 + b * 16u;
            for (int j = 0; j < 16; ++j) {
                int q0 = (int) ((float) q8[j]      * inv_s + 8.5f);
                int q1 = (int) ((float) q8[j + 16] * inv_s + 8.5f);
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                q4[j] = (uint8_t) (q0 | (q1 << 4));
            }
        }
    });
}

bool plan_qwen4_metal_arenas(
        const std::unordered_map<std::string, gguf_tensor_ref> & tensors,
        bool                                                     load_mtp,
        model_weights                                          & out,
        planned_arenas                                         & plans,
        const gguf_tensor_ref                                 *& t_ple_out,
        const gguf_tensor_ref                                 *& t_ple_scale_out,
        std::string                                            & err) {
    auto find_t = [&](const std::string & name) -> const gguf_tensor_ref * {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    };
    auto req_t = [&](const std::string & name) -> const gguf_tensor_ref * {
        const auto * r = find_t(name);
        if (!r) {
            err = "missing required tensor: " + name;
        }
        return r;
    };

    t_ple_out       = nullptr;
    t_ple_scale_out = nullptr;
    out.ple_bytes   = 0;
    if (out.ple.enabled) {
        t_ple_out = req_t("per_layer_token_embd.weight");
        if (!t_ple_out) return false;
        if (!dtype_is_ple_table(t_ple_out->dtype)) {
            err = "unsupported per_layer_token_embd.weight dtype " + std::to_string(t_ple_out->dtype);
            return false;
        }
        if (t_ple_out->ne0 != Q4M_PLE_HEAD_DIM) {
            err = "unexpected per_layer_token_embd.weight ne0 " + std::to_string(t_ple_out->ne0);
            return false;
        }
        out.ple.table_dtype = t_ple_out->dtype;
        out.ple.table_rows  = t_ple_out->ne1 * t_ple_out->ne2;
        out.ple_bytes       = q4m_align256(t_ple_out->nbytes);
        if (const auto * t_sc = find_t("per_layer_token_embd.scale")) {
            t_ple_scale_out = t_sc;
            if (t_sc->dtype == Q4M_TYPE_F32 && t_sc->nbytes >= 4u) {
                std::memcpy(&out.ple.table_scale, t_sc->ptr, sizeof(float));
            } else if (t_sc->dtype == Q4M_TYPE_F16 && t_sc->nbytes >= 2u) {
                __fp16 h = 0;
                std::memcpy(&h, t_sc->ptr, sizeof(h));
                out.ple.table_scale = (float) h;
            } else if (t_sc->dtype == Q4M_TYPE_BF16 && t_sc->nbytes >= 2u) {
                uint16_t b = 0;
                std::memcpy(&b, t_sc->ptr, sizeof(b));
                uint32_t u = (uint32_t) b << 16;
                std::memcpy(&out.ple.table_scale, &u, sizeof(float));
            } else {
                err = "unsupported per_layer_token_embd.scale dtype " + std::to_string(t_sc->dtype);
                return false;
            }
        }
    }

    auto check_f32 = [&](const gguf_tensor_ref * t, const std::string & name) -> bool {
        if (!t) return false;
        if (t->dtype != Q4M_TYPE_F32) {
            err = "tensor " + name + " must be F32 (got dtype " + std::to_string(t->dtype) + ")";
            return false;
        }
        return true;
    };
    auto check_embd = [&](const gguf_tensor_ref * t, const std::string & name) -> bool {
        if (!t) return false;
        if (t->dtype != Q4M_TYPE_Q8_0 && t->dtype != Q4M_TYPE_Q6_K) {
            err = "tensor " + name + " must be Q8_0 or Q6_K (got dtype " + std::to_string(t->dtype) + ")";
            return false;
        }
        return true;
    };
    auto check_float_w = [&](const gguf_tensor_ref * t, const std::string & name) -> bool {
        if (!t) return false;
        if (t->dtype != Q4M_TYPE_F32 && t->dtype != Q4M_TYPE_BF16 && t->dtype != Q4M_TYPE_F16) {
            err = "tensor " + name + " must be F32/BF16/F16 (got dtype " + std::to_string(t->dtype) + ")";
            return false;
        }
        return true;
    };

    const auto * t_tok = req_t("token_embd.weight");
    if (!check_embd(t_tok, "token_embd.weight")) return false;
    plans.embd.add_tensor(*t_tok, out.tok_embd);

    if (const auto * t_out = find_t("output.weight")) {
        if (!check_embd(t_out, "output.weight")) return false;
        plans.embd.add_tensor(*t_out, out.output);
    } else {
        out.output = out.tok_embd;
    }

    // Final HC head mixer
    {
        const auto * t_hn = req_t("output_hc_norm.weight");
        const auto * t_hd = req_t("output_hc_down.weight");
        const auto * t_hu = req_t("output_hc_up.weight");
        if (!check_f32(t_hn, "output_hc_norm.weight") || !t_hd || !t_hu) return false;
        plans.trunk.add_tensor(*t_hn, out.hc_head.norm);
        plans.trunk.add_tensor(*t_hd, out.hc_head.down_inject);
        plans.trunk.add_tensor(*t_hu, out.hc_head.up);
        out.hc_head.has_merged = false;
        out.hc_head.has_inject = false;
    }

    auto load_hc = [&](const std::string & prefix, hc_weights & hc) -> bool {
        const auto * t_norm = req_t(prefix + "_norm.weight");
        const auto * t_up   = req_t(prefix + "_up.weight");
        if (!check_f32(t_norm, prefix + "_norm.weight") || !t_up) return false;
        plans.trunk.add_tensor(*t_norm, hc.norm);
        plans.trunk.add_tensor(*t_up,   hc.up);
        hc.has_inject = true;
        if (const auto * t_di = find_t(prefix + "_down_inject.weight")) {
            plans.trunk.add_tensor(*t_di, hc.down_inject);
            hc.has_merged = true;
        } else {
            const auto * t_d = req_t(prefix + "_down.weight");
            const auto * t_i = req_t(prefix + "_inject.weight");
            if (!t_d || !t_i) return false;
            if (t_d->dtype == t_i->dtype && t_d->ne0 == t_i->ne0) {
                if (!plans.trunk.add_concat({ t_d, t_i }, hc.down_inject, err)) return false;
                hc.has_merged = true;
            } else {
                plans.trunk.add_tensor(*t_d, hc.down_inject);
                plans.trunk.add_tensor(*t_i, hc.inject);
                hc.has_merged = false;
            }
        }
        return true;
    };

    auto load_full_attn = [&](const std::string & p, layer_weights & lw) -> bool {
        if (const auto * qkv = find_t(p + "attn_qkv.weight")) {
            plans.trunk.add_tensor(*qkv, lw.wqkvg);
        } else {
            const auto * wq = req_t(p + "attn_q.weight");
            const auto * wk = req_t(p + "attn_k.weight");
            const auto * wv = req_t(p + "attn_v.weight");
            if (!wq || !wk || !wv) return false;
            if (!plans.trunk.add_concat({ wq, wk, wv }, lw.wqkvg, err)) return false;
        }
        const auto * qn  = req_t(p + "attn_q_norm.weight");
        const auto * kn  = req_t(p + "attn_k_norm.weight");
        const auto * wo  = req_t(p + "attn_output.weight");
        const auto * iqp = req_t(p + "indexer.q_proj.weight");
        const auto * ikp = req_t(p + "indexer.k_proj.weight");
        const auto * iqn = req_t(p + "indexer.q_norm.weight");
        const auto * ikn = req_t(p + "indexer.k_norm.weight");
        if (!check_f32(qn, p + "attn_q_norm.weight") || !check_f32(kn, p + "attn_k_norm.weight") ||
            !wo || !iqp || !ikp ||
            !check_f32(iqn, p + "indexer.q_norm.weight") || !check_f32(ikn, p + "indexer.k_norm.weight")) {
            return false;
        }
        plans.trunk.add_tensor(*qn,  lw.attn_q_norm);
        plans.trunk.add_tensor(*kn,  lw.attn_k_norm);
        plans.trunk.add_tensor(*wo,  lw.wo);
        plans.trunk.add_tensor(*iqp, lw.index_q_proj);
        plans.trunk.add_tensor(*ikp, lw.index_k_proj);
        plans.trunk.add_tensor(*iqn, lw.index_q_norm);
        plans.trunk.add_tensor(*ikn, lw.index_k_norm);
        return true;
    };

    auto load_moe = [&](const std::string & p, layer_weights & lw, arena_planner & exp_plan, expert_file_desc & desc) -> bool {
        const auto * rtr = req_t(p + "ffn_gate_inp.weight");
        const auto * shw = req_t(p + "ffn_gate_inp_shexp.weight");
        const auto * shg = req_t(p + "ffn_gate_shexp.weight");
        const auto * shu = req_t(p + "ffn_up_shexp.weight");
        const auto * shd = req_t(p + "ffn_down_shexp.weight");
        if (!check_float_w(rtr, p + "ffn_gate_inp.weight") ||
            !check_float_w(shw, p + "ffn_gate_inp_shexp.weight") ||
            !shg || !shu || !shd) {
            return false;
        }
        plans.trunk.add_tensor(*rtr, lw.moe_router);
        plans.trunk.add_tensor(*shw, lw.moe_sh_gate_w);
        plans.trunk.add_tensor(*shg, lw.moe_sh_gate);
        plans.trunk.add_tensor(*shu, lw.moe_sh_up);
        plans.trunk.add_tensor(*shd, lw.moe_sh_down);

        desc = {};
        desc.is_repacked = false;
        if (const auto * gu = find_t(p + "ffn_gate_up_exps.weight")) {
            exp_plan.add_expert_tensor(*gu, lw.moe_gate_exps);
            lw.moe_merged_gu     = true;
            desc.is_merged_gu    = true;
            desc.gate_file_idx   = gu->file_idx;
            desc.gate_file_off   = gu->file_off;
            desc.gate_dtype      = gu->dtype;
            desc.gate_ne0        = gu->ne0;
            desc.gate_ne1        = (uint32_t) gu->ne1;
            desc.gate_exp_bytes  = dtype_row_bytes(gu->dtype, gu->ne0) * (size_t) gu->ne1;
        } else {
            const auto * ge = req_t(p + "ffn_gate_exps.weight");
            const auto * ue = req_t(p + "ffn_up_exps.weight");
            if (!ge || !ue) return false;
            exp_plan.add_expert_tensor(*ge, lw.moe_gate_exps);
            exp_plan.add_expert_tensor(*ue, lw.moe_up_exps);
            lw.moe_merged_gu     = false;
            desc.is_merged_gu    = false;
            desc.gate_file_idx   = ge->file_idx;
            desc.gate_file_off   = ge->file_off;
            desc.gate_dtype      = ge->dtype;
            desc.gate_ne0        = ge->ne0;
            desc.gate_ne1        = (uint32_t) ge->ne1;
            desc.gate_exp_bytes  = dtype_row_bytes(ge->dtype, ge->ne0) * (size_t) ge->ne1;
            desc.up_file_idx     = ue->file_idx;
            desc.up_file_off     = ue->file_off;
            desc.up_dtype        = ue->dtype;
            desc.up_ne0          = ue->ne0;
            desc.up_ne1          = (uint32_t) ue->ne1;
            desc.up_exp_bytes    = dtype_row_bytes(ue->dtype, ue->ne0) * (size_t) ue->ne1;
        }
        const auto * de = req_t(p + "ffn_down_exps.weight");
        if (!de) return false;
        exp_plan.add_expert_tensor(*de, lw.moe_down_exps);
        desc.down_file_idx  = de->file_idx;
        desc.down_file_off  = de->file_off;
        desc.down_dtype     = de->dtype;
        desc.down_ne0       = de->ne0;
        desc.down_ne1       = (uint32_t) de->ne1;
        desc.down_exp_bytes = dtype_row_bytes(de->dtype, de->ne0) * (size_t) de->ne1;

        desc.slot_up_off    = desc.is_merged_gu ? 0u : (uint32_t) q4m_align256(desc.gate_exp_bytes);
        desc.slot_down_off  = (uint32_t) q4m_align256(desc.is_merged_gu
                                  ? desc.gate_exp_bytes
                                  : ((size_t) desc.slot_up_off + desc.up_exp_bytes));
        desc.slot_exp_bytes = (uint32_t) q4m_align256((size_t) desc.slot_down_off + desc.down_exp_bytes);
        desc.ring_gate_off  = lw.moe_gate_exps.off;
        desc.ring_up_off    = lw.moe_up_exps.off;
        desc.ring_down_off  = lw.moe_down_exps.off;
        desc.ring_bytes     = q4m_align256(exp_plan.cursor);
        return true;
    };

    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        auto & lw = out.layers[il];
        lw.is_gdn = q4m_is_gdn_layer(il);
        lw.is_ple = out.ple.enabled && (il == out.ple.layer_idx);
        const std::string p = "blk." + std::to_string(il) + ".";

        if (!load_hc(p + "hc_attn", lw.hc_attn)) return false;
        if (!load_hc(p + "hc_ffn",  lw.hc_ffn))  return false;

        if (lw.is_ple) {
            const auto * pk  = req_t(p + "ple_key.weight");
            const auto * pv  = req_t(p + "ple_value.weight");
            const auto * pnk = req_t(p + "ple_norm_key.weight");
            const auto * pnq = req_t(p + "ple_norm_query.weight");
            const auto * pnc = req_t(p + "ple_norm_conv.weight");
            const auto * pc1 = req_t(p + "ple_conv1d.weight");
            if (!pk || !pv ||
                !check_f32(pnk, p + "ple_norm_key.weight") ||
                !check_f32(pnq, p + "ple_norm_query.weight") ||
                !check_f32(pnc, p + "ple_norm_conv.weight") ||
                !pc1) {
                return false;
            }
            if (pc1->dtype != Q4M_TYPE_F16 && pc1->dtype != Q4M_TYPE_F32) {
                err = "tensor " + p + "ple_conv1d.weight must be F16 or F32 (got dtype " + std::to_string(pc1->dtype) + ")";
                return false;
            }
            plans.trunk.add_tensor(*pk,  lw.ple_key);
            plans.trunk.add_tensor(*pv,  lw.ple_value);
            plans.trunk.add_tensor(*pnk, lw.ple_norm_key);
            plans.trunk.add_tensor(*pnq, lw.ple_norm_query);
            plans.trunk.add_tensor(*pnc, lw.ple_norm_conv);
            plans.trunk.add_tensor(*pc1, lw.ple_conv1d);
        }

        if (lw.is_gdn) {
            if (const auto * qkvz = find_t(p + "attn_qkv_gate.weight")) {
                plans.trunk.add_tensor(*qkvz, lw.wqkvz);
            } else {
                const auto * qkv = req_t(p + "attn_qkv.weight");
                const auto * z   = req_t(p + "attn_gate.weight");
                if (!qkv || !z) return false;
                if (!plans.trunk.add_concat({ qkv, z }, lw.wqkvz, err)) return false;
            }

            if (const auto * ba = find_t(p + "ssm_beta_alpha.weight")) {
                plans.trunk.add_tensor(*ba, lw.wba);
            } else {
                const auto * b = req_t(p + "ssm_beta.weight");
                const auto * a = req_t(p + "ssm_alpha.weight");
                if (!b || !a) return false;
                // [beta, alpha] order matching qwen4exp.cpp
                if (!plans.trunk.add_concat({ b, a }, lw.wba, err)) return false;
            }

            const auto * cv = req_t(p + "ssm_conv1d.weight");
            const auto * sa = req_t(p + "ssm_a");
            const auto * dt = req_t(p + "ssm_dt.bias");
            const auto * sn = req_t(p + "ssm_norm.weight");
            const auto * so = req_t(p + "ssm_out.weight");
            if (!check_f32(cv, p + "ssm_conv1d.weight") ||
                !check_f32(sa, p + "ssm_a") ||
                !check_f32(dt, p + "ssm_dt.bias") ||
                !check_f32(sn, p + "ssm_norm.weight") || !so) {
                return false;
            }
            plans.trunk.add_tensor(*cv, lw.ssm_conv1d);
            plans.trunk.add_tensor(*sa, lw.ssm_a);
            plans.trunk.add_tensor(*dt, lw.ssm_dt);
            plans.trunk.add_tensor(*sn, lw.ssm_norm);
            plans.trunk.add_tensor(*so, lw.ssm_out);
        } else {
            if (!load_full_attn(p, lw)) return false;
        }

        if (!load_moe(p, lw, plans.exps[il], out.exp_desc[il])) return false;
    }

    out.has_mtp = false;
    if (load_mtp) {
        if (const auto * t_eh = find_t("blk.40.nextn.eh_proj.weight")) {
            const std::string p = "blk.40.";
            auto & mw = out.mtp;
            auto & lw = mw.layer;
            lw.is_gdn = false;
            lw.is_ple = false;

            const auto * t_en  = req_t(p + "nextn.enorm.weight");
            const auto * t_hn  = req_t(p + "nextn.hnorm.weight");
            const auto * t_hhn = req_t(p + "nextn.hc_head_norm.weight");
            const auto * t_hhd = req_t(p + "nextn.hc_head_down.weight");
            const auto * t_hhu = req_t(p + "nextn.hc_head_up.weight");
            if (!check_f32(t_en, p + "nextn.enorm.weight") ||
                !check_f32(t_hn, p + "nextn.hnorm.weight") ||
                !check_f32(t_hhn, p + "nextn.hc_head_norm.weight") ||
                !t_hhd || !t_hhu) {
                return false;
            }

            plans.trunk.add_tensor(*t_eh,  mw.eh_proj);
            plans.trunk.add_tensor(*t_en,  mw.enorm);
            plans.trunk.add_tensor(*t_hn,  mw.hnorm);
            plans.trunk.add_tensor(*t_hhn, mw.hc_head.norm);
            plans.trunk.add_tensor(*t_hhd, mw.hc_head.down_inject);
            plans.trunk.add_tensor(*t_hhu, mw.hc_head.up);
            mw.hc_head.has_merged = false;
            mw.hc_head.has_inject = false;

            if (!load_hc(p + "hc_attn", lw.hc_attn)) return false;
            if (!load_hc(p + "hc_ffn",  lw.hc_ffn))  return false;
            if (!load_full_attn(p, lw))              return false;
            if (!load_moe(p, lw, plans.mtp_exp, out.exp_desc[Q4M_N_LAYER])) return false;

            out.has_mtp = true;
        }
    }

    return true;
}

bool validate_slice_2d(
        const tensor_slice & sl,
        size_t               arena_bytes,
        uint32_t             exp_ne0,
        uint32_t             exp_ne1,
        uint32_t             n_exp,
        bool              (* dtype_ok)(uint32_t),
        const std::string  & name,
        std::string        & err) {
    if (!dtype_ok(sl.dtype)) {
        err = "invalid dtype " + std::to_string(sl.dtype) + " for tensor " + name;
        return false;
    }
    if (sl.ne0 != exp_ne0 || sl.ne1 != exp_ne1) {
        err = "invalid shape [" + std::to_string(sl.ne0) + ", " + std::to_string(sl.ne1) +
              "] for tensor " + name + " (expected [" + std::to_string(exp_ne0) + ", " + std::to_string(exp_ne1) + "])";
        return false;
    }
    const size_t rb = dtype_row_bytes(sl.dtype, sl.ne0);
    if (rb == 0u) {
        err = "unaligned ne0 " + std::to_string(sl.ne0) + " for dtype " + std::to_string(sl.dtype) + " in " + name;
        return false;
    }
    const uint64_t total_rows = (uint64_t) sl.ne1 * (uint64_t) n_exp;
    if (total_rows > SIZE_MAX / rb) {
        err = "slice size overflow for tensor " + name;
        return false;
    }
    if ((sl.off & 255u) != 0u) {
        err = "unaligned slice offset " + std::to_string(sl.off) + " for tensor " + name;
        return false;
    }
    const size_t nbytes = rb * (size_t) total_rows;
    if (sl.off > arena_bytes || nbytes > arena_bytes - (size_t) sl.off) {
        err = "slice out of arena bounds for tensor " + name;
        return false;
    }
    return true;
}

bool validate_slice_elems(
        const tensor_slice & sl,
        size_t               arena_bytes,
        uint64_t             exp_elems,
        bool              (* dtype_ok)(uint32_t),
        const std::string  & name,
        std::string        & err) {
    if (!dtype_ok(sl.dtype)) {
        err = "invalid dtype " + std::to_string(sl.dtype) + " for tensor " + name;
        return false;
    }
    if (sl.ne0 == 0u || sl.ne1 == 0u || (uint64_t) sl.ne0 * (uint64_t) sl.ne1 != exp_elems) {
        err = "invalid element count for tensor " + name;
        return false;
    }
    const size_t rb = dtype_row_bytes(sl.dtype, sl.ne0);
    if (rb == 0u || (uint64_t) sl.ne1 > SIZE_MAX / rb) {
        err = "invalid slice byte size for tensor " + name;
        return false;
    }
    if ((sl.off & 255u) != 0u) {
        err = "unaligned slice offset " + std::to_string(sl.off) + " for tensor " + name;
        return false;
    }
    const size_t nbytes = rb * (size_t) sl.ne1;
    if (sl.off > arena_bytes || nbytes > arena_bytes - (size_t) sl.off) {
        err = "slice out of arena bounds for tensor " + name;
        return false;
    }
    return true;
}

bool validate_hc_weights(
        const hc_weights  & hc,
        size_t              trunk_bytes,
        bool                exp_has_inject,
        const std::string & prefix,
        std::string       & err) {
    if (hc.has_inject != exp_has_inject) {
        err = "invalid has_inject flag for " + prefix;
        return false;
    }
    if (!validate_slice_elems(hc.norm, trunk_bytes, Q4M_HC_DIM, dtype_is_f32, prefix + "_norm", err)) return false;
    if (!validate_slice_2d(hc.up, trunk_bytes, Q4M_HC_LR, Q4M_HC_DIM, 1u, dtype_supported, prefix + "_up", err)) return false;
    if (hc.has_inject) {
        if (hc.has_merged) {
            if (!validate_slice_2d(hc.down_inject, trunk_bytes, Q4M_HC_DIM, Q4M_HC_DOWN_INJ_DIM, 1u, dtype_supported, prefix + "_down_inject", err)) return false;
        } else {
            if (!validate_slice_2d(hc.down_inject, trunk_bytes, Q4M_HC_DIM, Q4M_HC_LR, 1u, dtype_supported, prefix + "_down", err)) return false;
            if (!validate_slice_2d(hc.inject, trunk_bytes, Q4M_HC_DIM, Q4M_HC_MULT, 1u, dtype_supported, prefix + "_inject", err)) return false;
        }
    } else {
        if (hc.has_merged) {
            err = "unexpected merged down_inject for " + prefix;
            return false;
        }
        if (!validate_slice_2d(hc.down_inject, trunk_bytes, Q4M_HC_DIM, Q4M_HC_LR, 1u, dtype_supported, prefix + "_down", err)) return false;
    }
    return true;
}

bool validate_layer_weights(
        const layer_weights & lw,
        size_t                trunk_bytes,
        size_t                exp_bytes,
        bool                  exp_is_gdn,
        bool                  exp_is_ple,
        const std::string   & p,
        std::string         & err) {
    if (lw.is_gdn != exp_is_gdn || lw.is_ple != exp_is_ple) {
        err = "invalid layer flags for " + p;
        return false;
    }
    if (!validate_hc_weights(lw.hc_attn, trunk_bytes, true, p + "hc_attn", err)) return false;
    if (!validate_hc_weights(lw.hc_ffn,  trunk_bytes, true, p + "hc_ffn",  err)) return false;

    if (lw.is_ple) {
        if (!validate_slice_2d(lw.ple_key,        trunk_bytes, Q4M_N_EMBD, Q4M_HC_DIM, 1u, dtype_supported,   p + "ple_key",        err)) return false;
        if (!validate_slice_2d(lw.ple_value,      trunk_bytes, Q4M_N_EMBD, Q4M_N_EMBD, 1u, dtype_supported,   p + "ple_value",      err)) return false;
        if (!validate_slice_elems(lw.ple_norm_key,   trunk_bytes, Q4M_HC_DIM, dtype_is_f32, p + "ple_norm_key",   err)) return false;
        if (!validate_slice_elems(lw.ple_norm_query, trunk_bytes, Q4M_HC_DIM, dtype_is_f32, p + "ple_norm_query", err)) return false;
        if (!validate_slice_elems(lw.ple_norm_conv,  trunk_bytes, Q4M_HC_DIM, dtype_is_f32, p + "ple_norm_conv",  err)) return false;
        if (!validate_slice_elems(lw.ple_conv1d,     trunk_bytes, 4u * Q4M_HC_DIM, dtype_is_ple_conv, p + "ple_conv1d", err)) return false;
    }

    if (lw.is_gdn) {
        if (!validate_slice_2d(lw.wqkvz,      trunk_bytes, Q4M_N_EMBD, Q4M_GDN_QKVZ_DIM, 1u, dtype_supported, p + "wqkvz",      err)) return false;
        if (!validate_slice_2d(lw.wba,        trunk_bytes, Q4M_N_EMBD, Q4M_GDN_BA_DIM,   1u, dtype_supported, p + "wba",        err)) return false;
        if (!validate_slice_2d(lw.ssm_conv1d, trunk_bytes, 4u, Q4M_GDN_CONV_CH,          1u, dtype_is_f32,    p + "ssm_conv1d", err)) return false;
        if (!validate_slice_2d(lw.ssm_a,      trunk_bytes, Q4M_GDN_V_HEADS,  1u,         1u, dtype_is_f32,    p + "ssm_a",      err)) return false;
        if (!validate_slice_2d(lw.ssm_dt,     trunk_bytes, Q4M_GDN_V_HEADS,  1u,         1u, dtype_is_f32,    p + "ssm_dt",     err)) return false;
        if (!validate_slice_2d(lw.ssm_norm,   trunk_bytes, Q4M_GDN_HEAD_DIM, 1u,         1u, dtype_is_f32,    p + "ssm_norm",   err)) return false;
        if (!validate_slice_2d(lw.ssm_out,    trunk_bytes, Q4M_GDN_D_INNER,  Q4M_N_EMBD, 1u, dtype_supported, p + "ssm_out",    err)) return false;
    } else {
        if (!validate_slice_2d(lw.wqkvg,        trunk_bytes, Q4M_N_EMBD, Q4M_ATTN_QKVG_DIM, 1u, dtype_supported, p + "wqkvg",        err)) return false;
        if (!validate_slice_2d(lw.attn_q_norm,  trunk_bytes, Q4M_ATTN_HEAD_DIM, 1u,         1u, dtype_is_f32,    p + "attn_q_norm",  err)) return false;
        if (!validate_slice_2d(lw.attn_k_norm,  trunk_bytes, Q4M_ATTN_HEAD_DIM, 1u,         1u, dtype_is_f32,    p + "attn_k_norm",  err)) return false;
        if (!validate_slice_2d(lw.wo,           trunk_bytes, Q4M_ATTN_N_HEAD * Q4M_ATTN_HEAD_DIM, Q4M_N_EMBD, 1u, dtype_supported, p + "wo", err)) return false;
        if (!validate_slice_2d(lw.index_q_proj, trunk_bytes, Q4M_N_EMBD, Q4M_IDX_Q_DIM,     1u, dtype_supported, p + "index_q_proj", err)) return false;
        if (!validate_slice_2d(lw.index_k_proj, trunk_bytes, Q4M_N_EMBD, Q4M_IDX_HEAD_DIM,  1u, dtype_supported, p + "index_k_proj", err)) return false;
        if (!validate_slice_2d(lw.index_q_norm, trunk_bytes, Q4M_IDX_HEAD_DIM, 1u,          1u, dtype_is_f32,    p + "index_q_norm", err)) return false;
        if (!validate_slice_2d(lw.index_k_norm, trunk_bytes, Q4M_IDX_HEAD_DIM, 1u,          1u, dtype_is_f32,    p + "index_k_norm", err)) return false;
    }

    if (!validate_slice_2d(lw.moe_router,    trunk_bytes, Q4M_N_EMBD, Q4M_N_EXPERT,   1u, dtype_is_float_w, p + "moe_router",    err)) return false;
    if (!validate_slice_2d(lw.moe_sh_gate_w, trunk_bytes, Q4M_N_EMBD, 1u,             1u, dtype_is_float_w, p + "moe_sh_gate_w", err)) return false;
    if (!validate_slice_2d(lw.moe_sh_gate,   trunk_bytes, Q4M_N_EMBD, Q4M_N_FF_SHEXP, 1u, dtype_supported,  p + "moe_sh_gate",   err)) return false;
    if (!validate_slice_2d(lw.moe_sh_up,     trunk_bytes, Q4M_N_EMBD, Q4M_N_FF_SHEXP, 1u, dtype_supported,  p + "moe_sh_up",     err)) return false;
    if (!validate_slice_2d(lw.moe_sh_down,   trunk_bytes, Q4M_N_FF_SHEXP, Q4M_N_EMBD, 1u, dtype_supported,  p + "moe_sh_down",   err)) return false;

    if (lw.moe_merged_gu) {
        if (!validate_slice_2d(lw.moe_gate_exps, exp_bytes, Q4M_N_EMBD, Q4M_N_FF_EXP * 2u, Q4M_N_EXPERT, dtype_supported, p + "moe_gate_up_exps", err)) return false;
    } else {
        if (!validate_slice_2d(lw.moe_gate_exps, exp_bytes, Q4M_N_EMBD, Q4M_N_FF_EXP, Q4M_N_EXPERT, dtype_supported, p + "moe_gate_exps", err)) return false;
        if (!validate_slice_2d(lw.moe_up_exps,   exp_bytes, Q4M_N_EMBD, Q4M_N_FF_EXP, Q4M_N_EXPERT, dtype_supported, p + "moe_up_exps",   err)) return false;
    }
    if (!validate_slice_2d(lw.moe_down_exps, exp_bytes, Q4M_N_FF_EXP, Q4M_N_EMBD, Q4M_N_EXPERT, dtype_supported, p + "moe_down_exps", err)) return false;
    return true;
}

bool validate_model_weights(
        const model_weights   & w,
        size_t                  embd_bytes,
        size_t                  trunk_bytes,
        const size_t            exp_bytes[Q4M_N_LAYER],
        size_t                  mtp_exp_bytes,
        const gguf_tensor_ref * t_ple,
        const gguf_tensor_ref * t_mtp_q4,
        std::string           & err) {
    if (!std::isfinite(w.rms_eps) || w.rms_eps <= 0.0f) {
        err = "invalid rms_eps in model metadata";
        return false;
    }
    if (!std::isfinite(w.expert_weights_scale) || w.expert_weights_scale <= 0.0f) {
        err = "invalid expert_weights_scale in model metadata";
        return false;
    }
    if (w.ple.enabled) {
        if (w.ple.layer_idx >= Q4M_N_LAYER) {
            err = "invalid PLE layer_idx: " + std::to_string(w.ple.layer_idx);
            return false;
        }
        if (w.ple.ngram_size != Q4M_PLE_NGRAM_SIZE ||
            w.ple.n_heads != Q4M_PLE_N_HEADS ||
            w.ple.head_dim != Q4M_PLE_HEAD_DIM ||
            w.ple.heads_per_ngram == 0u ||
            (w.ple.ngram_size - 1u) * w.ple.heads_per_ngram != w.ple.n_heads) {
            err = "unsupported PLE geometry in manifest/metadata";
            return false;
        }
        if (!dtype_is_ple_table(w.ple.table_dtype)) {
            err = "unsupported PLE table_dtype: " + std::to_string(w.ple.table_dtype);
            return false;
        }
        if (!std::isfinite(w.ple.table_scale)) {
            err = "invalid PLE table_scale";
            return false;
        }
        for (uint32_t h = 0; h < w.ple.n_heads; ++h) {
            if (w.ple.head_vocab_sizes[h] == 0u) {
                err = "invalid PLE head_vocab_sizes[" + std::to_string(h) + "] == 0";
                return false;
            }
        }
        if (!t_ple) {
            err = "missing per_layer_token_embd.weight";
            return false;
        }
        const size_t ple_rb = dtype_row_bytes(w.ple.table_dtype, w.ple.head_dim);
        if (ple_rb == 0u || w.ple.table_rows == 0u || t_ple->dtype != w.ple.table_dtype ||
            t_ple->ne0 != w.ple.head_dim || w.ple.table_rows > SIZE_MAX / ple_rb ||
            ple_rb * (size_t) w.ple.table_rows > t_ple->nbytes) {
            err = "PLE table tensor does not match PLE config";
            return false;
        }
    }

    if (!validate_slice_2d(w.tok_embd, embd_bytes, Q4M_N_EMBD, Q4M_N_VOCAB, 1u, dtype_is_embd, "token_embd.weight", err)) return false;
    if (!validate_slice_2d(w.output,   embd_bytes, Q4M_N_EMBD, Q4M_N_VOCAB, 1u, dtype_is_embd, "output.weight",     err)) return false;
    if (!validate_hc_weights(w.hc_head, trunk_bytes, false, "output_hc", err)) return false;

    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool exp_ple = w.ple.enabled && (il == w.ple.layer_idx);
        if (!validate_layer_weights(w.layers[il], trunk_bytes, exp_bytes[il], q4m_is_gdn_layer(il), exp_ple, p, err)) {
            return false;
        }
    }

    if (w.has_mtp) {
        const std::string p = "blk.40.";
        if (!validate_slice_2d(w.mtp.eh_proj, trunk_bytes, Q4M_N_EMBD * 2u, Q4M_N_EMBD, 1u, dtype_supported, p + "nextn.eh_proj", err)) return false;
        if (!validate_slice_2d(w.mtp.enorm,   trunk_bytes, Q4M_N_EMBD, 1u, 1u, dtype_is_f32, p + "nextn.enorm", err)) return false;
        if (!validate_slice_elems(w.mtp.hnorm, trunk_bytes, Q4M_HC_DIM, dtype_is_f32, p + "nextn.hnorm", err)) return false;
        if (!validate_hc_weights(w.mtp.hc_head, trunk_bytes, false, p + "nextn.hc_head", err)) return false;
        if (!validate_layer_weights(w.mtp.layer, trunk_bytes, mtp_exp_bytes, false, false, p, err)) return false;
        if (t_mtp_q4 && t_mtp_q4->nbytes < Q4M_MTP_Q4_QS_BYTES + Q4M_MTP_Q4_SC_BYTES) {
            err = "repacked q4m.arena.mtp_out_q4 is smaller than required Q4_0 output table";
            return false;
        }
    }

    return true;
}

void fill_exp_desc_repacked(
        const layer_weights   & lw,
        const gguf_tensor_ref * t_arena,
        expert_file_desc      & desc) {
    desc = {};
    desc.is_repacked    = true;
    desc.is_merged_gu   = lw.moe_merged_gu;
    desc.gate_file_idx  = t_arena->file_idx;
    desc.up_file_idx    = t_arena->file_idx;
    desc.down_file_idx  = t_arena->file_idx;
    desc.arena_file_off = t_arena->file_off;
    desc.arena_bytes    = t_arena->nbytes;

    desc.gate_dtype     = lw.moe_gate_exps.dtype;
    desc.gate_ne0       = lw.moe_gate_exps.ne0;
    desc.gate_ne1       = lw.moe_gate_exps.ne1;
    desc.gate_exp_bytes = dtype_row_bytes(desc.gate_dtype, desc.gate_ne0) * (size_t) desc.gate_ne1;
    desc.gate_file_off  = t_arena->file_off + lw.moe_gate_exps.off;

    if (!lw.moe_merged_gu) {
        desc.up_dtype     = lw.moe_up_exps.dtype;
        desc.up_ne0       = lw.moe_up_exps.ne0;
        desc.up_ne1       = lw.moe_up_exps.ne1;
        desc.up_exp_bytes = dtype_row_bytes(desc.up_dtype, desc.up_ne0) * (size_t) desc.up_ne1;
        desc.up_file_off  = t_arena->file_off + lw.moe_up_exps.off;
    }

    desc.down_dtype     = lw.moe_down_exps.dtype;
    desc.down_ne0       = lw.moe_down_exps.ne0;
    desc.down_ne1       = lw.moe_down_exps.ne1;
    desc.down_exp_bytes = dtype_row_bytes(desc.down_dtype, desc.down_ne0) * (size_t) desc.down_ne1;
    desc.down_file_off  = t_arena->file_off + lw.moe_down_exps.off;

    desc.slot_up_off    = desc.is_merged_gu ? 0u : (uint32_t) q4m_align256(desc.gate_exp_bytes);
    desc.slot_down_off  = (uint32_t) q4m_align256(desc.is_merged_gu
                              ? desc.gate_exp_bytes
                              : ((size_t) desc.slot_up_off + desc.up_exp_bytes));
    desc.slot_exp_bytes = (uint32_t) q4m_align256((size_t) desc.slot_down_off + desc.down_exp_bytes);
    desc.ring_gate_off  = lw.moe_gate_exps.off;
    desc.ring_up_off    = lw.moe_up_exps.off;
    desc.ring_down_off  = lw.moe_down_exps.off;
    desc.ring_bytes     = t_arena->nbytes;
}

size_t parse_cache_size_mb(const char * str) {
    if (!str || str[0] == '\0') {
        return 0u;
    }
    char * end = nullptr;
    const double val = std::strtod(str, &end);
    if (end == str || !(val > 0.0) || !std::isfinite(val)) {
        return 0u;
    }
    while (*end == ' ' || *end == '\t') {
        ++end;
    }
    double mb = val; // bare number defaults to MiB (matching ggml-hexagon parse_size)
    if (*end == 'g' || *end == 'G') {
        mb = val * 1024.0;
    } else if (*end == 'm' || *end == 'M') {
        mb = val;
    } else if (*end == 'k' || *end == 'K') {
        mb = val / 1024.0;
    }
    return (mb >= 1.0) ? (size_t) mb : 1u;
}

void decide_streaming_mode(
        id<MTLDevice>   dev,
        size_t          non_expert_bytes,
        size_t          routed_exp_bytes,
        size_t          mtp_exp_bytes,
        model_weights & out) {
    constexpr size_t k_min_mb            = 512u;
    constexpr size_t k_max_mb            = 65536u;
    constexpr size_t k_resident_headroom = 4ull * 1024ull * 1024ull * 1024ull;
    constexpr size_t k_auto_margin       = 3ull * 1024ull * 1024ull * 1024ull;

    bool allow_resident = true;
    if (const char * env_res = std::getenv("LLAMA_DISTILLED_EXPERT_RESIDENT"); env_res && env_res[0] != '\0') {
        allow_resident = (std::atoi(env_res) != 0);
    }

    size_t explicit_mb = 0u;
    if (const char * env_sz = std::getenv("LLAMA_DISTILLED_EXPERT_CACHE_SIZE"); env_sz && env_sz[0] != '\0') {
        const size_t mb = parse_cache_size_mb(env_sz);
        if (mb > 0u) {
            explicit_mb = std::clamp<size_t>(mb, k_min_mb, k_max_mb);
        }
    }

    int pin_mtp_mode = 1; // 0 = stream, 1 = auto, 2 = always pin
    if (const char * env_pin = std::getenv("LLAMA_DISTILLED_PIN_MTP_EXPS"); env_pin && env_pin[0] != '\0') {
        pin_mtp_mode = std::atoi(env_pin);
    }

    const size_t max_ws = dev ? (size_t) [dev recommendedMaxWorkingSetSize] : 0u;
    const size_t full_model_bytes = non_expert_bytes + routed_exp_bytes + mtp_exp_bytes;
    const size_t all_exp_bytes    = routed_exp_bytes + mtp_exp_bytes;

    if (explicit_mb > 0u) {
        const size_t budget_bytes = explicit_mb * 1024ull * 1024ull;
        if (allow_resident && budget_bytes >= all_exp_bytes) {
            out.streaming_experts      = false;
            out.expert_cache_budget_mb = 0u;
        } else {
            out.streaming_experts      = true;
            out.expert_cache_budget_mb = explicit_mb;
        }
    } else if (allow_resident && max_ws > 0u && full_model_bytes + k_resident_headroom <= max_ws) {
        out.streaming_experts      = false;
        out.expert_cache_budget_mb = 0u;
    } else {
        out.streaming_experts = true;
        size_t auto_mb = 8192u;
        if (max_ws > non_expert_bytes + k_auto_margin) {
            auto_mb = (max_ws - non_expert_bytes - k_auto_margin) / (1024ull * 1024ull);
        } else if (max_ws > 0u) {
            auto_mb = k_min_mb;
        }
        if (!allow_resident && max_ws > 0u && full_model_bytes + k_resident_headroom <= max_ws) {
            // Forced streaming on a large-RAM Mac with no explicit budget -> default 8192 MiB
            auto_mb = std::min<size_t>(8192u, auto_mb);
        }
        out.expert_cache_budget_mb = std::clamp<size_t>(auto_mb, k_min_mb, k_max_mb);
    }

    if (!out.has_mtp) {
        out.pin_mtp_exps = false;
    } else if (!out.streaming_experts) {
        out.pin_mtp_exps = true;
    } else if (pin_mtp_mode <= 0) {
        out.pin_mtp_exps = false;
    } else if (pin_mtp_mode >= 2) {
        out.pin_mtp_exps = true;
    } else {
        out.pin_mtp_exps = (out.expert_cache_budget_mb >= 4096u);
    }

    out.n_exp_layers = (out.has_mtp && !out.pin_mtp_exps) ? Q4M_MAX_EXP_LAYER : Q4M_N_LAYER;
}

bool open_nocache_files(
        const std::vector<std::string> & paths,
        std::vector<nocache_file>      & out_files,
        std::string                    & err) {
    out_files.clear();
    out_files.reserve(paths.size());
    for (const auto & p : paths) {
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "failed to open GGUF file for streaming: " + p;
            out_files.clear();
            return false;
        }
        ::fcntl(fd, F_NOCACHE, 1);
        ::fcntl(fd, F_RDAHEAD, 0);
        nocache_file nf;
        nf.fd   = fd;
        nf.path = p;
        out_files.push_back(std::move(nf));
    }
    return true;
}

bool load_repacked_qwen4_metal_weights(
        const parsed_meta                                      & meta,
        const std::unordered_map<std::string, gguf_tensor_ref> & tensors,
        const std::vector<std::string>                         & paths,
        const std::shared_ptr<std::vector<mapped_file>>        & holder,
        bool                                                     no_alloc,
        bool                                                     load_mtp,
        model_weights                                          & out,
        std::string                                            & err) {
    if (meta.manifest_bytes.size() != sizeof(q4m_repack_manifest)) {
        err = "invalid distilled.manifest size in repacked GGUF";
        return false;
    }
    q4m_repack_manifest mf;
    std::memcpy(&mf, meta.manifest_bytes.data(), sizeof(mf));
    if (mf.magic != Q4M_REPACK_MAGIC || mf.version != Q4M_REPACK_VERSION || mf.struct_size != sizeof(q4m_repack_manifest)) {
        err = "incompatible distilled.manifest header in repacked GGUF";
        return false;
    }

    out.rms_eps              = mf.rms_eps;
    out.expert_weights_scale = mf.expert_weights_scale;
    out.tok_embd             = mf.tok_embd;
    out.output               = mf.output;
    out.hc_head              = mf.hc_head;
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        out.layers[il] = mf.layers[il];
    }
    out.mtp = mf.mtp;
    out.ple = mf.ple;
    out.has_mtp = load_mtp && ((mf.flags & Q4M_FLAG_HAS_MTP) != 0);

    auto find_t = [&](const std::string & name) -> const gguf_tensor_ref * {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    };
    auto req_t = [&](const std::string & name) -> const gguf_tensor_ref * {
        const auto * r = find_t(name);
        if (!r) {
            err = "missing arena tensor in repacked GGUF: " + name;
        }
        return r;
    };

    const gguf_tensor_ref * t_embd  = req_t("q4m.arena.embd");
    const gguf_tensor_ref * t_trunk = req_t("q4m.arena.trunk");
    if (!t_embd || !t_trunk) return false;

    const gguf_tensor_ref * t_exps[Q4M_N_LAYER] = {};
    size_t routed_exp_bytes = 0;
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        t_exps[il] = req_t("q4m.arena.exp." + std::to_string(il));
        if (!t_exps[il]) return false;
        routed_exp_bytes += t_exps[il]->nbytes;
        fill_exp_desc_repacked(out.layers[il], t_exps[il], out.exp_desc[il]);
    }

    const gguf_tensor_ref * t_mtp_exp = nullptr;
    const gguf_tensor_ref * t_mtp_q4  = nullptr;
    if (out.has_mtp) {
        t_mtp_exp = req_t("q4m.arena.mtp_exp");
        if (!t_mtp_exp) return false;
        fill_exp_desc_repacked(out.mtp.layer, t_mtp_exp, out.exp_desc[Q4M_N_LAYER]);

        const bool want_q4 = ((mf.flags & Q4M_FLAG_HAS_MTP_Q4) != 0);
        if (want_q4) {
            t_mtp_q4 = find_t("q4m.arena.mtp_out_q4");
        }
    }

    const gguf_tensor_ref * t_ple = nullptr;
    out.ple_bytes = 0;
    if (out.ple.enabled) {
        t_ple = req_t("per_layer_token_embd.weight");
        if (!t_ple) return false;
        out.ple_bytes = q4m_align256(t_ple->nbytes);
    }

    size_t exp_sizes[Q4M_N_LAYER] = {};
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        exp_sizes[il] = t_exps[il]->nbytes;
    }
    const size_t mtp_exp_size = t_mtp_exp ? t_mtp_exp->nbytes : 0u;
    if (!validate_model_weights(out, t_embd->nbytes, t_trunk->nbytes, exp_sizes, mtp_exp_size, t_ple, t_mtp_q4, err)) {
        return false;
    }

    out.embd_bytes          = t_embd->nbytes;
    out.trunk_bytes         = t_trunk->nbytes;
    out.mtp_output_q4_bytes = t_mtp_q4 ? t_mtp_q4->nbytes : 0;
    out.is_repacked         = true;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    const size_t non_exp_bytes = out.embd_bytes + out.trunk_bytes + out.mtp_output_q4_bytes;
    decide_streaming_mode(dev, non_exp_bytes, routed_exp_bytes, mtp_exp_size, out);
    out.experts_bytes = out.streaming_experts
        ? ((out.has_mtp && out.pin_mtp_exps) ? mtp_exp_size : 0u)
        : (routed_exp_bytes + mtp_exp_size);

    if (no_alloc) {
        return true;
    }

    if (!dev) {
        err = "no Metal device available";
        return false;
    }
    out.device = dev;

    const size_t page_sz = (size_t) getpagesize();
    const size_t max_buf = (size_t) [dev maxBufferLength];
    auto wrap_nocopy = [&](const gguf_tensor_ref * r, const std::string & label) -> id<MTLBuffer> {
        if (r->nbytes == 0u || r->nbytes > max_buf) {
            err = "repacked arena " + label + " size exceeds Metal maxBufferLength";
            return nil;
        }
        if (((uintptr_t) r->ptr & (page_sz - 1u)) != 0 || (r->nbytes & (page_sz - 1u)) != 0) {
            err = "repacked arena " + label + " is not page-aligned for zero-copy Metal mmap";
            return nil;
        }
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:(void *) r->ptr
                                                   length:r->nbytes
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (!buf) {
            err = "newBufferWithBytesNoCopy failed for repacked arena " + label;
        }
        return buf;
    };

    out.embd_buf  = wrap_nocopy(t_embd,  "q4m.arena.embd");
    out.trunk_buf = wrap_nocopy(t_trunk, "q4m.arena.trunk");
    if (!out.embd_buf || !out.trunk_buf) {
        free_qwen4_35b_metal_weights(out);
        return false;
    }
    if (!out.streaming_experts) {
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            out.expert_bufs[il] = wrap_nocopy(t_exps[il], "q4m.arena.exp." + std::to_string(il));
            if (!out.expert_bufs[il]) {
                free_qwen4_35b_metal_weights(out);
                return false;
            }
        }
    } else {
        if (!open_nocache_files(paths, out.exp_files, err)) {
            free_qwen4_35b_metal_weights(out);
            return false;
        }
    }
    if (t_mtp_exp && (!out.streaming_experts || out.pin_mtp_exps)) {
        out.mtp_expert_buf = wrap_nocopy(t_mtp_exp, "q4m.arena.mtp_exp");
        if (!out.mtp_expert_buf) {
            free_qwen4_35b_metal_weights(out);
            return false;
        }
    }
    if (t_mtp_q4) {
        out.mtp_output_q4_buf = wrap_nocopy(t_mtp_q4, "q4m.arena.mtp_out_q4");
        if (!out.mtp_output_q4_buf) {
            free_qwen4_35b_metal_weights(out);
            return false;
        }
    }

    if (t_ple) {
        const uintptr_t p_lo = ((uintptr_t) t_ple->ptr) & ~(page_sz - 1u);
        const size_t p_len   = ((uintptr_t) t_ple->ptr + t_ple->nbytes - p_lo + page_sz - 1u) & ~(page_sz - 1u);
        madvise((void *) p_lo, p_len, MADV_RANDOM);
        out.ple_ptr = t_ple->ptr;
    }
    // Keep the mmap backing alive for all zero-copy Metal buffers + PLE pointer
    out.ple_mmap = holder;

    if (q4m_is_verbose()) {
        std::fprintf(stderr, "qwen4-metal: loaded metal-v1 mode=%s pinned=%.1f MiB (embd=%.1f trunk=%.1f exps=%.1f) budget=%zu MiB pin_mtp=%d max_ws=%.1f GiB\n",
                     out.streaming_experts ? "streaming" : "resident",
                     (double) (out.embd_bytes + out.trunk_bytes + out.experts_bytes + out.mtp_output_q4_bytes) / (1024.0 * 1024.0),
                     (double) out.embd_bytes / (1024.0 * 1024.0),
                     (double) out.trunk_bytes / (1024.0 * 1024.0),
                     (double) out.experts_bytes / (1024.0 * 1024.0),
                     out.expert_cache_budget_mb,
                     out.pin_mtp_exps ? 1 : 0,
                     (double) [dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0));
    }

    return true;
}

} // namespace

bool load_qwen4_35b_metal_weights(
        const std::string              & path_model,
        const std::vector<std::string> & splits,
        bool                             no_alloc,
        bool                             load_mtp,
        model_weights                  & out,
        std::string                    & err) {
    @autoreleasepool {
        auto holder = std::make_shared<std::vector<mapped_file>>();
        auto & files = *holder;
        std::vector<std::string> paths;
        if (!splits.empty()) {
            paths = splits;
        } else {
            paths.push_back(path_model);
        }

        std::unordered_map<std::string, gguf_tensor_ref> tensors;
        parsed_meta meta;

        files.reserve(paths.size());
        for (uint32_t fi = 0; fi < (uint32_t) paths.size(); ++fi) {
            mapped_file mf;
            if (!mf.open_readonly(paths[fi], err)) {
                return false;
            }
            if (!parse_gguf_file(mf, fi, tensors, meta, err)) {
                return false;
            }
            files.push_back(std::move(mf));
        }

        if (meta.soa_layout == Q4M_SOA_LAYOUT_VAL) {
            return load_repacked_qwen4_metal_weights(meta, tensors, paths, holder, no_alloc, load_mtp, out, err);
        }

        out.rms_eps              = meta.rms_eps;
        out.expert_weights_scale = meta.expert_weights_scale;
        out.ple                  = meta.ple;
        out.is_repacked          = false;

        planned_arenas plans;
        const gguf_tensor_ref * t_ple       = nullptr;
        const gguf_tensor_ref * t_ple_scale = nullptr;
        if (!plan_qwen4_metal_arenas(tensors, load_mtp, out, plans, t_ple, t_ple_scale, err)) {
            return false;
        }

        out.embd_bytes  = q4m_align256(plans.embd.cursor);
        out.trunk_bytes = q4m_align256(plans.trunk.cursor);
        size_t exp_sizes[Q4M_N_LAYER] = {};
        size_t routed_exp_bytes = 0;
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            exp_sizes[il] = q4m_align256(plans.exps[il].cursor);
            routed_exp_bytes += exp_sizes[il];
        }
        const size_t mtp_exp_size = out.has_mtp ? q4m_align256(plans.mtp_exp.cursor) : 0u;

        if (!validate_model_weights(out, out.embd_bytes, out.trunk_bytes, exp_sizes, mtp_exp_size, t_ple, nullptr, err)) {
            return false;
        }

        const bool build_mtp_q4 = out.has_mtp && out.output.dtype == Q4M_TYPE_Q8_0;
        out.mtp_output_q4_bytes = build_mtp_q4 ? q4m_align256(Q4M_MTP_Q4_QS_BYTES + Q4M_MTP_Q4_SC_BYTES) : 0;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        const size_t non_exp_bytes = out.embd_bytes + out.trunk_bytes + out.mtp_output_q4_bytes;
        decide_streaming_mode(dev, non_exp_bytes, routed_exp_bytes, mtp_exp_size, out);
        out.experts_bytes = out.streaming_experts
            ? ((out.has_mtp && out.pin_mtp_exps) ? mtp_exp_size : 0u)
            : (routed_exp_bytes + mtp_exp_size);

        if (no_alloc) {
            return true;
        }

        if (!dev) {
            err = "no Metal device available";
            return false;
        }
        out.device = dev;

        const size_t max_buf = (size_t) [dev maxBufferLength];
        auto alloc_buf = [&](size_t nb, const std::string & label) -> id<MTLBuffer> {
            if (nb == 0u || nb > max_buf) {
                err = "Metal buffer " + label + " size exceeds maxBufferLength";
                return nil;
            }
            id<MTLBuffer> buf = [dev newBufferWithLength:nb options:MTLResourceStorageModeShared];
            if (!buf) {
                err = "failed to allocate Metal buffer: " + label;
            }
            return buf;
        };

        out.embd_buf  = alloc_buf(out.embd_bytes,  "embd");
        out.trunk_buf = alloc_buf(out.trunk_bytes, "trunk");
        if (!out.embd_buf || !out.trunk_buf) {
            free_qwen4_35b_metal_weights(out);
            return false;
        }

        if (!out.streaming_experts) {
            for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
                out.expert_bufs[il] = alloc_buf(exp_sizes[il], "expert." + std::to_string(il));
                if (!out.expert_bufs[il]) {
                    free_qwen4_35b_metal_weights(out);
                    return false;
                }
            }
        } else {
            if (!open_nocache_files(paths, out.exp_files, err)) {
                free_qwen4_35b_metal_weights(out);
                return false;
            }
        }
        if (out.has_mtp && (!out.streaming_experts || out.pin_mtp_exps)) {
            out.mtp_expert_buf = alloc_buf(mtp_exp_size, "mtp_expert");
            if (!out.mtp_expert_buf) {
                free_qwen4_35b_metal_weights(out);
                return false;
            }
        }
        if (out.streaming_experts) {
            // Unmap full GGUF before reading weights so embd/trunk never fault pages into RSS
            const bool     has_ple      = (t_ple != nullptr);
            const uint32_t ple_file_idx = has_ple ? t_ple->file_idx : 0u;
            const uint64_t ple_file_off = has_ple ? t_ple->file_off : 0u;
            const size_t   ple_nbytes   = has_ple ? t_ple->nbytes   : 0u;
            files.clear();

            if (has_ple) {
                auto ple_holder = std::make_shared<std::vector<mapped_file>>();
                mapped_file pmf;
                const uint8_t * ple_ptr = nullptr;
                if (!pmf.open_range_readonly(paths[ple_file_idx], ple_file_off, ple_nbytes, ple_ptr, err)) {
                    free_qwen4_35b_metal_weights(out);
                    return false;
                }
                ple_holder->push_back(std::move(pmf));
                out.ple_ptr  = ple_ptr;
                out.ple_mmap = ple_holder;
            }

            // Flatten copy and chunked SoA repack work items across 8 F_NOCACHE pread workers
            struct nocache_item {
                bool      is_soa;
                uint32_t  file_idx;
                uint64_t  file_off;
                uint8_t * dst_a;
                uint8_t * dst_b;
                size_t    count; // nbytes for copy, n_blocks for soa
                uint32_t  qpb;
            };
            constexpr size_t k_soa_chunk_blocks = 131072u; // ~4.2 MiB for Q8_0, ~2.2 MiB for Q4_0/IQ4_NL
            std::vector<nocache_item> items;
            auto enqueue_plan = [&](const arena_planner & pl, uint8_t * dst) {
                for (const auto & op : pl.ops) {
                    items.push_back({ false, op.file_idx, op.file_off, dst + op.dst_off, nullptr, op.nbytes, 0u });
                }
                for (const auto & op : pl.soa_ops) {
                    const size_t blk_bytes = (size_t) op.qs_per_block + 2u;
                    for (size_t b0 = 0u; b0 < op.n_blocks; b0 += k_soa_chunk_blocks) {
                        const size_t nb = std::min(k_soa_chunk_blocks, op.n_blocks - b0);
                        items.push_back({
                            true, op.file_idx, op.file_off + (uint64_t) b0 * blk_bytes,
                            dst + op.dst_qs_off + b0 * op.qs_per_block,
                            dst + op.dst_d_off  + b0 * 2u,
                            nb, op.qs_per_block
                        });
                    }
                }
            };
            enqueue_plan(plans.embd,  (uint8_t *) [out.embd_buf contents]);
            enqueue_plan(plans.trunk, (uint8_t *) [out.trunk_buf contents]);
            if (out.has_mtp && out.mtp_expert_buf != nil) {
                enqueue_plan(plans.mtp_exp, (uint8_t *) [out.mtp_expert_buf contents]);
            }

            const unsigned n_threads = std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
            std::atomic<size_t> next_item { 0 };
            std::atomic<bool>   io_failed { false };
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (unsigned t = 0; t < n_threads; ++t) {
                workers.emplace_back([&]() {
                    std::vector<uint8_t> scratch;
                    for (;;) {
                        const size_t idx = next_item.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= items.size()) break;
                        const auto & it = items[idx];
                        const int fd = (it.file_idx < out.exp_files.size()) ? out.exp_files[it.file_idx].fd : -1;
                        if (!it.is_soa) {
                            if (!q4m_pread_exact(fd, it.dst_a, it.count, it.file_off)) {
                                io_failed.store(true, std::memory_order_relaxed);
                            }
                        } else {
                            const size_t nb_bytes = it.count * ((size_t) it.qpb + 2u);
                            if (scratch.size() < nb_bytes) {
                                scratch.resize(nb_bytes);
                            }
                            if (!q4m_pread_exact(fd, scratch.data(), nb_bytes, it.file_off)) {
                                io_failed.store(true, std::memory_order_relaxed);
                            } else {
                                q4m_repack_soa_blocks(it.dst_a, it.dst_b, scratch.data(), it.count, it.qpb);
                            }
                        }
                    }
                });
            }
            for (auto & th : workers) {
                th.join();
            }
            if (io_failed.load(std::memory_order_relaxed)) {
                err = "failed F_NOCACHE pread while loading vanilla GGUF";
                free_qwen4_35b_metal_weights(out);
                return false;
            }
        } else {
            if (t_ple) {
                const size_t page_sz = (size_t) getpagesize();
                const uintptr_t p_lo = ((uintptr_t) t_ple->ptr) & ~(page_sz - 1u);
                const size_t p_len   = ((uintptr_t) t_ple->ptr + t_ple->nbytes - p_lo + page_sz - 1u) & ~(page_sz - 1u);
                madvise((void *) p_lo, p_len, MADV_RANDOM);
                out.ple_ptr  = (const uint8_t *) t_ple->ptr;
                out.ple_mmap = holder;
            }

            // Parallelize materialization across 8 worker threads
            struct mat_job {
                const arena_planner * plan;
                uint8_t             * dst;
            };
            std::vector<mat_job> jobs;
            jobs.reserve(Q4M_N_LAYER + 3u);
            jobs.push_back({ &plans.embd,  (uint8_t *) [out.embd_buf contents] });
            jobs.push_back({ &plans.trunk, (uint8_t *) [out.trunk_buf contents] });
            for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
                jobs.push_back({ &plans.exps[il], (uint8_t *) [out.expert_bufs[il] contents] });
            }
            if (out.has_mtp && out.mtp_expert_buf != nil) {
                jobs.push_back({ &plans.mtp_exp, (uint8_t *) [out.mtp_expert_buf contents] });
            }

            const unsigned n_threads = std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
            std::atomic<size_t> next_job { 0 };
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (unsigned t = 0; t < n_threads; ++t) {
                workers.emplace_back([&]() {
                    for (;;) {
                        const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= jobs.size()) break;
                        jobs[idx].plan->materialize(jobs[idx].dst);
                    }
                });
            }
            for (auto & th : workers) {
                th.join();
            }
        }

        // Build Q4_0 shadow copy of output.weight for MTP draft only (target verify stays exact Q8_0)
        if (build_mtp_q4 && out.mtp_output_q4_bytes <= max_buf) {
            out.mtp_output_q4_buf = [dev newBufferWithLength:out.mtp_output_q4_bytes options:MTLResourceStorageModeShared];
            if (!out.mtp_output_q4_buf) {
                out.mtp_output_q4_bytes = 0;
            } else {
                const uint8_t * src_base = (const uint8_t *) [out.embd_buf contents] + out.output.off;
                uint8_t       * dst_base = (uint8_t       *) [out.mtp_output_q4_buf contents];
                build_mtp_output_q4(src_base, dst_base);
            }
        } else if (build_mtp_q4) {
            out.mtp_output_q4_bytes = 0;
        }

        if (q4m_is_verbose()) {
            std::fprintf(stderr, "qwen4-metal: loaded vanilla gguf mode=%s pinned=%.1f MiB (embd=%.1f trunk=%.1f exps=%.1f) budget=%zu MiB pin_mtp=%d max_ws=%.1f GiB\n",
                         out.streaming_experts ? "streaming" : "resident",
                         (double) (out.embd_bytes + out.trunk_bytes + out.experts_bytes + out.mtp_output_q4_bytes) / (1024.0 * 1024.0),
                         (double) out.embd_bytes / (1024.0 * 1024.0),
                         (double) out.trunk_bytes / (1024.0 * 1024.0),
                         (double) out.experts_bytes / (1024.0 * 1024.0),
                         out.expert_cache_budget_mb,
                         out.pin_mtp_exps ? 1 : 0,
                         (double) [dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0));
        }

        return true;
    }
}

void free_qwen4_35b_metal_weights(model_weights & w) {
    @autoreleasepool {
        w.embd_buf          = nil;
        w.trunk_buf         = nil;
        w.mtp_expert_buf    = nil;
        w.mtp_output_q4_buf = nil;
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            w.expert_bufs[il] = nil;
        }
        // Release mmap only after all zero-copy MTLBuffers referencing it are released
        w.ple_ptr = nullptr;
        w.ple_mmap.reset();
        w.exp_files.clear();
        w.device = nil;
    }
}

int32_t repack_qwen4_metal_gguf(
        const std::string & path_in,
        const std::string & path_out,
        const char        * /*options*/,
        std::string       & err) {
    mapped_file mf;
    if (!mf.open_readonly(path_in, err)) {
        return -1;
    }

    std::unordered_map<std::string, gguf_tensor_ref> tensors;
    parsed_meta meta;
    std::vector<raw_kv> src_kvs;
    if (!parse_gguf_file(mf, 0u, tensors, meta, err, &src_kvs)) {
        return -1;
    }

    if (meta.soa_layout == Q4M_SOA_LAYOUT_VAL) {
        return 1; // already repacked
    }

    model_weights mw;
    mw.rms_eps              = meta.rms_eps;
    mw.expert_weights_scale = meta.expert_weights_scale;
    mw.ple                  = meta.ple;

    planned_arenas plans;
    const gguf_tensor_ref * t_ple       = nullptr;
    const gguf_tensor_ref * t_ple_scale = nullptr;
    // Always include MTP weights in repacked GGUF when present in source
    if (!plan_qwen4_metal_arenas(tensors, /*load_mtp=*/true, mw, plans, t_ple, t_ple_scale, err)) {
        return -1;
    }

    size_t exp_sizes[Q4M_N_LAYER] = {};
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        exp_sizes[il] = q4m_align_up(plans.exps[il].cursor, Q4M_PAGE_ALIGN);
    }
    const size_t mtp_exp_size = mw.has_mtp ? q4m_align_up(plans.mtp_exp.cursor, Q4M_PAGE_ALIGN) : 0u;
    if (!validate_model_weights(mw, q4m_align_up(plans.embd.cursor, Q4M_PAGE_ALIGN),
                                q4m_align_up(plans.trunk.cursor, Q4M_PAGE_ALIGN),
                                exp_sizes, mtp_exp_size, t_ple, nullptr, err)) {
        return -1;
    }

    const bool build_mtp_q4 = mw.has_mtp && mw.output.dtype == Q4M_TYPE_Q8_0;

    q4m_repack_manifest manifest;
    manifest.flags                = (mw.has_mtp ? Q4M_FLAG_HAS_MTP : 0u) |
                                    (build_mtp_q4 ? Q4M_FLAG_HAS_MTP_Q4 : 0u);
    manifest.rms_eps              = mw.rms_eps;
    manifest.expert_weights_scale = mw.expert_weights_scale;
    manifest.tok_embd             = mw.tok_embd;
    manifest.output               = mw.output;
    manifest.hc_head              = mw.hc_head;
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        manifest.layers[il] = mw.layers[il];
    }
    manifest.mtp = mw.mtp;
    manifest.ple = mw.ple;

    // Build output tensor table (each entry padded to Q4M_PAGE_ALIGN = 16 KB)
    enum class out_kind { SENTINEL, ARENA, MTP_Q4, VERBATIM };
    struct out_tensor {
        std::string           name;
        uint32_t              nd      = 1;
        uint64_t              dims[4] = { 1, 1, 1, 1 };
        uint32_t              dtype   = Q4M_TYPE_F32;
        uint64_t              off     = 0;
        size_t                nbytes  = 0; // exact logical byte count written
        out_kind              kind    = out_kind::ARENA;
        const arena_planner * plan    = nullptr;
        const uint8_t       * raw_ptr = nullptr;
    };

    std::vector<out_tensor> out_tensors;
    out_tensors.reserve(Q4M_N_LAYER + 8u);
    uint64_t cur_off = 0;

    auto push_arena = [&](const std::string & name, const arena_planner * plan) {
        const size_t aligned = q4m_align_up(plan->cursor, Q4M_PAGE_ALIGN);
        out_tensor t;
        t.name    = name;
        t.nd      = 1;
        t.dims[0] = (uint64_t) (aligned / 4u);
        t.dtype   = Q4M_TYPE_F32;
        t.off     = cur_off;
        t.nbytes  = aligned;
        t.kind    = out_kind::ARENA;
        t.plan    = plan;
        out_tensors.push_back(std::move(t));
        cur_off += aligned;
    };

    // Keep output.weight sentinel so llama_distilled_build_model_spec sees tied=0
    {
        out_tensor t;
        t.name    = "output.weight";
        t.nd      = 1;
        t.dims[0] = 1;
        t.dtype   = Q4M_TYPE_F32;
        t.off     = cur_off;
        t.nbytes  = 4u;
        t.kind    = out_kind::SENTINEL;
        out_tensors.push_back(std::move(t));
        cur_off += q4m_align_up(4u, Q4M_PAGE_ALIGN);
    }

    push_arena("q4m.arena.embd",  &plans.embd);
    if (build_mtp_q4) {
        const size_t aligned = q4m_align_up(Q4M_MTP_Q4_QS_BYTES + Q4M_MTP_Q4_SC_BYTES, Q4M_PAGE_ALIGN);
        out_tensor t;
        t.name    = "q4m.arena.mtp_out_q4";
        t.nd      = 1;
        t.dims[0] = (uint64_t) (aligned / 4u);
        t.dtype   = Q4M_TYPE_F32;
        t.off     = cur_off;
        t.nbytes  = aligned;
        t.kind    = out_kind::MTP_Q4;
        out_tensors.push_back(std::move(t));
        cur_off += aligned;
    }
    push_arena("q4m.arena.trunk", &plans.trunk);
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        push_arena("q4m.arena.exp." + std::to_string(il), &plans.exps[il]);
    }
    if (mw.has_mtp) {
        push_arena("q4m.arena.mtp_exp", &plans.mtp_exp);
    }
    if (t_ple) {
        out_tensor t;
        t.name    = "per_layer_token_embd.weight";
        t.nd      = t_ple->nd;
        std::memcpy(t.dims, t_ple->dims, sizeof(t.dims));
        t.dtype   = t_ple->dtype;
        t.off     = cur_off;
        t.nbytes  = t_ple->nbytes;
        t.kind    = out_kind::VERBATIM;
        t.raw_ptr = t_ple->ptr;
        out_tensors.push_back(std::move(t));
        cur_off += q4m_align_up(t_ple->nbytes, Q4M_PAGE_ALIGN);
    }
    if (t_ple_scale) {
        out_tensor t;
        t.name    = "per_layer_token_embd.scale";
        t.nd      = t_ple_scale->nd;
        std::memcpy(t.dims, t_ple_scale->dims, sizeof(t.dims));
        t.dtype   = t_ple_scale->dtype;
        t.off     = cur_off;
        t.nbytes  = t_ple_scale->nbytes;
        t.kind    = out_kind::VERBATIM;
        t.raw_ptr = t_ple_scale->ptr;
        out_tensors.push_back(std::move(t));
        cur_off += q4m_align_up(t_ple_scale->nbytes, Q4M_PAGE_ALIGN);
    }

    // Filter out KVs we replace
    std::vector<const raw_kv *> kept_kvs;
    kept_kvs.reserve(src_kvs.size());
    for (const auto & kv : src_kvs) {
        if (kv.key == "general.alignment" || kv.key == Q4M_SOA_LAYOUT_KEY || kv.key == Q4M_MANIFEST_KEY) {
            continue;
        }
        kept_kvs.push_back(&kv);
    }

    const std::string path_tmp = path_out + ".tmp." + std::to_string((long long) getpid());
    FILE * fp = std::fopen(path_tmp.c_str(), "wb");
    if (!fp) {
        err = "failed to open temp GGUF for writing: " + path_tmp;
        return -1;
    }

    size_t written = 0;
    auto write_bytes = [&](const void * data, size_t n) -> bool {
        const uint8_t * p = (const uint8_t *) data;
        size_t rem = n;
        while (rem > 0) {
            const size_t chunk = std::min<size_t>(rem, 16u * 1024u * 1024u);
            if (std::fwrite(p, 1, chunk, fp) != chunk) {
                err = "write failed on repacked GGUF: " + path_out;
                return false;
            }
            p       += chunk;
            rem     -= chunk;
            written += chunk;
        }
        return true;
    };
    auto write_u32 = [&](uint32_t v) { return write_bytes(&v, sizeof(v)); };
    auto write_u64 = [&](uint64_t v) { return write_bytes(&v, sizeof(v)); };
    auto write_str = [&](const std::string & s) -> bool {
        return write_u64((uint64_t) s.size()) && write_bytes(s.data(), s.size());
    };
    static const uint8_t k_zeros[Q4M_PAGE_ALIGN] = {};
    auto write_pad = [&](size_t align) -> bool {
        const size_t rem = written & (align - 1u);
        if (rem == 0) return true;
        return write_bytes(k_zeros, align - rem);
    };

    const uint64_t n_kv_out = (uint64_t) kept_kvs.size() + 3u;
    bool ok = write_u32(GGUF_MAGIC_LE) &&
              write_u32(3u) &&
              write_u64((uint64_t) out_tensors.size()) &&
              write_u64(n_kv_out);

    for (const raw_kv * kv : kept_kvs) {
        if (!ok) break;
        ok = write_str(kv->key) && write_u32(kv->vtype) && write_bytes(kv->val_ptr, kv->val_len);
    }
    // general.alignment = 16384
    if (ok) {
        ok = write_str("general.alignment") && write_u32(GGUF_VAL_UINT32) && write_u32(Q4M_PAGE_ALIGN);
    }
    // distilled.layout = "metal-v1"
    if (ok) {
        ok = write_str(Q4M_SOA_LAYOUT_KEY) && write_u32(GGUF_VAL_STRING) && write_str(Q4M_SOA_LAYOUT_VAL);
    }
    // distilled.manifest = uint8[]
    if (ok) {
        ok = write_str(Q4M_MANIFEST_KEY) &&
             write_u32(GGUF_VAL_ARRAY) &&
             write_u32(GGUF_VAL_UINT8) &&
             write_u64((uint64_t) sizeof(manifest)) &&
             write_bytes(&manifest, sizeof(manifest));
    }

    for (const auto & t : out_tensors) {
        if (!ok) break;
        ok = write_str(t.name) && write_u32(t.nd);
        for (uint32_t d = 0; d < t.nd && ok; ++d) {
            ok = write_u64(t.dims[d]);
        }
        if (ok) {
            ok = write_u32(t.dtype) && write_u64(t.off);
        }
    }

    if (ok) {
        ok = write_pad(Q4M_PAGE_ALIGN);
    }
    const size_t data_base = written;

    // Stream one arena at a time to keep peak RAM around ~1.5 GB.
    // Retain embd_buf briefly if mtp_out_q4 follows immediately.
    std::vector<uint8_t> saved_embd;
    for (const auto & t : out_tensors) {
        if (!ok) break;
        if (written != data_base + (size_t) t.off) {
            err = "internal offset mismatch writing tensor: " + t.name;
            ok = false;
            break;
        }
        if (t.kind == out_kind::SENTINEL) {
            const uint32_t z = 0;
            ok = write_bytes(&z, sizeof(z));
        } else if (t.kind == out_kind::ARENA) {
            std::vector<uint8_t> buf(t.nbytes, 0);
            t.plan->materialize(buf.data());
            ok = write_bytes(buf.data(), buf.size());
            if (ok && build_mtp_q4 && t.name == "q4m.arena.embd") {
                saved_embd = std::move(buf);
            }
        } else if (t.kind == out_kind::MTP_Q4) {
            std::vector<uint8_t> buf(t.nbytes, 0);
            build_mtp_output_q4(saved_embd.data() + mw.output.off, buf.data());
            saved_embd.clear();
            saved_embd.shrink_to_fit();
            ok = write_bytes(buf.data(), buf.size());
        } else if (t.kind == out_kind::VERBATIM) {
            ok = write_bytes(t.raw_ptr, t.nbytes);
        }
        if (ok) {
            ok = write_pad(Q4M_PAGE_ALIGN);
        }
    }

    if (std::fclose(fp) != 0 && ok) {
        err = "failed to close repacked GGUF: " + path_tmp;
        ok = false;
    }
    if (ok && ::rename(path_tmp.c_str(), path_out.c_str()) != 0) {
        err = "failed to rename repacked GGUF into place: " + path_out;
        ok = false;
    }
    if (!ok) {
        ::unlink(path_tmp.c_str());
    }

    return ok ? 0 : -1;
}

} // namespace q4_metal
