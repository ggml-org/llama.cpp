#include "repack-gguf.h"
#include "repack.h"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#    define htp_fseek _fseeki64
#    define htp_ftell _ftelli64
#else
#    define htp_fseek fseeko
#    define htp_ftell ftello
#endif

namespace {

constexpr uint32_t HTP_ALIGN         = Q4_ODIRECT_ALIGN;
constexpr uint32_t HTP_EXP_SUB_ALIGN = q4_hex::Q4_EXP_SUB_ALIGN;
constexpr char     HTP_LAYOUT_TAG[]  = Q4_LAYOUT_TAG;

static inline uint64_t align_up64(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline uint32_t align_up32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static bool ggml_type_block_info(uint32_t type, uint32_t & blck_size, uint32_t & type_size) {
    switch (type) {
        case GGML_TYPE_F32:    blck_size = 1;   type_size = sizeof(float);         return true;
        case GGML_TYPE_F16:    blck_size = 1;   type_size = sizeof(ggml_fp16_t);   return true;
        case GGML_TYPE_BF16:   blck_size = 1;   type_size = sizeof(ggml_bf16_t);   return true;
        case GGML_TYPE_I8:     blck_size = 1;   type_size = sizeof(int8_t);        return true;
        case GGML_TYPE_I16:    blck_size = 1;   type_size = sizeof(int16_t);       return true;
        case GGML_TYPE_I32:    blck_size = 1;   type_size = sizeof(int32_t);       return true;
        case GGML_TYPE_I64:    blck_size = 1;   type_size = sizeof(int64_t);       return true;
        case GGML_TYPE_Q4_0:   blck_size = 32;  type_size = sizeof(block_q4_0);    return true;
        case GGML_TYPE_Q4_1:   blck_size = 32;  type_size = sizeof(block_q4_1);    return true;
        case GGML_TYPE_Q8_0:   blck_size = 32;  type_size = sizeof(block_q8_0);    return true;
        case GGML_TYPE_Q6_K:   blck_size = 256; type_size = sizeof(block_q6_K);    return true;
        case GGML_TYPE_IQ4_NL: blck_size = 32;  type_size = sizeof(block_iq4_nl);  return true;
        default:               return false;
    }
}

static uint64_t ggml_row_bytes(uint32_t type, uint64_t ne0) {
    uint32_t blck = 0;
    uint32_t tsz  = 0;
    if (!ggml_type_block_info(type, blck, tsz) || (ne0 % blck) != 0) {
        return 0;
    }
    return (ne0 / blck) * (uint64_t) tsz;
}

template <typename Fn>
static void parallel_for_range(int total, int n_threads, Fn && fn) {
    const int nt = std::max(1, std::min(n_threads, total));
    if (nt <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t) (nt - 1));
    for (int t = 0; t < nt - 1; ++t) {
        const int i0 = (total * t) / nt;
        const int i1 = (total * (t + 1)) / nt;
        workers.emplace_back([&fn, i0, i1]() { fn(i0, i1); });
    }
    const int last0 = (total * (nt - 1)) / nt;
    fn(last0, total);
    for (auto & w : workers) {
        w.join();
    }
}

static bool repack_2d_rows(uint8_t * dst, const void * src, uint32_t ggml_type, int64_t ne0, int64_t ne1, int n_threads) {
    const uint32_t htp_type = q4_hex::map_ggml_to_htp_type(ggml_type);
    const uint32_t tsz      = q4_hex::htp_tile_size(htp_type);
    const uint64_t rb       = ggml_row_bytes(ggml_type, (uint64_t) ne0);
    if (htp_type == HTP_TYPE_INVALID || tsz == 0u || rb == 0u || (ne0 & 31) != 0) {
        return false;
    }
    const int      n_col_tiles = (int) ((ne1 + 31) / 32);
    const uint64_t n_k_tiles   = (uint64_t) ne0 >> 5;
    if (n_threads <= 1 || n_col_tiles <= 1) {
        return q4_hex::repack_2d_to_htp(dst, src, ggml_type, ne0, ne1);
    }
    std::atomic<bool> ok_all { true };
    parallel_for_range(n_col_tiles, n_threads, [&](int ct0, int ct1) {
        const int64_t   r0   = (int64_t) ct0 * 32;
        const int64_t   rows = std::min((int64_t) (ct1 - ct0) * 32, ne1 - r0);
        uint8_t *       d    = dst + (size_t) ct0 * (size_t) n_k_tiles * (size_t) tsz;
        const uint8_t * s    = (const uint8_t *) src + (size_t) r0 * (size_t) rb;
        if (!q4_hex::repack_2d_to_htp(d, s, ggml_type, ne0, rows)) {
            ok_all.store(false, std::memory_order_relaxed);
        }
    });
    return ok_all.load(std::memory_order_relaxed);
}

static bool dequant_to_f32(float * dst, const void * src, uint32_t ggml_type, uint64_t n) {
    if (q4_hex::dequant_1d_to_f32(dst, src, ggml_type, n)) {
        return true;
    }
    switch (ggml_type) {
        case GGML_TYPE_Q8_0: {
            if (n % 32 != 0) {
                return false;
            }
            const block_q8_0 * blocks = (const block_q8_0 *) src;
            for (uint64_t b = 0; b < n / 32; ++b) {
                const float d = q4_hex::repack_fp16_to_f32(blocks[b].d);
                for (int i = 0; i < 32; ++i) {
                    dst[b * 32 + i] = d * (float) blocks[b].qs[i];
                }
            }
            return true;
        }
        case GGML_TYPE_Q4_0: {
            if (n % 32 != 0) {
                return false;
            }
            const block_q4_0 * blocks = (const block_q4_0 *) src;
            for (uint64_t b = 0; b < n / 32; ++b) {
                const float d = q4_hex::repack_fp16_to_f32(blocks[b].d);
                for (int i = 0; i < 16; ++i) {
                    dst[b * 32 + i + 0]  = d * (float) ((int) (blocks[b].qs[i] & 0x0Fu) - 8);
                    dst[b * 32 + i + 16] = d * (float) ((int) (blocks[b].qs[i] >> 4)    - 8);
                }
            }
            return true;
        }
        case GGML_TYPE_IQ4_NL: {
            if (n % 32 != 0) {
                return false;
            }
            const block_iq4_nl * blocks = (const block_iq4_nl *) src;
            for (uint64_t b = 0; b < n / 32; ++b) {
                const float d = q4_hex::repack_fp16_to_f32(blocks[b].d);
                for (int i = 0; i < 16; ++i) {
                    dst[b * 32 + i + 0]  = d * (float) kvalues_iq4nl[blocks[b].qs[i] & 0x0Fu];
                    dst[b * 32 + i + 16] = d * (float) kvalues_iq4nl[blocks[b].qs[i] >> 4];
                }
            }
            return true;
        }
        case GGML_TYPE_Q6_K: {
            if (n % QK_K != 0) {
                return false;
            }
            const block_q6_K * blocks = (const block_q6_K *) src;
            float * y = dst;
            for (uint64_t bi = 0; bi < n / QK_K; ++bi) {
                const float     d  = q4_hex::repack_fp16_to_f32(blocks[bi].d);
                const uint8_t * ql = blocks[bi].ql;
                const uint8_t * qh = blocks[bi].qh;
                const int8_t *  sc = blocks[bi].scales;
                for (int c = 0; c < QK_K; c += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int    is = l / 16;
                        const int8_t q1 = (int8_t) ((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = (int8_t) ((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = (int8_t) ((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * (float) sc[is + 0] * (float) q1;
                        y[l + 32] = d * (float) sc[is + 2] * (float) q2;
                        y[l + 64] = d * (float) sc[is + 4] * (float) q3;
                        y[l + 96] = d * (float) sc[is + 6] * (float) q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

static void quantize_f32_to_q4_0(const float * src, block_q4_0 * dst, uint64_t n) {
    const uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float av = std::fabs(x[j]);
            if (amax < av) {
                amax = av;
                maxv = x[j];
            }
        }
        const float d  = maxv / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = q4_hex::repack_f32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            const float x0 = x[j]      * id;
            const float x1 = x[j + 16] * id;
            const int   q0 = std::max(0, std::min(15, (int) (x0 + 8.5f)));
            const int   q1 = std::max(0, std::min(15, (int) (x1 + 8.5f)));
            dst[b].qs[j]   = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

// Re-quantize a 2D expert slice to Q4_0 and tile it
static bool requant_and_tile_q4_0(uint8_t * dst, const void * src, uint32_t src_type, int64_t ne0, int64_t ne1) {
    if (src_type == GGML_TYPE_Q4_0) {
        return repack_2d_rows(dst, src, GGML_TYPE_Q4_0, ne0, ne1, 1);
    }
    const uint64_t n_elems = (uint64_t) ne0 * (uint64_t) ne1;
    std::vector<float>      f32_buf((size_t) n_elems);
    std::vector<block_q4_0> q4_buf((size_t) (n_elems / 32));
    if (!dequant_to_f32(f32_buf.data(), src, src_type, n_elems)) {
        return false;
    }
    quantize_f32_to_q4_0(f32_buf.data(), q4_buf.data(), n_elems);
    return repack_2d_rows(dst, q4_buf.data(), GGML_TYPE_Q4_0, ne0, ne1, 1);
}

// Minimal GGUF v3 reader/writer with arbitrary alignment support

struct raw_kv {
    std::string          key;
    uint32_t             type = 0;
    std::vector<uint8_t> raw_val;
};

struct in_tensor {
    std::string name;
    uint32_t    n_dims = 0;
    uint64_t    ne[4]  = { 1, 1, 1, 1 };
    uint32_t    type   = 0;
    uint64_t    offset = 0; // relative to input data_offset
    uint64_t    nbytes = 0;
};

struct gguf_in {
    FILE *                 fp          = nullptr;
    uint32_t               version     = 0;
    uint64_t               alignment   = GGUF_DEFAULT_ALIGNMENT;
    uint64_t               data_offset = 0;
    std::vector<raw_kv>    kvs;
    std::vector<in_tensor> tensors;

    gguf_in() = default;
    ~gguf_in() { close(); }
    gguf_in(const gguf_in &) = delete;
    gguf_in & operator=(const gguf_in &) = delete;

    void close() {
        if (fp) {
            std::fclose(fp);
            fp = nullptr;
        }
    }
};

static bool file_read_exact(FILE * fp, void * dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, fp) == n;
}

static bool file_write_exact(FILE * fp, const void * src, size_t n) {
    return n == 0 || std::fwrite(src, 1, n, fp) == n;
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

static bool read_gguf_string(FILE * fp, std::string & out) {
    uint64_t len = 0;
    if (!file_read_exact(fp, &len, sizeof(len)) || len > (1ull << 30)) {
        return false;
    }
    out.resize((size_t) len);
    return file_read_exact(fp, out.data(), (size_t) len);
}

static bool read_gguf_raw_value(FILE * fp, uint32_t type, std::vector<uint8_t> & buf) {
    auto append = [&](const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        buf.insert(buf.end(), b, b + n);
    };

    if (type == GGUF_TYPE_STRING) {
        uint64_t len = 0;
        if (!file_read_exact(fp, &len, sizeof(len)) || len > (1ull << 30)) {
            return false;
        }
        append(&len, sizeof(len));
        const size_t prev = buf.size();
        buf.resize(prev + (size_t) len);
        return file_read_exact(fp, buf.data() + prev, (size_t) len);
    }
    if (type == GGUF_TYPE_ARRAY) {
        uint32_t elem_type = 0;
        uint64_t count     = 0;
        if (!file_read_exact(fp, &elem_type, sizeof(elem_type)) ||
            !file_read_exact(fp, &count, sizeof(count))) {
            return false;
        }
        append(&elem_type, sizeof(elem_type));
        append(&count, sizeof(count));
        const size_t ssz = gguf_scalar_size(elem_type);
        if (ssz > 0) {
            if (count > (1ull << 30)) {
                return false;
            }
            const size_t total = (size_t) count * ssz;
            const size_t prev  = buf.size();
            buf.resize(prev + total);
            return file_read_exact(fp, buf.data() + prev, total);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!read_gguf_raw_value(fp, elem_type, buf)) {
                return false;
            }
        }
        return true;
    }
    const size_t ssz = gguf_scalar_size(type);
    if (ssz == 0) {
        return false;
    }
    const size_t prev = buf.size();
    buf.resize(prev + ssz);
    return file_read_exact(fp, buf.data() + prev, ssz);
}

static bool open_gguf_in(const std::string & path, gguf_in & in) {
    in.close();
    in.fp = std::fopen(path.c_str(), "rb");
    if (!in.fp) {
        std::fprintf(stderr, "error: failed to open input '%s'\n", path.c_str());
        return false;
    }

    auto fail = [&]() -> bool {
        in.close();
        return false;
    };

    char     magic[4]  = {};
    uint32_t version   = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv      = 0;
    if (!file_read_exact(in.fp, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !file_read_exact(in.fp, &version, sizeof(version)) ||
        !file_read_exact(in.fp, &n_tensors, sizeof(n_tensors)) ||
        !file_read_exact(in.fp, &n_kv, sizeof(n_kv))) {
        std::fprintf(stderr, "error: invalid GGUF header in '%s'\n", path.c_str());
        return fail();
    }
    if (version < 2 || version > 3) {
        std::fprintf(stderr, "error: unsupported GGUF version %u\n", version);
        return fail();
    }
    in.version = version;

    in.kvs.reserve((size_t) n_kv);
    for (uint64_t i = 0; i < n_kv; ++i) {
        raw_kv kv;
        if (!read_gguf_string(in.fp, kv.key) ||
            !file_read_exact(in.fp, &kv.type, sizeof(kv.type)) ||
            !read_gguf_raw_value(in.fp, kv.type, kv.raw_val)) {
            std::fprintf(stderr, "error: failed to read KV %llu\n", (unsigned long long) i);
            return fail();
        }
        if (kv.key == GGUF_KEY_GENERAL_ALIGNMENT && kv.type == GGUF_TYPE_UINT32 && kv.raw_val.size() == 4) {
            uint32_t a = 0;
            std::memcpy(&a, kv.raw_val.data(), 4);
            if (a > 0 && (a & (a - 1u)) == 0) {
                in.alignment = a;
            }
        }
        in.kvs.push_back(std::move(kv));
    }

    in.tensors.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        in_tensor t;
        if (!read_gguf_string(in.fp, t.name) ||
            !file_read_exact(in.fp, &t.n_dims, sizeof(t.n_dims)) ||
            t.n_dims == 0 || t.n_dims > 4) {
            std::fprintf(stderr, "error: failed to read tensor meta %llu\n", (unsigned long long) i);
            return fail();
        }
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            if (!file_read_exact(in.fp, &t.ne[d], sizeof(uint64_t))) {
                return fail();
            }
        }
        if (!file_read_exact(in.fp, &t.type, sizeof(t.type)) ||
            !file_read_exact(in.fp, &t.offset, sizeof(t.offset))) {
            return fail();
        }
        const uint64_t rb = ggml_row_bytes(t.type, t.ne[0]);
        if (rb == 0) {
            std::fprintf(stderr, "error: unsupported tensor type %u for '%s'\n", t.type, t.name.c_str());
            return fail();
        }
        t.nbytes = rb * t.ne[1] * t.ne[2] * t.ne[3];
        in.tensors.push_back(std::move(t));
    }

    const int64_t pos = htp_ftell(in.fp);
    if (pos < 0) {
        return fail();
    }
    in.data_offset = align_up64((uint64_t) pos, in.alignment);
    return true;
}

static void kv_set_u32(std::vector<raw_kv> & kvs, const std::string & key, uint32_t val) {
    kvs.erase(std::remove_if(kvs.begin(), kvs.end(), [&](const raw_kv & k) { return k.key == key; }), kvs.end());
    raw_kv kv;
    kv.key  = key;
    kv.type = GGUF_TYPE_UINT32;
    kv.raw_val.resize(sizeof(val));
    std::memcpy(kv.raw_val.data(), &val, sizeof(val));
    kvs.push_back(std::move(kv));
}

static void kv_set_str(std::vector<raw_kv> & kvs, const std::string & key, const std::string & val) {
    kvs.erase(std::remove_if(kvs.begin(), kvs.end(), [&](const raw_kv & k) { return k.key == key; }), kvs.end());
    raw_kv kv;
    kv.key  = key;
    kv.type = GGUF_TYPE_STRING;
    const uint64_t len = val.size();
    kv.raw_val.resize(sizeof(len) + val.size());
    std::memcpy(kv.raw_val.data(), &len, sizeof(len));
    if (!val.empty()) {
        std::memcpy(kv.raw_val.data() + sizeof(len), val.data(), val.size());
    }
    kvs.push_back(std::move(kv));
}

static void kv_set_u32_arr(std::vector<raw_kv> & kvs, const std::string & key, const uint32_t * vals, size_t n) {
    kvs.erase(std::remove_if(kvs.begin(), kvs.end(), [&](const raw_kv & k) { return k.key == key; }), kvs.end());
    raw_kv kv;
    kv.key  = key;
    kv.type = GGUF_TYPE_ARRAY;
    const uint32_t elem_type = GGUF_TYPE_UINT32;
    const uint64_t count     = (uint64_t) n;
    kv.raw_val.resize(sizeof(elem_type) + sizeof(count) + n * sizeof(uint32_t));
    std::memcpy(kv.raw_val.data(), &elem_type, sizeof(elem_type));
    std::memcpy(kv.raw_val.data() + sizeof(elem_type), &count, sizeof(count));
    if (n > 0) {
        std::memcpy(kv.raw_val.data() + sizeof(elem_type) + sizeof(count), vals, n * sizeof(uint32_t));
    }
    kvs.push_back(std::move(kv));
}

static bool write_gguf_string(FILE * fp, const std::string & s) {
    const uint64_t len = s.size();
    return file_write_exact(fp, &len, sizeof(len)) && file_write_exact(fp, s.data(), s.size());
}

static bool write_zero_pad(FILE * fp, uint64_t n) {
    static const uint8_t zeros[4096] = {};
    while (n > 0) {
        const size_t chunk = (size_t) std::min<uint64_t>(n, sizeof(zeros));
        if (!file_write_exact(fp, zeros, chunk)) {
            return false;
        }
        n -= chunk;
    }
    return true;
}

enum class out_kind {
    VERBATIM,
    F32_UNTILED,
    TILED_2D,
    FUSED_EXPERTS,
};

struct expert_triple {
    int gate_idx = -1;
    int up_idx   = -1;
    int down_idx = -1;
};

struct out_tensor_plan {
    out_kind    kind = out_kind::VERBATIM;
    std::string name;
    uint32_t    n_dims = 1;
    uint64_t    ne[4]  = { 1, 1, 1, 1 };
    uint32_t    ggml_type = GGML_TYPE_I8;
    uint64_t    nbytes    = 0;
    uint64_t    offset    = 0;

    // Source indices in gguf_in::tensors
    int      src_idx  = -1;
    int      gate_idx = -1;
    int      up_idx   = -1;
    int      down_idx = -1;
    int      layer_id = -1;

    // Tiled / expert metadata
    uint32_t htp_type      = 0;
    uint32_t expert_stride = 0;
    uint32_t gate_off      = 0;
    uint32_t up_off        = 0;
    uint32_t down_off      = 0;
    uint32_t gate_type     = 0;
    uint32_t up_type       = 0;
    uint32_t down_type     = 0;
};

// Parse "blk.<L>.ffn_{gate,up,down}_exps.weight"
static bool parse_expert_tensor_name(const std::string & name, int & layer_out, int & role_out) {
    if (name.rfind("blk.", 0) != 0) {
        return false;
    }
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) {
        return false;
    }
    for (size_t i = 4; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return false;
        }
    }
    const std::string suffix = name.substr(dot + 1);
    if (suffix == "ffn_gate_exps.weight") {
        role_out = 0;
    } else if (suffix == "ffn_up_exps.weight") {
        role_out = 1;
    } else if (suffix == "ffn_down_exps.weight") {
        role_out = 2;
    } else {
        return false;
    }
    layer_out = std::atoi(name.substr(4, dot - 4).c_str());
    return true;
}

static bool is_verbatim_embedding(const std::string & name) {
    return name == "token_embd.weight" || name == "per_layer_token_embd.weight";
}

static bool read_in_slice(FILE * fp, uint64_t abs_off, void * dst, size_t nbytes) {
    if (htp_fseek(fp, (int64_t) abs_off, SEEK_SET) != 0) {
        return false;
    }
    return file_read_exact(fp, dst, nbytes);
}

static bool stream_verbatim(FILE * fin, FILE * fout, uint64_t src_abs_off, uint64_t nbytes) {
    const size_t chunk_cap = 16u * 1024u * 1024u;
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(nbytes, chunk_cap));
    if (htp_fseek(fin, (int64_t) src_abs_off, SEEK_SET) != 0) {
        return false;
    }
    uint64_t rem = nbytes;
    while (rem > 0) {
        const size_t cur = (size_t) std::min<uint64_t>(rem, buf.size());
        if (!file_read_exact(fin, buf.data(), cur) || !file_write_exact(fout, buf.data(), cur)) {
            return false;
        }
        rem -= cur;
    }
    return true;
}

static bool stream_f32_untiled(FILE * fin, FILE * fout, const in_tensor & src, uint64_t data_off) {
    std::vector<uint8_t> raw((size_t) src.nbytes);
    if (!read_in_slice(fin, data_off + src.offset, raw.data(), raw.size())) {
        return false;
    }
    if (src.type == GGML_TYPE_F32) {
        return file_write_exact(fout, raw.data(), raw.size());
    }
    const uint64_t n_elems = src.ne[0] * src.ne[1] * src.ne[2] * src.ne[3];
    std::vector<float> f32((size_t) n_elems);
    if (!dequant_to_f32(f32.data(), raw.data(), src.type, n_elems)) {
        return false;
    }
    return file_write_exact(fout, f32.data(), f32.size() * sizeof(float));
}

static bool stream_tiled_2d(FILE * fin, FILE * fout, const in_tensor & src, uint64_t data_off, uint32_t htp_type, int n_threads) {
    const uint64_t ne0         = src.ne[0];
    const uint64_t ne1         = src.ne[1];
    const uint64_t row_bytes   = ggml_row_bytes(src.type, ne0);
    const uint32_t tsz         = q4_hex::htp_tile_size(htp_type);
    const uint64_t n_k_tiles   = ne0 >> 5;
    const uint64_t n_col_tiles = (ne1 + 31u) >> 5;

    // Stream in strips of 256 row-tiles (8192 rows) to keep peak RAM low
    const uint64_t strip_tiles = 256u;
    std::vector<uint8_t> in_buf;
    std::vector<uint8_t> out_buf;

    for (uint64_t ct0 = 0; ct0 < n_col_tiles; ct0 += strip_tiles) {
        const uint64_t cur_tiles = std::min(strip_tiles, n_col_tiles - ct0);
        const uint64_t r0        = ct0 * 32u;
        const uint64_t cur_rows  = std::min(cur_tiles * 32u, ne1 - r0);
        const size_t   in_bytes  = (size_t) (cur_rows * row_bytes);
        const size_t   out_bytes = (size_t) (cur_tiles * n_k_tiles * (uint64_t) tsz);

        in_buf.resize(in_bytes);
        out_buf.resize(out_bytes);

        if (!read_in_slice(fin, data_off + src.offset + r0 * row_bytes, in_buf.data(), in_bytes)) {
            return false;
        }
        if (!repack_2d_rows(out_buf.data(), in_buf.data(), src.type, (int64_t) ne0, (int64_t) cur_rows, n_threads)) {
            return false;
        }
        if (!file_write_exact(fout, out_buf.data(), out_bytes)) {
            return false;
        }
    }
    return true;
}

static bool stream_fused_experts(
        FILE *                  fin,
        FILE *                  fout,
        const gguf_in &         in,
        const out_tensor_plan & plan,
        bool                    expert_q4_0,
        int                     n_threads) {
    const in_tensor & tg = in.tensors[plan.gate_idx];
    const in_tensor & tu = in.tensors[plan.up_idx];
    const in_tensor & td = in.tensors[plan.down_idx];

    const uint64_t n_exp    = tg.ne[2];
    const uint64_t g_slice  = ggml_row_bytes(tg.type, tg.ne[0]) * tg.ne[1];
    const uint64_t u_slice  = ggml_row_bytes(tu.type, tu.ne[0]) * tu.ne[1];
    const uint64_t d_slice  = ggml_row_bytes(td.type, td.ne[0]) * td.ne[1];
    const uint64_t batch_sz = (uint64_t) std::max(n_threads, 8);

    std::vector<uint8_t> raw_g;
    std::vector<uint8_t> raw_u;
    std::vector<uint8_t> raw_d;
    std::vector<uint8_t> out_batch;

    for (uint64_t e0 = 0; e0 < n_exp; e0 += batch_sz) {
        const uint64_t cur = std::min(batch_sz, n_exp - e0);
        raw_g.resize((size_t) (cur * g_slice));
        raw_u.resize((size_t) (cur * u_slice));
        raw_d.resize((size_t) (cur * d_slice));
        out_batch.assign((size_t) (cur * (uint64_t) plan.expert_stride), 0);

        if (!read_in_slice(fin, in.data_offset + tg.offset + e0 * g_slice, raw_g.data(), raw_g.size()) ||
            !read_in_slice(fin, in.data_offset + tu.offset + e0 * u_slice, raw_u.data(), raw_u.size()) ||
            !read_in_slice(fin, in.data_offset + td.offset + e0 * d_slice, raw_d.data(), raw_d.size())) {
            return false;
        }

        std::atomic<bool> ok_all { true };
        parallel_for_range((int) cur, n_threads, [&](int i0, int i1) {
            bool ok = true;
            for (int i = i0; i < i1; ++i) {
                uint8_t *       dst_e = out_batch.data() + (size_t) i * (size_t) plan.expert_stride;
                const uint8_t * src_g = raw_g.data()     + (size_t) i * (size_t) g_slice;
                const uint8_t * src_u = raw_u.data()     + (size_t) i * (size_t) u_slice;
                const uint8_t * src_d = raw_d.data()     + (size_t) i * (size_t) d_slice;

                if (expert_q4_0) {
                    ok = ok && requant_and_tile_q4_0(dst_e + plan.gate_off, src_g, tg.type, (int64_t) tg.ne[0], (int64_t) tg.ne[1]);
                    ok = ok && requant_and_tile_q4_0(dst_e + plan.up_off,   src_u, tu.type, (int64_t) tu.ne[0], (int64_t) tu.ne[1]);
                    ok = ok && requant_and_tile_q4_0(dst_e + plan.down_off, src_d, td.type, (int64_t) td.ne[0], (int64_t) td.ne[1]);
                } else {
                    ok = ok && repack_2d_rows(dst_e + plan.gate_off, src_g, tg.type, (int64_t) tg.ne[0], (int64_t) tg.ne[1], 1);
                    ok = ok && repack_2d_rows(dst_e + plan.up_off,   src_u, tu.type, (int64_t) tu.ne[0], (int64_t) tu.ne[1], 1);
                    ok = ok && repack_2d_rows(dst_e + plan.down_off, src_d, td.type, (int64_t) td.ne[0], (int64_t) td.ne[1], 1);
                }
            }
            if (!ok) {
                ok_all.store(false, std::memory_order_relaxed);
            }
        });
        if (!ok_all.load(std::memory_order_relaxed)) {
            return false;
        }
        if (!file_write_exact(fout, out_batch.data(), out_batch.size())) {
            return false;
        }
    }
    return true;
}

} // namespace

namespace q4_hex {

int32_t repack_qwen4_gguf(
        const char *  path_in,
        const char *  path_out,
        const char *  options,
        std::string & err) {
    if (!path_in || !path_in[0] || !path_out || !path_out[0]) {
        err = "repack_qwen4_gguf: empty input or output path";
        return -1;
    }

    const std::string in_path  = path_in;
    const std::string out_path = path_out;
    bool expert_q4_0 = false;
    int  n_threads   = (int) std::thread::hardware_concurrency();
    if (n_threads < 1) {
        n_threads = 1;
    }

    if (options && options[0] != '\0') {
        std::string opt(options);
        size_t pos = 0;
        while (pos < opt.size()) {
            size_t end = opt.find_first_of(",;", pos);
            if (end == std::string::npos) {
                end = opt.size();
            }
            const std::string tok = opt.substr(pos, end - pos);
            if (tok.rfind("threads=", 0) == 0) {
                n_threads = std::max(1, std::atoi(tok.c_str() + 8));
            } else if (tok == "expert_q4_0" || tok == "expert_q4_0=1") {
                expert_q4_0 = true;
            }
            pos = end + 1;
        }
    }

    const auto t_start = std::chrono::steady_clock::now();

    gguf_in in;
    if (!open_gguf_in(in_path, in)) {
        err = "failed to open input GGUF: " + in_path;
        return -1;
    }

    for (const auto & kv : in.kvs) {
        if (kv.key == "distilled.layout" && kv.type == GGUF_TYPE_STRING && kv.raw_val.size() >= sizeof(uint64_t)) {
            uint64_t slen = 0;
            std::memcpy(&slen, kv.raw_val.data(), sizeof(slen));
            if (kv.raw_val.size() == sizeof(uint64_t) + slen &&
                slen == std::strlen(HTP_LAYOUT_TAG) &&
                std::memcmp(kv.raw_val.data() + sizeof(uint64_t), HTP_LAYOUT_TAG, (size_t) slen) == 0) {
                in.close();
                return 1;
            }
        }
    }

    // Group routed expert triples by layer
    std::map<int, expert_triple> exp_triples;
    for (int i = 0; i < (int) in.tensors.size(); ++i) {
        int layer = -1;
        int role  = -1;
        if (parse_expert_tensor_name(in.tensors[i].name, layer, role)) {
            if (role == 0) {
                exp_triples[layer].gate_idx = i;
            } else if (role == 1) {
                exp_triples[layer].up_idx = i;
            } else {
                exp_triples[layer].down_idx = i;
            }
        }
    }

    std::vector<raw_kv>          out_kvs = in.kvs;
    std::vector<out_tensor_plan> plans;
    std::unordered_set<int>      emitted_exp_layers;

    kv_set_u32(out_kvs, GGUF_KEY_GENERAL_ALIGNMENT, HTP_ALIGN);
    kv_set_str(out_kvs, "distilled.layout", HTP_LAYOUT_TAG);

    uint64_t cur_offset = 0;
    int      n_fused    = 0;
    int      n_tiled_2d = 0;
    int      n_f32_1d   = 0;
    int      n_verbatim = 0;

    for (int i = 0; i < (int) in.tensors.size(); ++i) {
        const in_tensor & t = in.tensors[i];

        int layer = -1;
        int role  = -1;
        if (parse_expert_tensor_name(t.name, layer, role)) {
            const expert_triple & tr = exp_triples[layer];
            if (tr.gate_idx < 0 || tr.up_idx < 0 || tr.down_idx < 0) {
                err = "incomplete expert triple for blk." + std::to_string(layer);
                in.close();
                return -1;
            }
            if (emitted_exp_layers.count(layer) != 0) {
                continue;
            }
            emitted_exp_layers.insert(layer);

            const in_tensor & tg = in.tensors[tr.gate_idx];
            const in_tensor & tu = in.tensors[tr.up_idx];
            const in_tensor & td = in.tensors[tr.down_idx];
            if (tg.n_dims != 3 || tu.n_dims != 3 || td.n_dims != 3 ||
                tg.ne[2] != tu.ne[2] || tg.ne[2] != td.ne[2]) {
                err = "invalid expert dimensions for blk." + std::to_string(layer);
                in.close();
                return -1;
            }

            const uint32_t g_type = expert_q4_0 ? (uint32_t) GGML_TYPE_Q4_0 : q4_hex::map_ggml_to_htp_type(tg.type);
            const uint32_t u_type = expert_q4_0 ? (uint32_t) GGML_TYPE_Q4_0 : q4_hex::map_ggml_to_htp_type(tu.type);
            const uint32_t d_type = expert_q4_0 ? (uint32_t) GGML_TYPE_Q4_0 : q4_hex::map_ggml_to_htp_type(td.type);
            const uint64_t g_bytes = q4_hex::htp_tiled_matrix_bytes(g_type, tg.ne[0], tg.ne[1]);
            const uint64_t u_bytes = q4_hex::htp_tiled_matrix_bytes(u_type, tu.ne[0], tu.ne[1]);
            const uint64_t d_bytes = q4_hex::htp_tiled_matrix_bytes(d_type, td.ne[0], td.ne[1]);
            if (g_bytes == 0 || u_bytes == 0 || d_bytes == 0) {
                err = "failed to tile experts for blk." + std::to_string(layer);
                in.close();
                return -1;
            }

            const uint32_t gate_off      = 0u;
            const uint32_t up_off        = align_up32((uint32_t) (gate_off + g_bytes), HTP_EXP_SUB_ALIGN);
            const uint32_t down_off      = align_up32((uint32_t) (up_off + u_bytes), HTP_EXP_SUB_ALIGN);
            const uint32_t expert_stride = align_up32((uint32_t) (down_off + d_bytes), HTP_ALIGN);
            const uint64_t total_bytes   = tg.ne[2] * (uint64_t) expert_stride;

            out_tensor_plan p;
            p.kind          = out_kind::FUSED_EXPERTS;
            p.name          = "blk." + std::to_string(layer) + ".ffn_exps_packed.weight";
            p.n_dims        = 1;
            p.ne[0]         = total_bytes;
            p.ggml_type     = GGML_TYPE_I8;
            p.nbytes        = total_bytes;
            p.offset        = cur_offset;
            p.gate_idx      = tr.gate_idx;
            p.up_idx        = tr.up_idx;
            p.down_idx      = tr.down_idx;
            p.layer_id      = layer;
            p.expert_stride = expert_stride;
            p.gate_off      = gate_off;
            p.up_off        = up_off;
            p.down_off      = down_off;
            p.gate_type     = g_type;
            p.up_type       = u_type;
            p.down_type     = d_type;

            const uint32_t layout_kv[7] = {
                expert_stride, gate_off, up_off, down_off, g_type, u_type, d_type
            };
            kv_set_u32_arr(out_kvs, "distilled.exp_layout.blk." + std::to_string(layer), layout_kv, 7);

            cur_offset += align_up64(p.nbytes, HTP_ALIGN);
            plans.push_back(std::move(p));
            ++n_fused;
            continue;
        }

        if (is_verbatim_embedding(t.name)) {
            out_tensor_plan p;
            p.kind      = out_kind::VERBATIM;
            p.name      = t.name;
            p.n_dims    = t.n_dims;
            std::memcpy(p.ne, t.ne, sizeof(p.ne));
            p.ggml_type = t.type;
            p.nbytes    = t.nbytes;
            p.offset    = cur_offset;
            p.src_idx   = i;
            cur_offset += align_up64(p.nbytes, HTP_ALIGN);
            plans.push_back(std::move(p));
            ++n_verbatim;
            continue;
        }

        if (t.n_dims == 2 && (t.ne[0] & 31u) == 0) {
            const uint32_t htp_type = q4_hex::map_ggml_to_htp_type(t.type);
            const uint64_t tbytes   = q4_hex::htp_tiled_matrix_bytes(htp_type, t.ne[0], t.ne[1]);
            if (htp_type == HTP_TYPE_INVALID || tbytes == 0) {
                err = "unsupported 2D weight '" + t.name + "' (type=" + std::to_string(t.type) +
                      ", ne=[" + std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) + "])";
                in.close();
                return -1;
            }
            out_tensor_plan p;
            p.kind      = out_kind::TILED_2D;
            p.name      = t.name;
            p.n_dims    = 1;
            p.ne[0]     = tbytes;
            p.ggml_type = GGML_TYPE_I8;
            p.nbytes    = tbytes;
            p.offset    = cur_offset;
            p.src_idx   = i;
            p.htp_type  = htp_type;

            const uint32_t wt_meta[4] = {
                (uint32_t) t.ne[0], (uint32_t) t.ne[1], htp_type, Q4_BUF_WEIGHT | Q4_BUF_TILED
            };
            kv_set_u32_arr(out_kvs, "distilled.wt_meta." + t.name, wt_meta, 4);

            cur_offset += align_up64(p.nbytes, HTP_ALIGN);
            plans.push_back(std::move(p));
            ++n_tiled_2d;
            continue;
        }

        // 1D tensors and small non-tileable conv1d weights (e.g. ssm_conv1d [4, 8192])
        const uint64_t n_elems = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        out_tensor_plan p;
        p.kind      = out_kind::F32_UNTILED;
        p.name      = t.name;
        p.n_dims    = t.n_dims;
        std::memcpy(p.ne, t.ne, sizeof(p.ne));
        p.ggml_type = GGML_TYPE_F32;
        p.nbytes    = n_elems * sizeof(float);
        p.offset    = cur_offset;
        p.src_idx   = i;
        cur_offset += align_up64(p.nbytes, HTP_ALIGN);
        plans.push_back(std::move(p));
        ++n_f32_1d;
    }

    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) {
        err = "failed to open output '" + out_path + "'";
        in.close();
        return -1;
    }

    // Write GGUF v3 header
    const uint32_t out_ver       = GGUF_VERSION;
    const uint64_t out_n_tensors = plans.size();
    const uint64_t out_n_kv      = out_kvs.size();
    bool ok = true;
    ok = ok && file_write_exact(fout, GGUF_MAGIC, 4);
    ok = ok && file_write_exact(fout, &out_ver, sizeof(out_ver));
    ok = ok && file_write_exact(fout, &out_n_tensors, sizeof(out_n_tensors));
    ok = ok && file_write_exact(fout, &out_n_kv, sizeof(out_n_kv));

    for (const auto & kv : out_kvs) {
        ok = ok && write_gguf_string(fout, kv.key);
        ok = ok && file_write_exact(fout, &kv.type, sizeof(kv.type));
        ok = ok && file_write_exact(fout, kv.raw_val.data(), kv.raw_val.size());
    }

    for (const auto & p : plans) {
        ok = ok && write_gguf_string(fout, p.name);
        ok = ok && file_write_exact(fout, &p.n_dims, sizeof(p.n_dims));
        for (uint32_t d = 0; d < p.n_dims; ++d) {
            ok = ok && file_write_exact(fout, &p.ne[d], sizeof(uint64_t));
        }
        ok = ok && file_write_exact(fout, &p.ggml_type, sizeof(p.ggml_type));
        ok = ok && file_write_exact(fout, &p.offset, sizeof(p.offset));
    }

    auto fail_out = [&](const std::string & msg) -> int32_t {
        err = msg;
        if (fout) {
            std::fclose(fout);
            fout = nullptr;
        }
        std::remove(out_path.c_str());
        in.close();
        return -1;
    };

    const int64_t hdr_end = htp_ftell(fout);
    if (!ok || hdr_end < 0) {
        return fail_out("failed to write GGUF header");
    }
    const uint64_t data_start = align_up64((uint64_t) hdr_end, HTP_ALIGN);
    if (!write_zero_pad(fout, data_start - (uint64_t) hdr_end)) {
        return fail_out("failed to pad GGUF header");
    }

    // Stream tensor data
    for (size_t idx = 0; idx < plans.size(); ++idx) {
        const auto & p = plans[idx];
        const int64_t cur_pos = htp_ftell(fout);
        if (cur_pos < 0 || (uint64_t) cur_pos != data_start + p.offset) {
            return fail_out("internal offset mismatch at tensor '" + p.name + "'");
        }

        bool tok = false;
        switch (p.kind) {
            case out_kind::VERBATIM:
                tok = stream_verbatim(in.fp, fout, in.data_offset + in.tensors[p.src_idx].offset, p.nbytes);
                break;
            case out_kind::F32_UNTILED:
                tok = stream_f32_untiled(in.fp, fout, in.tensors[p.src_idx], in.data_offset);
                break;
            case out_kind::TILED_2D:
                tok = stream_tiled_2d(in.fp, fout, in.tensors[p.src_idx], in.data_offset, p.htp_type, n_threads);
                break;
            case out_kind::FUSED_EXPERTS:
                tok = stream_fused_experts(in.fp, fout, in, p, expert_q4_0, n_threads);
                break;
        }
        if (!tok) {
            return fail_out("failed to write tensor '" + p.name + "'");
        }

        const uint64_t pad_bytes = align_up64(p.nbytes, HTP_ALIGN) - p.nbytes;
        if (!write_zero_pad(fout, pad_bytes)) {
            return fail_out("failed to pad tensor '" + p.name + "'");
        }
    }

    const int64_t total_out_bytes = htp_ftell(fout);
    const bool    had_err         = std::ferror(fout) != 0;
    const int     close_rc        = std::fclose(fout);
    fout = nullptr;
    if (had_err || close_rc != 0) {
        return fail_out("failed to close output '" + out_path + "'");
    }
    in.close();

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::fprintf(stdout,
        "qwen4-hexagon: wrote %s (%.2f MB) in %.2f s | tensors=%zu (fused_exp=%d, tiled_2d=%d, f32=%d, verbatim=%d) | threads=%d%s\n",
        out_path.c_str(),
        (double) total_out_bytes / (1024.0 * 1024.0),
        secs,
        plans.size(),
        n_fused,
        n_tiled_2d,
        n_f32_1d,
        n_verbatim,
        n_threads,
        expert_q4_0 ? " | expert_q4_0=on" : "");
    return 0;
}

} // namespace q4_hex
