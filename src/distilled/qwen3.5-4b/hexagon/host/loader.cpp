#include "loader.h"
#include "repack.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unordered_map>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q35_hex {
namespace {

constexpr uint32_t GGUF_MAGIC_LE = 0x46554747u;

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

struct mapped_file {
#if defined(_WIN32)
    HANDLE          h_file = INVALID_HANDLE_VALUE;
    HANDLE          h_map  = nullptr;
#else
    int             fd     = -1;
#endif
    const uint8_t * data   = nullptr;
    size_t          size   = 0;

    mapped_file() = default;
    ~mapped_file() {
#if defined(_WIN32)
        if (data) {
            UnmapViewOfFile(data);
        }
        if (h_map) {
            CloseHandle(h_map);
        }
        if (h_file != INVALID_HANDLE_VALUE) {
            CloseHandle(h_file);
        }
#else
        if (data && data != MAP_FAILED) {
            munmap((void *) data, size);
        }
        if (fd >= 0) {
            close(fd);
        }
#endif
    }

    mapped_file(const mapped_file &)            = delete;
    mapped_file & operator=(const mapped_file &) = delete;

    mapped_file(mapped_file && o) noexcept
#if defined(_WIN32)
        : h_file(o.h_file), h_map(o.h_map), data(o.data), size(o.size) {
        o.h_file = INVALID_HANDLE_VALUE;
        o.h_map  = nullptr;
#else
        : fd(o.fd), data(o.data), size(o.size) {
        o.fd   = -1;
#endif
        o.data = nullptr;
        o.size = 0;
    }

    bool open_readonly(const std::string & path, std::string & err) {
#if defined(_WIN32)
        const std::filesystem::path wp = std::filesystem::u8path(path);
        h_file = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            err = "failed to open GGUF file: " + path;
            return false;
        }
        LARGE_INTEGER fsz {};
        if (!GetFileSizeEx(h_file, &fsz) || fsz.QuadPart <= 0) {
            err = "failed to stat GGUF file: " + path;
            return false;
        }
        size  = (size_t) fsz.QuadPart;
        h_map = CreateFileMappingW(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) {
            err = "CreateFileMapping failed for GGUF file: " + path;
            return false;
        }
        void * p = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
        if (!p) {
            err = "MapViewOfFile failed for GGUF file: " + path;
            return false;
        }
        data = (const uint8_t *) p;
        return true;
#else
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
#endif
    }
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

static bool skip_gguf_value(byte_cursor & cur, uint32_t vtype, uint32_t * out_u32 = nullptr) {
    switch (vtype) {
        case GGUF_VAL_UINT8:
        case GGUF_VAL_INT8:
        case GGUF_VAL_BOOL:
            return cur.skip(1);
        case GGUF_VAL_UINT16:
        case GGUF_VAL_INT16:
            return cur.skip(2);
        case GGUF_VAL_UINT32: {
            uint32_t v = 0;
            if (!cur.read(v)) {
                return false;
            }
            if (out_u32) {
                *out_u32 = v;
            }
            return true;
        }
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
                if (!skip_gguf_value(cur, etype, nullptr)) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

struct gguf_tensor_ref {
    const uint8_t * data   = nullptr;
    size_t          nbytes = 0;
    uint32_t        qtype  = 0;
    uint32_t        n_dims = 0;
    uint64_t        ne[4]  = { 1, 1, 1, 1 };
};

static bool parse_gguf_file(
        const mapped_file &                              mf,
        std::unordered_map<std::string, gguf_tensor_ref> & tensors,
        std::string &                                    err) {
    byte_cursor cur{ mf.data, mf.size, 0 };
    uint32_t magic   = 0;
    uint32_t version = 0;
    int64_t  n_tens  = 0;
    int64_t  n_kv    = 0;
    if (!cur.read(magic) || magic != GGUF_MAGIC_LE ||
        !cur.read(version) || (version != 2u && version != 3u) ||
        !cur.read(n_tens) || n_tens < 0 || (uint64_t) n_tens > (cur.len - cur.pos) / 32u ||
        !cur.read(n_kv) || n_kv < 0 || (uint64_t) n_kv > (cur.len - cur.pos) / 12u) {
        err = "invalid GGUF header";
        return false;
    }

    uint32_t alignment = 32u;
    for (int64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t    vtype = 0;
        if (!cur.read_str(key) || !cur.read(vtype)) {
            err = "corrupt GGUF KV header";
            return false;
        }
        uint32_t u32_val = 0;
        if (!skip_gguf_value(cur, vtype, &u32_val)) {
            err = "unsupported or corrupt GGUF KV value for key: " + key;
            return false;
        }
        if (key == "general.alignment" && vtype == GGUF_VAL_UINT32 && u32_val > 0 && (u32_val & (u32_val - 1u)) == 0) {
            alignment = u32_val;
        }
    }

    struct raw_tinfo {
        std::string name;
        uint32_t    n_dims = 0;
        uint64_t    ne[4]  = { 1, 1, 1, 1 };
        uint32_t    qtype  = 0;
        uint64_t    offset = 0;
    };
    if ((uint64_t) n_tens > (cur.len - cur.pos) / 32u) {
        err = "GGUF tensor count exceeds file size";
        return false;
    }
    std::vector<raw_tinfo> infos((size_t) n_tens);
    for (int64_t i = 0; i < n_tens; ++i) {
        auto & ti = infos[(size_t) i];
        if (!cur.read_str(ti.name) || !cur.read(ti.n_dims) || ti.n_dims == 0 || ti.n_dims > 4) {
            err = "corrupt GGUF tensor info";
            return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!cur.read(ti.ne[d]) || ti.ne[d] == 0) {
                err = "invalid GGUF tensor dimension for " + ti.name;
                return false;
            }
        }
        if (!cur.read(ti.qtype) || !cur.read(ti.offset)) {
            err = "corrupt GGUF tensor type/offset for " + ti.name;
            return false;
        }
    }

    const size_t data_base = q35_align_up(cur.pos, alignment);
    if (data_base > mf.size) {
        err = "GGUF data section out of bounds";
        return false;
    }

    for (const auto & ti : infos) {
        if (ti.name.rfind("blk.32.", 0) == 0 || ti.name.rfind("mtp.", 0) == 0 || ti.name.rfind("nextn.", 0) == 0) {
            continue;
        }
        if (!q35_is_supported_gguf_qtype(ti.qtype)) {
            err = "unsupported tensor qtype " + std::to_string(ti.qtype) + " on " + ti.name;
            return false;
        }
        const size_t row_bytes = q35_gguf_row_bytes(ti.qtype, ti.ne[0]);
        if (row_bytes == 0) {
            err = "invalid tensor row size for qtype " + std::to_string(ti.qtype) + " on " + ti.name;
            return false;
        }
        uint64_t nrows64 = 1u;
        for (uint32_t d = 1u; d < ti.n_dims; ++d) {
            if (ti.ne[d] > UINT64_MAX / nrows64) {
                err = "GGUF tensor dimension overflow: " + ti.name;
                return false;
            }
            nrows64 *= ti.ne[d];
        }
        if (nrows64 > (uint64_t) SIZE_MAX / row_bytes) {
            err = "GGUF tensor byte size overflow: " + ti.name;
            return false;
        }
        const size_t nbytes = row_bytes * (size_t) nrows64;
        if (ti.offset > (uint64_t) (mf.size - data_base) || (uint64_t) nbytes > (uint64_t) (mf.size - data_base) - ti.offset) {
            err = "GGUF tensor out of file bounds: " + ti.name;
            return false;
        }
        gguf_tensor_ref ref;
        ref.data   = mf.data + data_base + (size_t) ti.offset;
        ref.nbytes = nbytes;
        ref.qtype  = ti.qtype;
        ref.n_dims = ti.n_dims;
        for (int d = 0; d < 4; ++d) {
            ref.ne[d] = ti.ne[d];
        }
        tensors[ti.name] = ref;
    }

    return true;
}

static const gguf_tensor_ref * require_tensor(
        const std::unordered_map<std::string, gguf_tensor_ref> & map,
        const std::string &                                      name,
        uint64_t                                                 exp_ne0,
        uint64_t                                                 exp_rows,
        std::string &                                            err) {
    auto it = map.find(name);
    if (it == map.end()) {
        err = "missing required tensor: " + name;
        return nullptr;
    }
    const auto & t = it->second;
    const uint64_t rows = t.ne[1] * t.ne[2] * t.ne[3];
    if (t.ne[0] != exp_ne0 || rows != exp_rows) {
        err = "unexpected shape for " + name + ": got [" + std::to_string(t.ne[0]) + ", " +
              std::to_string(rows) + "], expected [" + std::to_string(exp_ne0) + ", " + std::to_string(exp_rows) + "]";
        return nullptr;
    }
    return &t;
}

static const gguf_tensor_ref * find_tensor(
        const std::unordered_map<std::string, gguf_tensor_ref> & map,
        const std::string &                                      name) {
    auto it = map.find(name);
    return it == map.end() ? nullptr : &it->second;
}

static const uint8_t * row_ptr(const gguf_tensor_ref & t, uint32_t row_idx) {
    return t.data + (size_t) row_idx * q35_gguf_row_bytes(t.qtype, t.ne[0]);
}

static std::string blk_name(uint32_t il, const char * suffix) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "blk.%u.%s", il, suffix);
    return std::string(buf);
}

} // namespace

bool load_qwen35_4b_weights(
        const char *                     path_model,
        const std::vector<std::string> & splits,
        bool                             no_alloc,
        distilled_weights &              out,
        std::string &                    err) {
    if (!path_model || path_model[0] == '\0') {
        err = "empty GGUF model path";
        return false;
    }

    std::vector<std::string> paths;
    if (!splits.empty()) {
        paths = splits;
    } else {
        paths.emplace_back(path_model);
    }

    std::vector<mapped_file> mfiles(paths.size());
    std::unordered_map<std::string, gguf_tensor_ref> tensors;
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!mfiles[i].open_readonly(paths[i], err)) {
            return false;
        }
        if (!parse_gguf_file(mfiles[i], tensors, err)) {
            return false;
        }
    }

    const auto * t_embd = require_tensor(tensors, "token_embd.weight", Q35_N_EMBD, Q35_N_VOCAB, err);
    if (!t_embd) {
        return false;
    }
    const auto * t_out_norm = require_tensor(tensors, "output_norm.weight", Q35_N_EMBD, 1, err);
    if (!t_out_norm) {
        return false;
    }

    const gguf_tensor_ref * t_output = find_tensor(tensors, "output.weight");
    if (t_output) {
        if (!require_tensor(tensors, "output.weight", Q35_N_EMBD, Q35_N_VOCAB, err)) {
            return false;
        }
        if (t_output->data == t_embd->data) {
            t_output = nullptr;
        }
    }

    struct layer_sources {
        const gguf_tensor_ref * attn_norm      = nullptr;
        const gguf_tensor_ref * post_attn_norm = nullptr;
        const gguf_tensor_ref * ffn_gate       = nullptr;
        const gguf_tensor_ref * ffn_up         = nullptr;
        const gguf_tensor_ref * ffn_gate_up    = nullptr;
        const gguf_tensor_ref * ffn_down       = nullptr;

        // GDN
        const gguf_tensor_ref * gdn_qkvz       = nullptr;
        const gguf_tensor_ref * gdn_qkv        = nullptr;
        const gguf_tensor_ref * gdn_gate       = nullptr;
        const gguf_tensor_ref * ssm_conv1d     = nullptr;
        const gguf_tensor_ref * ssm_dt         = nullptr;
        const gguf_tensor_ref * ssm_a          = nullptr;
        const gguf_tensor_ref * ssm_ba         = nullptr;
        const gguf_tensor_ref * ssm_beta       = nullptr;
        const gguf_tensor_ref * ssm_alpha      = nullptr;
        const gguf_tensor_ref * ssm_norm       = nullptr;
        const gguf_tensor_ref * ssm_out        = nullptr;

        // Full attention
        const gguf_tensor_ref * attn_qkv       = nullptr;
        const gguf_tensor_ref * attn_q         = nullptr;
        const gguf_tensor_ref * attn_k         = nullptr;
        const gguf_tensor_ref * attn_v         = nullptr;
        const gguf_tensor_ref * attn_out       = nullptr;
        const gguf_tensor_ref * attn_q_norm    = nullptr;
        const gguf_tensor_ref * attn_k_norm    = nullptr;
    };

    std::vector<layer_sources> lsrc(Q35_N_LAYER);
    for (uint32_t il = 0; il < Q35_N_LAYER; ++il) {
        auto & ls = lsrc[il];
        ls.attn_norm = require_tensor(tensors, blk_name(il, "attn_norm.weight"), Q35_N_EMBD, 1, err);
        if (!ls.attn_norm) return false;
        const std::string pan_name = find_tensor(tensors, blk_name(il, "post_attention_norm.weight"))
            ? blk_name(il, "post_attention_norm.weight")
            : blk_name(il, "post_attn_norm.weight");
        ls.post_attn_norm = require_tensor(tensors, pan_name, Q35_N_EMBD, 1, err);
        if (!ls.post_attn_norm) return false;

        ls.ffn_gate_up = find_tensor(tensors, blk_name(il, "ffn_gate_up.weight"));
        if (ls.ffn_gate_up) {
            if (!require_tensor(tensors, blk_name(il, "ffn_gate_up.weight"), Q35_N_EMBD, 2u * Q35_N_FF, err)) return false;
        } else {
            ls.ffn_gate = require_tensor(tensors, blk_name(il, "ffn_gate.weight"), Q35_N_EMBD, Q35_N_FF, err);
            if (!ls.ffn_gate) return false;
            ls.ffn_up   = require_tensor(tensors, blk_name(il, "ffn_up.weight"), Q35_N_EMBD, Q35_N_FF, err);
            if (!ls.ffn_up) return false;
        }
        ls.ffn_down = require_tensor(tensors, blk_name(il, "ffn_down.weight"), Q35_N_FF, Q35_N_EMBD, err);
        if (!ls.ffn_down) return false;

        if (q35_is_gdn_layer(il)) {
            ls.gdn_qkvz = find_tensor(tensors, blk_name(il, "attn_qkv_gate.weight"));
            if (ls.gdn_qkvz) {
                if (!require_tensor(tensors, blk_name(il, "attn_qkv_gate.weight"), Q35_N_EMBD, Q35_GDN_CONV_CH + Q35_GDN_D_INNER, err)) return false;
            } else {
                ls.gdn_qkv  = require_tensor(tensors, blk_name(il, "attn_qkv.weight"), Q35_N_EMBD, Q35_GDN_CONV_CH, err);
                if (!ls.gdn_qkv) return false;
                ls.gdn_gate = require_tensor(tensors, blk_name(il, "attn_gate.weight"), Q35_N_EMBD, Q35_GDN_D_INNER, err);
                if (!ls.gdn_gate) return false;
            }
            ls.ssm_conv1d = require_tensor(tensors, blk_name(il, "ssm_conv1d.weight"), Q35_GDN_D_CONV, Q35_GDN_CONV_CH, err);
            if (!ls.ssm_conv1d) return false;
            ls.ssm_dt     = require_tensor(tensors, blk_name(il, "ssm_dt.bias"), Q35_GDN_V_HEADS, 1, err);
            if (!ls.ssm_dt) return false;
            ls.ssm_a      = require_tensor(tensors, blk_name(il, "ssm_a"), Q35_GDN_V_HEADS, 1, err);
            if (!ls.ssm_a) return false;

            ls.ssm_ba = find_tensor(tensors, blk_name(il, "ssm_beta_alpha.weight"));
            if (ls.ssm_ba) {
                if (!require_tensor(tensors, blk_name(il, "ssm_beta_alpha.weight"), Q35_N_EMBD, 2u * Q35_GDN_V_HEADS, err)) return false;
            } else {
                ls.ssm_beta  = require_tensor(tensors, blk_name(il, "ssm_beta.weight"), Q35_N_EMBD, Q35_GDN_V_HEADS, err);
                if (!ls.ssm_beta) return false;
                ls.ssm_alpha = require_tensor(tensors, blk_name(il, "ssm_alpha.weight"), Q35_N_EMBD, Q35_GDN_V_HEADS, err);
                if (!ls.ssm_alpha) return false;
            }
            ls.ssm_norm = require_tensor(tensors, blk_name(il, "ssm_norm.weight"), Q35_GDN_HEAD_DIM, 1, err);
            if (!ls.ssm_norm) return false;
            ls.ssm_out  = require_tensor(tensors, blk_name(il, "ssm_out.weight"), Q35_GDN_D_INNER, Q35_N_EMBD, err);
            if (!ls.ssm_out) return false;
        } else {
            const uint32_t qg_rows = Q35_ATTN_Q_DIM * 2u;
            const uint32_t kv_rows = Q35_ATTN_KV_DIM;
            ls.attn_qkv = find_tensor(tensors, blk_name(il, "attn_qkv.weight"));
            if (ls.attn_qkv) {
                if (!require_tensor(tensors, blk_name(il, "attn_qkv.weight"), Q35_N_EMBD, qg_rows + 2u * kv_rows, err)) return false;
            } else {
                ls.attn_q = require_tensor(tensors, blk_name(il, "attn_q.weight"), Q35_N_EMBD, qg_rows, err);
                if (!ls.attn_q) return false;
                ls.attn_k = require_tensor(tensors, blk_name(il, "attn_k.weight"), Q35_N_EMBD, kv_rows, err);
                if (!ls.attn_k) return false;
                ls.attn_v = require_tensor(tensors, blk_name(il, "attn_v.weight"), Q35_N_EMBD, kv_rows, err);
                if (!ls.attn_v) return false;
            }
            ls.attn_out    = require_tensor(tensors, blk_name(il, "attn_output.weight"), Q35_ATTN_Q_DIM, Q35_N_EMBD, err);
            if (!ls.attn_out) return false;
            ls.attn_q_norm = require_tensor(tensors, blk_name(il, "attn_q_norm.weight"), Q35_ATTN_HEAD_DIM, 1, err);
            if (!ls.attn_q_norm) return false;
            ls.attn_k_norm = require_tensor(tensors, blk_name(il, "attn_k_norm.weight"), Q35_ATTN_HEAD_DIM, 1, err);
            if (!ls.attn_k_norm) return false;
        }
    }

    q35_weight_dir dir = {};
    dir.magic       = Q35_WEIGHT_DIR_MAGIC;
    dir.version     = Q35_PROTOCOL_VERSION;
    dir.has_lm_head = t_output ? 1u : 0u;

    constexpr size_t Q35_WEIGHT_SLAB_MAX_BYTES = 1024ull * 1024ull * 1024ull;

    uint32_t slab_idx                        = 0u;
    size_t   slab_bytes[Q35_MAX_WEIGHT_SLABS] = {};
    size_t   cursor                          = q35_align_up(sizeof(q35_weight_dir), 128u);
    bool     slab_has_wt                     = false;

    auto ensure_slab_space = [&](size_t need_bytes) -> bool {
        if (slab_has_wt && q35_align_up(cursor + need_bytes, Q35_ARENA_ALIGN_2MB) > Q35_WEIGHT_SLAB_MAX_BYTES) {
            if (slab_idx + 1u >= Q35_MAX_WEIGHT_SLABS) {
                err = "weight layout exceeds Q35_MAX_WEIGHT_SLABS";
                return false;
            }
            slab_bytes[slab_idx] = q35_align_up(cursor, Q35_ARENA_ALIGN_2MB);
            ++slab_idx;
            cursor      = 0u;
            slab_has_wt = false;
        }
        return true;
    };

    auto alloc_wt = [&](q35_wt_desc & d) -> bool {
        const size_t sz = q35_align_up((size_t) d.size, 128u);
        if (!ensure_slab_space(sz)) {
            return false;
        }
        d.slab_idx  = slab_idx;
        d.off       = cursor;
        cursor     += sz;
        slab_has_wt = true;
        return true;
    };

    if (!q35_plan_2d_tiled(t_embd->qtype, Q35_N_EMBD, Q35_N_VOCAB, dir.tok_embd) ||
        !q35_plan_1d_f32(Q35_N_EMBD, 1, dir.output_norm)) {
        err = "failed to plan global weights";
        return false;
    }
    if (!alloc_wt(dir.tok_embd) || !alloc_wt(dir.output_norm)) {
        return false;
    }

    if (t_output) {
        if (!q35_plan_2d_tiled(t_output->qtype, Q35_N_EMBD, Q35_N_VOCAB, dir.lm_head)) {
            err = "failed to plan untied output.weight";
            return false;
        }
        if (!alloc_wt(dir.lm_head)) {
            return false;
        }
    }

    for (uint32_t il = 0; il < Q35_N_LAYER; ++il) {
        const auto & ls = lsrc[il];
        auto &       lw = dir.layers[il];
        lw.is_gdn       = q35_is_gdn_layer(il) ? 1u : 0u;

        const gguf_tensor_ref & t_fg = ls.ffn_gate_up ? *ls.ffn_gate_up : *ls.ffn_gate;
        const gguf_tensor_ref & t_fu = ls.ffn_gate_up ? *ls.ffn_gate_up : *ls.ffn_up;

        if (!q35_plan_1d_f32(Q35_N_EMBD, 1, lw.attn_norm) ||
            !q35_plan_1d_f32(Q35_N_EMBD, 1, lw.post_attn_norm) ||
            !q35_plan_2d_tiled(t_fg.qtype, Q35_N_EMBD, Q35_N_FF, lw.ffn_gate) ||
            !q35_plan_2d_tiled(t_fu.qtype, Q35_N_EMBD, Q35_N_FF, lw.ffn_up) ||
            !q35_plan_2d_tiled(ls.ffn_down->qtype, Q35_N_FF, Q35_N_EMBD, lw.ffn_down)) {
            err = "failed to plan norm/FFN weights on layer " + std::to_string(il);
            return false;
        }
        if (lw.is_gdn) {
            const gguf_tensor_ref & t_qkv   = ls.gdn_qkvz ? *ls.gdn_qkvz : *ls.gdn_qkv;
            const gguf_tensor_ref & t_gate  = ls.gdn_qkvz ? *ls.gdn_qkvz : *ls.gdn_gate;
            const gguf_tensor_ref & t_beta  = ls.ssm_ba ? *ls.ssm_ba : *ls.ssm_beta;
            const gguf_tensor_ref & t_alpha = ls.ssm_ba ? *ls.ssm_ba : *ls.ssm_alpha;

            if (!q35_plan_2d_tiled(t_qkv.qtype,   Q35_N_EMBD, Q35_GDN_CONV_CH, lw.gdn_wqkv) ||
                !q35_plan_2d_tiled(t_gate.qtype,  Q35_N_EMBD, Q35_GDN_D_INNER, lw.gdn_wz) ||
                !q35_plan_2d_tiled(t_beta.qtype,  Q35_N_EMBD, Q35_GDN_V_HEADS, lw.gdn_wbeta) ||
                !q35_plan_2d_tiled(t_alpha.qtype, Q35_N_EMBD, Q35_GDN_V_HEADS, lw.gdn_walpha) ||
                !q35_plan_1d_f32(Q35_GDN_D_CONV, Q35_GDN_CONV_CH, lw.ssm_conv1d) ||
                !q35_plan_1d_f32(Q35_GDN_V_HEADS, 1, lw.ssm_dt_bias) ||
                !q35_plan_1d_f32(Q35_GDN_V_HEADS, 1, lw.ssm_a) ||
                !q35_plan_1d_f32(Q35_GDN_HEAD_DIM, 1, lw.ssm_norm) ||
                !q35_plan_2d_tiled(ls.ssm_out->qtype, Q35_GDN_D_INNER, Q35_N_EMBD, lw.ssm_out)) {
                err = "failed to plan GDN weights on layer " + std::to_string(il);
                return false;
            }
            // Coalesce 1D F32 weights contiguously at the start of the layer in one slab
            const size_t f32_block_bytes =
                q35_align_up((size_t) lw.attn_norm.size,      128u) +
                q35_align_up((size_t) lw.post_attn_norm.size, 128u) +
                q35_align_up((size_t) lw.ssm_dt_bias.size,    128u) +
                q35_align_up((size_t) lw.ssm_a.size,          128u) +
                q35_align_up((size_t) lw.ssm_norm.size,       128u) +
                q35_align_up((size_t) lw.ssm_conv1d.size,     128u);
            if (!ensure_slab_space(f32_block_bytes) ||
                !alloc_wt(lw.attn_norm) ||
                !alloc_wt(lw.post_attn_norm) ||
                !alloc_wt(lw.ssm_dt_bias) ||
                !alloc_wt(lw.ssm_a) ||
                !alloc_wt(lw.ssm_norm) ||
                !alloc_wt(lw.ssm_conv1d)) {
                return false;
            }

            // 2D tiled weights
            if (!alloc_wt(lw.gdn_wqkv) ||
                !alloc_wt(lw.gdn_wz) ||
                !alloc_wt(lw.gdn_wbeta) ||
                !alloc_wt(lw.gdn_walpha) ||
                !alloc_wt(lw.ssm_out) ||
                !alloc_wt(lw.ffn_gate) ||
                !alloc_wt(lw.ffn_up) ||
                !alloc_wt(lw.ffn_down)) {
                return false;
            }
        } else {
            const gguf_tensor_ref & t_qg = ls.attn_qkv ? *ls.attn_qkv : *ls.attn_q;
            const gguf_tensor_ref & t_k  = ls.attn_qkv ? *ls.attn_qkv : *ls.attn_k;
            const gguf_tensor_ref & t_v  = ls.attn_qkv ? *ls.attn_qkv : *ls.attn_v;

            if (!q35_plan_2d_tiled(t_qg.qtype, Q35_N_EMBD, Q35_ATTN_Q_DIM,  lw.attn_wq) ||
                !q35_plan_2d_tiled(t_qg.qtype, Q35_N_EMBD, Q35_ATTN_Q_DIM,  lw.attn_wg) ||
                !q35_plan_2d_tiled(t_k.qtype,  Q35_N_EMBD, Q35_ATTN_KV_DIM, lw.attn_wk) ||
                !q35_plan_2d_tiled(t_v.qtype,  Q35_N_EMBD, Q35_ATTN_KV_DIM, lw.attn_wv) ||
                !q35_plan_1d_f32(Q35_ATTN_HEAD_DIM, 1, lw.attn_q_norm) ||
                !q35_plan_1d_f32(Q35_ATTN_HEAD_DIM, 1, lw.attn_k_norm) ||
                !q35_plan_2d_tiled(ls.attn_out->qtype, Q35_ATTN_Q_DIM, Q35_N_EMBD, lw.attn_wo)) {
                err = "failed to plan attention weights on layer " + std::to_string(il);
                return false;
            }
            if (lw.attn_wq.type == HTP_TYPE_F16 || lw.attn_wg.type == HTP_TYPE_F16 ||
                lw.attn_wk.type == HTP_TYPE_F16 || lw.attn_wv.type == HTP_TYPE_F16) {
                err = "unquantized FP16/BF16/F32 attention projection weights are not supported on layer " + std::to_string(il);
                return false;
            }
            // Coalesce 1D F32 weights contiguously at the start of the layer in one slab
            const size_t f32_block_bytes =
                q35_align_up((size_t) lw.attn_norm.size,      128u) +
                q35_align_up((size_t) lw.post_attn_norm.size, 128u) +
                q35_align_up((size_t) lw.attn_q_norm.size,    128u) +
                q35_align_up((size_t) lw.attn_k_norm.size,    128u);
            if (!ensure_slab_space(f32_block_bytes) ||
                !alloc_wt(lw.attn_norm) ||
                !alloc_wt(lw.post_attn_norm) ||
                !alloc_wt(lw.attn_q_norm) ||
                !alloc_wt(lw.attn_k_norm)) {
                return false;
            }

            // 2D tiled weights
            if (!alloc_wt(lw.attn_wq) ||
                !alloc_wt(lw.attn_wg) ||
                !alloc_wt(lw.attn_wk) ||
                !alloc_wt(lw.attn_wv) ||
                !alloc_wt(lw.attn_wo) ||
                !alloc_wt(lw.ffn_gate) ||
                !alloc_wt(lw.ffn_up) ||
                !alloc_wt(lw.ffn_down)) {
                return false;
            }
        }
    }

    slab_bytes[slab_idx] = q35_align_up(cursor, Q35_ARENA_ALIGN_2MB);
    out.n_slabs          = slab_idx + 1u;
    out.arena_bytes      = 0u;
    for (uint32_t s = 0u; s < out.n_slabs; ++s) {
        out.arena_bytes += slab_bytes[s];
    }
    out.dir = dir;

    if (no_alloc) {
        return true;
    }

    for (uint32_t s = 0u; s < out.n_slabs; ++s) {
        if (!out.slabs[s].alloc(slab_bytes[s], /*pin_va=*/false, /*align_2mb=*/true, err)) {
            return false;
        }
    }

    std::memcpy(out.slabs[0].base, &dir, sizeof(dir));

    auto wt_ptr = [&](const q35_wt_desc & d) -> uint8_t * {
        return out.slabs[d.slab_idx].base + d.off;
    };

    if (!q35_repack_2d_rows(wt_ptr(dir.tok_embd), t_embd->data, t_embd->qtype, Q35_N_EMBD, Q35_N_VOCAB) ||
        !q35_dequant_1d_f32((float *) wt_ptr(dir.output_norm), t_out_norm->data, t_out_norm->qtype, Q35_N_EMBD)) {
        err = "failed to repack global weights";
        return false;
    }

    if (t_output) {
        if (!q35_repack_2d_rows(wt_ptr(dir.lm_head), t_output->data, t_output->qtype, Q35_N_EMBD, Q35_N_VOCAB)) {
            err = "failed to repack untied output.weight";
            return false;
        }
    }

    for (uint32_t il = 0; il < Q35_N_LAYER; ++il) {
        const auto & ls = lsrc[il];
        const auto & lw = dir.layers[il];

        const gguf_tensor_ref & t_fg = ls.ffn_gate_up ? *ls.ffn_gate_up : *ls.ffn_gate;
        const gguf_tensor_ref & t_fu = ls.ffn_gate_up ? *ls.ffn_gate_up : *ls.ffn_up;
        const uint32_t up_row_base   = ls.ffn_gate_up ? Q35_N_FF : 0u;

        if (!q35_dequant_1d_f32((float *) wt_ptr(lw.attn_norm), ls.attn_norm->data, ls.attn_norm->qtype, Q35_N_EMBD) ||
            !q35_dequant_1d_f32((float *) wt_ptr(lw.post_attn_norm), ls.post_attn_norm->data, ls.post_attn_norm->qtype, Q35_N_EMBD) ||
            !q35_repack_2d_rows(wt_ptr(lw.ffn_gate), row_ptr(t_fg, 0u), t_fg.qtype, Q35_N_EMBD, Q35_N_FF) ||
            !q35_repack_2d_rows(wt_ptr(lw.ffn_up),   row_ptr(t_fu, up_row_base), t_fu.qtype, Q35_N_EMBD, Q35_N_FF) ||
            !q35_repack_2d_rows(wt_ptr(lw.ffn_down), ls.ffn_down->data, ls.ffn_down->qtype, Q35_N_FF, Q35_N_EMBD)) {
            err = "failed to repack norm/FFN weights on layer " + std::to_string(il);
            return false;
        }

        if (lw.is_gdn) {
            const gguf_tensor_ref & t_qkv   = ls.gdn_qkvz ? *ls.gdn_qkvz : *ls.gdn_qkv;
            const gguf_tensor_ref & t_gate  = ls.gdn_qkvz ? *ls.gdn_qkvz : *ls.gdn_gate;
            const gguf_tensor_ref & t_beta  = ls.ssm_ba ? *ls.ssm_ba : *ls.ssm_beta;
            const gguf_tensor_ref & t_alpha = ls.ssm_ba ? *ls.ssm_ba : *ls.ssm_alpha;
            const uint32_t z_row_base       = ls.gdn_qkvz ? Q35_GDN_CONV_CH : 0u;
            const uint32_t alpha_row_base   = ls.ssm_ba ? Q35_GDN_V_HEADS : 0u;

            // Permute gdn_wqkv [2560, 8192] into 8 worker groups [w = 0..7][Q_256 | K_256 | V_512]
            const size_t qk_slice_bytes = q35_tiled_slice_bytes(lw.gdn_wqkv.type, Q35_N_EMBD, 256u);
            const size_t v_slice_bytes  = q35_tiled_slice_bytes(lw.gdn_wqkv.type, Q35_N_EMBD, 512u);
            const size_t w_slice_bytes  = 2u * qk_slice_bytes + v_slice_bytes;
            uint8_t *    wqkv_dst       = wt_ptr(lw.gdn_wqkv);
            for (uint32_t w = 0; w < Q35_N_WORKERS; ++w) {
                uint8_t * w_dst = wqkv_dst + (size_t) w * w_slice_bytes;
                if (!q35_repack_2d_rows(w_dst,                          row_ptr(t_qkv, w * 256u),         t_qkv.qtype, Q35_N_EMBD, 256u) ||
                    !q35_repack_2d_rows(w_dst + qk_slice_bytes,         row_ptr(t_qkv, 2048u + w * 256u), t_qkv.qtype, Q35_N_EMBD, 256u) ||
                    !q35_repack_2d_rows(w_dst + 2u * qk_slice_bytes,    row_ptr(t_qkv, 4096u + w * 512u), t_qkv.qtype, Q35_N_EMBD, 512u)) {
                    err = "failed to repack GDN wqkv on layer " + std::to_string(il);
                    return false;
                }
            }

            // Permute ssm_conv1d [4, 8192] into [w = 0..7][tap = 0..3][1024] (Q_256 | K_256 | V_512 per worker)
            std::vector<float> conv_raw(Q35_GDN_D_CONV * Q35_GDN_CONV_CH);
            if (!q35_dequant_1d_f32(conv_raw.data(), ls.ssm_conv1d->data, ls.ssm_conv1d->qtype, Q35_GDN_D_CONV * Q35_GDN_CONV_CH)) {
                err = "failed to dequantize ssm_conv1d on layer " + std::to_string(il);
                return false;
            }
            float * conv_dst = (float *) wt_ptr(lw.ssm_conv1d);
            for (uint32_t w = 0; w < Q35_N_WORKERS; ++w) {
                for (uint32_t tap = 0; tap < Q35_GDN_D_CONV; ++tap) {
                    float * tap_dst = conv_dst + ((size_t) w * Q35_GDN_D_CONV + tap) * 1024u;
                    for (uint32_t c = 0; c < 256u; ++c) {
                        tap_dst[c]        = conv_raw[(size_t) (w * 256u + c) * Q35_GDN_D_CONV + tap];
                        tap_dst[256u + c] = conv_raw[(size_t) (2048u + w * 256u + c) * Q35_GDN_D_CONV + tap];
                    }
                    for (uint32_t c = 0; c < 512u; ++c) {
                        tap_dst[512u + c] = conv_raw[(size_t) (4096u + w * 512u + c) * Q35_GDN_D_CONV + tap];
                    }
                }
            }

            if (!q35_repack_2d_rows(wt_ptr(lw.gdn_wz),     row_ptr(t_gate, z_row_base),     t_gate.qtype,  Q35_N_EMBD, Q35_GDN_D_INNER) ||
                !q35_repack_2d_rows(wt_ptr(lw.gdn_wbeta),  row_ptr(t_beta, 0u),             t_beta.qtype,  Q35_N_EMBD, Q35_GDN_V_HEADS) ||
                !q35_repack_2d_rows(wt_ptr(lw.gdn_walpha), row_ptr(t_alpha, alpha_row_base), t_alpha.qtype, Q35_N_EMBD, Q35_GDN_V_HEADS) ||
                !q35_dequant_1d_f32((float *) wt_ptr(lw.ssm_dt_bias), ls.ssm_dt->data,     ls.ssm_dt->qtype,     Q35_GDN_V_HEADS) ||
                !q35_dequant_1d_f32((float *) wt_ptr(lw.ssm_a),       ls.ssm_a->data,      ls.ssm_a->qtype,      Q35_GDN_V_HEADS) ||
                !q35_dequant_1d_f32((float *) wt_ptr(lw.ssm_norm),    ls.ssm_norm->data,   ls.ssm_norm->qtype,   Q35_GDN_HEAD_DIM) ||
                !q35_repack_2d_rows(wt_ptr(lw.ssm_out), ls.ssm_out->data, ls.ssm_out->qtype, Q35_GDN_D_INNER, Q35_N_EMBD)) {
                err = "failed to repack GDN weights on layer " + std::to_string(il);
                return false;
            }
        } else {
            const gguf_tensor_ref & t_qg = ls.attn_qkv ? *ls.attn_qkv : *ls.attn_q;
            const gguf_tensor_ref & t_k  = ls.attn_qkv ? *ls.attn_qkv : *ls.attn_k;
            const gguf_tensor_ref & t_v  = ls.attn_qkv ? *ls.attn_qkv : *ls.attn_v;
            const uint32_t k_row_base    = ls.attn_qkv ? 8192u : 0u;
            const uint32_t v_row_base    = ls.attn_qkv ? 9216u : 0u;

            // De-interleave [Q_h(256), gate_h(256)] per head h = 0..15 into contiguous wq and wg
            const size_t head_slice_bytes = q35_tiled_slice_bytes(lw.attn_wq.type, Q35_N_EMBD, Q35_ATTN_HEAD_DIM);
            uint8_t *    wq_dst           = wt_ptr(lw.attn_wq);
            uint8_t *    wg_dst           = wt_ptr(lw.attn_wg);
            for (uint32_t h = 0; h < Q35_ATTN_N_HEAD; ++h) {
                const uint32_t q_row = h * 2u * Q35_ATTN_HEAD_DIM;
                const uint32_t g_row = q_row + Q35_ATTN_HEAD_DIM;
                if (!q35_repack_2d_rows(wq_dst + (size_t) h * head_slice_bytes, row_ptr(t_qg, q_row), t_qg.qtype, Q35_N_EMBD, Q35_ATTN_HEAD_DIM) ||
                    !q35_repack_2d_rows(wg_dst + (size_t) h * head_slice_bytes, row_ptr(t_qg, g_row), t_qg.qtype, Q35_N_EMBD, Q35_ATTN_HEAD_DIM)) {
                    err = "failed to repack attention Q/gate weights on layer " + std::to_string(il);
                    return false;
                }
            }

            if (!q35_repack_2d_rows(wt_ptr(lw.attn_wk), row_ptr(t_k, k_row_base), t_k.qtype, Q35_N_EMBD, Q35_ATTN_KV_DIM) ||
                !q35_repack_2d_rows(wt_ptr(lw.attn_wv), row_ptr(t_v, v_row_base), t_v.qtype, Q35_N_EMBD, Q35_ATTN_KV_DIM) ||
                !q35_dequant_1d_f32((float *) wt_ptr(lw.attn_q_norm), ls.attn_q_norm->data, ls.attn_q_norm->qtype, Q35_ATTN_HEAD_DIM) ||
                !q35_dequant_1d_f32((float *) wt_ptr(lw.attn_k_norm), ls.attn_k_norm->data, ls.attn_k_norm->qtype, Q35_ATTN_HEAD_DIM) ||
                !q35_repack_2d_rows(wt_ptr(lw.attn_wo), ls.attn_out->data, ls.attn_out->qtype, Q35_ATTN_Q_DIM, Q35_N_EMBD)) {
                err = "failed to repack attention K/V/out weights on layer " + std::to_string(il);
                return false;
            }
        }
    }

    return true;
}

} // namespace q35_hex
