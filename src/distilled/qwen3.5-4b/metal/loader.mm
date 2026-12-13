#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "loader.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace q35_metal {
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
};

struct byte_cursor {
    const uint8_t * ptr = nullptr;
    size_t          len = 0;
    size_t          pos = 0;

    template <typename T>
    bool read(T & out) {
        if (sizeof(T) > len - pos) {
            return false;
        }
        std::memcpy(&out, ptr + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_str(std::string & out) {
        uint64_t slen = 0;
        if (!read(slen) || slen > (len - pos) || slen > 65536u) {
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

bool skip_gguf_value(byte_cursor & cur, uint32_t vtype, uint32_t * out_u32 = nullptr, int depth = 0) {
    if (depth > 16) {
        return false;
    }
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
            return cur.read(slen) && slen <= (cur.len - cur.pos) && cur.skip((size_t) slen);
        }
        case GGUF_VAL_ARRAY: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) {
                return false;
            }
            if (count > cur.len - cur.pos) {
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
                if (!skip_gguf_value(cur, etype, nullptr, depth + 1)) {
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
    switch (dtype) {
        case Q35M_TYPE_F32:  return (size_t) ne0 * 4u;
        case Q35M_TYPE_Q4_0: return (ne0 % 32u)  == 0u ? (size_t) (ne0 / 32u)  * 18u  : 0u;
        case Q35M_TYPE_Q4_1: return (ne0 % 32u)  == 0u ? (size_t) (ne0 / 32u)  * 20u  : 0u;
        case Q35M_TYPE_Q8_0: return (ne0 % 32u)  == 0u ? (size_t) (ne0 / 32u)  * 34u  : 0u;
        case Q35M_TYPE_Q6_K: return (ne0 % 256u) == 0u ? (size_t) (ne0 / 256u) * 210u : 0u;
        default:             return 0u;
    }
}

uint32_t soa_qs_bytes(uint32_t dtype) {
    if (dtype == Q35M_TYPE_Q4_0) return 16u;
    if (dtype == Q35M_TYPE_Q8_0) return 32u;
    return 0u;
}

bool dtype_supported(uint32_t dtype) {
    switch (dtype) {
        case Q35M_TYPE_F32:
        case Q35M_TYPE_Q4_0:
        case Q35M_TYPE_Q4_1:
        case Q35M_TYPE_Q8_0:
        case Q35M_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

struct gguf_tensor_ref {
    const uint8_t * ptr    = nullptr;
    size_t          nbytes = 0;
    uint32_t        dtype  = 0;
    uint32_t        ne0    = 0;
    uint32_t        ne1    = 1;
};

bool parse_gguf_file(
        const mapped_file & mf,
        std::unordered_map<std::string, gguf_tensor_ref> & tensors,
        std::string & err) {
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

    if (n_kv > (cur.len - cur.pos) / 12u) {
        err = "GGUF metadata count exceeds file size";
        return false;
    }

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!cur.read_str(key) || !cur.read(vtype)) {
            err = "corrupt GGUF metadata";
            return false;
        }
        uint32_t u32_val = 0;
        if (!skip_gguf_value(cur, vtype, &u32_val)) {
            err = "unsupported GGUF metadata type";
            return false;
        }
        if (key == "general.alignment" && vtype == GGUF_VAL_UINT32) {
            if (u32_val == 0u || (u32_val & (u32_val - 1u)) != 0u) {
                err = "invalid GGUF alignment";
                return false;
            }
            alignment = u32_val;
        }
    }

    // Minimum tensor header size is 32 bytes (name len + nd + 1 dim + dtype + offset)
    if (n_t > (cur.len - cur.pos) / 32u || n_t > 65536u) {
        err = "GGUF tensor count exceeds bounds";
        return false;
    }

    struct raw_info {
        std::string name;
        uint32_t    ne0   = 0;
        uint32_t    ne1   = 1;
        uint32_t    dtype = 0;
        uint64_t    off   = 0;
    };
    std::vector<raw_info> infos;
    infos.reserve(std::min<size_t>((size_t) n_t, 1024u));

    for (uint64_t i = 0; i < n_t; ++i) {
        raw_info ri;
        uint32_t nd = 0;
        if (!cur.read_str(ri.name) || !cur.read(nd) || nd == 0 || nd > 4) {
            err = "corrupt GGUF tensor header";
            return false;
        }
        uint64_t dims[4] = { 1, 1, 1, 1 };
        for (uint32_t d = 0; d < nd; ++d) {
            if (!cur.read(dims[d]) || dims[d] == 0u || dims[d] > UINT32_MAX) {
                err = "corrupt GGUF tensor dims";
                return false;
            }
        }
        uint64_t ne1_64 = dims[1];
        if (ne1_64 > UINT32_MAX / dims[2]) {
            err = "GGUF tensor ne1 overflow";
            return false;
        }
        ne1_64 *= dims[2];
        if (ne1_64 > UINT32_MAX / dims[3]) {
            err = "GGUF tensor ne1 overflow";
            return false;
        }
        ne1_64 *= dims[3];
        ri.ne0 = (uint32_t) dims[0];
        ri.ne1 = (uint32_t) ne1_64;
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
            gguf_tensor_ref ref;
            ref.ptr    = nullptr;
            ref.nbytes = 0;
            ref.dtype  = ri.dtype;
            ref.ne0    = ri.ne0;
            ref.ne1    = ri.ne1;
            tensors[ri.name] = ref;
            continue;
        }
        const size_t rb = dtype_row_bytes(ri.dtype, ri.ne0);
        if (rb == 0u) {
            err = "invalid tensor row width: " + ri.name;
            return false;
        }
        if ((size_t) ri.ne1 > SIZE_MAX / rb) {
            err = "tensor size overflow: " + ri.name;
            return false;
        }
        const size_t nb = rb * (size_t) ri.ne1;
        if (ri.off > mf.size - data_base || nb > mf.size - data_base - (size_t) ri.off) {
            err = "tensor out of bounds: " + ri.name;
            return false;
        }
        gguf_tensor_ref ref;
        ref.ptr    = mf.data + data_base + (size_t) ri.off;
        ref.nbytes = nb;
        ref.dtype  = ri.dtype;
        ref.ne0    = ri.ne0;
        ref.ne1    = ri.ne1;
        tensors[ri.name] = ref;
    }

    return true;
}

struct arena_planner {
    struct copy_op {
        size_t          dst_off;
        const uint8_t * src;
        size_t          nbytes;
    };
    struct soa_op {
        size_t          dst_qs_off;
        size_t          dst_d_off;
        const uint8_t * src;
        size_t          n_blocks;
        uint32_t        qs_per_block; // 16 for Q4_0, 32 for Q8_0
    };

    size_t               cursor = 0;
    std::vector<copy_op> ops;
    std::vector<soa_op>  soa_ops;

    void add_tensor(const gguf_tensor_ref & ref, tensor_slice & out) {
        cursor = q35m_align256(cursor);
        const uint32_t off = (uint32_t) cursor;
        if (const uint32_t qpb = soa_qs_bytes(ref.dtype)) {
            const size_t n_blocks = (size_t) ref.ne1 * (ref.ne0 / 32u);
            const size_t qs_bytes = n_blocks * qpb;
            soa_ops.push_back({ cursor, cursor + qs_bytes, ref.ptr, n_blocks, qpb });
            cursor += qs_bytes + n_blocks * 2u;
        } else {
            ops.push_back({ cursor, ref.ptr, ref.nbytes });
            cursor += ref.nbytes;
        }
        out.off   = off;
        out.dtype = ref.dtype;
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
        const uint32_t qpb   = soa_qs_bytes(dtype);
        if (qpb == 0u) {
            err = "concat requires SoA dtype";
            return false;
        }
        uint32_t total_ne1 = 0;
        for (const auto * r : refs) {
            if (r->dtype != dtype || r->ne0 != ne0) {
                err = "concat tensor dtype/ne0 mismatch";
                return false;
            }
            if (r->ne1 > UINT32_MAX - total_ne1) {
                err = "concat tensor ne1 overflow";
                return false;
            }
            total_ne1 += r->ne1;
        }

        cursor = q35m_align256(cursor);
        const uint32_t off = (uint32_t) cursor;

        const size_t total_blocks = (size_t) total_ne1 * (ne0 / 32u);
        size_t qs_cur = cursor;
        size_t d_cur  = cursor + total_blocks * qpb;
        for (const auto * r : refs) {
            const size_t nb = (size_t) r->ne1 * (ne0 / 32u);
            soa_ops.push_back({ qs_cur, d_cur, r->ptr, nb, qpb });
            qs_cur += nb * qpb;
            d_cur  += nb * 2u;
        }
        cursor += total_blocks * (qpb + 2u);
        out.off   = off;
        out.dtype = dtype;
        return true;
    }

    bool add_interleaved_32(
            const gguf_tensor_ref & a,
            const gguf_tensor_ref & b,
            tensor_slice & out,
            std::string & err) {
        const uint32_t qpb = soa_qs_bytes(a.dtype);
        if (qpb == 0u || a.dtype != b.dtype || a.ne0 != b.ne0 || a.ne1 != b.ne1 || (a.ne1 % 32u) != 0u) {
            err = "interleaved_32 tensor shape/dtype mismatch";
            return false;
        }
        const uint32_t n_chunks = a.ne1 / 32u;
        cursor = q35m_align256(cursor);
        const uint32_t off = (uint32_t) cursor;

        const size_t blk_bytes    = (size_t) qpb + 2u;
        const size_t chunk_blocks = 32u * (size_t) (a.ne0 / 32u);
        const size_t chunk_bytes  = chunk_blocks * blk_bytes;
        const size_t total_blocks = (size_t) a.ne1 * 2u * (a.ne0 / 32u);
        size_t qs_cur = cursor;
        size_t d_cur  = cursor + total_blocks * qpb;
        for (uint32_t c = 0; c < n_chunks; ++c) {
            soa_ops.push_back({ qs_cur, d_cur, a.ptr + c * chunk_bytes, chunk_blocks, qpb });
            qs_cur += chunk_blocks * qpb;
            d_cur  += chunk_blocks * 2u;
            soa_ops.push_back({ qs_cur, d_cur, b.ptr + c * chunk_bytes, chunk_blocks, qpb });
            qs_cur += chunk_blocks * qpb;
            d_cur  += chunk_blocks * 2u;
        }
        cursor += total_blocks * blk_bytes;
        out.off   = off;
        out.dtype = a.dtype;
        return true;
    }

    void materialize(uint8_t * dst) const {
        for (const auto & op : ops) {
            std::memcpy(dst + op.dst_off, op.src, op.nbytes);
        }
        for (const auto & op : soa_ops) {
            const size_t    qpb = op.qs_per_block;
            const size_t    bs  = qpb + 2u;
            const uint8_t * s   = op.src;
            uint8_t       * dq  = dst + op.dst_qs_off;
            uint8_t       * dd  = dst + op.dst_d_off;
            for (size_t i = 0; i < op.n_blocks; ++i) {
                std::memcpy(dd + i * 2u,  s + i * bs,      2u);
                std::memcpy(dq + i * qpb, s + i * bs + 2u, qpb);
            }
        }
    }
};

} // namespace

bool load_qwen35_4b_metal_weights(
        const std::string              & path_model,
        const std::vector<std::string> & splits,
        bool                             no_alloc,
        model_weights                  & out,
        std::string                    & err) {
    @autoreleasepool {
      try {
        std::vector<std::string> paths;
        if (!splits.empty()) {
            paths = splits;
        } else {
            paths.push_back(path_model);
        }

        std::vector<mapped_file> files;
        files.reserve(paths.size());
        std::unordered_map<std::string, gguf_tensor_ref> tensors;

        for (const auto & p : paths) {
            mapped_file mf;
            if (!mf.open_readonly(p, err)) {
                return false;
            }
            if (!parse_gguf_file(mf, tensors, err)) {
                return false;
            }
            files.push_back(std::move(mf));
        }

        auto req = [&](const std::string & name, uint32_t exp_ne0, uint32_t exp_ne1,
                       uint32_t dt0, uint32_t dt1 = UINT32_MAX) -> const gguf_tensor_ref * {
            auto it = tensors.find(name);
            if (it == tensors.end()) {
                err = "missing required tensor: " + name;
                return nullptr;
            }
            const auto & t = it->second;
            if (t.ne0 != exp_ne0 || t.ne1 != exp_ne1) {
                err = "unexpected shape for tensor: " + name;
                return nullptr;
            }
            if (!t.ptr || (t.dtype != dt0 && t.dtype != dt1)) {
                err = "unsupported dtype for tensor: " + name;
                return nullptr;
            }
            return &t;
        };
        auto opt = [&](const std::string & name) -> const gguf_tensor_ref * {
            auto it = tensors.find(name);
            return it == tensors.end() ? nullptr : &it->second;
        };

        arena_planner embd_plan;
        arena_planner layers_plan;

        const auto * t_embd = req("token_embd.weight",  Q35M_N_EMBD, Q35M_N_VOCAB, Q35M_TYPE_Q6_K);
        const auto * t_onrm = req("output_norm.weight", Q35M_N_EMBD, 1u,           Q35M_TYPE_F32);
        if (!t_embd || !t_onrm) {
            return false;
        }
        embd_plan.add_tensor(*t_embd, out.tok_embd);
        if (opt("output.weight")) {
            const auto * t_out = req("output.weight", Q35M_N_EMBD, Q35M_N_VOCAB, Q35M_TYPE_Q6_K);
            if (!t_out) {
                return false;
            }
            embd_plan.add_tensor(*t_out, out.output);
        } else {
            out.output = out.tok_embd;
        }
        layers_plan.add_tensor(*t_onrm, out.output_norm);

        for (uint32_t il = 0; il < Q35M_N_LAYER; ++il) {
            auto & lw = out.layers[il];
            lw.is_gdn = q35m_is_gdn_layer(il);
            const std::string pfx = "blk." + std::to_string(il) + ".";

            const auto * t_anorm = req(pfx + "attn_norm.weight",           Q35M_N_EMBD, 1u,          Q35M_TYPE_F32);
            const auto * t_pnorm = req(pfx + "post_attention_norm.weight", Q35M_N_EMBD, 1u,          Q35M_TYPE_F32);
            const auto * t_fgate = req(pfx + "ffn_gate.weight",            Q35M_N_EMBD, Q35M_N_FF,   Q35M_TYPE_Q4_0);
            const auto * t_fup   = req(pfx + "ffn_up.weight",              Q35M_N_EMBD, Q35M_N_FF,   Q35M_TYPE_Q4_0);
            const auto * t_fdown = req(pfx + "ffn_down.weight",            Q35M_N_FF,   Q35M_N_EMBD, Q35M_TYPE_Q4_0, Q35M_TYPE_Q4_1);
            if (!t_anorm || !t_pnorm || !t_fgate || !t_fup || !t_fdown) {
                return false;
            }

            layers_plan.add_tensor(*t_anorm, lw.attn_norm);
            layers_plan.add_tensor(*t_pnorm, lw.post_norm);
            if (!layers_plan.add_interleaved_32(*t_fgate, *t_fup, lw.wgate_up, err)) {
                return false;
            }
            layers_plan.add_tensor(*t_fdown, lw.wdown);

            if (lw.is_gdn) {
                if (opt(pfx + "attn_qkv_gate.weight")) {
                    const auto * t_qkvz = req(pfx + "attn_qkv_gate.weight", Q35M_N_EMBD, Q35M_GDN_QKVZ_DIM, Q35M_TYPE_Q4_0);
                    if (!t_qkvz) {
                        return false;
                    }
                    layers_plan.add_tensor(*t_qkvz, lw.wqkvz);
                } else {
                    const auto * t_qkv = req(pfx + "attn_qkv.weight",  Q35M_N_EMBD, Q35M_GDN_CONV_CH, Q35M_TYPE_Q4_0);
                    const auto * t_z   = req(pfx + "attn_gate.weight", Q35M_N_EMBD, Q35M_GDN_D_INNER, Q35M_TYPE_Q4_0);
                    if (!t_qkv || !t_z || !layers_plan.add_concat({ t_qkv, t_z }, lw.wqkvz, err)) {
                        return false;
                    }
                }

                // alpha first (rows 0..31), beta second (rows 32..63)
                const auto * t_alpha = req(pfx + "ssm_alpha.weight",  Q35M_N_EMBD,      Q35M_GDN_V_HEADS, Q35M_TYPE_Q8_0);
                const auto * t_beta  = req(pfx + "ssm_beta.weight",   Q35M_N_EMBD,      Q35M_GDN_V_HEADS, Q35M_TYPE_Q8_0);
                const auto * t_conv  = req(pfx + "ssm_conv1d.weight", Q35M_GDN_D_CONV,  Q35M_GDN_CONV_CH, Q35M_TYPE_F32);
                const auto * t_a     = req(pfx + "ssm_a",             Q35M_GDN_V_HEADS, 1u,               Q35M_TYPE_F32);
                const auto * t_dt    = req(pfx + "ssm_dt.bias",       Q35M_GDN_V_HEADS, 1u,               Q35M_TYPE_F32);
                const auto * t_snorm = req(pfx + "ssm_norm.weight",   Q35M_GDN_HEAD_DIM,1u,               Q35M_TYPE_F32);
                const auto * t_sout  = req(pfx + "ssm_out.weight",    Q35M_GDN_D_INNER, Q35M_N_EMBD,      Q35M_TYPE_Q8_0);
                if (!t_alpha || !t_beta || !t_conv || !t_a || !t_dt || !t_snorm || !t_sout) {
                    return false;
                }
                if (!layers_plan.add_concat({ t_alpha, t_beta }, lw.wab, err)) {
                    return false;
                }
                layers_plan.add_tensor(*t_conv,  lw.ssm_conv1d);
                layers_plan.add_tensor(*t_a,     lw.ssm_a);
                layers_plan.add_tensor(*t_dt,    lw.ssm_dt);
                layers_plan.add_tensor(*t_snorm, lw.ssm_norm);
                layers_plan.add_tensor(*t_sout,  lw.ssm_out);
            } else {
                const auto * t_wq    = req(pfx + "attn_q.weight",      Q35M_N_EMBD,        Q35M_ATTN_QG_DIM, Q35M_TYPE_Q4_0);
                const auto * t_wk    = req(pfx + "attn_k.weight",      Q35M_N_EMBD,        Q35M_ATTN_KV_DIM, Q35M_TYPE_Q4_0);
                const auto * t_wv    = req(pfx + "attn_v.weight",      Q35M_N_EMBD,        Q35M_ATTN_KV_DIM, Q35M_TYPE_Q4_0);
                const auto * t_qnorm = req(pfx + "attn_q_norm.weight", Q35M_ATTN_HEAD_DIM, 1u,               Q35M_TYPE_F32);
                const auto * t_knorm = req(pfx + "attn_k_norm.weight", Q35M_ATTN_HEAD_DIM, 1u,               Q35M_TYPE_F32);
                const auto * t_wo    = req(pfx + "attn_output.weight", Q35M_ATTN_Q_DIM,    Q35M_N_EMBD,      Q35M_TYPE_Q4_0);
                if (!t_wq || !t_wk || !t_wv || !t_qnorm || !t_knorm || !t_wo) {
                    return false;
                }
                if (!layers_plan.add_concat({ t_wq, t_wk, t_wv }, lw.wqkvg, err)) {
                    return false;
                }
                layers_plan.add_tensor(*t_qnorm, lw.attn_q_norm);
                layers_plan.add_tensor(*t_knorm, lw.attn_k_norm);
                layers_plan.add_tensor(*t_wo,    lw.wo);
            }
        }

        out.embd_bytes   = q35m_align256(embd_plan.cursor);
        out.layers_bytes = q35m_align256(layers_plan.cursor);
        if (out.embd_bytes == 0u || out.layers_bytes == 0u ||
            out.embd_bytes > UINT32_MAX || out.layers_bytes > UINT32_MAX) {
            err = "weight arena size out of bounds";
            return false;
        }

        out.device = MTLCreateSystemDefaultDevice();
        if (!out.device) {
            err = "MTLCreateSystemDefaultDevice returned nil";
            return false;
        }

        const size_t max_buf = (size_t) [out.device maxBufferLength];
        if (out.embd_bytes > max_buf || out.layers_bytes > max_buf) {
            err = "weight arena exceeds Metal maxBufferLength";
            free_qwen35_4b_metal_weights(out);
            return false;
        }

        if (no_alloc) {
            return true;
        }

        out.embd_buf = [out.device newBufferWithLength:out.embd_bytes
                                               options:MTLResourceStorageModeShared];
        out.layers_buf = [out.device newBufferWithLength:out.layers_bytes
                                                 options:MTLResourceStorageModeShared];
        if (!out.embd_buf || !out.layers_buf || ![out.embd_buf contents] || ![out.layers_buf contents]) {
            err = "failed to allocate Metal weight buffers";
            free_qwen35_4b_metal_weights(out);
            return false;
        }

        embd_plan.materialize((uint8_t *) [out.embd_buf contents]);
        layers_plan.materialize((uint8_t *) [out.layers_buf contents]);
        return true;
      } catch (const std::bad_alloc &) {
        err = "out of memory loading weights";
        free_qwen35_4b_metal_weights(out);
        return false;
      }
    }
}

void free_qwen35_4b_metal_weights(model_weights & w) {
    @autoreleasepool {
        w.embd_buf   = nil;
        w.layers_buf = nil;
        w.device     = nil;
    }
}

} // namespace q35_metal
