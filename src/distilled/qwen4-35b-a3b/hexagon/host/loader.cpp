#include "loader.h"
#include "repack.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(_WIN32)
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q4_hex {
namespace {

constexpr uint32_t GGUF_MAGIC_LE = 0x46554747u;

static bool should_pin_mtp_exps() {
    int mode = 1; // 0 = disable, 1 = auto, 2 = always
    if (const char * v = std::getenv("LLAMA_DISTILLED_PIN_MTP_EXPS"); v && *v) {
        mode = std::atoi(v);
    }
    if (mode <= 0) {
        return false;
    }
    if (mode >= 2) {
        return true;
    }
#if defined(__linux__)
    std::FILE * fp = std::fopen("/proc/meminfo", "r");
    if (!fp) {
        return true;
    }
    char   line[256];
    size_t total_mb = 0u;
    while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long val = 0;
        if (std::sscanf(line, "MemTotal: %llu kB", &val) == 1) {
            total_mb = (size_t) (val / 1024ull);
            break;
        }
    }
    std::fclose(fp);
    // Pin blk.40 (~432 MiB) on 16 GB+ devices; unpin into shared cache on 12 GB devices
    return total_mb == 0u || total_mb >= 14336u;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms {};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return true;
    }
    const size_t total_mb = (size_t) (ms.ullTotalPhys / (1024ull * 1024ull));
    return total_mb == 0u || total_mb >= 14336u;
#else
    return true;
#endif
}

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

struct aligned_buf {
    uint8_t * ptr  = nullptr;
    size_t    size = 0;

    aligned_buf() = default;
    ~aligned_buf() {
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

    aligned_buf(const aligned_buf &)            = delete;
    aligned_buf & operator=(const aligned_buf &) = delete;

    bool ensure(size_t n) {
        const size_t need = q4_align_up(std::max<size_t>(n, Q4_ODIRECT_ALIGN), Q4_ODIRECT_ALIGN);
        if (ptr && size >= need) {
            return true;
        }
#if defined(_WIN32)
        _aligned_free(ptr);
        ptr  = nullptr;
        size = 0;
        void * p = _aligned_malloc(need, Q4_ODIRECT_ALIGN);
        if (!p) {
            return false;
        }
#else
        std::free(ptr);
        ptr  = nullptr;
        size = 0;
        void * p = nullptr;
        if (posix_memalign(&p, Q4_ODIRECT_ALIGN, need) != 0 || !p) {
            return false;
        }
#endif
        ptr  = (uint8_t *) p;
        size = need;
        return true;
    }
};

#if defined(_WIN32)
struct win_overlapped_event {
    HANDLE h = nullptr;
    win_overlapped_event() { h = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
    ~win_overlapped_event() {
        if (h) {
            CloseHandle(h);
        }
    }
    win_overlapped_event(const win_overlapped_event &)            = delete;
    win_overlapped_event & operator=(const win_overlapped_event &) = delete;
};
#endif

static bool pread_at_least(q4_file_handle fd, void * dst, size_t min_bytes, size_t req_bytes, uint64_t off) {
    uint8_t * p    = (uint8_t *) dst;
    size_t    done = 0;
#if defined(_WIN32)
    thread_local win_overlapped_event tls_ev;
    if (!tls_ev.h) {
        return false;
    }
    const size_t max_chunk = 64u * 1024u * 1024u;
    while (done < req_bytes) {
        const uint64_t cur_off = off + done;
        const DWORD    want    = (DWORD) std::min(req_bytes - done, max_chunk);
        OVERLAPPED     ov {};
        ov.Offset     = (DWORD) (cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (cur_off >> 32);
        ov.hEvent     = tls_ev.h;
        ResetEvent(tls_ev.h);

        DWORD got = 0;
        if (!ReadFile((HANDLE) fd, p + done, want, &got, &ov)) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult((HANDLE) fd, &ov, &got, TRUE)) {
                    if (GetLastError() == ERROR_HANDLE_EOF) {
                        return done >= min_bytes;
                    }
                    return false;
                }
            } else if (err == ERROR_HANDLE_EOF) {
                return done >= min_bytes;
            } else {
                return false;
            }
        }
        if (got == 0) {
            return done >= min_bytes;
        }
        done += (size_t) got;
    }
    return true;
#else
    while (done < req_bytes) {
        const ssize_t r = ::pread(fd, p + done, req_bytes - done, (off_t) (off + done));
        if (r > 0) {
            done += (size_t) r;
            continue;
        }
        if (r == 0) {
            return done >= min_bytes;
        }
        if (errno == EINTR) {
            continue;
        }
        return false;
    }
    return true;
#endif
}

static bool pread_loop(q4_file_handle fd, void * dst, size_t nbytes, uint64_t off) {
    return pread_at_least(fd, dst, nbytes, nbytes, off);
}

static size_t ggml_type_row_bytes(uint32_t qtype, uint64_t ne0) {
    switch (qtype) {
        case HTP_TYPE_F32:    return (size_t) ne0 * 4u;
        case HTP_TYPE_F16:    return (size_t) ne0 * 2u;
        case HTP_TYPE_BF16:   return (size_t) ne0 * 2u;
        case HTP_TYPE_Q4_0:   return (ne0 % 32u == 0u)  ? (size_t) (ne0 / 32u)  * 18u  : 0u;
        case HTP_TYPE_IQ4_NL: return (ne0 % 32u == 0u)  ? (size_t) (ne0 / 32u)  * 18u  : 0u;
        case HTP_TYPE_Q8_0:   return (ne0 % 32u == 0u)  ? (size_t) (ne0 / 32u)  * 34u  : 0u;
        case HTP_TYPE_Q6_K:   return (ne0 % 256u == 0u) ? (size_t) (ne0 / 256u) * 210u : 0u;
        case HTP_TYPE_I32:    return (size_t) ne0 * 4u;
        case HTP_TYPE_I64:    return (size_t) ne0 * 8u;
        case 24u:             return (size_t) ne0;       // GGML_TYPE_I8 (raw repacked byte blobs)
        default:              return 0u;
    }
}

struct file_reader {
    q4_file_handle       fd      = k_invalid_file_handle;
    uint64_t             size    = 0;
    uint64_t             pos     = 0;
    std::vector<uint8_t> buf;
    uint64_t             buf_off = 0;
    size_t               buf_len = 0;

    bool init(const std::string & path, std::string & err) {
#if defined(_WIN32)
        const std::filesystem::path wp = std::filesystem::u8path(path);
        HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "failed to open GGUF header: " + path;
            return false;
        }
        LARGE_INTEGER fsz {};
        if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0) {
            CloseHandle(h);
            err = "failed to stat GGUF file: " + path;
            return false;
        }
        fd   = (q4_file_handle) h;
        size = (uint64_t) fsz.QuadPart;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "failed to open GGUF header: " + path;
            return false;
        }
        struct stat st = {};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            fd = k_invalid_file_handle;
            err = "failed to stat GGUF file: " + path;
            return false;
        }
        size = (uint64_t) st.st_size;
#endif
        buf.resize(256u * 1024u);
        return true;
    }

    ~file_reader() {
        if (fd != k_invalid_file_handle) {
#if defined(_WIN32)
            CloseHandle((HANDLE) fd);
#else
            ::close(fd);
#endif
        }
    }

    bool read_bytes(void * dst, size_t n) {
        if (n > size - pos) {
            return false;
        }
        uint8_t * out = (uint8_t *) dst;
        while (n > 0) {
            if (pos < buf_off || pos >= buf_off + buf_len) {
                const size_t to_read = (size_t) std::min<uint64_t>(buf.size(), size - pos);
                if (!pread_loop(fd, buf.data(), to_read, pos)) {
                    return false;
                }
                buf_off = pos;
                buf_len = to_read;
            }
            const size_t avail = (size_t) (buf_off + buf_len - pos);
            const size_t take  = std::min(n, avail);
            std::memcpy(out, buf.data() + (pos - buf_off), take);
            out += take;
            pos += take;
            n   -= take;
        }
        return true;
    }

    template <typename T>
    bool read(T & out) {
        return read_bytes(&out, sizeof(T));
    }

    bool read_str(std::string & out) {
        uint64_t slen = 0;
        if (!read(slen) || slen > size - pos) {
            return false;
        }
        out.resize((size_t) slen);
        if (slen > 0 && !read_bytes(out.data(), (size_t) slen)) {
            return false;
        }
        return true;
    }

    bool skip(uint64_t n) {
        if (n > size - pos) {
            return false;
        }
        pos += n;
        return true;
    }
};

static bool read_int_scalar(file_reader & cur, uint32_t vt, uint64_t & out_v) {
    if (vt == GGUF_VAL_UINT32) { uint32_t v = 0; if (!cur.read(v)) return false; out_v = v; return true; }
    if (vt == GGUF_VAL_INT32)  { int32_t  v = 0; if (!cur.read(v)) return false; out_v = (uint64_t) (int64_t) v; return true; }
    if (vt == GGUF_VAL_UINT64) { return cur.read(out_v); }
    if (vt == GGUF_VAL_INT64)  { int64_t  v = 0; if (!cur.read(v)) return false; out_v = (uint64_t) v; return true; }
    return false;
}

static bool skip_gguf_value(file_reader & cur, uint32_t vtype) {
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
            return cur.read(slen) && cur.skip(slen);
        }
        case GGUF_VAL_ARRAY: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) {
                return false;
            }
            if (etype == GGUF_VAL_UINT8 || etype == GGUF_VAL_INT8 || etype == GGUF_VAL_BOOL) {
                return cur.skip(count);
            }
            if (etype == GGUF_VAL_UINT16 || etype == GGUF_VAL_INT16) {
                return count <= (cur.size - cur.pos) / 2 && cur.skip(count * 2u);
            }
            if (etype == GGUF_VAL_UINT32 || etype == GGUF_VAL_INT32 || etype == GGUF_VAL_FLOAT32) {
                return count <= (cur.size - cur.pos) / 4 && cur.skip(count * 4u);
            }
            if (etype == GGUF_VAL_UINT64 || etype == GGUF_VAL_INT64 || etype == GGUF_VAL_FLOAT64) {
                return count <= (cur.size - cur.pos) / 8 && cur.skip(count * 8u);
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

struct wt_meta_entry {
    uint32_t type  = HTP_TYPE_INVALID;
    uint32_t flags = Q4_BUF_WEIGHT;
    uint32_t ne0   = 0;
    uint32_t ne1   = 0;
};

struct gguf_tensor_loc {
    uint32_t file_idx = 0;
    uint64_t file_off = 0;
    uint64_t nbytes   = 0;
    uint32_t qtype    = 0;
    uint32_t n_dims   = 0;
    uint64_t ne[4]    = { 1, 1, 1, 1 };
};

struct parsed_gguf_meta {
    std::string                                    layout_tag;
    uint32_t                                       n_layer              = 0;
    uint32_t                                       n_nextn              = 0;
    float                                          rms_eps              = Q4_RMS_EPS;
    float                                          expert_weights_scale = 1.0f;
    ple_config                                     ple;
    std::unordered_map<uint32_t, q4_exp_layout>    exp_layouts;
    std::unordered_map<std::string, wt_meta_entry> wt_metas;
};

static bool parse_gguf_header(
        const std::string &                              path,
        uint32_t                                         file_idx,
        std::unordered_map<std::string, gguf_tensor_loc> & tensors,
        parsed_gguf_meta &                               meta,
        std::string &                                    err) {
    file_reader cur;
    if (!cur.init(path, err)) {
        return false;
    }

    uint32_t magic   = 0;
    uint32_t version = 0;
    uint64_t n_tens  = 0;
    uint64_t n_kv    = 0;
    if (!cur.read(magic) || magic != GGUF_MAGIC_LE ||
        !cur.read(version) || (version != 2u && version != 3u) ||
        !cur.read(n_tens) || !cur.read(n_kv)) {
        err = "invalid GGUF header: " + path;
        return false;
    }

    uint32_t alignment = 32u;
    const std::string exp_prefix = "distilled.exp_layout.blk.";
    const std::string wm_prefix  = "distilled.wt_meta.";

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t    vtype = 0;
        if (!cur.read_str(key) || !cur.read(vtype)) {
            err = "corrupt GGUF KV header";
            return false;
        }

        uint64_t iv_tmp = 0;
        if (key == "general.alignment" && read_int_scalar(cur, vtype, iv_tmp)) {
            if (iv_tmp > 0 && (iv_tmp & (iv_tmp - 1u)) == 0) {
                alignment = (uint32_t) iv_tmp;
            }
        } else if (key == "distilled.layout" && vtype == GGUF_VAL_STRING) {
            if (!cur.read_str(meta.layout_tag)) return false;
        } else if (key == "qwen4exp.block_count" && read_int_scalar(cur, vtype, iv_tmp)) {
            meta.n_layer = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.nextn_predict_layers" && read_int_scalar(cur, vtype, iv_tmp)) {
            meta.n_nextn = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon" && vtype == GGUF_VAL_FLOAT32) {
            float v = 0.0f;
            if (!cur.read(v)) return false;
            if (v > 0.0f) meta.rms_eps = v;
        } else if (key == "qwen4exp.expert_weights_scale" && vtype == GGUF_VAL_FLOAT32) {
            float v = 0.0f;
            if (!cur.read(v)) return false;
            if (v > 0.0f) meta.expert_weights_scale = v;
        } else if (key == "qwen4exp.ple.ngram_size" && read_int_scalar(cur, vtype, iv_tmp)) {
            meta.ple.ngram_size = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.ple.heads_per_ngram" && read_int_scalar(cur, vtype, iv_tmp)) {
            meta.ple.heads_per_ngram = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.ple.conv_kernel" && read_int_scalar(cur, vtype, iv_tmp)) {
            meta.ple.conv_kernel = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.ple.eos_token_id" && read_int_scalar(cur, vtype, iv_tmp)) {
            meta.ple.eos_token_id = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.ple.image_token_id" && read_int_scalar(cur, vtype, iv_tmp)) {
            meta.ple.image_token_id = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.embedding_length_per_layer_input" && read_int_scalar(cur, vtype, iv_tmp)) {
            meta.ple.head_dim = (uint32_t) iv_tmp;
        } else if (key == "qwen4exp.ple.layers" && vtype == GGUF_VAL_ARRAY) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) return false;
            if (count > 0) meta.ple.enabled = true;
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t lv = 0;
                if (read_int_scalar(cur, etype, lv)) {
                    if (k == 0) meta.ple.layer_idx = (uint32_t) lv;
                } else {
                    if (!skip_gguf_value(cur, etype)) return false;
                }
            }
        } else if (key == "qwen4exp.ple.layer_multipliers" && vtype == GGUF_VAL_ARRAY) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) return false;
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t v = 0;
                if (!read_int_scalar(cur, etype, v)) {
                    if (!skip_gguf_value(cur, etype)) return false;
                }
                if (k < meta.ple.layer_multipliers.size()) {
                    meta.ple.layer_multipliers[(size_t) k] = v;
                }
            }
        } else if ((key == "qwen4exp.ple.head_offsets" || key == "qwen4exp.ple.head_vocab_sizes") && vtype == GGUF_VAL_ARRAY) {
            const bool is_off = (key == "qwen4exp.ple.head_offsets");
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) return false;
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t v = 0;
                if (!read_int_scalar(cur, etype, v)) {
                    if (!skip_gguf_value(cur, etype)) return false;
                }
                if (k < 32u) {
                    if (is_off) meta.ple.head_offsets[(size_t) k]     = (uint32_t) v;
                    else        meta.ple.head_vocab_sizes[(size_t) k] = (uint32_t) v;
                }
            }
        } else if (key.rfind(exp_prefix, 0) == 0 && vtype == GGUF_VAL_ARRAY) {
            const uint32_t blk_id = (uint32_t) std::strtoul(key.c_str() + exp_prefix.size(), nullptr, 10);
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) return false;
            uint32_t vals[8] = {};
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t v = 0;
                if (!read_int_scalar(cur, etype, v)) {
                    if (!skip_gguf_value(cur, etype)) return false;
                }
                if (k < 8u) {
                    vals[k] = (uint32_t) v;
                }
            }
            q4_exp_layout el = {};
            el.expert_stride = vals[0];
            el.gate_off      = vals[1];
            el.up_off        = vals[2];
            el.down_off      = vals[3];
            el.gate_type     = vals[4];
            el.up_type       = vals[5];
            el.down_type     = vals[6];
            el.pad0          = vals[7];
            meta.exp_layouts[blk_id] = el;
        } else if (key.rfind(wm_prefix, 0) == 0 && vtype == GGUF_VAL_ARRAY) {
            const std::string tname = key.substr(wm_prefix.size());
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!cur.read(etype) || !cur.read(count)) return false;
            uint32_t vals[4] = {};
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t v = 0;
                if (!read_int_scalar(cur, etype, v)) {
                    if (!skip_gguf_value(cur, etype)) return false;
                }
                if (k < 4u) {
                    vals[k] = (uint32_t) v;
                }
            }
            wt_meta_entry wm = {};
            wm.ne0   = vals[0];
            wm.ne1   = vals[1];
            wm.type  = vals[2];
            wm.flags = vals[3];
            meta.wt_metas[tname] = wm;
        } else {
            if (!skip_gguf_value(cur, vtype)) {
                err = "unsupported GGUF KV value for key: " + key;
                return false;
            }
        }
    }

    if (meta.ple.enabled && meta.ple.ngram_size >= 2u) {
        meta.ple.n_heads = (meta.ple.ngram_size - 1u) * meta.ple.heads_per_ngram;
    }

    struct raw_tinfo {
        std::string name;
        uint32_t    n_dims = 0;
        uint64_t    ne[4]  = { 1, 1, 1, 1 };
        uint32_t    qtype  = 0;
        uint64_t    offset = 0;
    };
    std::vector<raw_tinfo> infos((size_t) n_tens);
    for (uint64_t i = 0; i < n_tens; ++i) {
        auto & ti = infos[(size_t) i];
        if (!cur.read_str(ti.name) || !cur.read(ti.n_dims) || ti.n_dims == 0 || ti.n_dims > 4) {
            err = "corrupt GGUF tensor info";
            return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!cur.read(ti.ne[d]) || ti.ne[d] == 0) {
                err = "invalid GGUF tensor dim on " + ti.name;
                return false;
            }
        }
        if (!cur.read(ti.qtype) || !cur.read(ti.offset)) {
            err = "corrupt GGUF tensor type/offset on " + ti.name;
            return false;
        }
    }

    const uint64_t data_base = q4_align_up64(cur.pos, alignment);
    if (data_base > cur.size) {
        err = "GGUF data section out of bounds";
        return false;
    }

    for (const auto & ti : infos) {
        const size_t rb = ggml_type_row_bytes(ti.qtype, ti.ne[0]);
        if (rb == 0) {
            continue;
        }
        const uint64_t nrows  = ti.ne[1] * ti.ne[2] * ti.ne[3];
        const uint64_t nbytes = (uint64_t) rb * nrows;
        if (ti.offset > cur.size - data_base || nbytes > cur.size - data_base - ti.offset) {
            err = "GGUF tensor out of file bounds: " + ti.name;
            return false;
        }
        gguf_tensor_loc loc;
        loc.file_idx = file_idx;
        loc.file_off = data_base + ti.offset;
        loc.nbytes   = nbytes;
        loc.qtype    = ti.qtype;
        loc.n_dims   = ti.n_dims;
        for (int d = 0; d < 4; ++d) {
            loc.ne[d] = ti.ne[d];
        }
        tensors[ti.name] = loc;
    }

    return true;
}

static constexpr int8_t k_iq4nl_vals[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static void dequant_row_to_f16(
        const uint8_t * src,
        uint32_t        dtype,
        uint32_t        ne0,
        float           scale,
        uint16_t *      dst) {
    if (dtype == HTP_TYPE_F16 && scale == 1.0f) {
        std::memcpy(dst, src, (size_t) ne0 * sizeof(uint16_t));
        return;
    }
    if (dtype == HTP_TYPE_F16) {
        const uint16_t * hp = (const uint16_t *) src;
        for (uint32_t j = 0; j < ne0; ++j) {
            dst[j] = repack_f32_to_fp16(repack_fp16_to_f32(hp[j]) * scale);
        }
        return;
    }
    if (dtype == HTP_TYPE_BF16) {
        const uint16_t * bp = (const uint16_t *) src;
        for (uint32_t j = 0; j < ne0; ++j) {
            dst[j] = repack_f32_to_fp16(repack_bf16_to_f32(bp[j]) * scale);
        }
        return;
    }
    if (dtype == HTP_TYPE_F32) {
        const float * fp = (const float *) src;
        for (uint32_t j = 0; j < ne0; ++j) {
            dst[j] = repack_f32_to_fp16(fp[j] * scale);
        }
        return;
    }
    if (dtype == HTP_TYPE_Q4_0) {
        const uint32_t nb = ne0 / 32u;
        for (uint32_t ib = 0; ib < nb; ++ib) {
            uint16_t dh = 0;
            std::memcpy(&dh, src + ib * 18u, 2u);
            const float     d  = repack_fp16_to_f32(dh) * scale;
            const uint8_t * qs = src + ib * 18u + 2u;
            uint16_t *      o  = dst + ib * 32u;
            for (uint32_t j = 0; j < 16u; ++j) {
                o[j]       = repack_f32_to_fp16(d * (float) ((int) (qs[j] & 0x0Fu) - 8));
                o[j + 16u] = repack_f32_to_fp16(d * (float) ((int) (qs[j] >> 4)    - 8));
            }
        }
        return;
    }
    if (dtype == HTP_TYPE_IQ4_NL) {
        const uint32_t nb = ne0 / 32u;
        for (uint32_t ib = 0; ib < nb; ++ib) {
            uint16_t dh = 0;
            std::memcpy(&dh, src + ib * 18u, 2u);
            const float     d  = repack_fp16_to_f32(dh) * scale;
            const uint8_t * qs = src + ib * 18u + 2u;
            uint16_t *      o  = dst + ib * 32u;
            for (uint32_t j = 0; j < 16u; ++j) {
                o[j]       = repack_f32_to_fp16(d * (float) k_iq4nl_vals[qs[j] & 0x0Fu]);
                o[j + 16u] = repack_f32_to_fp16(d * (float) k_iq4nl_vals[qs[j] >> 4]);
            }
        }
        return;
    }
    if (dtype == HTP_TYPE_Q8_0) {
        const uint32_t nb = ne0 / 32u;
        for (uint32_t ib = 0; ib < nb; ++ib) {
            uint16_t dh = 0;
            std::memcpy(&dh, src + ib * 34u, 2u);
            const float    d  = repack_fp16_to_f32(dh) * scale;
            const int8_t * qs = (const int8_t *) (src + ib * 34u + 2u);
            uint16_t *     o  = dst + ib * 32u;
            for (uint32_t j = 0; j < 32u; ++j) {
                o[j] = repack_f32_to_fp16(d * (float) qs[j]);
            }
        }
        return;
    }
    if (dtype == HTP_TYPE_Q6_K) {
        const uint32_t nb = ne0 / 256u;
        for (uint32_t ib = 0; ib < nb; ++ib) {
            const uint8_t * blk = src + ib * 210u;
            const uint8_t * ql  = blk;
            const uint8_t * qh  = blk + 128u;
            const int8_t *  sc  = (const int8_t *) (blk + 192u);
            uint16_t dh = 0;
            std::memcpy(&dh, blk + 208u, 2u);
            const float d = repack_fp16_to_f32(dh) * scale;
            uint16_t *  o = dst + ib * 256u;
            for (uint32_t n = 0; n < 256u; n += 128u) {
                for (uint32_t l = 0; l < 32u; ++l) {
                    const uint32_t is = l / 16u;
                    const int8_t q1 = (int8_t) ((ql[l +  0u] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int8_t q2 = (int8_t) ((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int8_t q3 = (int8_t) ((ql[l +  0u] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int8_t q4 = (int8_t) ((ql[l + 32u] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    o[l +  0u] = repack_f32_to_fp16(d * (float) sc[is + 0u] * (float) q1);
                    o[l + 32u] = repack_f32_to_fp16(d * (float) sc[is + 2u] * (float) q2);
                    o[l + 64u] = repack_f32_to_fp16(d * (float) sc[is + 4u] * (float) q3);
                    o[l + 96u] = repack_f32_to_fp16(d * (float) sc[is + 6u] * (float) q4);
                }
                o  += 128u;
                ql += 64u;
                qh += 32u;
                sc += 8u;
            }
        }
        return;
    }
    std::memset(dst, 0, (size_t) ne0 * sizeof(uint16_t));
}

constexpr uint32_t Q4_GATHER_MIN_ITEMS = 2u;
constexpr uint32_t Q4_GATHER_THREADS   = 32u;
constexpr uint32_t Q4_GATHER_SMALL_THR = 8u;

} // namespace

// Model-owned worker pool for parallel O_DIRECT pread gathers.
// Workers spawn lazily up to the largest concurrency requested; caller executes chunk 0.
class q4_gather_pool {
public:
    static constexpr uint32_t k_threads = Q4_GATHER_THREADS;
    static constexpr uint32_t k_workers = k_threads - 1u;

    q4_gather_pool() {
        workers.reserve(k_workers);
    }

    ~q4_gather_pool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & th : workers) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    q4_gather_pool(const q4_gather_pool &)            = delete;
    q4_gather_pool & operator=(const q4_gather_pool &) = delete;

    bool run(uint32_t n_items, const std::function<bool(uint32_t, uint32_t)> & fn, uint32_t max_threads = Q4_GATHER_SMALL_THR) {
        if (n_items < Q4_GATHER_MIN_ITEMS) {
            return fn(0u, n_items);
        }

        std::lock_guard<std::mutex> call_lk(call_mtx);

        const uint32_t lim      = std::min<uint32_t>(k_threads, std::max<uint32_t>(1u, max_threads));
        const uint32_t n_chunks = std::min<uint32_t>(lim, n_items);
        const uint32_t n_active = n_chunks - 1u;

        std::atomic<bool> ok { true };
        {
            std::lock_guard<std::mutex> lk(mtx);
            while (workers.size() < n_active) {
                const uint32_t w         = (uint32_t) workers.size();
                const uint64_t start_gen = gen;
                workers.emplace_back([this, w, start_gen]() { worker_loop(w, start_gen); });
            }
            cur_fn       = &fn;
            cur_ok       = &ok;
            cur_n_items  = n_items;
            cur_n_chunks = n_chunks;
            pending      = n_active;
            ++gen;
        }
        cv_work.notify_all();

        uint32_t c0_begin = 0u;
        uint32_t c0_end   = 0u;
        chunk_range(n_items, n_chunks, 0u, c0_begin, c0_end);
        if (!fn(c0_begin, c0_end)) {
            ok.store(false, std::memory_order_relaxed);
        }

        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return pending == 0u; });
            cur_fn = nullptr;
            cur_ok = nullptr;
        }

        return ok.load(std::memory_order_relaxed);
    }

private:
    static void chunk_range(uint32_t n_items, uint32_t n_chunks, uint32_t idx, uint32_t & begin, uint32_t & end) {
        const uint32_t base = n_items / n_chunks;
        const uint32_t rem  = n_items % n_chunks;
        begin = idx * base + std::min(idx, rem);
        end   = begin + base + (idx < rem ? 1u : 0u);
    }

    void worker_loop(uint32_t worker_idx, uint64_t seen_gen) {
        const uint32_t chunk_idx = worker_idx + 1u;
        for (;;) {
            const std::function<bool(uint32_t, uint32_t)> * fn       = nullptr;
            std::atomic<bool> *                             ok_ptr   = nullptr;
            uint32_t                                        begin    = 0u;
            uint32_t                                        end      = 0u;
            bool                                            has_work = false;

            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]() { return stop || gen != seen_gen; });
                if (stop) {
                    return;
                }
                seen_gen = gen;
                if (chunk_idx < cur_n_chunks) {
                    fn       = cur_fn;
                    ok_ptr   = cur_ok;
                    chunk_range(cur_n_items, cur_n_chunks, chunk_idx, begin, end);
                    has_work = true;
                }
            }

            if (has_work) {
                if (!(*fn)(begin, end)) {
                    ok_ptr->store(false, std::memory_order_relaxed);
                }
                std::lock_guard<std::mutex> lk(mtx);
                if (--pending == 0u) {
                    cv_done.notify_one();
                }
            }
        }
    }

    std::mutex                                      call_mtx;
    std::mutex                                      mtx;
    std::condition_variable                         cv_work;
    std::condition_variable                         cv_done;
    std::vector<std::thread>                        workers;
    const std::function<bool(uint32_t, uint32_t)> * cur_fn       = nullptr;
    std::atomic<bool> *                             cur_ok       = nullptr;
    uint32_t                                        cur_n_items  = 0u;
    uint32_t                                        cur_n_chunks = 0u;
    uint32_t                                        pending      = 0u;
    uint64_t                                        gen          = 0u;
    bool                                            stop         = false;
};

distilled_weights::distilled_weights()
    : gather(std::make_unique<q4_gather_pool>()) {}

distilled_weights::~distilled_weights() = default;

direct_file::~direct_file() {
    close_file();
}

direct_file::direct_file(direct_file && o) noexcept
    : fd(o.fd), size(o.size), is_direct(o.is_direct) {
    o.fd        = k_invalid_file_handle;
    o.size      = 0;
    o.is_direct = false;
}

direct_file & direct_file::operator=(direct_file && o) noexcept {
    if (this != &o) {
        close_file();
        fd          = o.fd;
        size        = o.size;
        is_direct   = o.is_direct;
        o.fd        = k_invalid_file_handle;
        o.size      = 0;
        o.is_direct = false;
    }
    return *this;
}

bool direct_file::open_readonly(const std::string & path, std::string & err) {
    close_file();
#if defined(_WIN32)
    const std::filesystem::path wp = std::filesystem::u8path(path);
    // FILE_FLAG_OVERLAPPED is required so concurrent ReadFile calls do not serialize on the handle
    HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        is_direct = true;
    } else {
        h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED, nullptr);
        is_direct = false;
    }
    if (h == INVALID_HANDLE_VALUE) {
        err = "failed to open GGUF file: " + path;
        return false;
    }
    LARGE_INTEGER fsz {};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(h);
        err = "failed to stat GGUF file: " + path;
        return false;
    }
    fd   = (q4_file_handle) h;
    size = (size_t) fsz.QuadPart;
    return true;
#else
#if defined(__linux__) && defined(O_DIRECT)
    fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        is_direct = true;
    } else {
        fd = ::open(path.c_str(), O_RDONLY);
        is_direct = false;
    }
#else
    fd = ::open(path.c_str(), O_RDONLY);
    is_direct = false;
#endif
    if (fd < 0) {
        err = "failed to open GGUF file: " + path;
        return false;
    }
    struct stat st = {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close_file();
        err = "failed to stat GGUF file: " + path;
        return false;
    }
    size = (size_t) st.st_size;
    return true;
#endif
}

void direct_file::close_file() {
    if (fd != k_invalid_file_handle) {
#if defined(_WIN32)
        CloseHandle((HANDLE) fd);
#else
        ::close(fd);
#endif
        fd = k_invalid_file_handle;
    }
    size      = 0;
    is_direct = false;
}

bool pread_direct_exact(q4_file_handle fd, bool is_direct, void * dst, size_t nbytes, uint64_t file_off) {
    if (nbytes == 0) {
        return true;
    }
    if (!is_direct) {
        return pread_loop(fd, dst, nbytes, file_off);
    }

    // Read through a 4KB-aligned host bounce buffer because Android dma-buf/rpcmem
    // mappings (VM_PFNMAP) reject direct O_DIRECT get_user_pages().
    uint8_t *      out         = (uint8_t *) dst;
    const uint64_t off_aligned = file_off & ~((uint64_t) Q4_ODIRECT_ALIGN - 1u);
    const size_t   lead        = (size_t) (file_off - off_aligned);
    const size_t   chunk_max   = 2u * 1024u * 1024u;
    thread_local aligned_buf bounce;

    size_t   done      = 0;
    uint64_t cur_aoff  = off_aligned;
    size_t   cur_lead  = lead;
    while (done < nbytes) {
        const size_t want     = std::min(nbytes - done, chunk_max - cur_lead);
        const size_t read_len = q4_align_up(cur_lead + want, Q4_ODIRECT_ALIGN);
        if (!bounce.ensure(read_len)) {
            return false;
        }
        if (!pread_at_least(fd, bounce.ptr, cur_lead + want, read_len, cur_aoff)) {
            return false;
        }
        std::memcpy(out + done, bounce.ptr + cur_lead, want);
        done     += want;
        cur_aoff += read_len;
        cur_lead  = 0;
    }
    return true;
}

const uint8_t * pread_direct_aligned_view(q4_file_handle fd, bool is_direct, size_t nbytes, uint64_t file_off) {
    thread_local aligned_buf view_buf;
    if (nbytes == 0u) {
        return view_buf.ptr;
    }
    if (!is_direct) {
        if (!view_buf.ensure(nbytes)) {
            return nullptr;
        }
        return pread_loop(fd, view_buf.ptr, nbytes, file_off) ? view_buf.ptr : nullptr;
    }
    const uint64_t off_aligned = file_off & ~((uint64_t) Q4_ODIRECT_ALIGN - 1u);
    const size_t   lead        = (size_t) (file_off - off_aligned);
    const size_t   read_len    = q4_align_up(lead + nbytes, Q4_ODIRECT_ALIGN);
    if (!view_buf.ensure(read_len)) {
        return nullptr;
    }
    if (!pread_at_least(fd, view_buf.ptr, lead + nbytes, read_len, off_aligned)) {
        return nullptr;
    }
    return view_buf.ptr + lead;
}

bool load_qwen4_35b_weights(
        const char *                     path_model,
        const std::vector<std::string> & splits,
        bool                             no_alloc,
        bool                             load_mtp,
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

    out.files.clear();
    out.files.resize(paths.size());
    std::unordered_map<std::string, gguf_tensor_loc> tensors;
    parsed_gguf_meta meta;

    for (size_t i = 0; i < paths.size(); ++i) {
        if (!parse_gguf_header(paths[i], (uint32_t) i, tensors, meta, err)) {
            return false;
        }
        if (!no_alloc) {
            if (!out.files[i].open_readonly(paths[i], err)) {
                return false;
            }
        }
    }

    const bool is_htp_repacked = (meta.layout_tag == Q4_LAYOUT_TAG);
    if (!is_htp_repacked && !meta.layout_tag.empty()) {
        err = "GGUF distilled.layout mismatch: got '" + meta.layout_tag +
              "', expected '" + std::string(Q4_LAYOUT_TAG) + "' or vanilla GGUF";
        return false;
    }
    out.is_vanilla_gguf = !is_htp_repacked;

    if (meta.n_nextn > 0u && meta.n_layer > meta.n_nextn) {
        meta.n_layer -= meta.n_nextn;
    }

    if (meta.n_layer == 0 || meta.n_layer > Q4_MAX_LAYER) {
        err = "invalid n_layer in GGUF: " + std::to_string(meta.n_layer);
        return false;
    }

    out.rms_eps = meta.rms_eps;
    out.ple     = meta.ple;

    auto find_t = [&](const std::string & name) -> const gguf_tensor_loc * {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    };
    auto req_t = [&](const std::string & name) -> const gguf_tensor_loc * {
        const auto * t = find_t(name);
        if (!t) {
            err = "missing required tensor: " + name;
        }
        return t;
    };

    // Unpinned token_embd.weight
    const auto * t_embd = req_t("token_embd.weight");
    if (!t_embd) {
        return false;
    }
    out.tok_embd.file_idx = t_embd->file_idx;
    out.tok_embd.file_off = t_embd->file_off;
    out.tok_embd.nbytes   = t_embd->nbytes;
    out.tok_embd.dtype    = t_embd->qtype;
    out.tok_embd.ne0      = (uint32_t) t_embd->ne[0];
    out.tok_embd.ne1      = t_embd->ne[1] * t_embd->ne[2] * t_embd->ne[3];

    // Unpinned per_layer_token_embd.weight (blk.1 PLE)
    if (out.ple.enabled) {
        const auto * t_ple = req_t("per_layer_token_embd.weight");
        if (!t_ple) {
            return false;
        }
        out.ple.table.file_idx = t_ple->file_idx;
        out.ple.table.file_off = t_ple->file_off;
        out.ple.table.nbytes   = t_ple->nbytes;
        out.ple.table.dtype    = t_ple->qtype;
        out.ple.table.ne0      = (uint32_t) t_ple->ne[0];
        out.ple.table.ne1      = t_ple->ne[1] * t_ple->ne[2] * t_ple->ne[3];

        if (const auto * t_sc = find_t("per_layer_token_embd.scale")) {
            if (!no_alloc && t_sc->nbytes >= sizeof(float)) {
                float sc = 1.0f;
                const auto & df = out.files[t_sc->file_idx];
                if (pread_direct_exact(df.fd, df.is_direct, &sc, sizeof(float), t_sc->file_off)) {
                    out.ple.table_scale = sc;
                }
            }
        }
    }

    q4_weight_dir dir = {};
    dir.magic                = Q4_WEIGHT_DIR_MAGIC;
    dir.version              = Q4_PROTOCOL_VERSION;
    dir.n_layer              = meta.n_layer;
    dir.has_ple              = out.ple.enabled ? 1u : 0u;
    dir.expert_weights_scale = meta.expert_weights_scale;

    constexpr size_t Q4_WEIGHT_SLAB_MAX_BYTES = 1024ull * 1024ull * 1024ull;

    uint32_t slab_idx                         = 0u;
    size_t   slab_bytes[Q4_MAX_WEIGHT_SLABS]  = {};
    size_t   cursor                           = q4_align_up(sizeof(q4_weight_dir), Q4_ODIRECT_ALIGN);
    bool     slab_has_wt                      = false;

    enum class load_kind : uint8_t {
        VERBATIM = 0,
        F32_1D   = 1,
        TILE_2D  = 2,
    };

    struct copy_job {
        load_kind kind      = load_kind::VERBATIM;
        uint32_t  file_idx  = 0;
        uint64_t  file_off  = 0;
        uint32_t  slab_idx  = 0;
        uint64_t  slab_off  = 0;
        size_t    src_bytes = 0;
        uint32_t  src_type  = 0;
        uint32_t  ne0       = 0;
        uint32_t  ne1       = 0;
    };
    std::vector<copy_job> jobs;
    jobs.reserve(1024);

    auto reserve_slab_space = [&](size_t sz_aligned, uint32_t & out_slab, size_t & out_off) -> bool {
        if (slab_has_wt && q4_align_up(cursor + sz_aligned, Q4_ARENA_ALIGN_2MB) > Q4_WEIGHT_SLAB_MAX_BYTES) {
            if (slab_idx + 1u >= Q4_MAX_WEIGHT_SLABS) {
                err = "hot trunk exceeds Q4_MAX_WEIGHT_SLABS";
                return false;
            }
            slab_bytes[slab_idx] = q4_align_up(cursor, Q4_ARENA_ALIGN_2MB);
            ++slab_idx;
            cursor      = 0u;
            slab_has_wt = false;
        }
        out_slab    = slab_idx;
        out_off     = cursor;
        cursor     += sz_aligned;
        slab_has_wt = true;
        return true;
    };

    auto plan_wt = [&](const std::string & name, q4_wt_desc & desc, bool required = true) -> bool {
        const auto * loc = find_t(name);
        if (!loc) {
            if (required) {
                err = "missing required hot-trunk tensor: " + name;
                return false;
            }
            desc = {};
            return true;
        }

        if (is_htp_repacked) {
            const size_t sz_aligned = q4_align_up((size_t) loc->nbytes, Q4_ODIRECT_ALIGN);
            uint32_t sidx = 0u;
            size_t   soff = 0u;
            if (!reserve_slab_space(sz_aligned, sidx, soff)) {
                return false;
            }
            desc = {};
            desc.off      = soff;
            desc.size     = (uint32_t) loc->nbytes;
            desc.slab_idx = sidx;
            auto wm_it    = meta.wt_metas.find(name);
            if (wm_it != meta.wt_metas.end()) {
                desc.type  = wm_it->second.type;
                desc.flags = wm_it->second.flags;
                desc.ne0   = wm_it->second.ne0;
                desc.ne1   = wm_it->second.ne1;
            } else {
                desc.type  = loc->qtype;
                desc.flags = Q4_BUF_WEIGHT;
                desc.ne0   = (uint32_t) loc->ne[0];
                desc.ne1   = (uint32_t) (loc->ne[1] * loc->ne[2] * loc->ne[3]);
            }
            jobs.push_back({ load_kind::VERBATIM, loc->file_idx, loc->file_off, sidx, soff, (size_t) loc->nbytes, loc->qtype, desc.ne0, desc.ne1 });
            return true;
        }

        // Vanilla GGUF: classify 2D matmul weights (ne0 % 32 == 0) vs 1D/conv F32 tensors
        if (loc->n_dims == 2u && (loc->ne[0] & 31u) == 0u) {
            const uint32_t htp_type = map_ggml_to_htp_type(loc->qtype);
            const uint64_t tbytes   = htp_tiled_matrix_bytes(htp_type, loc->ne[0], loc->ne[1]);
            if (htp_type == HTP_TYPE_INVALID || tbytes == 0u) {
                err = "unsupported 2D vanilla tensor: " + name;
                return false;
            }
            const size_t sz_aligned = q4_align_up((size_t) tbytes, Q4_ODIRECT_ALIGN);
            uint32_t sidx = 0u;
            size_t   soff = 0u;
            if (!reserve_slab_space(sz_aligned, sidx, soff)) {
                return false;
            }
            desc = {};
            desc.off      = soff;
            desc.size     = (uint32_t) tbytes;
            desc.slab_idx = sidx;
            desc.type     = htp_type;
            desc.flags    = Q4_BUF_WEIGHT | Q4_BUF_TILED;
            desc.ne0      = (uint32_t) loc->ne[0];
            desc.ne1      = (uint32_t) loc->ne[1];

            // Split large 2D matrices (e.g. lm_head) into 4096-row strips for parallel tiling and low staging RAM
            const size_t   src_row_b  = ggml_type_row_bytes(loc->qtype, loc->ne[0]);
            const uint64_t n_k_tiles  = loc->ne[0] >> 5;
            const uint32_t tsz        = htp_tile_size(htp_type);
            const uint64_t strip_rows = 4096u;
            for (uint64_t r0 = 0u; r0 < loc->ne[1]; r0 += strip_rows) {
                const uint64_t cur_rows = std::min(strip_rows, loc->ne[1] - r0);
                const uint64_t dst_off  = soff + (r0 >> 5) * n_k_tiles * (uint64_t) tsz;
                jobs.push_back({
                    load_kind::TILE_2D,
                    loc->file_idx,
                    loc->file_off + r0 * src_row_b,
                    sidx,
                    dst_off,
                    (size_t) (cur_rows * src_row_b),
                    loc->qtype,
                    (uint32_t) loc->ne[0],
                    (uint32_t) cur_rows,
                });
            }
            return true;
        }

        // Untiled 1D / conv tensor -> convert to F32 if needed
        const uint64_t n_elems    = loc->ne[0] * loc->ne[1] * loc->ne[2] * loc->ne[3];
        const size_t   f32_bytes  = (size_t) n_elems * sizeof(float);
        const size_t   sz_aligned = q4_align_up(f32_bytes, Q4_ODIRECT_ALIGN);
        uint32_t sidx = 0u;
        size_t   soff = 0u;
        if (!reserve_slab_space(sz_aligned, sidx, soff)) {
            return false;
        }
        desc = {};
        desc.off      = soff;
        desc.size     = (uint32_t) f32_bytes;
        desc.slab_idx = sidx;
        desc.type     = HTP_TYPE_F32;
        desc.flags    = Q4_BUF_WEIGHT;
        desc.ne0      = (uint32_t) loc->ne[0];
        desc.ne1      = (uint32_t) (loc->ne[1] * loc->ne[2] * loc->ne[3]);
        jobs.push_back({
            (loc->qtype == HTP_TYPE_F32) ? load_kind::VERBATIM : load_kind::F32_1D,
            loc->file_idx,
            loc->file_off,
            sidx,
            soff,
            (size_t) loc->nbytes,
            loc->qtype,
            (uint32_t) n_elems,
            1u,
        });
        return true;
    };

    auto build_vanilla_exp = [&](const std::string & pfx, q4_exp_layout & out_lay, vanilla_exp_src & out_src) -> bool {
        const auto * tg = req_t(pfx + "ffn_gate_exps.weight");
        const auto * tu = req_t(pfx + "ffn_up_exps.weight");
        const auto * td = req_t(pfx + "ffn_down_exps.weight");
        if (!tg || !tu || !td) {
            return false;
        }
        if (tg->n_dims != 3u || tu->n_dims != 3u || td->n_dims != 3u ||
            tg->ne[2] != tu->ne[2] || tg->ne[2] != td->ne[2]) {
            err = "invalid vanilla expert dims for " + pfx;
            return false;
        }
        const uint32_t g_type  = map_ggml_to_htp_type(tg->qtype);
        const uint32_t u_type  = map_ggml_to_htp_type(tu->qtype);
        const uint32_t d_type  = map_ggml_to_htp_type(td->qtype);
        const uint64_t g_bytes = htp_tiled_matrix_bytes(g_type, tg->ne[0], tg->ne[1]);
        const uint64_t u_bytes = htp_tiled_matrix_bytes(u_type, tu->ne[0], tu->ne[1]);
        const uint64_t d_bytes = htp_tiled_matrix_bytes(d_type, td->ne[0], td->ne[1]);
        if (g_bytes == 0u || u_bytes == 0u || d_bytes == 0u) {
            err = "unsupported vanilla expert quant type for " + pfx;
            return false;
        }
        const uint32_t gate_off      = 0u;
        const uint32_t up_off        = (uint32_t) q4_align_up((size_t) (gate_off + g_bytes), Q4_EXP_SUB_ALIGN);
        const uint32_t down_off      = (uint32_t) q4_align_up((size_t) (up_off + u_bytes), Q4_EXP_SUB_ALIGN);
        const uint32_t expert_stride = (uint32_t) q4_align_up((size_t) (down_off + d_bytes), Q4_ODIRECT_ALIGN);

        out_lay               = {};
        out_lay.expert_stride = expert_stride;
        out_lay.gate_off      = gate_off;
        out_lay.up_off        = up_off;
        out_lay.down_off      = down_off;
        out_lay.gate_type     = g_type;
        out_lay.up_type       = u_type;
        out_lay.down_type     = d_type;

        out_src           = {};
        out_src.n_experts = (uint32_t) tg->ne[2];
        out_src.gate      = { tg->file_idx, tg->file_off, ggml_type_row_bytes(tg->qtype, tg->ne[0]) * tg->ne[1], tg->qtype, (uint32_t) tg->ne[0], (uint32_t) tg->ne[1] };
        out_src.up        = { tu->file_idx, tu->file_off, ggml_type_row_bytes(tu->qtype, tu->ne[0]) * tu->ne[1], tu->qtype, (uint32_t) tu->ne[0], (uint32_t) tu->ne[1] };
        out_src.down      = { td->file_idx, td->file_off, ggml_type_row_bytes(td->qtype, td->ne[0]) * td->ne[1], td->qtype, (uint32_t) td->ne[0], (uint32_t) td->ne[1] };
        return true;
    };

    // Global hot trunk weights
    if (!plan_wt("output_hc_norm.weight", dir.output_norm) ||
        !plan_wt("output_hc_down.weight", dir.output_hc_down) ||
        !plan_wt("output_hc_up.weight",   dir.output_hc_up) ||
        !plan_wt("output.weight",         dir.lm_head)) {
        return false;
    }

    auto plan_hc = [&](const std::string & pfx, q4_wt_desc & norm, q4_wt_desc & down_inj, q4_wt_desc & up) -> bool {
        if (!plan_wt(pfx + "_norm.weight", norm)) return false;
        if (find_t(pfx + "_down_inject.weight")) {
            if (!plan_wt(pfx + "_down_inject.weight", down_inj)) return false;
        } else {
            if (!plan_wt(pfx + "_down_inj.weight", down_inj)) return false;
        }
        return plan_wt(pfx + "_up.weight", up);
    };

    for (uint32_t il = 0; il < meta.n_layer; ++il) {
        auto & lw = dir.layers[il];
        lw.is_gdn  = q4_is_gdn_layer(il) ? 1u : 0u;
        lw.has_ple = (out.ple.enabled && il == out.ple.layer_idx) ? 1u : 0u;

        const std::string p = "blk." + std::to_string(il) + ".";

        if (is_htp_repacked) {
            auto exp_it = meta.exp_layouts.find(il);
            if (exp_it == meta.exp_layouts.end() || exp_it->second.expert_stride == 0u) {
                err = "missing distilled.exp_layout.blk." + std::to_string(il);
                return false;
            }
            lw.exp             = exp_it->second;
            out.exp_layout[il] = exp_it->second;

            const auto * t_exps = req_t(p + "ffn_exps_packed.weight");
            if (!t_exps) {
                return false;
            }
            out.exp_file_idx[il]   = t_exps->file_idx;
            out.exp_file_off[il]   = t_exps->file_off;
            out.exp_file_bytes[il] = t_exps->nbytes;
        } else {
            if (!build_vanilla_exp(p, out.exp_layout[il], out.exp_vanilla[il])) {
                return false;
            }
            lw.exp                 = out.exp_layout[il];
            out.exp_file_idx[il]   = out.exp_vanilla[il].gate.file_idx;
            out.exp_file_off[il]   = 0u;
            out.exp_file_bytes[il] = (uint64_t) out.exp_vanilla[il].n_experts * (uint64_t) out.exp_layout[il].expert_stride;
        }

        if (!plan_hc(p + "hc_attn", lw.hc_attn_norm, lw.hc_attn_down_inj, lw.hc_attn_up) ||
            !plan_hc(p + "hc_ffn",  lw.hc_ffn_norm,  lw.hc_ffn_down_inj,  lw.hc_ffn_up) ||
            !plan_wt(p + "ffn_gate_inp.weight",       lw.ffn_gate_inp) ||
            !plan_wt(p + "ffn_gate_inp_shexp.weight", lw.ffn_gate_inp_shexp) ||
            !plan_wt(p + "ffn_gate_shexp.weight",     lw.ffn_gate_shexp) ||
            !plan_wt(p + "ffn_up_shexp.weight",       lw.ffn_up_shexp) ||
            !plan_wt(p + "ffn_down_shexp.weight",     lw.ffn_down_shexp)) {
            return false;
        }

        if (lw.is_gdn) {
            if (!plan_wt(p + "attn_qkv_gate.weight",  lw.attn_qkv_gate) ||
                !plan_wt(p + "ssm_conv1d.weight",     lw.ssm_conv1d) ||
                !plan_wt(p + "ssm_dt.bias",           lw.ssm_dt_bias) ||
                !plan_wt(p + "ssm_a",                 lw.ssm_a) ||
                !plan_wt(p + "ssm_beta_alpha.weight", lw.ssm_beta_alpha) ||
                !plan_wt(p + "ssm_norm.weight",       lw.ssm_norm) ||
                !plan_wt(p + "ssm_out.weight",        lw.ssm_out)) {
                return false;
            }
            if (lw.has_ple) {
                if (!plan_wt(p + "ple_key.weight",        lw.ple_key) ||
                    !plan_wt(p + "ple_value.weight",      lw.ple_value) ||
                    !plan_wt(p + "ple_conv1d.weight",     lw.ple_conv1d) ||
                    !plan_wt(p + "ple_norm_key.weight",   lw.ple_norm_key) ||
                    !plan_wt(p + "ple_norm_query.weight", lw.ple_norm_query) ||
                    !plan_wt(p + "ple_norm_conv.weight",  lw.ple_norm_conv)) {
                    return false;
                }
            }
        } else {
            if (!plan_wt(p + "attn_q.weight",          lw.attn_wq) ||
                !plan_wt(p + "attn_k.weight",          lw.attn_wk) ||
                !plan_wt(p + "attn_v.weight",          lw.attn_wv) ||
                !plan_wt(p + "attn_q_norm.weight",     lw.attn_q_norm) ||
                !plan_wt(p + "attn_k_norm.weight",     lw.attn_k_norm) ||
                !plan_wt(p + "attn_output.weight",     lw.attn_wo) ||
                !plan_wt(p + "indexer.q_proj.weight",  lw.idx_q_proj) ||
                !plan_wt(p + "indexer.k_proj.weight",  lw.idx_k_proj) ||
                !plan_wt(p + "indexer.q_norm.weight",  lw.idx_q_norm) ||
                !plan_wt(p + "indexer.k_norm.weight",  lw.idx_k_norm)) {
                return false;
            }
        }
    }

    out.n_exp_layers = dir.n_layer;

    // Optional blk.40 MTP head (only loaded when requested via params->load_mtp)
    if (load_mtp && find_t("blk.40.nextn.eh_proj.weight")) {
        const std::string p            = "blk.40.";
        const uint32_t    mtp_il       = dir.n_layer;
        const bool        pin_mtp_exps = should_pin_mtp_exps();
        dir.has_mtp                    = 1u;
        dir.mtp.present                = 1u;
        dir.mtp.exps_pinned            = {};

        if (is_htp_repacked) {
            auto exp_it = meta.exp_layouts.find(40u);
            if (exp_it == meta.exp_layouts.end() || exp_it->second.expert_stride == 0u) {
                err = "missing distilled.exp_layout.blk.40 for MTP";
                return false;
            }
            dir.mtp.exp     = exp_it->second;
            dir.mtp.blk.exp = exp_it->second;
            if (pin_mtp_exps) {
                if (!plan_wt(p + "ffn_exps_packed.weight", dir.mtp.exps_pinned)) {
                    return false;
                }
            } else {
                const auto * t_exps = find_t(p + "ffn_exps_packed.weight");
                if (!t_exps) {
                    err = "missing tensor " + p + "ffn_exps_packed.weight";
                    return false;
                }
                out.exp_layout[mtp_il]     = exp_it->second;
                out.exp_file_idx[mtp_il]   = t_exps->file_idx;
                out.exp_file_off[mtp_il]   = t_exps->file_off;
                out.exp_file_bytes[mtp_il] = t_exps->nbytes;
                out.n_exp_layers           = dir.n_layer + 1u;
            }
        } else {
            vanilla_exp_src mtp_src;
            if (!build_vanilla_exp(p, dir.mtp.exp, mtp_src)) {
                return false;
            }
            dir.mtp.blk.exp = dir.mtp.exp;
            if (pin_mtp_exps) {
                const size_t total_exp_b = (size_t) mtp_src.n_experts * (size_t) dir.mtp.exp.expert_stride;
                uint32_t sidx = 0u;
                size_t   soff = 0u;
                if (!reserve_slab_space(q4_align_up(total_exp_b, Q4_ODIRECT_ALIGN), sidx, soff)) {
                    return false;
                }
                dir.mtp.exps_pinned.off      = soff;
                dir.mtp.exps_pinned.size     = (uint32_t) total_exp_b;
                dir.mtp.exps_pinned.slab_idx = sidx;
                dir.mtp.exps_pinned.type     = 24u; // GGML_TYPE_I8 (raw repacked blob)
                dir.mtp.exps_pinned.flags    = Q4_BUF_WEIGHT;
                dir.mtp.exps_pinned.ne0      = (uint32_t) total_exp_b;
                dir.mtp.exps_pinned.ne1      = 1u;

                for (uint32_t e = 0u; e < mtp_src.n_experts; ++e) {
                    const uint64_t dst_e = soff + (uint64_t) e * dir.mtp.exp.expert_stride;
                    jobs.push_back({ load_kind::TILE_2D, mtp_src.gate.file_idx, mtp_src.gate.file_off + (uint64_t) e * mtp_src.gate.slice_bytes, sidx, dst_e + dir.mtp.exp.gate_off, (size_t) mtp_src.gate.slice_bytes, mtp_src.gate.ggml_type, mtp_src.gate.ne0, mtp_src.gate.ne1 });
                    jobs.push_back({ load_kind::TILE_2D, mtp_src.up.file_idx,   mtp_src.up.file_off   + (uint64_t) e * mtp_src.up.slice_bytes,   sidx, dst_e + dir.mtp.exp.up_off,   (size_t) mtp_src.up.slice_bytes,   mtp_src.up.ggml_type,   mtp_src.up.ne0,   mtp_src.up.ne1 });
                    jobs.push_back({ load_kind::TILE_2D, mtp_src.down.file_idx, mtp_src.down.file_off + (uint64_t) e * mtp_src.down.slice_bytes, sidx, dst_e + dir.mtp.exp.down_off, (size_t) mtp_src.down.slice_bytes, mtp_src.down.ggml_type, mtp_src.down.ne0, mtp_src.down.ne1 });
                }
            } else {
                out.exp_layout[mtp_il]     = dir.mtp.exp;
                out.exp_vanilla[mtp_il]    = mtp_src;
                out.exp_file_idx[mtp_il]   = mtp_src.gate.file_idx;
                out.exp_file_off[mtp_il]   = 0u;
                out.exp_file_bytes[mtp_il] = (uint64_t) mtp_src.n_experts * (uint64_t) dir.mtp.exp.expert_stride;
                out.n_exp_layers           = dir.n_layer + 1u;
            }
        }
        dir.mtp.blk.is_gdn  = 0u;
        dir.mtp.blk.has_ple = 0u;

        if (!plan_wt(p + "nextn.enorm.weight",        dir.mtp.enorm) ||
            !plan_wt(p + "nextn.hnorm.weight",        dir.mtp.hnorm) ||
            !plan_wt(p + "nextn.eh_proj.weight",      dir.mtp.eh_proj) ||
            !plan_wt(p + "nextn.hc_head_norm.weight", dir.mtp.hc_head_norm) ||
            !plan_wt(p + "nextn.hc_head_down.weight", dir.mtp.hc_head_down) ||
            !plan_wt(p + "nextn.hc_head_up.weight",   dir.mtp.hc_head_up) ||
            !plan_hc(p + "hc_attn", dir.mtp.blk.hc_attn_norm, dir.mtp.blk.hc_attn_down_inj, dir.mtp.blk.hc_attn_up) ||
            !plan_hc(p + "hc_ffn",  dir.mtp.blk.hc_ffn_norm,  dir.mtp.blk.hc_ffn_down_inj,  dir.mtp.blk.hc_ffn_up) ||
            !plan_wt(p + "attn_q.weight",             dir.mtp.blk.attn_wq) ||
            !plan_wt(p + "attn_k.weight",             dir.mtp.blk.attn_wk) ||
            !plan_wt(p + "attn_v.weight",             dir.mtp.blk.attn_wv) ||
            !plan_wt(p + "attn_q_norm.weight",        dir.mtp.blk.attn_q_norm) ||
            !plan_wt(p + "attn_k_norm.weight",        dir.mtp.blk.attn_k_norm) ||
            !plan_wt(p + "attn_output.weight",        dir.mtp.blk.attn_wo) ||
            !plan_wt(p + "indexer.q_proj.weight",     dir.mtp.blk.idx_q_proj) ||
            !plan_wt(p + "indexer.k_proj.weight",     dir.mtp.blk.idx_k_proj) ||
            !plan_wt(p + "indexer.q_norm.weight",     dir.mtp.blk.idx_q_norm) ||
            !plan_wt(p + "indexer.k_norm.weight",     dir.mtp.blk.idx_k_norm) ||
            !plan_wt(p + "ffn_gate_inp.weight",       dir.mtp.blk.ffn_gate_inp) ||
            !plan_wt(p + "ffn_gate_inp_shexp.weight", dir.mtp.blk.ffn_gate_inp_shexp) ||
            !plan_wt(p + "ffn_gate_shexp.weight",     dir.mtp.blk.ffn_gate_shexp) ||
            !plan_wt(p + "ffn_up_shexp.weight",       dir.mtp.blk.ffn_up_shexp) ||
            !plan_wt(p + "ffn_down_shexp.weight",     dir.mtp.blk.ffn_down_shexp)) {
            return false;
        }
    }

    slab_bytes[slab_idx] = q4_align_up(cursor, Q4_ARENA_ALIGN_2MB);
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

    // 8-thread O_DIRECT pread (+ on-the-fly NEON tiling for vanilla GGUF) into rpcmem slabs
    std::atomic<size_t> next_job { 0 };
    std::atomic<bool>   failed   { false };
    constexpr unsigned  n_threads = 8u;
    std::thread         workers[n_threads];

    for (unsigned t = 0; t < n_threads; ++t) {
        workers[t] = std::thread([&]() {
            std::vector<uint8_t> raw;
            for (;;) {
                const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                if (idx >= jobs.size() || failed.load(std::memory_order_relaxed)) {
                    break;
                }
                const auto & j  = jobs[idx];
                const auto & df = out.files[j.file_idx];
                uint8_t *    dp = out.slabs[j.slab_idx].base + j.slab_off;
                if (j.kind == load_kind::VERBATIM) {
                    if (!pread_direct_exact(df.fd, df.is_direct, dp, j.src_bytes, j.file_off)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                } else {
                    if (raw.size() < j.src_bytes) {
                        raw.resize(j.src_bytes);
                    }
                    if (!pread_direct_exact(df.fd, df.is_direct, raw.data(), j.src_bytes, j.file_off)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (j.kind == load_kind::TILE_2D) {
                        if (!repack_2d_to_htp(dp, raw.data(), j.src_type, (int64_t) j.ne0, (int64_t) j.ne1)) {
                            failed.store(true, std::memory_order_relaxed);
                            break;
                        }
                    } else {
                        if (!dequant_1d_to_f32((float *) dp, raw.data(), j.src_type, (uint64_t) j.ne0)) {
                            failed.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                }
            }
        });
    }
    for (auto & th : workers) {
        th.join();
    }
    if (failed.load(std::memory_order_relaxed)) {
        err = "O_DIRECT pread failed while loading hot trunk weights";
        return false;
    }

    return true;
}

namespace {

struct gather_row_req {
    uint32_t row_id;
    uint32_t dst_idx;
};

struct gather_read_span {
    uint64_t min_off;
    uint64_t max_end;
    uint32_t begin;
    uint32_t end;
};

template <typename GetRowFn>
bool gather_rows_coalesced(
        q4_gather_pool * pool,
        q4_file_handle   fd,
        bool             is_direct,
        uint64_t         file_off_base,
        uint32_t         dtype,
        uint32_t         ne0,
        uint64_t         ne1,
        float            scale,
        size_t           row_b,
        uint32_t         n_req,
        uint16_t *       dst_f16,
        GetRowFn         get_row) {
    if (n_req == 0u) {
        return true;
    }
    if (n_req <= 64u) {
        auto run_small = [&](uint32_t begin, uint32_t end) -> bool {
            for (uint32_t i = begin; i < end; ++i) {
                const int64_t rid = get_row(i);
                uint16_t *    out = dst_f16 + (size_t) i * ne0;
                if (rid < 0 || (uint64_t) rid >= ne1) {
                    std::memset(out, 0, (size_t) ne0 * sizeof(uint16_t));
                    continue;
                }
                const uint64_t  off = file_off_base + (uint64_t) rid * row_b;
                const uint8_t * raw = pread_direct_aligned_view(fd, is_direct, row_b, off);
                if (!raw) {
                    return false;
                }
                dequant_row_to_f16(raw, dtype, ne0, scale, out);
            }
            return true;
        };
        return pool ? pool->run(n_req, run_small) : run_small(0u, n_req);
    }

    std::vector<gather_row_req> reqs;
    reqs.reserve(n_req);
    for (uint32_t i = 0u; i < n_req; ++i) {
        const int64_t rid = get_row(i);
        if (rid < 0 || (uint64_t) rid >= ne1) {
            std::memset(dst_f16 + (size_t) i * ne0, 0, (size_t) ne0 * sizeof(uint16_t));
        } else {
            reqs.push_back({ (uint32_t) rid, i });
        }
    }
    if (reqs.empty()) {
        return true;
    }

    std::sort(reqs.begin(), reqs.end(), [](const gather_row_req & a, const gather_row_req & b) {
        return (a.row_id != b.row_id) ? (a.row_id < b.row_id) : (a.dst_idx < b.dst_idx);
    });

    // Coalesce sorted rows within a 16KB page gap (up to 128KB per read) to cut UFS random IOPS
    constexpr uint64_t k_page_mask  = (uint64_t) Q4_ODIRECT_ALIGN - 1u;
    constexpr uint64_t k_max_gap_b  = 16u * 1024u;
    constexpr uint64_t k_max_span_b = 128u * 1024u;

    std::vector<gather_read_span> spans;
    spans.reserve(reqs.size());

    const uint32_t n_valid = (uint32_t) reqs.size();
    uint32_t       idx     = 0u;
    while (idx < n_valid) {
        const uint64_t off0    = file_off_base + (uint64_t) reqs[idx].row_id * row_b;
        const uint64_t lo_page = off0 & ~k_page_mask;
        uint64_t       hi_page = (off0 + row_b + k_page_mask) & ~k_page_mask;
        uint64_t       max_end = off0 + row_b;
        const uint32_t sp_beg  = idx;
        ++idx;
        while (idx < n_valid) {
            const uint64_t off_i   = file_off_base + (uint64_t) reqs[idx].row_id * row_b;
            const uint64_t lo_i    = off_i & ~k_page_mask;
            const uint64_t hi_i    = (off_i + row_b + k_page_mask) & ~k_page_mask;
            if (lo_i > hi_page + k_max_gap_b || (hi_i - lo_page) > k_max_span_b) {
                break;
            }
            if (hi_i > hi_page) {
                hi_page = hi_i;
            }
            if (off_i + row_b > max_end) {
                max_end = off_i + row_b;
            }
            ++idx;
        }
        spans.push_back({ off0, max_end, sp_beg, idx });
    }

    const uint32_t        n_spans = (uint32_t) spans.size();
    const uint32_t        n_tasks = std::min<uint32_t>(Q4_GATHER_THREADS, n_spans);
    std::atomic<uint32_t> next_sp { 0u };

    auto run_spans = [&](uint32_t /*begin*/, uint32_t /*end*/) -> bool {
        for (;;) {
            const uint32_t s0 = next_sp.fetch_add(8u, std::memory_order_relaxed);
            if (s0 >= n_spans) {
                return true;
            }
            const uint32_t s1 = std::min(s0 + 8u, n_spans);
            for (uint32_t s = s0; s < s1; ++s) {
                const gather_read_span & sp = spans[s];
                const uint8_t *          raw = pread_direct_aligned_view(
                    fd, is_direct, (size_t) (sp.max_end - sp.min_off), sp.min_off);
                if (!raw) {
                    return false;
                }
                uint32_t         prev_rid = UINT32_MAX;
                const uint16_t * prev_dst = nullptr;
                for (uint32_t k = sp.begin; k < sp.end; ++k) {
                    const uint32_t rid = reqs[k].row_id;
                    uint16_t *     out = dst_f16 + (size_t) reqs[k].dst_idx * ne0;
                    if (rid == prev_rid && prev_dst != nullptr) {
                        std::memcpy(out, prev_dst, (size_t) ne0 * sizeof(uint16_t));
                    } else {
                        const uint64_t off_k = file_off_base + (uint64_t) rid * row_b;
                        dequant_row_to_f16(raw + (size_t) (off_k - sp.min_off), dtype, ne0, scale, out);
                        prev_rid = rid;
                        prev_dst = out;
                    }
                }
            }
        }
    };

    return pool ? pool->run(n_tasks, run_spans, Q4_GATHER_THREADS) : run_spans(0u, n_tasks);
}

} // namespace

bool gather_tok_embd_f16(
        const distilled_weights & w,
        const int32_t *           tokens,
        uint32_t                  n_tokens,
        uint16_t *                dst_f16) {
    if (n_tokens == 0) {
        return true;
    }
    if (!tokens || !dst_f16 || w.tok_embd.file_idx >= w.files.size()) {
        return false;
    }
    const auto & df    = w.files[w.tok_embd.file_idx];
    const size_t row_b = ggml_type_row_bytes(w.tok_embd.dtype, w.tok_embd.ne0);
    if (df.fd == k_invalid_file_handle || row_b == 0 || w.tok_embd.ne0 != Q4_N_EMBD) {
        return false;
    }

    return gather_rows_coalesced(
        w.gather.get(), df.fd, df.is_direct, w.tok_embd.file_off, w.tok_embd.dtype,
        Q4_N_EMBD, w.tok_embd.ne1, 1.0f, row_b, n_tokens, dst_f16,
        [&](uint32_t i) -> int64_t { return (int64_t) tokens[i]; });
}

bool gather_ple_f16(
        const distilled_weights & w,
        const uint32_t *          row_ids,
        uint32_t                  n_tokens,
        uint16_t *                dst_f16) {
    if (n_tokens == 0 || !w.ple.enabled) {
        return true;
    }
    if (!row_ids || !dst_f16 || w.ple.table.file_idx >= w.files.size()) {
        return false;
    }
    const auto &   df       = w.files[w.ple.table.file_idx];
    const uint32_t n_heads  = w.ple.n_heads;
    const uint32_t head_dim = w.ple.head_dim;
    const size_t   row_b    = ggml_type_row_bytes(w.ple.table.dtype, head_dim);
    if (df.fd == k_invalid_file_handle || row_b == 0 || n_heads * head_dim != Q4_PLE_EMB_DIM) {
        return false;
    }

    const uint32_t n_req = n_tokens * n_heads;
    return gather_rows_coalesced(
        w.gather.get(), df.fd, df.is_direct, w.ple.table.file_off, w.ple.table.dtype,
        head_dim, w.ple.table.ne1, w.ple.table_scale, row_b, n_req, dst_f16,
        [&](uint32_t i) -> int64_t { return (int64_t) row_ids[i]; });
}

bool gather_tok_and_ple_f16(
        const distilled_weights & w,
        const int32_t *           tokens,
        const uint32_t *          ple_row_ids,
        uint32_t                  n_tokens,
        uint16_t *                dst_tok_f16,
        uint16_t *                dst_ple_f16) {
    if (n_tokens == 0u) {
        return true;
    }
    if (!w.ple.enabled || !ple_row_ids || !dst_ple_f16) {
        return gather_tok_embd_f16(w, tokens, n_tokens, dst_tok_f16);
    }
    if (!tokens || !dst_tok_f16 ||
        w.tok_embd.file_idx >= w.files.size() || w.ple.table.file_idx >= w.files.size()) {
        return false;
    }
    const auto &   df_tok    = w.files[w.tok_embd.file_idx];
    const auto &   df_ple    = w.files[w.ple.table.file_idx];
    const size_t   tok_row_b = ggml_type_row_bytes(w.tok_embd.dtype, w.tok_embd.ne0);
    const uint32_t n_heads   = w.ple.n_heads;
    const uint32_t head_dim  = w.ple.head_dim;
    const size_t   ple_row_b = ggml_type_row_bytes(w.ple.table.dtype, head_dim);
    if (df_tok.fd == k_invalid_file_handle || tok_row_b == 0 || w.tok_embd.ne0 != Q4_N_EMBD ||
        df_ple.fd == k_invalid_file_handle || ple_row_b == 0 || n_heads * head_dim != Q4_PLE_EMB_DIM) {
        return false;
    }

    const uint32_t n_ple = n_tokens * n_heads;
    const uint32_t total = n_tokens + n_ple;

    auto run_both = [&](uint32_t begin, uint32_t end) -> bool {
        for (uint32_t idx = begin; idx < end; ++idx) {
            if (idx < n_tokens) {
                const int32_t tok = tokens[idx];
                uint16_t *    out = dst_tok_f16 + (size_t) idx * Q4_N_EMBD;
                if (tok < 0 || (uint64_t) tok >= w.tok_embd.ne1) {
                    std::memset(out, 0, Q4_N_EMBD * sizeof(uint16_t));
                    continue;
                }
                const uint64_t  off = w.tok_embd.file_off + (uint64_t) tok * tok_row_b;
                const uint8_t * raw = pread_direct_aligned_view(df_tok.fd, df_tok.is_direct, tok_row_b, off);
                if (!raw) {
                    return false;
                }
                dequant_row_to_f16(raw, w.tok_embd.dtype, Q4_N_EMBD, 1.0f, out);
            } else {
                const uint32_t  pi  = idx - n_tokens;
                const uint32_t  r   = ple_row_ids[pi];
                uint16_t *      out = dst_ple_f16 + (size_t) pi * head_dim;
                if ((uint64_t) r >= w.ple.table.ne1) {
                    std::memset(out, 0, head_dim * sizeof(uint16_t));
                    continue;
                }
                const uint64_t  off = w.ple.table.file_off + (uint64_t) r * ple_row_b;
                const uint8_t * raw = pread_direct_aligned_view(df_ple.fd, df_ple.is_direct, ple_row_b, off);
                if (!raw) {
                    return false;
                }
                dequant_row_to_f16(raw, w.ple.table.dtype, head_dim, w.ple.table_scale, out);
            }
        }
        return true;
    };

    return w.gather ? w.gather->run(total, run_both) : run_both(0u, total);
}

} // namespace q4_hex
