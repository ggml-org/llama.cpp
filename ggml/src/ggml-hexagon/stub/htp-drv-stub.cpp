#include "ggml-impl.h"
#include "htp-drv.h"
#include "htp_iface.h"
#include "htp/htp-ops.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <sys/mman.h>
#endif

extern int opt_arch;
extern int opt_verbose;

namespace {

constexpr int    STUB_DEFAULT_ARCH   = 81;
constexpr size_t STUB_VTCM_SIZE      = 8ull * 1024 * 1024;
constexpr size_t STUB_MAX_PINNED_MEM = 4ull * 1024 * 1024 * 1024;
constexpr size_t STUB_PAGE_SIZE      = 4096;

struct stub_alloc_info {
    int    fd;
    size_t size;
};

std::mutex                              g_alloc_mtx;
std::unordered_map<void *, stub_alloc_info> g_allocs;
int                                     g_next_fd = 1;

std::mutex                              g_mmap_mtx;
std::unordered_map<uint64_t, size_t>    g_pinned_mmaps;
size_t                                  g_pinned_bytes = 0;

std::atomic<uint64_t> g_next_handle { 1 };
std::atomic<uint64_t> g_next_queue_id { 1 };
bool                  g_stub_zerofill = true;
size_t                g_stub_max_pinned = STUB_MAX_PINNED_MEM;

static domain g_stub_domains[] = {
    { 3, "cdsp"  },
    { 4, "cdsp1" },
    { 5, "cdsp2" },
    { 6, "cdsp3" },
};

static int domain_id_from_name(const char * name, uint32_t len) {
    if (!name || len == 0) {
        return CDSP_DOMAIN_ID;
    }
    for (const auto & d : g_stub_domains) {
        if (strlen(d.uri) == len && memcmp(d.uri, name, len) == 0) {
            return d.id;
        }
    }
    return CDSP_DOMAIN_ID;
}

static uint64_t mmap_key(int domain_id, int fd) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(domain_id)) << 32) | static_cast<uint32_t>(fd);
}

struct stub_dspqueue_item {
    htp_opbatch_rsp        rsp;
    struct dspqueue_buffer dbuf;
};

static uint32_t stub_process_batch(const htp_opbatch_req & req, const struct dspqueue_buffer & dbuf) {
    if (!dbuf.ptr) {
        GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: null dbuf ptr\n", (unsigned long long) req.seq);
        return HTP_STATUS_INVAL_PARAMS;
    }

    const size_t b_size = sizeof(htp_buf_desc) * req.n_bufs;
    const size_t t_size = sizeof(htp_tensor) * req.n_tensors;
    const size_t o_size = sizeof(htp_op_desc) * req.n_ops;
    const size_t p_size = sizeof(htp_prof_desc) * req.n_ops;
    if (b_size + t_size + o_size + p_size > dbuf.size) {
        GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: dbuf size %u smaller than required %zu\n",
                       (unsigned long long) req.seq, dbuf.size, b_size + t_size + o_size + p_size);
        return HTP_STATUS_INVAL_PARAMS;
    }

    auto * base = static_cast<uint8_t *>(dbuf.ptr);
    if (p_size > 0) {
        memset(base + b_size + t_size + o_size, 0, p_size);
    }

    const auto * bufs    = reinterpret_cast<const htp_buf_desc *>(base);
    const auto * tensors = reinterpret_cast<const htp_tensor *>(base + b_size);
    const auto * ops     = reinterpret_cast<const htp_op_desc *>(base + b_size + t_size);

    if (opt_verbose > 1) {
        GGML_LOG_DEBUG("ggml-hex: stub opbatch #%llu: n-bufs %u n-tensors %u n-ops %u n-traces %u m-size %u\n",
                       (unsigned long long) req.seq, req.n_bufs, req.n_tensors, req.n_ops, req.n_traces, dbuf.size);
    }

    for (uint32_t i = 0; i < req.n_bufs; i++) {
        if (!bufs[i].base || bufs[i].size == 0) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: invalid buf #%u (base 0x%llx size %llu fd %u)\n",
                           (unsigned long long) req.seq, i,
                           (unsigned long long) bufs[i].base, (unsigned long long) bufs[i].size, bufs[i].fd);
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    for (uint32_t i = 0; i < req.n_tensors; i++) {
        const htp_tensor & t = tensors[i];
        if (t.bi >= req.n_bufs) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: tensor #%u bad buffer index %u (n-bufs %u)\n",
                           (unsigned long long) req.seq, i, t.bi, req.n_bufs);
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (t.type >= HTP_TYPE_INVALID) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: tensor #%u invalid type %u\n",
                           (unsigned long long) req.seq, i, t.type);
            return HTP_STATUS_INVAL_PARAMS;
        }
        const htp_buf_desc & b = bufs[t.bi];
        if (t.data > b.size || b.size - t.data < t.size) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: tensor #%u out of bounds (off %llu size %u buf-size %llu)\n",
                           (unsigned long long) req.seq, i,
                           (unsigned long long) t.data, t.size, (unsigned long long) b.size);
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    for (uint32_t i = 0; i < req.n_ops; i++) {
        const htp_op_desc & op = ops[i];
        if (op.opcode >= HTP_OP_INVALID) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: op #%u invalid opcode %u\n",
                           (unsigned long long) req.seq, i, op.opcode);
            return HTP_STATUS_INVAL_PARAMS;
        }

        for (uint32_t k = 0; k < HTP_OP_MAX_INPUTS; k++) {
            if (op.src[k] != 0xffff && op.src[k] >= req.n_tensors) {
                GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: op #%u src[%u] index %u out of range (n-tensors %u)\n",
                               (unsigned long long) req.seq, i, k, op.src[k], req.n_tensors);
                return HTP_STATUS_INVAL_PARAMS;
            }
        }
        for (uint32_t k = 0; k < HTP_OP_MAX_OUTPUTS; k++) {
            if (op.dst[k] != 0xffff && op.dst[k] >= req.n_tensors) {
                GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: op #%u dst[%u] index %u out of range (n-tensors %u)\n",
                               (unsigned long long) req.seq, i, k, op.dst[k], req.n_tensors);
                return HTP_STATUS_INVAL_PARAMS;
            }
        }

        if (opt_verbose > 1) {
            std::string src_str;
            for (uint32_t k = 0; k < HTP_OP_MAX_INPUTS; k++) {
                if (op.src[k] == 0xffff) {
                    continue;
                }
                if (!src_str.empty()) {
                    src_str += ",";
                }
                src_str += std::to_string(op.src[k]);
            }
            std::string dst_str;
            for (uint32_t k = 0; k < HTP_OP_MAX_OUTPUTS; k++) {
                if (op.dst[k] == 0xffff) {
                    continue;
                }
                if (!dst_str.empty()) {
                    dst_str += ",";
                }
                dst_str += std::to_string(op.dst[k]);
            }
            GGML_LOG_DEBUG("ggml-hex: stub op #%u: opcode %u flags 0x%x src=[%s] dst=[%s]\n",
                           i, op.opcode, op.flags, src_str.c_str(), dst_str.c_str());
        }

        if (g_stub_zerofill && op.opcode != HTP_OP_FENCE && op.opcode != HTP_OP_MDEV_GROUP) {
            for (uint32_t k = 0; k < HTP_OP_MAX_OUTPUTS; k++) {
                const uint16_t di = op.dst[k];
                if (di != 0xffff) {
                    const htp_tensor &   t = tensors[di];
                    const htp_buf_desc & b = bufs[t.bi];
                    memset(reinterpret_cast<void *>(static_cast<uintptr_t>(b.base + t.data)), 0, t.size);
                }
            }
        }

        if (op.opcode == HTP_OP_FENCE && op.params[1] == 1) {
            const uint16_t ti = op.src[0];
            if (ti == 0xffff) {
                GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: fence op #%u missing src[0]\n",
                               (unsigned long long) req.seq, i);
                return HTP_STATUS_INVAL_PARAMS;
            }
            const htp_tensor &   t = tensors[ti];
            const htp_buf_desc & b = bufs[t.bi];
            if (b.size - t.data < 2 * sizeof(uint32_t)) {
                GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: fence op #%u slot too small\n",
                               (unsigned long long) req.seq, i);
                return HTP_STATUS_INVAL_PARAMS;
            }
            auto * fence = reinterpret_cast<std::atomic<uint32_t> *>(static_cast<uintptr_t>(b.base + t.data));
            fence[1].store(HTP_STATUS_OK, std::memory_order_relaxed);
            fence[0].store(static_cast<uint32_t>(op.params[0]), std::memory_order_release);
        }
    }

    return HTP_STATUS_OK;
}

} // namespace

struct dspqueue_s {
    uint64_t                     id;
    std::mutex                   mtx;
    std::deque<stub_dspqueue_item> responses;
};

//
// Driver entry points
//

int htpdrv_init(void) {
    static bool initialized = false;
    if (!initialized) {
        const char * env_zerofill = getenv("GGML_HEXAGON_STUB_ZEROFILL");
        g_stub_zerofill = !env_zerofill || atoi(env_zerofill) != 0;
        const char * env_max_pinned = getenv("GGML_HEXAGON_STUB_MAX_PINNED");
        if (env_max_pinned) {
            g_stub_max_pinned = strtoull(env_max_pinned, nullptr, 0);
        }
        GGML_LOG_INFO("ggml-hex: running in stub mode (no Hexagon NPU/FastRPC, zerofill=%d)\n", (int) g_stub_zerofill);
        initialized = true;
    }
    return AEE_SUCCESS;
}

domain * htpdrv_get_domain(int domain_id) {
    for (auto & d : g_stub_domains) {
        if (d.id == domain_id) {
            return &d;
        }
    }
    return nullptr;
}

int htpdrv_get_arch(int domain_id, int * arch) {
    GGML_UNUSED(domain_id);
    if (!arch) {
        return AEE_EFAILED;
    }
    *arch = STUB_DEFAULT_ARCH;
    return AEE_SUCCESS;
}

bool htpdrv_has_read_noblock(void) {
    return true;
}

std::string htp_lib_dir() {
    return {};
}

int htpdrv_set_dsp_search_path(int domain_id, const std::string & path, const char * dev_name) {
    GGML_UNUSED(domain_id);
    GGML_UNUSED(path);
    GGML_UNUSED(dev_name);
    return AEE_SUCCESS;
}

void htpdrv_set_dsp_env_path(const std::string & path, const char * dev_name) {
    GGML_UNUSED(path);
    GGML_UNUSED(dev_name);
}

//
// rpcmem
//

void * rpcmem_alloc2(int heapid, uint32_t flags, size_t size) {
    GGML_UNUSED(heapid);
    GGML_UNUSED(flags);

    if (size > SIZE_MAX - STUB_PAGE_SIZE) {
        return nullptr;
    }
    const size_t alloc_size = size == 0 ? STUB_PAGE_SIZE : ((size + STUB_PAGE_SIZE - 1) & ~(STUB_PAGE_SIZE - 1));

#ifdef _WIN32
    void * ptr = VirtualAlloc(nullptr, alloc_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!ptr) {
        return nullptr;
    }
#else
    void * ptr = mmap(nullptr, alloc_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
#endif

    std::lock_guard<std::mutex> lock(g_alloc_mtx);
    int fd = g_next_fd++;
    if (g_next_fd <= 0) {
        g_next_fd = 1;
    }
    g_allocs.emplace(ptr, stub_alloc_info { fd, alloc_size });
    return ptr;
}

void * rpcmem_alloc(int heapid, uint32_t flags, int size) {
    if (size < 0) {
        return nullptr;
    }
    return rpcmem_alloc2(heapid, flags, static_cast<size_t>(size));
}

void rpcmem_free(void * po) {
    if (!po) {
        return;
    }

    size_t alloc_size = 0;
    {
        std::lock_guard<std::mutex> lock(g_alloc_mtx);
        auto it = g_allocs.find(po);
        if (it == g_allocs.end()) {
            return;
        }
        alloc_size = it->second.size;
        g_allocs.erase(it);
    }

#ifdef _WIN32
    GGML_UNUSED(alloc_size);
    VirtualFree(po, 0, MEM_RELEASE);
#else
    munmap(po, alloc_size);
#endif
}

int rpcmem_to_fd(void * po) {
    if (!po) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(g_alloc_mtx);
    auto it = g_allocs.find(po);
    return it != g_allocs.end() ? it->second.fd : -1;
}

//
// FastRPC
//

HTPDRV_API int fastrpc_mmap(int domain_id, int fd, void * addr, int offset, size_t length, enum fastrpc_map_flags flags) {
    GGML_UNUSED(addr);
    GGML_UNUSED(offset);

    // Pinned and delayed maps share the 32-bit IOVA window; extended maps use the 64-bit one
    if (flags == FASTRPC_MAP_FD || flags == FASTRPC_MAP_FD_DELAYED) {
        std::lock_guard<std::mutex> lock(g_mmap_mtx);
        if (length > g_stub_max_pinned || g_pinned_bytes + length > g_stub_max_pinned) {
            return AEE_EFAILED;
        }
        const uint64_t key = mmap_key(domain_id, fd);
        g_pinned_mmaps[key] = length;
        g_pinned_bytes += length;
    }
    return AEE_SUCCESS;
}

HTPDRV_API int fastrpc_munmap(int domain_id, int fd, void * addr, size_t length) {
    GGML_UNUSED(addr);
    GGML_UNUSED(length);

    std::lock_guard<std::mutex> lock(g_mmap_mtx);
    const uint64_t key = mmap_key(domain_id, fd);
    auto it = g_pinned_mmaps.find(key);
    if (it != g_pinned_mmaps.end()) {
        g_pinned_bytes -= it->second;
        g_pinned_mmaps.erase(it);
    }
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle64_open(const char * name, remote_handle64 * ph) {
    GGML_UNUSED(name);
    if (!ph) {
        return AEE_EFAILED;
    }
    *ph = g_next_handle.fetch_add(1, std::memory_order_relaxed);
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg * pra) {
    GGML_UNUSED(h);
    GGML_UNUSED(dwScalars);
    GGML_UNUSED(pra);
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle64_close(remote_handle64 h) {
    GGML_UNUSED(h);
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle_control(uint32_t req, void * data, uint32_t datalen) {
    if (req == DSPRPC_GET_DSP_INFO && data && datalen >= sizeof(struct remote_dsp_capability)) {
        auto * cap = static_cast<struct remote_dsp_capability *>(data);
        if (cap->attribute_ID == ARCH_VER) {
            cap->capability = ((STUB_DEFAULT_ARCH / 10) << 4) | (STUB_DEFAULT_ARCH % 10);
            return AEE_SUCCESS;
        }
    }
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle64_control(remote_handle64 h, uint32_t req, void * data, uint32_t datalen) {
    GGML_UNUSED(h);
    GGML_UNUSED(req);
    GGML_UNUSED(data);
    GGML_UNUSED(datalen);
    return AEE_SUCCESS;
}

HTPDRV_API int remote_session_control(uint32_t req, void * data, uint32_t datalen) {
    switch (req) {
        case FASTRPC_RESERVE_NEW_SESSION:
            if (data && datalen >= sizeof(struct remote_rpc_reserve_new_session)) {
                auto * n = static_cast<struct remote_rpc_reserve_new_session *>(data);
                int base_id = domain_id_from_name(n->domain_name, n->domain_name_len);
                n->effective_domain_id = static_cast<uint32_t>(base_id) + (n->session_id << 8);
            }
            return AEE_SUCCESS;

        case FASTRPC_GET_EFFECTIVE_DOMAIN_ID:
            if (data && datalen >= sizeof(struct remote_rpc_effective_domain_id)) {
                auto * eff = static_cast<struct remote_rpc_effective_domain_id *>(data);
                eff->effective_domain_id = static_cast<uint32_t>(domain_id_from_name(eff->domain_name, eff->domain_name_len));
            }
            return AEE_SUCCESS;

        case FASTRPC_GET_URI:
            if (data && datalen >= sizeof(struct remote_rpc_get_uri)) {
                auto * u = static_cast<struct remote_rpc_get_uri *>(data);
                if (u->uri && u->uri_len > 0) {
                    snprintf(u->uri, u->uri_len, "%.*s&_dom=%.*s&_session=%u",
                             static_cast<int>(u->module_uri_len), u->module_uri ? u->module_uri : "",
                             static_cast<int>(u->domain_name_len), u->domain_name ? u->domain_name : "",
                             u->session_id);
                }
            }
            return AEE_SUCCESS;

        default:
            return AEE_SUCCESS;
    }
}

HTPDRV_API int remote_system_request(system_req_payload * req) {
    if (!req || req->id != FASTRPC_GET_DOMAINS) {
        return AEE_EUNSUPPORTEDAPI;
    }

    constexpr int n_domains = static_cast<int>(sizeof(g_stub_domains) / sizeof(g_stub_domains[0]));
    req->sys.num_domains = n_domains;

    if (req->sys.domains && req->sys.max_domains > 0) {
        const int count = req->sys.max_domains < n_domains ? req->sys.max_domains : n_domains;
        for (int i = 0; i < count; i++) {
            struct fastrpc_domain & d = req->sys.domains[i];
            d.type        = FASTRPC_NSP;
            d.id          = g_stub_domains[i].id;
            d.status      = 1;
            d.instance_id = i;
            snprintf(d.name, sizeof(d.name), "%s", g_stub_domains[i].uri);
        }
    }
    return AEE_SUCCESS;
}

//
// dspqueue
//

AEEResult dspqueue_create(int                 domain_id,
                          uint32_t            flags,
                          uint32_t            req_queue_size,
                          uint32_t            resp_queue_size,
                          dspqueue_callback_t packet_callback,
                          dspqueue_callback_t error_callback,
                          void *              callback_context,
                          dspqueue_t *        queue) {
    GGML_UNUSED(domain_id);
    GGML_UNUSED(flags);
    GGML_UNUSED(req_queue_size);
    GGML_UNUSED(resp_queue_size);
    GGML_UNUSED(packet_callback);
    GGML_UNUSED(error_callback);
    GGML_UNUSED(callback_context);

    if (!queue) {
        return AEE_EFAILED;
    }
    auto * q = new dspqueue_s {};
    q->id = g_next_queue_id.fetch_add(1, std::memory_order_relaxed);
    *queue = q;
    return AEE_SUCCESS;
}

AEEResult dspqueue_close(dspqueue_t queue) {
    delete queue;
    return AEE_SUCCESS;
}

AEEResult dspqueue_export(dspqueue_t queue, uint64_t * queue_id) {
    if (!queue || !queue_id) {
        return AEE_EFAILED;
    }
    *queue_id = queue->id;
    return AEE_SUCCESS;
}

AEEResult dspqueue_write(dspqueue_t               queue,
                         uint32_t                 flags,
                         uint32_t                 num_buffers,
                         struct dspqueue_buffer * buffers,
                         uint32_t                 message_length,
                         const uint8_t *          message,
                         uint32_t                 timeout_us) {
    GGML_UNUSED(flags);
    GGML_UNUSED(timeout_us);

    if (!queue || !message || message_length != sizeof(htp_opbatch_req) || num_buffers < 1 || !buffers) {
        return AEE_EFAILED;
    }

    htp_opbatch_req req {};
    memcpy(&req, message, sizeof(req));

    const uint32_t status = stub_process_batch(req, buffers[0]);

    stub_dspqueue_item item {};
    item.rsp.seq       = req.seq;
    item.rsp.status    = status;
    item.rsp.n_bufs    = req.n_bufs;
    item.rsp.n_tensors = req.n_tensors;
    item.rsp.n_ops     = req.n_ops;
    item.dbuf          = buffers[0];

    std::lock_guard<std::mutex> lock(queue->mtx);
    queue->responses.push_back(item);
    return AEE_SUCCESS;
}

AEEResult dspqueue_read(dspqueue_t               queue,
                        uint32_t *               flags,
                        uint32_t                 max_buffers,
                        uint32_t *               num_buffers,
                        struct dspqueue_buffer * buffers,
                        uint32_t                 max_message_length,
                        uint32_t *               message_length,
                        uint8_t *                message,
                        uint32_t                 timeout_us) {
    if (!queue || !message || !message_length || max_message_length < sizeof(htp_opbatch_rsp) ||
        !num_buffers || !buffers || max_buffers < 1) {
        return AEE_EFAILED;
    }

    stub_dspqueue_item item {};
    {
        std::lock_guard<std::mutex> lock(queue->mtx);
        if (queue->responses.empty()) {
            return timeout_us == 0 ? AEE_EWOULDBLOCK : AEE_EEXPIRED;
        }
        item = queue->responses.front();
        queue->responses.pop_front();
    }

    if (flags) {
        *flags = 0;
    }
    buffers[0]      = item.dbuf;
    *num_buffers    = 1;
    memcpy(message, &item.rsp, sizeof(item.rsp));
    *message_length = sizeof(item.rsp);
    return AEE_SUCCESS;
}

//
// htp_iface
//

AEEResult htp_iface_open(const char * uri, remote_handle64 * h) {
    return remote_handle64_open(uri, h);
}

AEEResult htp_iface_close(remote_handle64 h) {
    return remote_handle64_close(h);
}

AEEResult htp_iface_start(remote_handle64 h, uint32_t sess_id, uint64_t dsp_queue_id, uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size, uint64_t max_vmem, uint32_t power_mode) {
    GGML_UNUSED(h);
    GGML_UNUSED(sess_id);
    GGML_UNUSED(dsp_queue_id);
    GGML_UNUSED(n_hvx);
    GGML_UNUSED(n_hmx);
    GGML_UNUSED(vtcm_size);
    GGML_UNUSED(max_vmem);
    GGML_UNUSED(power_mode);
    return AEE_SUCCESS;
}

AEEResult htp_iface_stop(remote_handle64 h) {
    GGML_UNUSED(h);
    return AEE_SUCCESS;
}

AEEResult htp_iface_mmap(remote_handle64 h, uint32_t fd, uint64_t size) {
    GGML_UNUSED(h);
    GGML_UNUSED(fd);
    GGML_UNUSED(size);
    return AEE_SUCCESS;
}

AEEResult htp_iface_munmap(remote_handle64 h, uint32_t fd) {
    GGML_UNUSED(h);
    GGML_UNUSED(fd);
    return AEE_SUCCESS;
}

AEEResult htp_iface_profiler(remote_handle64 h, uint32_t mode, const struct htp_iface_pmu_conf * pmu) {
    GGML_UNUSED(h);
    GGML_UNUSED(mode);
    GGML_UNUSED(pmu);
    return AEE_SUCCESS;
}

AEEResult htp_iface_etm(remote_handle64 h, uint32_t enable) {
    GGML_UNUSED(h);
    GGML_UNUSED(enable);
    return AEE_SUCCESS;
}

AEEResult htp_iface_hwinfo(remote_handle64 h, unsigned int * n_threads, unsigned int * n_hvx, unsigned int * n_hmx, unsigned long long * vtcm_size) {
    GGML_UNUSED(h);
    if (!n_threads || !n_hvx || !n_hmx || !vtcm_size) {
        return AEE_EFAILED;
    }

    if (opt_arch <= 73) {
        *n_threads = 6;
        *n_hvx     = 4;
    } else if (opt_arch <= 75) {
        *n_threads = 8;
        *n_hvx     = 6;
    } else {
        *n_threads = 10;
        *n_hvx     = 8;
    }
    *n_hmx     = 1;
    *vtcm_size = STUB_VTCM_SIZE;
    return AEE_SUCCESS;
}
