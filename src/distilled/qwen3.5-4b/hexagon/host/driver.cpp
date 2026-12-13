#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wmissing-prototypes"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wlanguage-extension-token"
#pragma clang diagnostic ignored "-Wnested-anon-types"

#include "driver.h"
#include "qwen35_htp.h"

#include <AEEStdErr.h>
#include <domain.h>
#include <dspqueue.h>
#include <remote.h>
#include <rpcmem.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <strings.h>
#include <unistd.h>
#endif

namespace {

#if defined(_WIN32)
static constexpr uint32_t k_dspqueue_timeout_us = DSPQUEUE_TIMEOUT_NONE;
#else
static constexpr uint32_t k_dspqueue_timeout_us = 1000000u;
#endif

typedef void *    (*rpcmem_alloc_pfn_t)(int heapid, uint32_t flags, int size);
typedef void *    (*rpcmem_alloc2_pfn_t)(int heapid, uint32_t flags, size_t size);
typedef void      (*rpcmem_free_pfn_t)(void * po);
typedef int       (*rpcmem_to_fd_pfn_t)(void * po);
typedef int       (*fastrpc_mmap_pfn_t)(int domain, int fd, void * addr, int offset, size_t length, enum fastrpc_map_flags flags);
typedef int       (*fastrpc_munmap_pfn_t)(int domain, int fd, void * addr, size_t length);
typedef AEEResult (*dspqueue_create_pfn_t)(int domain, uint32_t flags, uint32_t req_q_size, uint32_t resp_q_size,
                                           dspqueue_callback_t pkt_cb, dspqueue_callback_t err_cb, void * ctx, dspqueue_t * q);
typedef AEEResult (*dspqueue_close_pfn_t)(dspqueue_t q);
typedef AEEResult (*dspqueue_export_pfn_t)(dspqueue_t q, uint64_t * q_id);
typedef AEEResult (*dspqueue_write_pfn_t)(dspqueue_t q, uint32_t flags, uint32_t n_bufs, struct dspqueue_buffer * bufs,
                                          uint32_t msg_len, const uint8_t * msg, uint32_t timeout_us);
typedef AEEResult (*dspqueue_read_pfn_t)(dspqueue_t q, uint32_t * flags, uint32_t max_bufs, uint32_t * n_bufs,
                                         struct dspqueue_buffer * bufs, uint32_t max_msg_len, uint32_t * msg_len,
                                         uint8_t * msg, uint32_t timeout_us);
typedef AEEResult (*dspqueue_read_noblock_pfn_t)(dspqueue_t q, uint32_t * flags, uint32_t max_bufs, uint32_t * n_bufs,
                                                 struct dspqueue_buffer * bufs, uint32_t max_msg_len, uint32_t * msg_len,
                                                 uint8_t * msg);
typedef int       (*remote_handle64_open_pfn_t)(const char * name, remote_handle64 * ph);
typedef int       (*remote_handle64_invoke_pfn_t)(remote_handle64 h, uint32_t scalars, remote_arg * pra);
typedef int       (*remote_handle64_close_pfn_t)(remote_handle64 h);
typedef int       (*remote_handle_control_pfn_t)(uint32_t req, void * data, uint32_t datalen);
typedef int       (*remote_handle64_control_pfn_t)(remote_handle64 h, uint32_t req, void * data, uint32_t datalen);
typedef int       (*remote_session_control_pfn_t)(uint32_t req, void * data, uint32_t datalen);
typedef int       (*remote_system_request_pfn_t)(system_req_payload * req);

struct cdsp_api {
    void *                        dl             = nullptr;
    bool                          ready          = false;
    rpcmem_alloc_pfn_t            alloc1         = nullptr;
    rpcmem_alloc2_pfn_t           alloc2         = nullptr;
    rpcmem_free_pfn_t             free_fn        = nullptr;
    rpcmem_to_fd_pfn_t            to_fd          = nullptr;
    fastrpc_mmap_pfn_t            mmap_fn        = nullptr;
    fastrpc_munmap_pfn_t          munmap_fn      = nullptr;
    dspqueue_create_pfn_t         q_create       = nullptr;
    dspqueue_close_pfn_t          q_close        = nullptr;
    dspqueue_export_pfn_t         q_export       = nullptr;
    dspqueue_write_pfn_t          q_write        = nullptr;
    dspqueue_read_pfn_t           q_read         = nullptr;
    dspqueue_read_noblock_pfn_t   q_read_noblock = nullptr;
    remote_handle64_open_pfn_t    h_open         = nullptr;
    remote_handle64_invoke_pfn_t  h_invoke       = nullptr;
    remote_handle64_close_pfn_t   h_close        = nullptr;
    remote_handle_control_pfn_t   h_ctrl         = nullptr;
    remote_handle64_control_pfn_t h64_ctrl       = nullptr;
    remote_session_control_pfn_t  s_ctrl         = nullptr;
    remote_system_request_pfn_t   sys_req        = nullptr;
};

cdsp_api & get_cdsp() {
    static cdsp_api g;
    return g;
}

#if defined(_WIN32)
static std::wstring get_windows_cdsp_driver_dir() {
    SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, STANDARD_RIGHTS_READ);
    if (!scm) {
        return {};
    }
    SC_HANDLE svc = OpenServiceW(scm, L"qcnspmcdm", SERVICE_QUERY_CONFIG);
    if (!svc) {
        CloseServiceHandle(scm);
        return {};
    }
    DWORD need = 0;
    if (!QueryServiceConfigW(svc, nullptr, 0, &need) && GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        CloseServiceHandle(svc);
        CloseServiceHandle(scm);
        return {};
    }
    std::vector<uint8_t> buf(need);
    auto * cfg = reinterpret_cast<LPQUERY_SERVICE_CONFIGW>(buf.data());
    std::wstring dir;
    if (QueryServiceConfigW(svc, cfg, need, &need) && cfg->lpBinaryPathName) {
        std::wstring p(cfg->lpBinaryPathName);
        const size_t slash = p.find_last_of(L"\\/");
        if (slash != std::wstring::npos) {
            p.resize(slash);
        }
        const std::wstring prefix = L"\\SystemRoot";
        if (p.compare(0, prefix.size(), prefix) == 0) {
            DWORD n = GetEnvironmentVariableW(L"windir", nullptr, 0);
            if (n > 0) {
                std::wstring windir(n, L'\0');
                n = GetEnvironmentVariableW(L"windir", windir.data(), n);
                if (n > 0) {
                    windir.resize(n);
                    p.replace(0, prefix.size(), windir);
                    dir = std::move(p);
                }
            }
        } else {
            dir = std::move(p);
        }
    }
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
    return dir;
}
#endif

bool ensure_cdsp_loaded(std::string & err) {
    static std::mutex mtx;
    std::lock_guard<std::mutex> lock(mtx);
    err.clear();
    cdsp_api & c = get_cdsp();
    if (c.ready) {
        return true;
    }

#if defined(_WIN32)
    std::wstring dll_path = get_windows_cdsp_driver_dir();
    if (!dll_path.empty()) {
        dll_path += L"\\libcdsprpc.dll";
    } else {
        dll_path = L"libcdsprpc.dll";
    }
    HMODULE hm = LoadLibraryW(dll_path.c_str());
    if (!hm && dll_path != L"libcdsprpc.dll") {
        hm = LoadLibraryW(L"libcdsprpc.dll");
    }
    if (!hm) {
        err = "failed to load libcdsprpc.dll (err=" + std::to_string((unsigned long) GetLastError()) + ")";
        return false;
    }
    c.dl = (void *) hm;

    auto sym = [&](const char * name, bool optional = false) -> void * {
        void * p = reinterpret_cast<void *>(GetProcAddress(hm, name));
        if (!p && !optional) {
            err = std::string("missing FastRPC symbol: ") + name;
        }
        return p;
    };
#else
    c.dl = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_LOCAL);
    if (!c.dl) {
        const char * e = dlerror();
        err = std::string("failed to load libcdsprpc.so: ") + (e ? e : "unknown");
        return false;
    }

    auto sym = [&](const char * name, bool optional = false) -> void * {
        void * p = dlsym(c.dl, name);
        if (!p && !optional) {
            err = std::string("missing FastRPC symbol: ") + name;
        }
        return p;
    };
#endif

    c.alloc1         = (rpcmem_alloc_pfn_t)            sym("rpcmem_alloc");
    c.alloc2         = (rpcmem_alloc2_pfn_t)           sym("rpcmem_alloc2", true);
    c.free_fn        = (rpcmem_free_pfn_t)             sym("rpcmem_free");
    c.to_fd          = (rpcmem_to_fd_pfn_t)            sym("rpcmem_to_fd");
    c.mmap_fn        = (fastrpc_mmap_pfn_t)            sym("fastrpc_mmap");
    c.munmap_fn      = (fastrpc_munmap_pfn_t)          sym("fastrpc_munmap");
    c.q_create       = (dspqueue_create_pfn_t)         sym("dspqueue_create");
    c.q_close        = (dspqueue_close_pfn_t)          sym("dspqueue_close");
    c.q_export       = (dspqueue_export_pfn_t)         sym("dspqueue_export");
    c.q_write        = (dspqueue_write_pfn_t)          sym("dspqueue_write");
    c.q_read         = (dspqueue_read_pfn_t)           sym("dspqueue_read");
    c.q_read_noblock = (dspqueue_read_noblock_pfn_t)   sym("dspqueue_read_noblock", true);
    c.h_open         = (remote_handle64_open_pfn_t)    sym("remote_handle64_open");
    c.h_invoke       = (remote_handle64_invoke_pfn_t)  sym("remote_handle64_invoke");
    c.h_close        = (remote_handle64_close_pfn_t)   sym("remote_handle64_close");
    c.h_ctrl         = (remote_handle_control_pfn_t)   sym("remote_handle_control");
    c.h64_ctrl       = (remote_handle64_control_pfn_t) sym("remote_handle64_control", true);
    c.s_ctrl         = (remote_session_control_pfn_t)  sym("remote_session_control");
    c.sys_req        = (remote_system_request_pfn_t)   sym("remote_system_request", true);

    if (!err.empty()) {
#if defined(_WIN32)
        FreeLibrary((HMODULE) c.dl);
#else
        dlclose(c.dl);
#endif
        c.dl = nullptr;
        return false;
    }
    c.ready = true;
    return true;
}

std::string resolve_htp_skel_dir(int arch) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;

    if (const char * env_p = std::getenv("LLAMA_DISTILLED_PATH"); env_p && *env_p) {
        std::string s(env_p);
        size_t pos = 0;
        while (pos <= s.size()) {
            size_t next = s.find_first_of(":;", pos);
            std::string tok = (next == std::string::npos) ? s.substr(pos) : s.substr(pos, next - pos);
            if (!tok.empty()) {
                dirs.emplace_back(tok);
            }
            if (next == std::string::npos) {
                break;
            }
            pos = next + 1;
        }
    }
    if (const char * hex_p = std::getenv("GGML_HEXAGON_LIBHTP_DIR"); hex_p && *hex_p) {
        dirs.emplace_back(hex_p);
    }

#if defined(_WIN32)
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR) &resolve_htp_skel_dir, &hm)) {
        std::wstring buf(32768, L'\0');
        DWORD n = GetModuleFileNameW(hm, buf.data(), (DWORD) buf.size());
        if (n > 0 && n < buf.size()) {
            buf.resize(n);
            std::error_code ec;
            fs::path mod = fs::canonical(buf, ec);
            if (ec) {
                mod = fs::absolute(buf, ec);
            }
            if (!mod.empty()) {
                const fs::path parent = mod.parent_path();
                dirs.push_back(parent);
                dirs.push_back(parent / "lib");
                dirs.push_back(parent / ".." / "lib");
            }
        }
    }
#else
    Dl_info info {};
    if (dladdr((void *) &resolve_htp_skel_dir, &info) && info.dli_fname) {
        std::error_code ec;
        fs::path mod = fs::canonical(info.dli_fname, ec);
        if (ec) {
            mod = fs::absolute(info.dli_fname, ec);
        }
        if (!mod.empty()) {
            const fs::path parent = mod.parent_path();
            dirs.push_back(parent);
            dirs.push_back(parent / "lib");
            dirs.push_back(parent / ".." / "lib");
        }
    }
#endif

    const std::string skel_name = "libdistilled-qwen35-htp-v" + std::to_string(arch) + ".so";
    for (const auto & d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) {
            continue;
        }
        if (fs::exists(d / skel_name, ec)) {
            fs::path abs_d = fs::canonical(d, ec);
            if (ec) {
                abs_d = fs::absolute(d, ec);
            }
#if defined(_WIN32)
            std::wstring wdir = abs_d.wstring();
            auto is_ascii = [](const std::wstring & s) {
                return std::all_of(s.begin(), s.end(), [](wchar_t ch) { return ch < 0x80; });
            };
            auto has_spaces = [](const std::wstring & s) {
                return std::any_of(s.begin(), s.end(), [](wchar_t ch) { return ch == L' '; });
            };
            if (!is_ascii(wdir) || has_spaces(wdir)) {
                DWORD m = GetShortPathNameW(wdir.c_str(), nullptr, 0);
                if (m > 0) {
                    std::wstring sp(m, L'\0');
                    DWORD res = GetShortPathNameW(wdir.c_str(), sp.data(), (DWORD) sp.size());
                    if (res > 0 && res < sp.size()) {
                        sp.resize(res);
                        if (is_ascii(sp)) {
                            wdir = sp;
                        }
                    }
                }
                if (!is_ascii(wdir)) {
                    continue;
                }
            }
            if (!wdir.empty() && wdir.back() != L'\\' && wdir.back() != L'/') {
                wdir.push_back(L'\\');
            }
            return std::string(wdir.begin(), wdir.end());
#else
            std::string out = abs_d.string();
            if (!out.empty() && out.back() != '/') {
                out.push_back('/');
            }
            return out;
#endif
        }
    }
    return {};
}

std::vector<int> parse_hexagon_devices_phys(const char * str_devices) {
    std::vector<int> phys_list;
    auto push_unique = [&](int p) {
        if (p >= 0 && std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
            phys_list.push_back(p);
        }
    };

    if (!str_devices || !*str_devices) {
        phys_list.push_back(0);
        return phys_list;
    }

    bool all_digits = true;
    for (const char * p = str_devices; *p; ++p) {
        if (!std::isdigit((unsigned char) *p)) {
            all_digits = false;
            break;
        }
    }
    if (all_digits) {
        const int n = std::atoi(str_devices);
        if (n <= 0) {
            phys_list.push_back(0);
        } else {
            const int capped = std::min(n, 64);
            for (int i = 0; i < capped; ++i) {
                push_unique(i);
            }
        }
        return phys_list;
    }

    // Split top-level comma-separated items (ignoring commas inside [...])
    std::vector<std::string> items;
    std::string curr;
    int depth = 0;
    for (const char * p = str_devices; *p; ++p) {
        const char ch = *p;
        if (ch == '[') {
            depth++;
            curr.push_back(ch);
        } else if (ch == ']') {
            if (depth > 0) depth--;
            curr.push_back(ch);
        } else if (ch == ',' && depth == 0) {
            const size_t s = curr.find_first_not_of(" \t\r\n");
            const size_t e = curr.find_last_not_of(" \t\r\n");
            if (s != std::string::npos) {
                items.push_back(curr.substr(s, e - s + 1));
            }
            curr.clear();
        } else {
            curr.push_back(ch);
        }
    }
    {
        const size_t s = curr.find_first_not_of(" \t\r\n");
        const size_t e = curr.find_last_not_of(" \t\r\n");
        if (s != std::string::npos) {
            items.push_back(curr.substr(s, e - s + 1));
        }
    }

    for (const auto & item : items) {
        const size_t b_open  = item.find('[');
        const size_t b_close = item.rfind(']');
        if (b_open != std::string::npos && b_close != std::string::npos && b_close > b_open) {
            // Grouped syntax: HTP0[0-3], HTP0[0,1], HTP0[0-3:0]
            std::string spec = item.substr(b_open + 1, b_close - b_open - 1);
            const size_t colon = spec.find(':');
            if (colon != std::string::npos) {
                spec = spec.substr(0, colon);
            }
            size_t pos = 0;
            while (pos <= spec.size()) {
                const size_t next = spec.find(',', pos);
                std::string part = (next == std::string::npos) ? spec.substr(pos) : spec.substr(pos, next - pos);
                const size_t ps = part.find_first_not_of(" \t\r\n");
                const size_t pe = part.find_last_not_of(" \t\r\n");
                if (ps != std::string::npos) {
                    part = part.substr(ps, pe - ps + 1);
                    const size_t dash = part.find('-');
                    if (dash != std::string::npos) {
                        const int p_start = std::atoi(part.substr(0, dash).c_str());
                        const int p_end   = std::atoi(part.substr(dash + 1).c_str());
                        for (int p = p_start; p <= p_end; ++p) {
                            push_unique(p);
                        }
                    } else {
                        push_unique(std::atoi(part.c_str()));
                    }
                }
                if (next == std::string::npos) break;
                pos = next + 1;
            }
            break;
        } else if (item.rfind("HTP", 0) == 0 && item.size() > 3) {
            std::string rest = item.substr(3);
            const size_t colon = rest.find(':');
            if (colon != std::string::npos) {
                rest = rest.substr(0, colon);
            }
            push_unique(std::atoi(rest.c_str()));
        }
    }

    if (phys_list.empty()) {
        phys_list.push_back(0);
    }
    return phys_list;
}

} // namespace

#if defined(_WIN32)
#define Q35_HIDDEN_SYM
#else
#define Q35_HIDDEN_SYM __attribute__((visibility("hidden")))
#endif

// qaic generated stub calls these C symbols; forward them to our dynamically loaded cdsp table
extern "C" {

Q35_HIDDEN_SYM int remote_handle64_open(const char * name, remote_handle64 * ph) {
    return get_cdsp().h_open(name, ph);
}

Q35_HIDDEN_SYM int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg * pra) {
    return get_cdsp().h_invoke(h, dwScalars, pra);
}

Q35_HIDDEN_SYM int remote_handle64_close(remote_handle64 h) {
    return get_cdsp().h_close(h);
}

Q35_HIDDEN_SYM int remote_handle_control(uint32_t req, void * data, uint32_t datalen) {
    return get_cdsp().h_ctrl(req, data, datalen);
}

Q35_HIDDEN_SYM int remote_handle64_control(remote_handle64 h, uint32_t req, void * data, uint32_t datalen) {
    return get_cdsp().h64_ctrl ? get_cdsp().h64_ctrl(h, req, data, datalen) : AEE_EUNSUPPORTEDAPI;
}

Q35_HIDDEN_SYM int remote_session_control(uint32_t req, void * data, uint32_t datalen) {
    return get_cdsp().s_ctrl(req, data, datalen);
}

} // extern "C"

namespace q35_hex {

rpcmem_arena::~rpcmem_arena() {
    release(0);
}

bool rpcmem_arena::alloc(size_t req_size, bool pin_va, bool align_2mb, std::string & err) {
    if (!ensure_cdsp_loaded(err)) {
        return false;
    }
    size_t total = (req_size + 4095u) & ~size_t(4095u);
    if (align_2mb) {
        const size_t a = Q35_ARENA_ALIGN_2MB;
        total = (total + a - 1u) & ~(a - 1u);
    } else {
        total += 4096u;
    }

    cdsp_api & c = get_cdsp();
    void * p = nullptr;
    if (c.alloc2) {
        p = c.alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total);
    } else if (total <= (size_t) INT_MAX) {
        p = c.alloc1(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int) total);
    }
    if (!p) {
        err = "rpcmem_alloc2 failed for size " + std::to_string(total);
        return false;
    }
    const int f = c.to_fd(p);
    if (f < 0) {
        c.free_fn(p);
        err = "rpcmem_to_fd failed";
        return false;
    }

    base     = (uint8_t *) p;
    fd       = f;
    size     = total;
    pinned   = pin_va;
    extended = align_2mb && !pin_va;
    {
        std::lock_guard<std::mutex> lock(map_mu);
        mapped_domains.clear();
    }
    return true;
}

bool rpcmem_arena::map_to_domain(int dom_id, uint64_t handle, std::string & err) {
    if (!base) {
        return true;
    }
    std::lock_guard<std::mutex> lock(map_mu);
    auto it = mapped_domains.find(dom_id);
    if (it != mapped_domains.end()) {
        ++it->second.ref_count;
        if (handle != 0u) {
            it->second.handle = handle;
        }
        return true;
    }
    const fastrpc_map_flags flags = pinned ? FASTRPC_MAP_FD
        : (extended ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_DELAYED);
    const int rc = get_cdsp().mmap_fn(dom_id, fd, (void *) base, 0, size, flags);
    if (rc != 0) {
        err = "fastrpc_mmap failed (dom=" + std::to_string(dom_id) + ", rc=" + std::to_string(rc) +
              ", size=" + std::to_string(size) + ")";
        return false;
    }
    mapped_domains.emplace(dom_id, domain_map_entry{ 1u, handle });
    return true;
}

void rpcmem_arena::unmap_from_domain(int dom_id, uint64_t handle) {
    if (!base) {
        return;
    }
    std::lock_guard<std::mutex> lock(map_mu);
    auto it = mapped_domains.find(dom_id);
    if (it == mapped_domains.end()) {
        return;
    }
    if (it->second.ref_count > 1u) {
        --it->second.ref_count;
        return;
    }
    if (!pinned && handle != 0) {
        qwen35_htp_unmap_fd((remote_handle64) handle, fd);
    }
    get_cdsp().munmap_fn(dom_id, fd, (void *) base, size);
    mapped_domains.erase(it);
}

void rpcmem_arena::release_all(const uint64_t * handles, uint32_t n_handles) {
    std::lock_guard<std::mutex> lock(map_mu);
    if (base) {
        for (const auto & kv : mapped_domains) {
            const int dom_id = kv.first;
            uint64_t  h      = 0u;
            if (handles && n_handles > 0u) {
                if (kv.second.handle != 0u) {
                    for (uint32_t j = 0u; j < n_handles; ++j) {
                        if (handles[j] == kv.second.handle) {
                            h = kv.second.handle;
                            break;
                        }
                    }
                } else if (n_handles == 1u && mapped_domains.size() == 1u) {
                    h = handles[0];
                }
            }
            if (!pinned && h != 0u) {
                qwen35_htp_unmap_fd((remote_handle64) h, fd);
            }
            get_cdsp().munmap_fn(dom_id, fd, (void *) base, size);
        }
        mapped_domains.clear();
        get_cdsp().free_fn(base);
        base = nullptr;
        fd   = -1;
        size = 0;
    }
}

void rpcmem_arena::release(uint64_t handle) {
    if (handle != 0) {
        release_all(&handle, 1u);
    } else {
        release_all(nullptr, 0u);
    }
}

htp_driver_session::~htp_driver_session() {
    close();
}

bool htp_driver_session::probe_arch(int & out_arch, std::string & err) {
    if (const char * ov = std::getenv("GGML_HEXAGON_ARCH"); ov && *ov) {
        const char * p = (ov[0] == 'v' || ov[0] == 'V') ? ov + 1 : ov;
        const int parsed = std::atoi(p);
        if (parsed >= 81) {
            out_arch = parsed;
            return true;
        }
    }

    if (!ensure_cdsp_loaded(err)) {
        return false;
    }

    remote_dsp_capability cap {};
    cap.domain       = CDSP_DOMAIN_ID;
    cap.attribute_ID = ARCH_VER;
    cap.capability   = 0;

    const int rc = get_cdsp().h_ctrl(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
    if (rc != AEE_SUCCESS) {
        err = "DSPRPC_GET_DSP_INFO(ARCH_VER) failed: " + std::to_string(rc);
        return false;
    }

    const uint32_t v = cap.capability & 0xFFu;
    out_arch = (int) ((v >> 4) * 10u + (v & 0x0Fu));
    if (out_arch < 81) {
        err = "Hexagon v81+ required for distilled Qwen3.5-4B, got v" + std::to_string(out_arch);
        return false;
    }
    return true;
}

uint32_t htp_driver_session::select_n_npu(std::vector<cdsp_domain_desc> & out_domains, std::string & err) {
    out_domains.clear();

    const std::vector<int> phys_list = parse_hexagon_devices_phys(std::getenv("GGML_HEXAGON_DEVICES"));
    const uint32_t         chosen    = (uint32_t) phys_list.size();
    if (chosen != 1u && chosen != 2u && chosen != 4u) {
        err = "GGML_HEXAGON_DEVICES specifies " + std::to_string(chosen) +
              " NPUs, distilled Qwen3.5-4B supports 1, 2, or 4";
        return 0u;
    }

    std::vector<cdsp_domain_desc> discovered;
    std::string cdsp_err;
    if (ensure_cdsp_loaded(cdsp_err)) {
        cdsp_api & c = get_cdsp();
        if (c.sys_req) {
            system_req_payload domain_info = {};
            domain_info.id              = FASTRPC_GET_DOMAINS;
            domain_info.sys.domains     = nullptr;
            domain_info.sys.max_domains = 0;
            domain_info.sys.flags       = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);

            int rc = c.sys_req(&domain_info);
            if (rc == AEE_SUCCESS && domain_info.sys.num_domains > 0) {
                std::vector<fastrpc_domain> domains((size_t) domain_info.sys.num_domains);
                domain_info.sys.domains     = domains.data();
                domain_info.sys.max_domains = (int) domains.size();
                rc = c.sys_req(&domain_info);
                if (rc == AEE_SUCCESS) {
                    const int n = std::min(domain_info.sys.num_domains, (int) domains.size());
                    for (int i = 0; i < n; ++i) {
                        if (domains[i].type != FASTRPC_NSP || !domains[i].status) {
                            continue;
                        }
                        cdsp_domain_desc d;
                        d.domain_id   = domains[i].id;
                        d.instance_id = domains[i].instance_id;
                        d.name        = domains[i].name;
                        discovered.push_back(d);
                    }
                    std::sort(discovered.begin(), discovered.end(),
                              [](const cdsp_domain_desc & a, const cdsp_domain_desc & b) {
                                  return a.instance_id < b.instance_id;
                              });
                }
            }
        }
    }

    if (discovered.empty()) {
        // Fallback when FASTRPC_GET_DOMAINS is unavailable
        discovered.push_back({ CDSP_DOMAIN_ID, 0, CDSP_DOMAIN_NAME });
        if (chosen >= 2u) {
            discovered.push_back({ 4, 1, "cdsp1" });
        }
    }

    for (int phys : phys_list) {
        const cdsp_domain_desc * match = nullptr;
        for (const auto & d : discovered) {
            if (d.instance_id == phys) {
                match = &d;
                break;
            }
        }
        if (!match && phys >= 0 && (size_t) phys < discovered.size()) {
            match = &discovered[(size_t) phys];
        }
        if (!match) {
            err = "GGML_HEXAGON_DEVICES physical index " + std::to_string(phys) +
                  " not found (" + std::to_string(discovered.size()) + " CDSP domains available)";
            return 0u;
        }
        out_domains.push_back(*match);
    }

    return chosen;
}

bool htp_driver_session::open(const cdsp_domain_desc & dom, uint32_t n_npu, uint32_t rank, std::string & err) {
    if (handle_ != 0) {
        return true;
    }
    if (!probe_arch(arch_, err)) {
        return false;
    }
    const int skel_arch = (arch_ >= 85) ? 85 : 81;
    n_npu_    = n_npu;
    rank_     = rank;
    dom_name_ = dom.name;

    cdsp_api & c = get_cdsp();
    const std::string & dom_name = dom_name_;
    domain_id_ = dom.domain_id;

    remote_rpc_effective_domain_id eff {};
    eff.domain_name     = const_cast<char *>(dom_name.c_str());
    eff.domain_name_len = (uint32_t) dom_name.size();
    eff.session_id      = 0;
    if (c.s_ctrl(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff)) == AEE_SUCCESS) {
        domain_id_ = eff.effective_domain_id;
    }

    remote_rpc_control_unsigned_module unsign {};
    unsign.domain = domain_id_;
    unsign.enable = 1;
    if (c.s_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &unsign, sizeof(unsign)) != AEE_SUCCESS) {
        err = "DSPRPC_CONTROL_UNSIGNED_MODULE failed on " + dom_name;
        return false;
    }

    const std::string lib_dir = resolve_htp_skel_dir(skel_arch);
    auto try_open = [&](const std::string & prefix) -> int {
        const std::string mod_uri = prefix + "libdistilled-qwen35-htp-v" + std::to_string(skel_arch) +
                                    ".so?qwen35_htp_skel_handle_invoke&_modver=1.0";
        std::vector<char> sess_uri(mod_uri.size() + 256, '\0');
        remote_rpc_get_uri gu {};
        gu.session_id      = 0;
        gu.domain_name     = const_cast<char *>(dom_name.c_str());
        gu.domain_name_len = (uint32_t) dom_name.size();
        gu.module_uri      = const_cast<char *>(mod_uri.c_str());
        gu.module_uri_len  = (uint32_t) mod_uri.size();
        gu.uri             = sess_uri.data();
        gu.uri_len         = (uint32_t) sess_uri.size();
        if (c.s_ctrl(FASTRPC_GET_URI, &gu, sizeof(gu)) != AEE_SUCCESS) {
            std::snprintf(sess_uri.data(), sess_uri.size(), "%s&_dom=%s&_session=0",
                          mod_uri.c_str(), dom_name.c_str());
        }
        remote_handle64 h = 0;
        const int rc = qwen35_htp_open(sess_uri.data(), &h);
        if (rc == AEE_SUCCESS) {
            handle_ = (uint64_t) h;
        }
        return rc;
    };

    int rc = AEE_EFAILED;
    if (!lib_dir.empty()) {
        rc = try_open("file:///" + lib_dir);
    }
    if (rc != AEE_SUCCESS && !lib_dir.empty()) {
        std::string clean = lib_dir;
        while (clean.size() > 1 && (clean.back() == '/' || clean.back() == '\\')) {
            clean.pop_back();
        }
        fastrpc_manage_dsp_lib_path mp {};
        mp.effec_domain_id = domain_id_;
        mp.type            = FASTRPC_SET_PATH;
        mp.path            = const_cast<char *>(clean.c_str());
        mp.pathlen         = (uint32_t) clean.size() + 1u;
        if (c.s_ctrl(FASTRPC_MANAGE_DSP_LIBRARY_PATH, &mp, sizeof(mp)) != AEE_SUCCESS && domain_id_ != -1) {
            mp.effec_domain_id = -1;
            c.s_ctrl(FASTRPC_MANAGE_DSP_LIBRARY_PATH, &mp, sizeof(mp));
        }
        static const char * const env_names[] = {
            "ADSP_LIBRARY_PATH",
            "CDSP_LIBRARY_PATH",
            "CDSP1_LIBRARY_PATH",
            "CDSP2_LIBRARY_PATH",
            "CDSP3_LIBRARY_PATH",
        };
        for (const char * env_name : env_names) {
#if defined(_WIN32)
            SetEnvironmentVariableA(env_name, clean.c_str());
#else
            setenv(env_name, clean.c_str(), 1);
#endif
        }
        rc = try_open("file:///");
    }
    if (rc != AEE_SUCCESS) {
        char hex_rc[32];
        std::snprintf(hex_rc, sizeof(hex_rc), "0x%x", (unsigned) rc);
        err = "qwen35_htp_open failed on " + dom_name + " (" + hex_rc + ")";
        return false;
    }

    if (c.h64_ctrl) {
        remote_rpc_control_latency lat {};
        lat.enable = 1;
        c.h64_ctrl((remote_handle64) handle_, DSPRPC_CONTROL_LATENCY, &lat, sizeof(lat));
    }

    // GGML_HEXAGON_MM_SELECT: 0/3 (default) = Pure 2-win W8A8, 2 = FP16 HMX
    step_flags_ = 0u;
    if (const char * mm_env = std::getenv("GGML_HEXAGON_MM_SELECT"); mm_env && *mm_env) {
        if (std::atoi(mm_env) == 2) {
            step_flags_ |= Q35_FLAG_FP16_HMX;
        }
    }

    const char * p_env = std::getenv("GGML_HEXAGON_PROFILE");
    if (!p_env || !*p_env) {
        p_env = std::getenv("LLAMA_DISTILLED_PROFILE");
    }
    if (p_env && *p_env) {
        const uint32_t req_prof = (uint32_t) std::max(0, std::atoi(p_env));
        if (rank_ == 0u || req_prof == Q35_PROF_BASIC || req_prof == Q35_PROF_PMU) {
            prof_mode_ = req_prof;
        }
    }
    if (rank_ == 0u) {
        if (const char * t_env = std::getenv("GGML_HEXAGON_OPTRACE"); t_env && *t_env) {
            max_trace_events_ = (uint32_t) std::max(256, std::atoi(t_env));
        }
    }

    oppoll_ = c.q_read_noblock ? 50 : 0;
    if (const char * hex_poll = std::getenv("GGML_HEXAGON_OPPOLL"); hex_poll && *hex_poll) {
        oppoll_ = std::max(0, std::atoi(hex_poll));
    }

    power_mode_ = HTP_POWER_MODE_BURST;
    if (const char * pm_env = std::getenv("GGML_HEXAGON_POWER_MODE"); pm_env && *pm_env) {
        static const struct { const char * name; uint32_t mode; } pm_table[] = {
            { "low_power_saver",            HTP_POWER_MODE_LOW_POWER_SAVER },
            { "power_saver",                HTP_POWER_MODE_POWER_SAVER },
            { "high_power_saver",           HTP_POWER_MODE_HIGH_POWER_SAVER },
            { "low_balanced",               HTP_POWER_MODE_LOW_BALANCED },
            { "balanced",                   HTP_POWER_MODE_BALANCED },
            { "high_performance",           HTP_POWER_MODE_HIGH_PERFORMANCE },
            { "sustained_high_performance", HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE },
            { "burst",                      HTP_POWER_MODE_BURST },
            { "default",                    HTP_POWER_MODE_BURST },
        };
        bool matched = false;
        for (const auto & e : pm_table) {
#if defined(_MSC_VER)
            if (_stricmp(pm_env, e.name) == 0) {
#else
            if (strcasecmp(pm_env, e.name) == 0) {
#endif
                power_mode_ = e.mode;
                matched     = true;
                break;
            }
        }
        if (!matched && rank_ == 0u) {
            std::fprintf(stderr, "qwen35-hexagon: unknown GGML_HEXAGON_POWER_MODE '%s', falling back to 'burst'\n", pm_env);
        }
    }
    return true;
}

bool htp_driver_session::start(const q35_session_cfg & cfg, std::string & err) {
    if (started_) {
        return true;
    }
    if (handle_ == 0) {
        err = "HTP session is not open";
        return false;
    }

    cdsp_api & c = get_cdsp();
    dspqueue_t q = nullptr;
    int rc = c.q_create(domain_id_, 0, 64 * 1024, 64 * 1024, nullptr, nullptr, nullptr, &q);
    if (rc != AEE_SUCCESS) {
        err = "dspqueue_create failed on " + dom_name_;
        return false;
    }
    queue_ = (void *) q;

    if (c.q_export(q, &queue_id_) != AEE_SUCCESS) {
        c.q_close(q);
        queue_ = nullptr;
        err = "dspqueue_export failed on " + dom_name_;
        return false;
    }

    rc = qwen35_htp_start((remote_handle64) handle_, 0, queue_id_, power_mode_,
                          reinterpret_cast<const unsigned char *>(&cfg), (int) sizeof(cfg));
    if (rc != AEE_SUCCESS) {
        c.q_close(q);
        queue_ = nullptr;
        char hex_rc[32];
        std::snprintf(hex_rc, sizeof(hex_rc), "0x%x", (unsigned) rc);
        err = "qwen35_htp_start failed on " + dom_name_ + " (" + hex_rc + ")";
        return false;
    }

    if (prof_mode_ > 0) {
        qwen35_htp_pmu_conf pmu {};
        const uint32_t def_evts[8] = { 0x3, 0x111, 0x100, 0x105, 0x240, 0x256, 0x7D, 0x8C };
        std::memcpy(pmu.events, def_evts, sizeof(def_evts));
        qwen35_htp_set_profiler((remote_handle64) handle_, prof_mode_, &pmu);
    }

    if (const char * v_env = std::getenv("GGML_HEXAGON_VERBOSE"); v_env && std::atoi(v_env) > 0) {
        static const char * const pm_names[HTP_POWER_MODE_COUNT] = {
            "low_power_saver", "power_saver", "high_power_saver", "low_balanced",
            "balanced", "high_performance", "sustained_high_performance", "burst",
        };
        const char * pm_str = (power_mode_ < HTP_POWER_MODE_COUNT) ? pm_names[power_mode_] : "unknown";
        std::fprintf(stderr, "qwen35-hexagon: rank=%u/%u domain=%s(%d) arch=v%d oppoll=%d profile=%u fp16_hmx=%u power=%s\n",
                     rank_, n_npu_, dom_name_.c_str(), domain_id_, arch_, oppoll_, prof_mode_,
                     (step_flags_ & Q35_FLAG_FP16_HMX) ? 1u : 0u, pm_str);
    }

    io_layout_ = cfg.io;
    started_   = true;
    return true;
}

void htp_driver_session::stop() {
    if (started_ && handle_ != 0) {
        qwen35_htp_stop((remote_handle64) handle_);
        started_ = false;
    }
    if (queue_) {
        get_cdsp().q_close((dspqueue_t) queue_);
        queue_ = nullptr;
    }
}

void htp_driver_session::close() {
    stop();
    if (handle_ != 0) {
        qwen35_htp_close((remote_handle64) handle_);
        handle_ = 0;
    }
}

bool htp_driver_session::enqueue(
        const q35_step_req & req_in,
        std::string &        err) {
    if (!started_ || !queue_) {
        err = "HTP session is not started";
        return false;
    }

    q35_step_req req = req_in;
    req.seq_no = ++seq_no_;

    const int rc = get_cdsp().q_write((dspqueue_t) queue_, 0, 0, nullptr, sizeof(req), (const uint8_t *) &req, k_dspqueue_timeout_us);
    if (rc != AEE_SUCCESS) {
        err = "dspqueue_write failed on rank " + std::to_string(rank_) + ": " + std::to_string(rc);
        return false;
    }
    return true;
}

bool htp_driver_session::wait_response(
        const q35_step_req & req_in,
        const uint8_t *      io_base,
        q35_step_rsp &       rsp,
        std::string &        err) {
    if (!started_ || !queue_) {
        err = "HTP session is not started";
        return false;
    }

    cdsp_api & c = get_cdsp();
    // oppoll_: 0 = block, 1 = poll, >1 = hybrid poll budget in ms
    const auto now           = std::chrono::steady_clock::now();
    const auto total_deadline = now + std::chrono::seconds(60);
    const auto poll_deadline = oppoll_ > 1
        ? now + std::chrono::milliseconds(oppoll_)
        : std::chrono::steady_clock::time_point::max();
    while (true) {
        uint32_t flags   = 0;
        uint32_t n_dbufs = 0;
        uint32_t r_len   = sizeof(rsp);
        const auto cur_t = std::chrono::steady_clock::now();
        if (cur_t >= total_deadline) {
            err = "dspqueue_read timed out on rank " + std::to_string(rank_);
            return false;
        }
        const bool poll = (oppoll_ == 1) || (oppoll_ > 1 && cur_t < poll_deadline);
        int rc = AEE_SUCCESS;
        if (poll && c.q_read_noblock) {
            rc = c.q_read_noblock((dspqueue_t) queue_, &flags, 0, &n_dbufs, nullptr, sizeof(rsp), &r_len, (uint8_t *) &rsp);
        } else {
            rc = c.q_read((dspqueue_t) queue_, &flags, 0, &n_dbufs, nullptr, sizeof(rsp), &r_len, (uint8_t *) &rsp, poll ? 0u : k_dspqueue_timeout_us);
        }
        if (rc == AEE_EEXPIRED || rc == AEE_EWOULDBLOCK) {
            continue;
        }
        if (rc != AEE_SUCCESS) {
            err = "dspqueue_read failed on rank " + std::to_string(rank_) + ": " + std::to_string(rc);
            return false;
        }
        break;
    }

    if (rsp.seq_no != seq_no_) {
        err = "HTP response seq_no mismatch on rank " + std::to_string(rank_) +
              ": got " + std::to_string(rsp.seq_no) + ", expected " + std::to_string(seq_no_);
        return false;
    }
    if (rsp.status != Q35_STATUS_OK) {
        err = "HTP step failed on rank " + std::to_string(rank_) + " with status " + std::to_string(rsp.status);
        return false;
    }

    if (prof_mode_ > 0) {
        dump_profile(req_in, rsp, io_base);
    }
    return true;
}

void htp_driver_session::dump_profile(const q35_step_req & req, const q35_step_rsp & rsp, const uint8_t * io_base) {
    const auto * stages  = (const q35_stage_prof *) (io_base + io_layout_.stage_prof_off);
    const uint32_t n_st  = std::min<uint32_t>(rsp.n_stages, Q35_MAX_STAGES_PER_STEP);
    const uint64_t b_cyc = rsp.cycles_stop - rsp.cycles_start;
    const double   mhz   = (rsp.usecs > 0 && b_cyc > 0) ? ((double) b_cyc / (double) rsp.usecs) : 1000.0;

    for (uint32_t i = 0; i < n_st; ++i) {
        const q35_stage_prof & s = stages[i];
        const uint64_t cyc   = s.cycles_stop - s.cycles_start;
        const float    s_mhz = s.usecs > 0 ? (float) cyc / (float) s.usecs : 0.0f;
        char pmu_str[256] = "";
        if (prof_mode_ == Q35_PROF_PMU) {
            std::snprintf(pmu_str, sizeof(pmu_str), " pmu [%u,%u,%u,%u,%u,%u,%u,%u]",
                          s.pmu[0], s.pmu[1], s.pmu[2], s.pmu[3],
                          s.pmu[4], s.pmu[5], s.pmu[6], s.pmu[7]);
        }
        std::fprintf(stderr,
                     "qwen35-hexagon: HTP%u profile-op %s|blk.%d|ntok %u|----|----|usec %u cycles %llu start %llu mhz %.1f%s\n",
                     rank_, q35_stage_name(s.stage_id), (int) s.layer, req.n_tokens,
                     s.usecs, (unsigned long long) cyc, (unsigned long long) s.cycles_start, s_mhz, pmu_str);
    }

    char evt_cnt[256] = "----";
    if (prof_mode_ == Q35_PROF_TRACE) {
        std::snprintf(evt_cnt, sizeof(evt_cnt), "evt-cnt %u,%u,%u,%u,%u,%u,%u,%u,%u,%u",
                      rsp.n_traces[0], rsp.n_traces[1], rsp.n_traces[2], rsp.n_traces[3], rsp.n_traces[4],
                      rsp.n_traces[5], rsp.n_traces[6], rsp.n_traces[7], rsp.n_traces[8], rsp.n_traces[9]);
    }
    std::fprintf(stderr,
                 "qwen35-hexagon: HTP%u profile-op OPBATCH|----|n-ops %u|%s|----|----|usec %llu cycles %llu start %llu mhz %.1f\n",
                 rank_, n_st, evt_cnt, (unsigned long long) rsp.usecs,
                 (unsigned long long) b_cyc, (unsigned long long) rsp.cycles_start, (float) mhz);

    if (rank_ == 0u && prof_mode_ == Q35_PROF_TRACE && io_layout_.max_trace_events > 0) {
        const auto * evts = (const struct htp_trace_desc *) (io_base + io_layout_.trace_evt_off);
        for (uint32_t t = 0; t < Q35_TRACE_MAX_THREADS; ++t) {
            const uint32_t cnt = std::min<uint32_t>(rsp.n_traces[t], io_layout_.max_trace_events);
            for (uint32_t idx = 0; idx < cnt; ++idx) {
                const struct htp_trace_desc & e = evts[(size_t) t * io_layout_.max_trace_events + idx];
                const bool is_stop = (e.info & 0x8000u) != 0u;
                const uint16_t tag = e.info & 0x7FFFu;
                std::fprintf(stderr, "qwen35-hexagon: HTP%u trace-evt %s: thread %u info %u %s %u\n",
                             rank_, q35_trace_evt_name(e.id), t, tag, is_stop ? "stop" : "start", e.cycles);
            }
        }
    }
}

htp_driver_group::~htp_driver_group() {
    close();
}

bool htp_driver_group::open(std::string & err) {
    if (n_npu_ > 0u) {
        return true;
    }
    std::vector<cdsp_domain_desc> doms;
    const uint32_t chosen = htp_driver_session::select_n_npu(doms, err);
    if (chosen == 0u || doms.size() < chosen) {
        return false;
    }
    for (uint32_t r = 0; r < chosen; ++r) {
        if (!sessions_[r].open(doms[r], chosen, r, err)) {
            for (uint32_t j = 0; j < r; ++j) {
                sessions_[j].close();
            }
            return false;
        }
    }
    n_npu_ = chosen;
    return true;
}

bool htp_driver_group::start(const q35_session_cfg * cfgs, std::string & err) {
    if (n_npu_ == 0u) {
        err = "HTP driver group is not open";
        return false;
    }
    for (uint32_t r = 0; r < n_npu_; ++r) {
        if (!sessions_[r].start(cfgs[r], err)) {
            return false;
        }
    }
    return true;
}

void htp_driver_group::stop() {
    for (uint32_t r = 0; r < n_npu_; ++r) {
        sessions_[r].stop();
    }
}

void htp_driver_group::close() {
    for (uint32_t r = 0; r < n_npu_; ++r) {
        sessions_[r].close();
    }
    n_npu_ = 0u;
}

bool htp_driver_group::submit_and_wait_all(
        const q35_step_req & req,
        const uint8_t *      io_base,
        q35_step_rsp *       rsps,
        std::string &        err) {
    if (n_npu_ == 0u) {
        err = "HTP driver group is not open";
        return false;
    }
    uint32_t enqueued = 0u;
    bool ok = true;
    for (uint32_t r = 0; r < n_npu_; ++r) {
        if (!sessions_[r].enqueue(req, err)) {
            ok = false;
            break;
        }
        ++enqueued;
    }
    if (!ok) {
        // Partial enqueue on multi-NPU would deadlock peer barriers if we waited
        return false;
    }
    for (uint32_t r = 0; r < enqueued; ++r) {
        std::string r_err;
        if (!sessions_[r].wait_response(req, io_base, rsps[r], r_err)) {
            if (ok) {
                err = r_err;
                ok  = false;
            }
        }
    }
    return ok;
}

} // namespace q35_hex
