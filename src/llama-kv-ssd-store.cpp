// 4 KiB-aligned NVMe backing store (Win11 IoRing + IOCP fallback / POSIX O_DIRECT / macOS F_NOCACHE).
#include "llama-kv-ssd-store.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    if defined(__has_include)
#        if __has_include(<ioringapi.h>)
#            include <ioringapi.h>
#            define LLAMA_KV_SSD_HAS_IORING 1
#        endif
#    endif
#else
#    include <cerrno>
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace {

constexpr uint64_t kAlign = 4096;
std::atomic<uint64_t> g_file_seq{1};

bool is_aligned_ptr(const void * p) {
    return (reinterpret_cast<uintptr_t>(p) & (kAlign - 1)) == 0;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) {
        return {};
    }
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), w.data(), n);
    return w;
}

std::string wide_to_utf8(const std::wstring & w) {
    if (w.empty()) {
        return {};
    }
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) {
        return {};
    }
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

// Dynamically resolved Win11 IoRing API from kernelbase.dll so binaries still load on older Windows
// and do not require linking OneCore.lib.
#ifdef LLAMA_KV_SSD_HAS_IORING
struct ioring_api {
    using fn_create           = HRESULT(WINAPI *)(IORING_VERSION, IORING_CREATE_FLAGS, UINT32, UINT32, HIORING *);
    using fn_close            = HRESULT(WINAPI *)(HIORING);
    using fn_build_read       = HRESULT(WINAPI *)(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF, UINT32, UINT64, UINT_PTR, IORING_SQE_FLAGS);
    using fn_register_files   = HRESULT(WINAPI *)(HIORING, UINT32, HANDLE const *, UINT_PTR);
    using fn_register_buffers = HRESULT(WINAPI *)(HIORING, UINT32, IORING_BUFFER_INFO const *, UINT_PTR);
    using fn_submit           = HRESULT(WINAPI *)(HIORING, UINT32, UINT32, UINT32 *);
    using fn_pop              = HRESULT(WINAPI *)(HIORING, IORING_CQE *);

    fn_create           create           = nullptr;
    fn_close            close            = nullptr;
    fn_build_read       build_read       = nullptr;
    fn_register_files   register_files   = nullptr;
    fn_register_buffers register_buffers = nullptr;
    fn_submit           submit           = nullptr;
    fn_pop              pop              = nullptr;
    bool                loaded           = false;

    static const ioring_api & get() {
        static ioring_api api = []() {
            ioring_api a;
            HMODULE mod = GetModuleHandleW(L"kernelbase.dll");
            if (mod) {
                a.create           = reinterpret_cast<fn_create>(GetProcAddress(mod, "CreateIoRing"));
                a.close            = reinterpret_cast<fn_close>(GetProcAddress(mod, "CloseIoRing"));
                a.build_read       = reinterpret_cast<fn_build_read>(GetProcAddress(mod, "BuildIoRingReadFile"));
                a.register_files   = reinterpret_cast<fn_register_files>(GetProcAddress(mod, "BuildIoRingRegisterFileHandles"));
                a.register_buffers = reinterpret_cast<fn_register_buffers>(GetProcAddress(mod, "BuildIoRingRegisterBuffers"));
                a.submit           = reinterpret_cast<fn_submit>(GetProcAddress(mod, "SubmitIoRing"));
                a.pop              = reinterpret_cast<fn_pop>(GetProcAddress(mod, "PopIoRingCompletion"));
                a.loaded           = a.create && a.close && a.build_read && a.submit && a.pop;
            }
            return a;
        }();
        return api;
    }
};
#endif // LLAMA_KV_SSD_HAS_IORING
#endif // _WIN32

} // namespace

struct llama_kv_ssd_store::impl {
#ifdef _WIN32
    HANDLE                        h_rw             = INVALID_HANDLE_VALUE;
    HANDLE                        h_iocp           = nullptr;
#    ifdef LLAMA_KV_SSD_HAS_IORING
    HIORING                       ring             = nullptr;
    UINT32                        ring_depth       = 512;
    bool                          file_registered  = false;
    uint8_t *                     reg_buf_base     = nullptr;
    size_t                        reg_buf_bytes    = 0;
    size_t                        inflight_count   = 0;
#    endif
    bool                          sync_fallback_ok = true;
    std::vector<OVERLAPPED>       ovs;
    std::vector<OVERLAPPED_ENTRY> entries;
#else
    int  fd               = -1;
    bool sync_fallback_ok = true;
#endif
};

llama_kv_ssd_store::~llama_kv_ssd_store() {
    close();
}

bool llama_kv_ssd_store::is_open() const {
#ifdef _WIN32
    return impl_ != nullptr && impl_->h_rw != INVALID_HANDLE_VALUE;
#else
    return impl_ != nullptr && impl_->fd >= 0;
#endif
}

bool llama_kv_ssd_store::using_ioring() const {
#ifdef LLAMA_KV_SSD_HAS_IORING
    return impl_ != nullptr && impl_->ring != nullptr;
#else
    return false;
#endif
}

bool llama_kv_ssd_store::ioring_registered() const {
#ifdef LLAMA_KV_SSD_HAS_IORING
    return impl_ != nullptr && impl_->ring != nullptr && impl_->file_registered && impl_->reg_buf_base != nullptr;
#else
    return false;
#endif
}

bool llama_kv_ssd_store::register_read_buffer(void * base_aligned, size_t bytes) {
    if (!is_open()) {
        return false;
    }
#ifdef LLAMA_KV_SSD_HAS_IORING
    if (impl_->ring == nullptr) {
        return true;
    }
    const ioring_api & api = ioring_api::get();
    if (!api.register_buffers) {
        return false;
    }

    if (base_aligned == nullptr || bytes == 0) {
        if (impl_->reg_buf_base == nullptr) {
            return true;
        }
        impl_->reg_buf_base  = nullptr;
        impl_->reg_buf_bytes = 0;
        if (SUCCEEDED(api.register_buffers(impl_->ring, 0, nullptr, 0))) {
            UINT32 submitted = 0;
            if (SUCCEEDED(api.submit(impl_->ring, 1, INFINITE, &submitted))) {
                IORING_CQE cqe{};
                api.pop(impl_->ring, &cqe);
            }
        }
        return true;
    }

    if (!is_aligned_ptr(base_aligned) || bytes > UINT32_MAX) {
        return false;
    }

    IORING_BUFFER_INFO info{};
    info.Address = base_aligned;
    info.Length  = static_cast<UINT32>(bytes);
    if (FAILED(api.register_buffers(impl_->ring, 1, &info, 0))) {
        impl_->reg_buf_base  = nullptr;
        impl_->reg_buf_bytes = 0;
        return false;
    }
    UINT32 submitted = 0;
    if (FAILED(api.submit(impl_->ring, 1, INFINITE, &submitted))) {
        impl_->reg_buf_base  = nullptr;
        impl_->reg_buf_bytes = 0;
        return false;
    }
    IORING_CQE cqe{};
    if (FAILED(api.pop(impl_->ring, &cqe)) || FAILED(cqe.ResultCode)) {
        impl_->reg_buf_base  = nullptr;
        impl_->reg_buf_bytes = 0;
        return false;
    }
    impl_->reg_buf_base  = static_cast<uint8_t *>(base_aligned);
    impl_->reg_buf_bytes = bytes;
    return true;
#else
    (void) base_aligned;
    (void) bytes;
    return true;
#endif
}

bool llama_kv_ssd_store::open(const std::string & dir, uint64_t block_bytes, uint64_t max_blocks, std::string * err) {
    close();
    if (block_bytes == 0 || (block_bytes % kAlign) != 0 || max_blocks == 0) {
        if (err) {
            *err = "llama_kv_ssd_store: block_bytes must be a non-zero multiple of 4096 and max_blocks > 0";
        }
        return false;
    }

    auto * im = new impl();
#ifdef _WIN32
    std::wstring wdir;
    if (dir.empty()) {
        wchar_t tmp[MAX_PATH + 1]{};
        const DWORD n = GetTempPathW(MAX_PATH, tmp);
        if (n == 0 || n > MAX_PATH) {
            if (err) {
                *err = "llama_kv_ssd_store: GetTempPathW failed";
            }
            delete im;
            return false;
        }
        wdir.assign(tmp, n);
    } else {
        wdir = utf8_to_wide(dir);
        if (!wdir.empty() && wdir.back() != L'\\' && wdir.back() != L'/') {
            wdir.push_back(L'\\');
        }
    }

    const uint64_t seq = g_file_seq.fetch_add(1, std::memory_order_relaxed);
    wchar_t name[128];
    swprintf(name, 128, L"llama_kv_%lu_%llu.tmp", (unsigned long) GetCurrentProcessId(), (unsigned long long) seq);
    const std::wstring full = wdir + name;

    const DWORD flags = FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED |
                        FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_DELETE_ON_CLOSE;
    im->h_rw = CreateFileW(full.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, CREATE_ALWAYS, flags, nullptr);
    if (im->h_rw == INVALID_HANDLE_VALUE) {
        if (err) {
            *err = "llama_kv_ssd_store: CreateFileW failed (error " + std::to_string(GetLastError()) + ")";
        }
        delete im;
        return false;
    }

#ifdef LLAMA_KV_SSD_HAS_IORING
    const ioring_api & api = ioring_api::get();
    if (api.loaded) {
        IORING_CREATE_FLAGS cf{};
        cf.Required = IORING_CREATE_REQUIRED_FLAGS_NONE;
        cf.Advisory = IORING_CREATE_ADVISORY_FLAGS_NONE;
        HRESULT hr = api.create(IORING_VERSION_3, cf, im->ring_depth, im->ring_depth, &im->ring);
        if (FAILED(hr)) {
            hr = api.create(IORING_VERSION_2, cf, im->ring_depth, im->ring_depth, &im->ring);
        }
        if (FAILED(hr)) {
            im->ring = nullptr;
        }

        if (im->ring != nullptr && api.register_files != nullptr) {
            HANDLE handles[1] = { im->h_rw };
            if (SUCCEEDED(api.register_files(im->ring, 1, handles, 0))) {
                UINT32     submitted = 0;
                IORING_CQE cqe{};
                if (SUCCEEDED(api.submit(im->ring, 1, INFINITE, &submitted)) &&
                    SUCCEEDED(api.pop(im->ring, &cqe)) && SUCCEEDED(cqe.ResultCode)) {
                    im->file_registered = true;
                }
            }
        }
    }

    if (im->ring == nullptr)
#endif
    {
        im->h_iocp = CreateIoCompletionPort(im->h_rw, nullptr, 1, 1);
        if (!im->h_iocp) {
            if (err) {
                *err = "llama_kv_ssd_store: CreateIoCompletionPort failed";
            }
            CloseHandle(im->h_rw);
            delete im;
            return false;
        }
    }

    path_ = wide_to_utf8(full);
#else
    std::string base = dir;
    if (base.empty()) {
        const char * env_tmp = std::getenv("TMPDIR");
        base = (env_tmp != nullptr && env_tmp[0] != '\0') ? env_tmp : "/var/tmp";
    }
    if (!base.empty() && base.back() != '/') {
        base.push_back('/');
    }
    const uint64_t seq = g_file_seq.fetch_add(1, std::memory_order_relaxed);
    path_ = base + "llama_kv_" + std::to_string((unsigned long) getpid()) + "_" +
            std::to_string((unsigned long long) seq) + ".tmp";
    int oflags = O_RDWR | O_CREAT | O_TRUNC;
#    ifdef O_DIRECT
    im->fd = ::open(path_.c_str(), oflags | O_DIRECT, 0600);
    if (im->fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
        im->fd = ::open(path_.c_str(), oflags, 0600);
    }
#    else
    im->fd = ::open(path_.c_str(), oflags, 0600);
#    endif
    if (im->fd < 0) {
        if (err) {
            *err = "llama_kv_ssd_store: open failed (errno " + std::to_string(errno) + ")";
        }
        delete im;
        return false;
    }
#    ifdef F_NOCACHE
    (void) ::fcntl(im->fd, F_NOCACHE, 1);
#    endif
    ::unlink(path_.c_str()); // auto-delete on close or crash
#endif

    impl_        = im;
    block_bytes_ = block_bytes;
    max_blocks_  = max_blocks;
    return true;
}

void llama_kv_ssd_store::close() {
    if (!impl_) {
        return;
    }
#ifdef _WIN32
#    ifdef LLAMA_KV_SSD_HAS_IORING
    if (impl_->ring) {
        ioring_api::get().close(impl_->ring);
        impl_->ring = nullptr;
    }
#    endif
    if (impl_->h_iocp) {
        CloseHandle(impl_->h_iocp);
        impl_->h_iocp = nullptr;
    }
    if (impl_->h_rw != INVALID_HANDLE_VALUE) {
        CloseHandle(impl_->h_rw);
        impl_->h_rw = INVALID_HANDLE_VALUE;
    }
#else
    if (impl_->fd >= 0) {
        ::close(impl_->fd);
        impl_->fd = -1;
    }
#endif
    delete impl_;
    impl_        = nullptr;
    block_bytes_ = 0;
    max_blocks_  = 0;
    path_.clear();
}

bool llama_kv_ssd_store::write_blocks(uint64_t first_block, const void * src_aligned, uint64_t n_blocks) {
    if (!is_open() || n_blocks == 0) {
        return n_blocks == 0 && is_open();
    }
    if (first_block + n_blocks > max_blocks_ || !is_aligned_ptr(src_aligned)) {
        return false;
    }

    const uint64_t total_bytes = n_blocks * block_bytes_;
    const uint64_t base_off    = first_block * block_bytes_;
    const uint8_t * ptr        = static_cast<const uint8_t *>(src_aligned);

#ifdef _WIN32
    constexpr uint64_t kMaxChunk = 16ULL * 1024ULL * 1024ULL;
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) {
        return false;
    }

    uint64_t done = 0;
    while (done < total_bytes) {
        const DWORD    chunk = static_cast<DWORD>(std::min<uint64_t>(kMaxChunk, total_bytes - done));
        const uint64_t off   = base_off + done;
        OVERLAPPED     ov{};
        ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        ov.hEvent     = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | 1ULL);
        ResetEvent(ev);

        DWORD written = 0;
        BOOL  ok      = WriteFile(impl_->h_rw, ptr + done, chunk, &written, &ov);
        if (!ok) {
            const DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                CloseHandle(ev);
                return false;
            }
            if (!GetOverlappedResult(impl_->h_rw, &ov, &written, TRUE)) {
                CloseHandle(ev);
                return false;
            }
        }
        if (written != chunk) {
            CloseHandle(ev);
            return false;
        }
        done += chunk;
    }
    CloseHandle(ev);
    return true;
#else
    uint64_t done = 0;
    while (done < total_bytes) {
        const ssize_t w = ::pwrite(impl_->fd, ptr + done, (size_t) (total_bytes - done), (off_t) (base_off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        done += (uint64_t) w;
    }
    return true;
#endif
}

bool llama_kv_ssd_store::read_blocks_batch(const read_req * reqs, size_t count) {
    if (!is_open()) {
        return false;
    }
    if (count == 0) {
        return true;
    }

    for (size_t i = 0; i < count; ++i) {
        if (reqs[i].n_blocks == 0 || reqs[i].block_id + reqs[i].n_blocks > max_blocks_ ||
            !is_aligned_ptr(reqs[i].dst_aligned)) {
            return false;
        }
    }

#ifdef _WIN32
#    ifdef LLAMA_KV_SSD_HAS_IORING
    if (impl_->ring != nullptr) {
        const ioring_api &      api      = ioring_api::get();
        const IORING_HANDLE_REF file_ref = impl_->file_registered
            ? IoRingHandleRefFromIndex(0)
            : IoRingHandleRefFromHandle(impl_->h_rw);
        size_t pos = 0;
        while (pos < count) {
            const size_t chunk = std::min<size_t>(count - pos, impl_->ring_depth);
            for (size_t i = 0; i < chunk; ++i) {
                const read_req & r         = reqs[pos + i];
                const uint64_t   off       = r.block_id * block_bytes_;
                const uint32_t   len       = static_cast<uint32_t>(r.n_blocks * block_bytes_);
                const auto *     dst_bytes = static_cast<const uint8_t *>(r.dst_aligned);
                const bool       in_reg    = impl_->reg_buf_base != nullptr &&
                                             dst_bytes >= impl_->reg_buf_base &&
                                             static_cast<size_t>(dst_bytes - impl_->reg_buf_base) + len <= impl_->reg_buf_bytes;
                const IORING_BUFFER_REF buf_ref = in_reg
                    ? IoRingBufferRefFromIndexAndOffset(0, static_cast<UINT32>(dst_bytes - impl_->reg_buf_base))
                    : IoRingBufferRefFromPointer(r.dst_aligned);
                if (FAILED(api.build_read(impl_->ring, file_ref, buf_ref, len, off, pos + i, IOSQE_FLAGS_NONE))) {
                    return false;
                }
            }
            UINT32 submitted = 0;
            if (FAILED(api.submit(impl_->ring, static_cast<UINT32>(chunk), INFINITE, &submitted))) {
                return false;
            }
            for (size_t i = 0; i < chunk; ++i) {
                IORING_CQE cqe{};
                if (FAILED(api.pop(impl_->ring, &cqe)) || FAILED(cqe.ResultCode)) {
                    return false;
                }
            }
            pos += chunk;
        }
        return true;
    }
#    endif

    if (impl_->ovs.size() < count) {
        impl_->ovs.resize(count);
    }
    if (impl_->entries.size() < count) {
        impl_->entries.resize(count);
    }

    for (size_t i = 0; i < count; ++i) {
        const read_req & r   = reqs[i];
        const uint64_t   off = r.block_id * block_bytes_;
        const DWORD      len = static_cast<DWORD>(r.n_blocks * block_bytes_);
        OVERLAPPED &     ov  = impl_->ovs[i];
        ZeroMemory(&ov, sizeof(OVERLAPPED));
        ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        const BOOL ok = ReadFile(impl_->h_rw, r.dst_aligned, len, nullptr, &ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            return false;
        }
    }

    size_t done = 0;
    while (done < count) {
        ULONG removed = 0;
        if (!GetQueuedCompletionStatusEx(impl_->h_iocp, impl_->entries.data(),
                                         static_cast<ULONG>(count - done), &removed, INFINITE, FALSE)) {
            return false;
        }
        for (ULONG i = 0; i < removed; ++i) {
            if (impl_->entries[i].Internal != 0 && static_cast<LONG>(impl_->entries[i].Internal) < 0) {
                return false;
            }
        }
        done += removed;
    }
    return true;
#else
    for (size_t i = 0; i < count; ++i) {
        const read_req & r     = reqs[i];
        const uint64_t   total = r.n_blocks * block_bytes_;
        const uint64_t   off   = r.block_id * block_bytes_;
        uint8_t *        dst   = static_cast<uint8_t *>(r.dst_aligned);
        uint64_t         done  = 0;
        while (done < total) {
            const ssize_t n = ::pread(impl_->fd, dst + done, (size_t) (total - done), (off_t) (off + done));
            if (n <= 0) {
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                return false;
            }
            done += (uint64_t) n;
        }
    }
    return true;
#endif
}

bool llama_kv_ssd_store::submit_read_batch(const read_req * reqs, size_t count) {
    if (!is_open()) {
        return false;
    }
    if (count == 0) {
#ifdef LLAMA_KV_SSD_HAS_IORING
        impl_->inflight_count = 0;
#endif
        impl_->sync_fallback_ok = true;
        return true;
    }

    for (size_t i = 0; i < count; ++i) {
        if (reqs[i].n_blocks == 0 || reqs[i].block_id + reqs[i].n_blocks > max_blocks_ ||
            !is_aligned_ptr(reqs[i].dst_aligned)) {
#ifdef LLAMA_KV_SSD_HAS_IORING
            impl_->inflight_count = 0;
#endif
            impl_->sync_fallback_ok = false;
            return false;
        }
    }

#ifdef LLAMA_KV_SSD_HAS_IORING
    if (impl_->ring != nullptr && count <= impl_->ring_depth) {
        const ioring_api &      api      = ioring_api::get();
        const IORING_HANDLE_REF file_ref = impl_->file_registered
            ? IoRingHandleRefFromIndex(0)
            : IoRingHandleRefFromHandle(impl_->h_rw);
        for (size_t i = 0; i < count; ++i) {
            const read_req & r         = reqs[i];
            const uint64_t   off       = r.block_id * block_bytes_;
            const uint32_t   len       = static_cast<uint32_t>(r.n_blocks * block_bytes_);
            const auto *     dst_bytes = static_cast<const uint8_t *>(r.dst_aligned);
            const bool       in_reg    = impl_->reg_buf_base != nullptr &&
                                         dst_bytes >= impl_->reg_buf_base &&
                                         static_cast<size_t>(dst_bytes - impl_->reg_buf_base) + len <= impl_->reg_buf_bytes;
            const IORING_BUFFER_REF buf_ref = in_reg
                ? IoRingBufferRefFromIndexAndOffset(0, static_cast<UINT32>(dst_bytes - impl_->reg_buf_base))
                : IoRingBufferRefFromPointer(r.dst_aligned);
            if (FAILED(api.build_read(impl_->ring, file_ref, buf_ref, len, off, i, IOSQE_FLAGS_NONE))) {
                impl_->inflight_count   = 0;
                impl_->sync_fallback_ok = false;
                return false;
            }
        }
        UINT32 submitted = 0;
        if (FAILED(api.submit(impl_->ring, /*waitOperations=*/0, 0, &submitted))) {
            impl_->inflight_count   = 0;
            impl_->sync_fallback_ok = false;
            return false;
        }
        impl_->inflight_count   = count;
        impl_->sync_fallback_ok = true;
        return true;
    }
    impl_->inflight_count = 0;
#endif
    impl_->sync_fallback_ok = read_blocks_batch(reqs, count);
    return impl_->sync_fallback_ok;
}

bool llama_kv_ssd_store::wait_read_batch() {
    if (!is_open()) {
        return false;
    }
#ifdef LLAMA_KV_SSD_HAS_IORING
    if (impl_->ring != nullptr && impl_->inflight_count > 0) {
        const ioring_api & api = ioring_api::get();
        const size_t       n   = impl_->inflight_count;
        impl_->inflight_count  = 0;
        UINT32 submitted       = 0;
        if (FAILED(api.submit(impl_->ring, static_cast<UINT32>(n), INFINITE, &submitted))) {
            return false;
        }
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            IORING_CQE cqe{};
            if (FAILED(api.pop(impl_->ring, &cqe)) || FAILED(cqe.ResultCode)) {
                ok = false;
            }
        }
        return ok;
    }
#endif
    return impl_->sync_fallback_ok;
}
