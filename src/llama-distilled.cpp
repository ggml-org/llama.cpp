#include "llama-distilled.h"

#include "llama-adapter.h"
#include "llama-batch.h"
#include "llama-context.h"
#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-model-loader.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <string>
#include <vector>

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <process.h>
#    include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#    include <dlfcn.h>
#    include <unistd.h>
#endif

#if defined(__APPLE__)
#    include <mach-o/dyld.h>
#endif

namespace fs = std::filesystem;

llama_distilled_model_state::~llama_distilled_model_state() {
    if (iface && handle && iface->model_free) {
        iface->model_free(handle);
        handle = nullptr;
    }
}

std::string llama_distilled_read_layout(const gguf_context * gguf_ctx) {
    if (!gguf_ctx) {
        return {};
    }
    const int64_t kid = gguf_find_key(gguf_ctx, "distilled.layout");
    if (kid < 0 || gguf_get_kv_type(gguf_ctx, kid) != GGUF_TYPE_STRING) {
        return {};
    }
    const char * layout = gguf_get_val_str(gguf_ctx, kid);
    if (!layout || layout[0] == '\0') {
        return {};
    }
    for (const unsigned char * p = (const unsigned char *) layout; *p; ++p) {
        if (*p == ';' || *p == '=' || *p == '|' || *p <= 0x20 || *p == 0x7f) {
            LLAMA_LOG_WARN("%s: ignoring invalid distilled.layout value\n", __func__);
            return {};
        }
    }
    return std::string(layout);
}

uint64_t llama_distilled_fnv1a(const char * str) {
    uint64_t h = 14695981039346656037ull;
    if (!str) {
        return h;
    }
    for (const unsigned char * p = (const unsigned char *) str; *p; ++p) {
        h ^= (uint64_t) *p;
        h *= 1099511628211ull;
    }
    return h;
}

namespace {

#if defined(_WIN32)
using distilled_dl_handle = HMODULE;

distilled_dl_handle distilled_dl_open(const fs::path & path) {
    DWORD old_mode = 0;
    SetThreadErrorMode(SEM_FAILCRITICALERRORS, &old_mode);
    HMODULE h = LoadLibraryW(path.wstring().c_str());
    SetThreadErrorMode(old_mode, nullptr);
    return h;
}

void distilled_dl_close(distilled_dl_handle h) {
    if (h) {
        FreeLibrary(h);
    }
}

void * distilled_dl_sym(distilled_dl_handle h, const char * name) {
    return (void *) GetProcAddress(h, name);
}

std::string distilled_dl_err() {
    return "LoadLibraryW failed";
}
#elif defined(__EMSCRIPTEN__)
using distilled_dl_handle = void *;

distilled_dl_handle distilled_dl_open(const fs::path &) { return nullptr; }
void distilled_dl_close(distilled_dl_handle) {}
void * distilled_dl_sym(distilled_dl_handle, const char *) { return nullptr; }
std::string distilled_dl_err() { return "dynamic plugins unsupported on Emscripten"; }
#else
using distilled_dl_handle = void *;

distilled_dl_handle distilled_dl_open(const fs::path & path) {
    return dlopen(path.string().c_str(), RTLD_NOW | RTLD_LOCAL);
}

void distilled_dl_close(distilled_dl_handle h) {
    if (h) {
        dlclose(h);
    }
}

void * distilled_dl_sym(distilled_dl_handle h, const char * name) {
    return dlsym(h, name);
}

std::string distilled_dl_err() {
    const char * e = dlerror();
    return e ? e : "";
}
#endif

fs::path path_from_utf8(const std::string & s) {
    return fs::u8path(s);
}

unsigned long get_current_pid() {
#if defined(_WIN32)
    return (unsigned long) _getpid();
#elif defined(__EMSCRIPTEN__)
    return 0;
#else
    return (unsigned long) getpid();
#endif
}

struct plugin_module {
    fs::path                                   path;
    distilled_dl_handle                        handle = nullptr;
    std::vector<const llama_distilled_iface *> variants;
};

struct plugin_registry {
    std::mutex                 mtx;
    std::set<std::string>      scanned_targets;
    std::vector<plugin_module> modules;
};

plugin_registry & get_registry() {
    static plugin_registry reg;
    return reg;
}

bool is_plugin_filename(const fs::path & path) {
    const std::string fname = path.filename().string();
    const std::string ext   = path.extension().string();
#if defined(_WIN32)
    const bool ok_prefix = fname.rfind("llama-distilled-", 0) == 0 || fname.rfind("libllama-distilled-", 0) == 0;
    const bool ok_ext    = ext == ".dll";
#elif defined(__APPLE__)
    const bool ok_prefix = fname.rfind("libllama-distilled-", 0) == 0;
    const bool ok_ext    = ext == ".dylib" || ext == ".so";
#else
    const bool ok_prefix = fname.rfind("libllama-distilled-", 0) == 0;
    const bool ok_ext    = ext == ".so";
#endif
    return ok_prefix && ok_ext;
}

fs::path get_self_library_dir() {
#if defined(_WIN32)
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR) &llama_distilled_fnv1a, &hm)) {
        std::vector<wchar_t> buf(MAX_PATH);
        DWORD len = GetModuleFileNameW(hm, buf.data(), (DWORD) buf.size());
        if (len > 0 && len < buf.size()) {
            return fs::path(std::wstring(buf.data(), len)).parent_path();
        }
    }
    return {};
#elif defined(__EMSCRIPTEN__)
    return {};
#else
    Dl_info info = {};
    if (dladdr((const void *) &llama_distilled_fnv1a, &info) != 0 && info.dli_fname) {
        std::error_code ec;
        fs::path p = fs::weakly_canonical(path_from_utf8(info.dli_fname), ec);
        return ec ? path_from_utf8(info.dli_fname).parent_path() : p.parent_path();
    }
    return {};
#endif
}

fs::path get_executable_dir() {
#if defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> buf(size + 1, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) == 0) {
        std::error_code ec;
        fs::path p = fs::weakly_canonical(path_from_utf8(buf.data()), ec);
        return ec ? path_from_utf8(buf.data()).parent_path() : p.parent_path();
    }
    return {};
#elif defined(__linux__) || defined(__ANDROID__)
    std::vector<char> buf(4096, '\0');
    ssize_t len = readlink("/proc/self/exe", buf.data(), buf.size() - 1);
    if (len > 0) {
        buf[len] = '\0';
        return path_from_utf8(buf.data()).parent_path();
    }
    return {};
#elif defined(_WIN32)
    std::vector<wchar_t> buf(MAX_PATH);
    DWORD len = GetModuleFileNameW(nullptr, buf.data(), (DWORD) buf.size());
    if (len > 0 && len < buf.size()) {
        return fs::path(std::wstring(buf.data(), len)).parent_path();
    }
    return {};
#else
    return {};
#endif
}

bool validate_iface(const llama_distilled_iface * iface, const fs::path & path) {
    if (!iface) {
        return false;
    }
    if (iface->abi_version != LLAMA_DISTILLED_ABI_VERSION) {
        LLAMA_LOG_WARN("%s: skipping %s: ABI version %u != %u\n",
                __func__, path.string().c_str(), iface->abi_version, LLAMA_DISTILLED_ABI_VERSION);
        return false;
    }
    const size_t min_size = offsetof(llama_distilled_iface, state_seq_set_data) + sizeof(iface->state_seq_set_data);
    if (iface->struct_size < min_size) {
        LLAMA_LOG_WARN("%s: skipping %s: struct_size %zu < %zu\n",
                __func__, path.string().c_str(), iface->struct_size, min_size);
        return false;
    }
    if (!iface->name || !iface->spec || !iface->model_load || !iface->model_free ||
        !iface->context_init || !iface->context_free || !iface->decode) {
        LLAMA_LOG_WARN("%s: skipping %s: incomplete llama_distilled_iface table\n",
                __func__, path.string().c_str());
        return false;
    }
    return true;
}

void try_load_plugin_file(plugin_registry & reg, const fs::path & file_path) {
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(file_path, ec);
    const std::string key = (ec ? file_path : canon).string();
    if (!reg.scanned_targets.insert(key).second) {
        return;
    }

    distilled_dl_handle h = distilled_dl_open(file_path);
    if (!h) {
        LLAMA_LOG_WARN("%s: failed to load %s: %s\n", __func__, file_path.string().c_str(), distilled_dl_err().c_str());
        return;
    }

    plugin_module mod;
    mod.path   = file_path;
    mod.handle = h;

    auto get_var = (llama_distilled_get_variant_fn) distilled_dl_sym(h, "llama_distilled_get_variant");
    if (get_var) {
        constexpr size_t k_max_variants = 1024;
        for (size_t idx = 0; idx < k_max_variants; ++idx) {
            const llama_distilled_iface * iface = get_var(idx);
            if (!iface) {
                break;
            }
            if (validate_iface(iface, file_path)) {
                mod.variants.push_back(iface);
            }
        }
    } else {
        auto init_fn = (llama_distilled_init_fn) distilled_dl_sym(h, "llama_distilled_init");
        if (!init_fn) {
            LLAMA_LOG_WARN("%s: %s does not export llama_distilled_init\n", __func__, file_path.string().c_str());
            distilled_dl_close(h);
            return;
        }
        const llama_distilled_iface * iface = init_fn();
        if (validate_iface(iface, file_path)) {
            mod.variants.push_back(iface);
        }
    }

    if (!mod.variants.empty()) {
        LLAMA_LOG_INFO("%s: loaded distilled plugin %s (%zu variant%s)\n",
                __func__, file_path.filename().string().c_str(), mod.variants.size(),
                mod.variants.size() == 1 ? "" : "s");
        reg.modules.push_back(std::move(mod));
    } else {
        distilled_dl_close(h);
    }
}

void scan_plugins_locked(plugin_registry & reg) {
    std::vector<fs::path> entries;
    const char * env_path = std::getenv("LLAMA_DISTILLED_PATH");
    if (env_path && env_path[0] != '\0') {
#if defined(_WIN32)
        const char sep = ';';
#else
        const char sep = ':';
#endif
        std::string s(env_path);
        size_t start = 0;
        while (start <= s.size()) {
            size_t pos = s.find(sep, start);
            std::string part = pos == std::string::npos ? s.substr(start) : s.substr(start, pos - start);
            if (!part.empty()) {
                entries.push_back(path_from_utf8(part));
            }
            if (pos == std::string::npos) {
                break;
            }
            start = pos + 1;
        }
    } else {
        fs::path lib_dir = get_self_library_dir();
        if (!lib_dir.empty()) {
            entries.push_back(lib_dir);
        }
        fs::path exe_dir = get_executable_dir();
        if (!exe_dir.empty()) {
            entries.push_back(exe_dir);
        }
    }

    for (const auto & entry : entries) {
        std::error_code ec;
        if (fs::is_regular_file(entry, ec)) {
            try_load_plugin_file(reg, entry);
            continue;
        }
        if (!fs::is_directory(entry, ec)) {
            continue;
        }
        std::vector<fs::path> files;
        for (fs::directory_iterator it(entry, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code fec;
            if (it->is_regular_file(fec) && is_plugin_filename(it->path())) {
                files.push_back(it->path());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto & f : files) {
            try_load_plugin_file(reg, f);
        }
    }
}

enum class distilled_filter_mode {
    DISABLED,
    AUTO,
    REGEX,
};

distilled_filter_mode parse_env_filter(std::string & out_pattern) {
    const char * env = std::getenv("LLAMA_DISTILLED");
    if (!env || env[0] == '\0') {
        return distilled_filter_mode::AUTO;
    }
    std::string v(env);
    if (v == "0" || v == "off" || v == "OFF" || v == "false" || v == "FALSE") {
        return distilled_filter_mode::DISABLED;
    }
    if (v == "1" || v == "on" || v == "ON" || v == "true" || v == "TRUE" || v == "auto" || v == "AUTO") {
        return distilled_filter_mode::AUTO;
    }
    out_pattern = std::move(v);
    return distilled_filter_mode::REGEX;
}

std::string trim_str(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return s.substr(b, e - b);
}

std::vector<std::string> split_char(const std::string & s, char delim) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        size_t p = s.find(delim, start);
        std::string item = trim_str(p == std::string::npos ? s.substr(start) : s.substr(start, p - start));
        if (!item.empty()) {
            out.push_back(std::move(item));
        }
        if (p == std::string::npos) {
            break;
        }
        start = p + 1;
    }
    return out;
}

bool parse_double_strict(const std::string & s, double & out) {
    if (s.empty()) {
        return false;
    }
    char * end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return end && *end == '\0' && std::isfinite(out);
}

bool subtokens_equal(const std::string & a, const std::string & b) {
    if (a == b) {
        return true;
    }
    double da = 0.0;
    double db = 0.0;
    if (parse_double_strict(a, da) && parse_double_strict(b, db)) {
        const double scale = std::max({ 1.0, std::abs(da), std::abs(db) });
        return std::abs(da - db) <= 1e-6 * scale;
    }
    return false;
}

bool tokens_equal(const std::string & a, const std::string & b) {
    if (subtokens_equal(a, b)) {
        return true;
    }
    if (a.find(':') != std::string::npos && b.find(':') != std::string::npos) {
        const auto pa = split_char(a, ':');
        const auto pb = split_char(b, ':');
        if (pa.size() != pb.size()) {
            return false;
        }
        for (size_t i = 0; i < pa.size(); ++i) {
            if (!subtokens_equal(pa[i], pb[i])) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool is_plugin_meta_key(const std::string & k) {
    return k == "id" || k == "dev" || k == "ver";
}

bool is_exec_key(const std::string & k) {
    return k == "ct" || k == "causal" || k == "kv" || k == "ctx" || k == "seq" ||
           k == "rope" || k == "embd" || k == "einp" || k == "mnd" || k == "nextn" ||
           k == "linp" || k == "lora" || k == "cvec" || k == "smpl" || k == "rss" || k == "trn";
}

std::vector<plugin_module> snapshot_plugins() {
    auto & reg = get_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    scan_plugins_locked(reg);
    return reg.modules;
}

bool compile_env_filter(distilled_filter_mode & mode, std::regex & rx) {
    std::string rx_pattern;
    mode = parse_env_filter(rx_pattern);
    if (mode == distilled_filter_mode::DISABLED) {
        return false;
    }
    if (mode == distilled_filter_mode::REGEX) {
        try {
            rx = std::regex(rx_pattern);
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: invalid LLAMA_DISTILLED regex '%s': %s\n", __func__, rx_pattern.c_str(), e.what());
            return false;
        }
    }
    return true;
}

uint32_t find_first_attn_layer(const llama_hparams & hp) {
    if (hp.n_layer_all == 0 || hp.n_layer_nextn >= hp.n_layer_all) {
        return 0;
    }
    const uint32_t n_layer = hp.n_layer();
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!hp.is_recr(il)) {
            return il;
        }
    }
    return n_layer;
}

bool is_mtp_or_extra_tensor(const char * tname, uint32_t n_layer_trunk) {
    if (std::strncmp(tname, "mtp.", 4) == 0 || std::strncmp(tname, "nextn.", 6) == 0) {
        return true;
    }
    if (std::strncmp(tname, "blk.", 4) == 0) {
        char * end = nullptr;
        unsigned long bid = std::strtoul(tname + 4, &end, 10);
        if (end > tname + 4 && *end == '.' && bid >= n_layer_trunk) {
            return true;
        }
    }
    return false;
}

const char * rope_scaling_short_name(llama_rope_scaling_type t) {
    switch (t) {
        case LLAMA_ROPE_SCALING_TYPE_NONE:        return "none";
        case LLAMA_ROPE_SCALING_TYPE_LINEAR:      return "linear";
        case LLAMA_ROPE_SCALING_TYPE_YARN:        return "yarn";
        case LLAMA_ROPE_SCALING_TYPE_LONGROPE:    return "longrope";
        case LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED: return "none";
    }
    return "other";
}

class llama_memory_context_noop : public llama_memory_context_i {
public:
    explicit llama_memory_context_noop(llama_memory_status st) : st(st) {}

    bool next() override { return false; }
    bool apply() override { return true; }
    const llama_ubatch & get_ubatch() const override { return empty_ubatch; }
    llama_memory_status get_status() const override { return st; }

private:
    llama_memory_status st;
    llama_ubatch        empty_ubatch = {};
};

class llama_memory_distilled : public llama_memory_i {
public:
    llama_memory_distilled(
            const llama_distilled_iface * iface,
            llama_distilled_model_t       dmodel,
            llama_distilled_context_t     dctx,
            uint32_t                      n_seq_max) :
        iface(iface), dmodel(dmodel), dctx(dctx), n_seq_max(n_seq_max) {}

    llama_memory_context_ptr init_batch(llama_batch_allocr &, uint32_t, bool) override {
        return std::make_unique<llama_memory_context_noop>(LLAMA_MEMORY_STATUS_SUCCESS);
    }

    llama_memory_context_ptr init_full() override {
        return std::make_unique<llama_memory_context_noop>(LLAMA_MEMORY_STATUS_SUCCESS);
    }

    llama_memory_context_ptr init_update(llama_context *, bool) override {
        return std::make_unique<llama_memory_context_noop>(LLAMA_MEMORY_STATUS_NO_UPDATE);
    }

    bool get_can_shift() const override {
        return false;
    }

    void clear(bool data) override {
        if (iface->mem_clear) {
            iface->mem_clear(dctx, data);
        }
    }

    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override {
        return iface->mem_seq_rm ? iface->mem_seq_rm(dctx, seq_id, p0, p1) : false;
    }

    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override {
        if (iface->mem_seq_cp) {
            iface->mem_seq_cp(dctx, seq_id_src, seq_id_dst, p0, p1);
        }
    }

    void seq_keep(llama_seq_id seq_id) override {
        if (iface->mem_seq_keep) {
            iface->mem_seq_keep(dctx, seq_id);
        }
    }

    void seq_add(llama_seq_id, llama_pos, llama_pos, llama_pos shift) override {
        if (shift != 0) {
            LLAMA_LOG_WARN("%s: context shift is not supported by distilled plugin '%s'\n", __func__, iface->name);
        }
    }

    void seq_div(llama_seq_id, llama_pos, llama_pos, int d) override {
        if (d != 1) {
            LLAMA_LOG_WARN("%s: seq_div is not supported by distilled plugin '%s'\n", __func__, iface->name);
        }
    }

    llama_pos seq_pos_min(llama_seq_id seq_id) const override {
        return iface->mem_seq_pos_min ? iface->mem_seq_pos_min(dctx, seq_id) : -1;
    }

    llama_pos seq_pos_max(llama_seq_id seq_id) const override {
        return iface->mem_seq_pos_max ? iface->mem_seq_pos_max(dctx, seq_id) : -1;
    }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override {
        std::map<ggml_backend_buffer_type_t, size_t> ret;
        if (iface->get_footprint) {
            llama_distilled_mem_footprint fp = {};
            fp.struct_size = sizeof(fp);
            iface->get_footprint(dmodel, dctx, &fp);
            ret[ggml_backend_cpu_buffer_type()] += fp.device_context_bytes;
        }
        return ret;
    }

    static constexpr uint32_t k_state_magic   = 0x4C445354u; // "LDST"
    static constexpr uint32_t k_state_version = 1u;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override {
        if (!iface->state_seq_get_size || !iface->state_seq_get_data) {
            throw std::runtime_error("distilled plugin does not support state save");
        }
        if (seq_id >= 0 && (uint32_t) seq_id >= n_seq_max) {
            throw std::runtime_error("distilled state save seq_id out of range");
        }
        const uint32_t magic   = k_state_magic;
        const uint32_t version = k_state_version;
        io.write(&magic,   sizeof(magic));
        io.write(&version, sizeof(version));
        if (seq_id >= 0) {
            const uint32_t count = 1;
            io.write(&count, sizeof(count));
            write_one_seq(io, seq_id, flags);
            return;
        }
        std::vector<llama_seq_id> active;
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            if (seq_pos_max((llama_seq_id) s) >= 0) {
                active.push_back((llama_seq_id) s);
            }
        }
        const uint32_t count = (uint32_t) active.size();
        io.write(&count, sizeof(count));
        for (llama_seq_id s : active) {
            write_one_seq(io, s, flags);
        }
    }

    void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override {
        if (!iface->state_seq_set_data) {
            throw std::runtime_error("distilled plugin does not support state restore");
        }
        uint32_t magic = 0;
        uint32_t version = 0;
        io.read(&magic,   sizeof(magic));
        io.read(&version, sizeof(version));
        if (magic != k_state_magic || version != k_state_version) {
            throw std::runtime_error("distilled state stream has invalid header");
        }
        uint32_t count = 0;
        io.read(&count, sizeof(count));
        if (count > n_seq_max || count > LLAMA_MAX_SEQ) {
            throw std::runtime_error("distilled state stream has invalid sequence count");
        }
        if (seq_id >= 0 && count > 1) {
            throw std::runtime_error("distilled state stream has multiple sequences for single-sequence restore");
        }
        if (seq_id >= 0 && (uint32_t) seq_id >= n_seq_max) {
            throw std::runtime_error("distilled state restore seq_id out of range");
        }
        if (seq_id < 0) {
            clear(false);
        } else {
            seq_rm(seq_id, -1, -1);
        }
        if (count == 0) {
            return;
        }
        constexpr uint64_t k_max_seq_state_bytes = 16ull * 1024ull * 1024ull * 1024ull;
        for (uint32_t i = 0; i < count; ++i) {
            int32_t stored_seq = 0;
            uint64_t nbytes = 0;
            io.read(&stored_seq, sizeof(stored_seq));
            io.read(&nbytes, sizeof(nbytes));
            if (stored_seq < 0 || (seq_id < 0 && (uint32_t) stored_seq >= n_seq_max)) {
                throw std::runtime_error("distilled state stream has invalid sequence id");
            }
            if (nbytes > k_max_seq_state_bytes || nbytes > (uint64_t) std::numeric_limits<size_t>::max()) {
                throw std::runtime_error("distilled state stream sequence size exceeds limit");
            }
            const llama_seq_id dst_seq = seq_id >= 0 ? seq_id : (llama_seq_id) stored_seq;
            if (nbytes == 0) {
                seq_rm(dst_seq, -1, -1);
                continue;
            }
            std::vector<uint8_t> buf((size_t) nbytes);
            io.read(buf.data(), (size_t) nbytes);
            const size_t consumed = iface->state_seq_set_data(dctx, dst_seq, buf.data(), buf.size(), (uint32_t) flags);
            if (consumed != buf.size()) {
                throw std::runtime_error("distilled plugin failed to restore sequence state");
            }
        }
    }

private:
    void write_one_seq(llama_io_write_i & io, llama_seq_id s, llama_state_seq_flags flags) const {
        const size_t sz = iface->state_seq_get_size(dctx, s, (uint32_t) flags);
        const int32_t sid = (int32_t) s;
        const uint64_t nbytes = (uint64_t) sz;
        io.write(&sid, sizeof(sid));
        io.write(&nbytes, sizeof(nbytes));
        if (sz == 0) {
            return;
        }
        if (io.is_dummy()) {
            io.write(nullptr, sz);
            return;
        }
        if (uint8_t * direct = io.reserve(sz)) {
            const size_t written = iface->state_seq_get_data(dctx, s, direct, sz, (uint32_t) flags);
            if (written != sz) {
                throw std::runtime_error("distilled plugin state_seq_get_data size mismatch");
            }
            return;
        }
        std::vector<uint8_t> buf(sz);
        const size_t written = iface->state_seq_get_data(dctx, s, buf.data(), sz, (uint32_t) flags);
        if (written != sz) {
            throw std::runtime_error("distilled plugin state_seq_get_data size mismatch");
        }
        io.write(buf.data(), written);
    }

    const llama_distilled_iface * iface;
    llama_distilled_model_t       dmodel;
    llama_distilled_context_t     dctx;
    uint32_t                      n_seq_max;
};

bool fallback_reload_ggml_tensors(llama_model & model_const) {
    if (!model_const.distilled) {
        return false;
    }
    auto & st = *model_const.distilled;
    std::lock_guard<std::mutex> lock(st.mtx);
    if (st.fallback_loaded) {
        return true;
    }
    if (st.fname.empty()) {
        LLAMA_LOG_ERROR("%s: cannot reload standard tensors without GGUF path\n", __func__);
        return false;
    }

    auto * model_base = dynamic_cast<llama_model_base *>(&model_const);
    if (!model_base) {
        return false;
    }

    std::vector<std::string> splits_copy = st.splits;
    llama_model_loader ml(
            nullptr, nullptr, nullptr,
            st.fname, splits_copy, nullptr,
            st.mparams.load_mode,
            st.mparams.check_tensors,
            st.mparams.no_alloc,
            st.mparams.load_mtp,
            st.mparams.kv_overrides,
            st.mparams.tensor_buft_overrides);
    ml.lazy.mode = st.mparams.lazy_mode;

    const std::string layout = llama_distilled_read_layout(ml.metadata);
    if (!layout.empty()) {
        LLAMA_LOG_ERROR("%s: cannot fallback to standard ggml for pre-repacked distilled layout '%s'\n",
                __func__, layout.c_str());
        return false;
    }

    model_base->clear_borrowed_params();

    if (!model_base->load_tensors(ml)) {
        LLAMA_LOG_ERROR("%s: fallback load_tensors failed for %s\n", __func__, st.fname.c_str());
        return false;
    }

    st.fallback_loaded = true;

    // only free the distilled model handle after fallback succeeds and no contexts use it
    if (st.active_contexts == 0 && st.in_flight_inits == 0 && st.iface && st.handle && st.iface->model_free) {
        st.iface->model_free(st.handle);
        st.handle = nullptr;
    }

    return true;
}

int32_t repack_with_iface(
        const llama_distilled_iface * chosen,
        const char                  * path_in,
        const char                  * path_out,
        const char                  * options,
        bool                          in_place,
        std::string                 & err_out) {
    const std::string dest_str = in_place ? std::string(path_in) : (path_out ? std::string(path_out) : std::string());
    if (dest_str.empty()) {
        err_out = "path_out is empty";
        return -1;
    }

    std::error_code ec;
    const fs::path in_path = path_from_utf8(path_in);
    const uint64_t in_size = fs::file_size(in_path, ec);
    if (ec || in_size == 0u) {
        err_out = "cannot stat input file: " + std::string(path_in);
        return -1;
    }

    const fs::path dest_path = path_from_utf8(dest_str);
    fs::path check_dir = dest_path.has_parent_path() ? dest_path.parent_path() : fs::current_path(ec);
    if (check_dir.empty()) {
        check_dir = ".";
    }
    const fs::space_info sp = fs::space(check_dir, ec);
    const uint64_t margin = std::min<uint64_t>(2ull * 1024ull * 1024ull * 1024ull, in_size / 4ull + 64ull * 1024ull * 1024ull);
    const uint64_t needed = (in_size > std::numeric_limits<uint64_t>::max() - margin)
            ? std::numeric_limits<uint64_t>::max()
            : (in_size + margin);
    if (!ec && sp.available < needed) {
        err_out = "insufficient disk space for repack (need " +
                  std::to_string(needed / (1024ull * 1024ull)) + " MiB, have " +
                  std::to_string(sp.available / (1024ull * 1024ull)) + " MiB)";
        return -1;
    }

    static std::atomic<uint64_t> tmp_seq { 0 };
    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const fs::path tmp_path = path_from_utf8(
            dest_str + ".repack." + std::to_string(get_current_pid()) + "." + std::to_string(seq) + ".tmp");
    fs::remove(tmp_path, ec);

    char err_buf[512] = {};
    const int32_t rc = chosen->repack_model(path_in, tmp_path.string().c_str(), options, err_buf, sizeof(err_buf));
    if (rc == 1) {
        fs::remove(tmp_path, ec);
        return 1;
    }
    if (rc != 0) {
        fs::remove(tmp_path, ec);
        err_out = err_buf[0] ? std::string(err_buf) : ("plugin '" + std::string(chosen->name) + "' repack_model failed");
        return -1;
    }

    fs::rename(tmp_path, dest_path, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp_path, rm_ec);
        err_out = "atomic rename failed: " + ec.message();
        return -1;
    }
    return 0;
}

bool spec_matches_clause(const char * spec, const char * key_name, const std::string & val) {
    if (!spec || !key_name || val.empty()) {
        return false;
    }
    for (const auto & clause : split_char(spec, ';')) {
        size_t eq = clause.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        if (trim_str(clause.substr(0, eq)) != key_name) {
            continue;
        }
        for (const auto & choice : split_char(clause.substr(eq + 1), '|')) {
            if (choice == val) {
                return true;
            }
        }
    }
    return false;
}

std::string spec_repack_layout_tag(const char * spec, const char * fallback_name) {
    if (spec) {
        for (const auto & clause : split_char(spec, ';')) {
            size_t eq = clause.find('=');
            if (eq == std::string::npos || trim_str(clause.substr(0, eq)) != "layout") {
                continue;
            }
            for (const auto & choice : split_char(clause.substr(eq + 1), '|')) {
                if (!choice.empty() && choice != "none") {
                    return choice;
                }
            }
        }
    }
    return fallback_name ? std::string(fallback_name) : std::string("custom");
}

fs::path make_repack_sidecar_path(const std::string & fname, const llama_distilled_iface * iface) {
    const fs::path p = path_from_utf8(fname);
    const std::string tag = spec_repack_layout_tag(iface ? iface->spec : nullptr, iface ? iface->name : nullptr);
    return p.parent_path() / (p.stem().string() + "-repacked-" + tag + p.extension().string());
}

llama_distilled_model_sig build_model_sig(
        const llama_model  & model,
        const gguf_context * gguf_ctx,
        const std::string  & model_spec,
        const std::string  & arch_str) {
    const auto & hp = model.hparams;
    if (hp.n_layer_all == 0) {
        llama_distilled_model_sig sig = {};
        sig.struct_size = sizeof(sig);
        sig.hash        = llama_distilled_fnv1a(model_spec.c_str());
        sig.spec        = model_spec.c_str();
        sig.arch_name   = arch_str.c_str();
        return sig;
    }
    const uint32_t n_layer = hp.n_layer_nextn <= hp.n_layer_all ? hp.n_layer() : 0;
    const uint32_t il_attn = find_first_attn_layer(hp);
    const uint32_t il_meta = (il_attn < n_layer && il_attn < hp.n_layer_all) ? il_attn : 0;

    llama_distilled_model_sig sig = {};
    sig.struct_size       = sizeof(sig);
    sig.hash              = llama_distilled_fnv1a(model_spec.c_str());
    sig.spec              = model_spec.c_str();
    sig.arch_name         = arch_str.c_str();
    sig.n_layer           = n_layer;
    sig.n_embd            = hp.n_embd;
    sig.n_ff              = hp.n_ff(0);
    sig.n_vocab           = (uint32_t) model.vocab.n_tokens();
    sig.n_head            = hp.n_head(il_meta);
    sig.n_head_kv         = hp.n_head_kv(il_meta);
    sig.n_embd_head_k     = hp.n_embd_head_k(il_meta);
    sig.n_embd_head_v     = hp.n_embd_head_v(il_meta);
    sig.n_rot             = hp.n_rot(il_meta);
    sig.ssm_d_conv        = hp.ssm_d_conv;
    sig.ssm_d_inner       = hp.ssm_d_inner;
    sig.ssm_d_state       = hp.ssm_d_state;
    sig.ssm_dt_rank       = hp.ssm_dt_rank;
    sig.ssm_n_group       = hp.ssm_n_group;
    sig.hc_mult           = hp.dsv4_hc_mult;
    sig.hc_low_rank       = hp.hc_low_rank;
    sig.indexer_n_head    = hp.indexer_n_head;
    sig.indexer_head_size = hp.indexer_head_size;
    sig.indexer_top_k     = hp.indexer_top_k;
    sig.indexer_kpool     = hp.indexer_kpool;
    sig.tied_output       = gguf_ctx ? (gguf_find_tensor(gguf_ctx, "output.weight") < 0) : false;
    sig.has_hadamard      = !model.hdmd.weight_blocks.empty();
    sig.n_expert          = hp.n_expert;
    sig.n_expert_used     = hp.n_expert > 0 ? hp.n_expert_used() : 0;
    sig.n_ff_exp          = hp.n_expert > 0 ? hp.n_ff_exp() : 0;
    sig.n_ff_shexp        = hp.n_ff_shexp;
    sig.n_layer_nextn     = hp.n_layer_nextn;
    sig.has_ple           = hp.ple_n_heads > 0;
    return sig;
}

} // namespace

int llama_distilled_match_spec(
        const char  * runtime_spec,
        const char  * plugin_spec,
        std::string * reject_reason) {
    if (!runtime_spec || !plugin_spec) {
        if (reject_reason) {
            *reject_reason = "null spec";
        }
        return -1;
    }

    std::map<std::string, std::string> rt;
    for (const auto & item : split_char(runtime_spec, ';')) {
        size_t eq = item.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        rt[trim_str(item.substr(0, eq))] = trim_str(item.substr(eq + 1));
    }

    std::set<std::string> covered_rt_keys;
    int total_score = 0;

    for (const auto & clause : split_char(plugin_spec, ';')) {
        std::string key;
        std::string op;
        std::string rhs;

        size_t p_le = clause.find("<=");
        size_t p_ge = clause.find(">=");
        size_t p_eq = clause.find('=');

        if (p_le != std::string::npos && (p_eq == std::string::npos || p_le <= p_eq)) {
            key = trim_str(clause.substr(0, p_le));
            op  = "<=";
            rhs = trim_str(clause.substr(p_le + 2));
        } else if (p_ge != std::string::npos && (p_eq == std::string::npos || p_ge <= p_eq)) {
            key = trim_str(clause.substr(0, p_ge));
            op  = ">=";
            rhs = trim_str(clause.substr(p_ge + 2));
        } else if (p_eq != std::string::npos) {
            key = trim_str(clause.substr(0, p_eq));
            op  = "=";
            rhs = trim_str(clause.substr(p_eq + 1));
        } else {
            continue;
        }

        auto it = rt.find(key);
        std::string absent_val;
        if (it == rt.end()) {
            if (is_plugin_meta_key(key) || is_exec_key(key)) {
                continue;
            }
            absent_val = (key == "layout") ? "none" : "0";
        } else {
            covered_rt_keys.insert(key);
        }
        const std::string & rval = (it != rt.end()) ? it->second : absent_val;

        if (op == "=") {
            if (key == "w") {
                const auto rt_types = split_char(rval, ',');
                std::set<std::string> allowed;
                for (const auto & p : split_char(rhs, '|')) {
                    for (const auto & q : split_char(p, ',')) {
                        allowed.insert(q);
                    }
                }
                for (const auto & t : rt_types) {
                    if (allowed.count(t) == 0) {
                        if (reject_reason) {
                            *reject_reason = "clause '" + clause + "' rejected runtime 'w=" + rval + "'";
                        }
                        return -1;
                    }
                }
                const int slack = std::max(0, (int) allowed.size() - (int) rt_types.size());
                total_score += 100 - 5 * std::min(15, slack);
            } else {
                const auto choices = split_char(rhs, '|');
                bool matched = false;
                for (const auto & c : choices) {
                    if (tokens_equal(rval, c)) {
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    if (reject_reason) {
                        *reject_reason = "clause '" + clause + "' rejected runtime '" + key + "=" + rval + "'";
                    }
                    return -1;
                }
                if (choices.size() <= 1) {
                    total_score += 100;
                } else {
                    total_score += 80 - 5 * std::min<int>(10, (int) choices.size() - 1);
                }
            }
        } else if (op == "<=") {
            double rv = 0.0;
            double bv = 0.0;
            if (!parse_double_strict(rval, rv) || !parse_double_strict(rhs, bv) || rv > bv) {
                if (reject_reason) {
                    *reject_reason = "clause '" + clause + "' rejected runtime '" + key + "=" + rval + "'";
                }
                return -1;
            }
            const double ratio = bv > 0.0 ? std::clamp(rv / bv, 0.0, 1.0) : 1.0;
            total_score += 50 + (int) std::llround(40.0 * ratio);
        } else if (op == ">=") {
            double rv = 0.0;
            double bv = 0.0;
            if (!parse_double_strict(rval, rv) || !parse_double_strict(rhs, bv) || rv < bv) {
                if (reject_reason) {
                    *reject_reason = "clause '" + clause + "' rejected runtime '" + key + "=" + rval + "'";
                }
                return -1;
            }
            const double ratio = rv > 0.0 ? std::clamp(bv / rv, 0.0, 1.0) : 1.0;
            total_score += 50 + (int) std::llround(40.0 * ratio);
        }
    }

    for (const auto & [k, v] : rt) {
        if (is_plugin_meta_key(k)) {
            continue;
        }
        if (covered_rt_keys.count(k) == 0) {
            if (reject_reason) {
                *reject_reason = "plugin spec missing clause for '" + k + "=" + v + "'";
            }
            return -1;
        }
    }

    return total_score;
}

std::string llama_distilled_build_model_spec(
        const llama_model  & model,
        const gguf_context * gguf_ctx,
        bool                 load_mtp) {
    const auto & hp = model.hparams;
    if (hp.n_layer_all == 0) {
        return {};
    }
    const uint32_t n_layer = hp.n_layer_nextn <= hp.n_layer_all ? hp.n_layer() : 0;

    const uint32_t il_attn = find_first_attn_layer(hp);
    const uint32_t il_meta = (il_attn < n_layer && il_attn < hp.n_layer_all) ? il_attn : 0;

    std::string gdn_str = "0";
    if (hp.ssm_d_inner > 0 || hp.ssm_d_state > 0) {
        const uint32_t attn_interval = (il_attn < n_layer && hp.is_recr(0)) ? (il_attn + 1) : 0;
        gdn_str = std::to_string(hp.ssm_n_group) + "x" +
                  std::to_string(hp.ssm_dt_rank) + "x" +
                  std::to_string(hp.ssm_d_state) + "c" +
                  std::to_string(hp.ssm_d_conv) + "i" +
                  std::to_string(attn_interval);
    }

    bool tied = false;
    if (gguf_ctx) {
        tied = gguf_find_tensor(gguf_ctx, "output.weight") < 0;
    } else {
        tied = model.output == nullptr || model.output == model.tok_embd;
    }

    const bool has_hdmd = !model.hdmd.weight_blocks.empty();

    std::set<std::string> wtypes;
    if (gguf_ctx) {
        const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * tname = gguf_get_tensor_name(gguf_ctx, i);
            if (!load_mtp && tname && is_mtp_or_extra_tensor(tname, n_layer)) {
                continue;
            }
            const ggml_type tt = gguf_get_tensor_type(gguf_ctx, i);
            const char * tn = ggml_type_name(tt);
            if (tn) {
                wtypes.insert(tn);
            }
        }
    }

    std::string w_joined;
    for (const auto & wt : wtypes) {
        if (!w_joined.empty()) {
            w_joined += ",";
        }
        w_joined += wt;
    }
    if (w_joined.empty()) {
        w_joined = "none";
    }

    std::string spec;
    spec.reserve(256);
    spec += "arch=";  spec += model.arch_name();
    spec += ";l=";    spec += std::to_string(n_layer);
    spec += ";e=";    spec += std::to_string(hp.n_embd);
    spec += ";ff=";   spec += std::to_string(hp.n_ff(0));
    spec += ";hq=";   spec += std::to_string(hp.n_head(il_meta));
    spec += ";hkv=";  spec += std::to_string(hp.n_head_kv(il_meta));
    spec += ";hd=";   spec += std::to_string(hp.n_embd_head_k(il_meta));
    spec += ";rot=";  spec += std::to_string(hp.n_rot(il_meta));
    spec += ";gdn=";  spec += gdn_str;
    spec += ";v=";    spec += std::to_string((int) model.vocab.n_tokens());
    spec += ";tied="; spec += (tied ? "1" : "0");
    spec += ";hdmd="; spec += (has_hdmd ? "1" : "0");
    spec += ";w=";    spec += w_joined;

    if (hp.dsv4_hc_mult > 0 || hp.hc_low_rank > 0) {
        spec += ";hc=" + std::to_string(hp.dsv4_hc_mult) + "x" + std::to_string(hp.hc_low_rank);
    }
    if (hp.indexer_n_head > 0) {
        spec += ";idx=" + std::to_string(hp.indexer_n_head) + "x" + std::to_string(hp.indexer_head_size) +
                "k" + std::to_string(hp.indexer_top_k) + "p" + std::to_string(hp.indexer_kpool);
    }
    if (hp.n_expert > 0) {
        spec += ";moe=" + std::to_string(hp.n_expert) + "x" + std::to_string(hp.n_expert_used());
    }
    if (hp.ple_n_heads > 0) {
        spec += ";ple=1";
    }
    if (load_mtp && hp.n_layer_nextn > 0) {
        spec += ";mtp=1";
    }
    const std::string layout = llama_distilled_read_layout(gguf_ctx);
    if (!layout.empty()) {
        spec += ";layout=" + layout;
    }

    return spec;
}

std::string llama_distilled_build_exec_spec(
        const llama_cparams & cparams,
        ggml_type             type_k,
        ggml_type             type_v,
        bool                  has_einp,
        bool                  has_mnd,
        bool                  has_lora,
        bool                  has_cvec,
        bool                  has_dev_samplers) {
    const char * ct = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "mtp" : "def";
    const char * tk = ggml_type_name(type_k);
    const char * tv = ggml_type_name(type_v);
    const bool   embd = cparams.embeddings || cparams.pooling_type != LLAMA_POOLING_TYPE_NONE;
    const bool   nextn = cparams.embeddings_nextn || cparams.embeddings_nextn_dev;

    bool linp = cparams.embeddings_layer_inp_dev;
    if (!linp) {
        for (bool en : cparams.embeddings_layer_inp) {
            if (en) {
                linp = true;
                break;
            }
        }
    }

    char spec[512];
    std::snprintf(spec, sizeof(spec),
            "ct=%s;causal=%d;kv=%s:%s;ctx=%u;seq=%u;rope=%s:%.6g:%.6g;"
            "embd=%d;einp=%d;mnd=%d;nextn=%d;linp=%d;lora=%d;cvec=%d;smpl=%s;rss=%d;trn=%d",
            ct,
            cparams.causal_attn ? 1 : 0,
            tk ? tk : "f16",
            tv ? tv : "f16",
            cparams.n_ctx,
            cparams.n_seq_max,
            rope_scaling_short_name(cparams.rope_scaling_type),
            (double) cparams.rope_freq_base,
            (double) cparams.rope_freq_scale,
            embd ? 1 : 0,
            has_einp ? 1 : 0,
            has_mnd ? 1 : 0,
            nextn ? 1 : 0,
            linp ? 1 : 0,
            has_lora ? 1 : 0,
            has_cvec ? 1 : 0,
            has_dev_samplers ? "dev" : "host",
            cparams.n_rs_seq > 0 ? 1 : 0,
            cparams.training ? 1 : 0);

    return std::string(spec);
}

bool llama_distilled_try_load(
        llama_model_base               & model,
        llama_model_loader             & ml,
        const std::string              & fname,
        const std::vector<std::string> & splits,
        const llama_model_params       & params) {
    if (fname.empty() || params.vocab_only || model.hparams.n_layer_all == 0) {
        return false;
    }
    if (params.n_gpu_layers >= 0 && (uint32_t) params.n_gpu_layers <= model.hparams.n_layer_all) {
        LLAMA_LOG_DEBUG("%s: partial offload requested (n_gpu_layers=%d <= %u); skipping distilled plugins\n",
                __func__, params.n_gpu_layers, model.hparams.n_layer_all);
        return false;
    }
    if (params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern != nullptr) {
        LLAMA_LOG_DEBUG("%s: tensor_buft_overrides set; skipping distilled plugins\n", __func__);
        return false;
    }

    distilled_filter_mode mode = distilled_filter_mode::AUTO;
    std::regex rx;
    if (!compile_env_filter(mode, rx)) {
        return false;
    }

    const std::vector<plugin_module> modules_snapshot = snapshot_plugins();

    if (modules_snapshot.empty()) {
        return false;
    }

    const std::string arch_str   = model.arch_name();
    const std::string model_spec = llama_distilled_build_model_spec(model, ml.metadata, params.load_mtp);
    const llama_distilled_model_sig sig = build_model_sig(model, ml.metadata, model_spec, arch_str);

    struct scored_candidate {
        int                                        score = -1;
        const llama_distilled_iface *              iface = nullptr;
        std::vector<const llama_distilled_iface *> sibling_variants;
    };

    std::vector<scored_candidate> candidates;
    for (const auto & mod : modules_snapshot) {
        std::vector<std::pair<int, const llama_distilled_iface *>> mod_matched;
        for (const auto * iface : mod.variants) {
            if (mode == distilled_filter_mode::REGEX && !std::regex_search(iface->spec, rx)) {
                continue;
            }
            std::string reason;
            const int score = llama_distilled_match_spec(model_spec.c_str(), iface->spec, &reason);
            if (score < 0) {
                LLAMA_LOG_DEBUG("%s: variant '%s' skipped: %s\n", __func__, iface->name, reason.c_str());
                continue;
            }
            if (iface->probe_model && !iface->probe_model(&sig, ml.metadata, &params)) {
                LLAMA_LOG_DEBUG("%s: variant '%s' probe_model returned false\n", __func__, iface->name);
                continue;
            }
            mod_matched.push_back({ score, iface });
        }

        for (const auto & [score, iface] : mod_matched) {
            std::vector<const llama_distilled_iface *> siblings;
            for (const auto & [other_score, other] : mod_matched) {
                (void) other_score;
                if (other->model_load == iface->model_load && other->model_free == iface->model_free) {
                    siblings.push_back(other);
                }
            }
            candidates.push_back({ score, iface, std::move(siblings) });
        }
    }

    std::stable_sort(candidates.begin(), candidates.end(),
            [](const scored_candidate & a, const scored_candidate & b) { return a.score > b.score; });

    std::vector<const char *> split_ptrs;
    split_ptrs.reserve(splits.size());
    for (const auto & s : splits) {
        split_ptrs.push_back(s.c_str());
    }

    const char * auto_repack_env = std::getenv("LLAMA_DISTILLED_AUTO_REPACK");
    const bool   auto_repack_on  = auto_repack_env && auto_repack_env[0] != '\0' && std::strcmp(auto_repack_env, "0") != 0;
    bool         auto_repack_rep = auto_repack_on && std::strcmp(auto_repack_env, "replace") == 0;
#ifdef _WIN32
    if (auto_repack_rep) {
        LLAMA_LOG_WARN("%s: auto-repack replace is not supported on Windows while model file is open; using sidecar\n", __func__);
        auto_repack_rep = false;
    }
#endif

    using load_fn_t = decltype(llama_distilled_iface::model_load);
    std::set<std::pair<load_fn_t, std::string>> failed_loads;
    bool orig_file_replaced = false;

    for (const auto & cand : candidates) {
        std::string load_path = fname;
        if (auto_repack_on && !params.no_alloc && splits.empty() && !orig_file_replaced &&
                LLAMA_DISTILLED_HAS_CB(cand.iface, repack_model)) {
            std::string rep_err;
            if (auto_repack_rep) {
                const int32_t rc = repack_with_iface(cand.iface, fname.c_str(), fname.c_str(), nullptr, true, rep_err);
                if (rc == 0) {
                    orig_file_replaced = true;
                } else if (rc < 0) {
                    LLAMA_LOG_WARN("%s: auto-repack replace skipped (%s); loading original\n", __func__, rep_err.c_str());
                }
            } else {
                const fs::path p = path_from_utf8(fname);
                const fs::path sidecar_p = make_repack_sidecar_path(fname, cand.iface);
                const std::string sidecar = sidecar_p.string();
                std::error_code ec;
                bool reuse_sidecar = false;
                if (fs::exists(sidecar_p, ec) && !ec) {
                    const auto src_mtime = fs::last_write_time(p, ec);
                    const auto dst_mtime = !ec ? fs::last_write_time(sidecar_p, ec) : fs::file_time_type{};
                    if (!ec && dst_mtime >= src_mtime) {
                        gguf_init_params sgp = { /*no_alloc=*/true, /*ctx=*/nullptr };
                        if (gguf_context * sgctx = gguf_init_from_file(sidecar.c_str(), sgp)) {
                            const std::string lay = llama_distilled_read_layout(sgctx);
                            if (!lay.empty() && spec_matches_clause(cand.iface->spec, "layout", lay)) {
                                reuse_sidecar = true;
                            }
                            gguf_free(sgctx);
                        }
                    }
                }
                if (reuse_sidecar) {
                    load_path = sidecar;
                } else {
                    const int32_t rc = repack_with_iface(cand.iface, fname.c_str(), sidecar.c_str(), nullptr, false, rep_err);
                    if (rc == 0) {
                        load_path = sidecar;
                    } else if (rc < 0) {
                        LLAMA_LOG_WARN("%s: auto-repack skipped (%s); loading original\n", __func__, rep_err.c_str());
                    }
                }
            }
        }

        if (failed_loads.count({ cand.iface->model_load, load_path }) > 0) {
            LLAMA_LOG_DEBUG("%s: skipping variant '%s' (model_load already failed for '%s')\n",
                    __func__, cand.iface->name, load_path.c_str());
            continue;
        }

        const bool file_repacked = (load_path != fname) || orig_file_replaced;
        gguf_context * repacked_gctx = nullptr;
        const gguf_context * load_gctx = ml.metadata;
        std::string cand_model_spec = model_spec;
        llama_distilled_model_sig cand_sig = sig;
        if (file_repacked) {
            gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
            repacked_gctx = gguf_init_from_file(load_path.c_str(), gp);
            if (!repacked_gctx) {
                LLAMA_LOG_ERROR("%s: failed to open repacked GGUF '%s'\n", __func__, load_path.c_str());
                if (load_path != fname && !orig_file_replaced) {
                    load_path = fname;
                    if (failed_loads.count({ cand.iface->model_load, load_path }) > 0) {
                        continue;
                    }
                } else {
                    continue;
                }
            } else {
                load_gctx = repacked_gctx;
                cand_model_spec = llama_distilled_build_model_spec(model, repacked_gctx, params.load_mtp);
                cand_sig = build_model_sig(model, repacked_gctx, cand_model_spec, arch_str);
                std::string repack_reason;
                if (llama_distilled_match_spec(cand_model_spec.c_str(), cand.iface->spec, &repack_reason) < 0) {
                    LLAMA_LOG_WARN("%s: repacked GGUF '%s' does not match variant '%s' (%s)\n",
                            __func__, load_path.c_str(), cand.iface->name, repack_reason.c_str());
                    gguf_free(repacked_gctx);
                    repacked_gctx = nullptr;
                    if (load_path != fname && !orig_file_replaced) {
                        load_path = fname;
                        load_gctx = ml.metadata;
                        cand_model_spec = model_spec;
                        cand_sig = sig;
                        if (failed_loads.count({ cand.iface->model_load, load_path }) > 0) {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
            }
        }

        llama_distilled_model_t handle = cand.iface->model_load(
                &cand_sig, load_gctx, load_path.c_str(),
                split_ptrs.empty() ? nullptr : split_ptrs.data(),
                split_ptrs.size(), &params);
        if (repacked_gctx) {
            gguf_free(repacked_gctx);
        }
        if (!handle) {
            failed_loads.insert({ cand.iface->model_load, load_path });
            LLAMA_LOG_WARN("%s: distilled plugin '%s' model_load declined; trying next\n", __func__, cand.iface->name);
            continue;
        }

        auto st = std::make_unique<llama_distilled_model_state>();
        st->iface           = cand.iface;
        st->module_variants = cand.sibling_variants;
        st->handle          = handle;
        st->model_spec      = cand_model_spec;
        st->fname           = fname;
        st->splits          = splits;
        st->mparams         = params;
        st->mparams.tensor_buft_overrides       = nullptr;
        st->mparams.devices                     = nullptr;
        st->mparams.tensor_split                = nullptr;
        st->mparams.progress_callback           = nullptr;
        st->mparams.progress_callback_user_data = nullptr;

        if (params.kv_overrides) {
            for (const auto * kv = params.kv_overrides; kv->key[0] != '\0'; ++kv) {
                st->kv_overrides_copy.push_back(*kv);
            }
            llama_model_kv_override term = {};
            st->kv_overrides_copy.push_back(term);
            st->mparams.kv_overrides = st->kv_overrides_copy.data();
        }

        // clear borrowed stack pointers on llama_model before returning so lazy fallback never reads them
        model.clear_borrowed_params();

        LLAMA_LOG_INFO("%s: routed to distilled plugin '%s' (score=%d, model_hash=0x%016llx)\n",
                __func__, cand.iface->name, cand.score, (unsigned long long) cand_sig.hash);
        LLAMA_LOG_INFO("%s: model_spec = %s\n", __func__, cand_model_spec.c_str());

        model.distilled = std::move(st);
        return true;
    }

    return false;
}

bool llama_distilled_init_context(
        const llama_model               & model,
        const llama_cparams             & cparams,
        const llama_context_params      & params,
        bool                              has_dev_samplers,
        const llama_distilled_iface    ** out_iface,
        llama_distilled_context_t       * out_ctx,
        std::unique_ptr<llama_memory_i> & out_memory,
        ggml_type                       * out_type_k,
        ggml_type                       * out_type_v) {
    if (!model.distilled) {
        return false;
    }

    struct in_flight_guard {
        llama_distilled_model_state & st;
        bool active = false;

        explicit in_flight_guard(llama_distilled_model_state & st) : st(st) {}

        void release() {
            if (active) {
                std::lock_guard<std::mutex> lock(st.mtx);
                if (st.in_flight_inits > 0) {
                    st.in_flight_inits--;
                }
                active = false;
                if (st.fallback_loaded && st.active_contexts == 0 && st.in_flight_inits == 0 &&
                        st.handle && st.iface && st.iface->model_free) {
                    st.iface->model_free(st.handle);
                    st.handle = nullptr;
                }
            }
        }

        ~in_flight_guard() {
            release();
        }
    };

    auto & st = *model.distilled;
    llama_distilled_model_t dmodel = nullptr;
    in_flight_guard guard(st);
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        if (st.fallback_loaded) {
            return false;
        }
        if (!st.handle) {
            throw std::runtime_error("distilled model handle is unavailable and standard ggml fallback is not loaded");
        }
        st.in_flight_inits++;
        guard.active = true;
        dmodel = st.handle;
    }

    auto require_fallback = [&]() -> bool {
        guard.release();
        if (!fallback_reload_ggml_tensors(const_cast<llama_model &>(model))) {
            throw std::runtime_error("failed to reload standard ggml model tensors after distilled fallback");
        }
        const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
        if (fp8_cache) {
            for (uint32_t il = 0; il < model.hparams.n_layer_all && il < model.layers.size(); ++il) {
                if (!model.hparams.has_kv(il)) {
                    continue;
                }
                for (ggml_tensor * scale : { model.layers[il].k_cache_s, model.layers[il].v_cache_s }) {
                    if (!scale || !scale->data) {
                        continue;
                    }
                    float value = 0.0f;
                    ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                    if (!std::isfinite(value) || value == 0.0f) {
                        LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                        throw std::runtime_error("invalid FP8 KV cache scale tensor");
                    }
                }
            }
        }
        return false;
    };

    if (!cparams.offload_kqv) {
        LLAMA_LOG_DEBUG("%s: offload_kqv is false; falling back to standard ggml\n", __func__);
        return require_fallback();
    }

    distilled_filter_mode mode = distilled_filter_mode::AUTO;
    std::regex rx;
    if (!compile_env_filter(mode, rx)) {
        return require_fallback();
    }

    const std::string exec_spec = llama_distilled_build_exec_spec(
            cparams, params.type_k, params.type_v,
            false, false, false, false, has_dev_samplers);
    const uint64_t exec_hash = llama_distilled_fnv1a(exec_spec.c_str());

    llama_distilled_exec_sig esig = {};
    esig.struct_size     = sizeof(esig);
    esig.hash            = exec_hash;
    esig.spec            = exec_spec.c_str();
    esig.type_k          = params.type_k;
    esig.type_v          = params.type_v;
    esig.rope_scaling    = cparams.rope_scaling_type;
    esig.rope_freq_base  = cparams.rope_freq_base;
    esig.rope_freq_scale = cparams.rope_freq_scale;
    esig.n_ctx           = cparams.n_ctx;
    esig.n_seq_max       = cparams.n_seq_max;

    struct exec_cand {
        int                           score = -1;
        const llama_distilled_iface * iface = nullptr;
    };
    std::vector<exec_cand> matched;
    std::string last_reason = "no matching variant";

    const std::string combined_spec = st.model_spec + ";" + exec_spec;

    for (const auto * iface : st.module_variants) {
        if (mode == distilled_filter_mode::REGEX && !std::regex_search(iface->spec, rx)) {
            last_reason = "filtered out by LLAMA_DISTILLED regex";
            continue;
        }
        std::string reason;
        const int score = llama_distilled_match_spec(combined_spec.c_str(), iface->spec, &reason);
        if (score < 0) {
            last_reason = reason;
            continue;
        }
        if (iface->probe_context && !iface->probe_context(dmodel, &esig)) {
            last_reason = "probe_context returned false";
            continue;
        }
        matched.push_back({ score, iface });
    }

    std::stable_sort(matched.begin(), matched.end(),
            [](const exec_cand & a, const exec_cand & b) { return a.score > b.score; });

    for (const auto & mc : matched) {
        llama_distilled_context_t dctx = mc.iface->context_init(dmodel, &esig, &params);
        if (!dctx) {
            last_reason = "context_init returned null";
            continue;
        }

        {
            std::lock_guard<std::mutex> lock(st.mtx);
            st.active_contexts++;
            if (guard.active && st.in_flight_inits > 0) {
                st.in_flight_inits--;
                guard.active = false;
            }
        }

        *out_iface  = mc.iface;
        *out_ctx    = dctx;
        *out_type_k = params.type_k;
        *out_type_v = params.type_v;
        out_memory  = std::make_unique<llama_memory_distilled>(
                mc.iface, dmodel, dctx, cparams.n_seq_max);

        LLAMA_LOG_INFO("%s: active distilled variant '%s' (score=%d, exec_hash=0x%016llx)\n",
                __func__, mc.iface->name, mc.score, (unsigned long long) exec_hash);
        LLAMA_LOG_INFO("%s: exec_spec  = %s\n", __func__, exec_spec.c_str());
        return true;
    }

    LLAMA_LOG_WARN("%s: distilled plugin '%s' cannot serve context (%s); falling back to standard ggml\n",
            __func__, st.iface ? st.iface->name : "unknown", last_reason.c_str());

    return require_fallback();
}

void llama_distilled_free_context(
        const llama_model           & model,
        const llama_distilled_iface * iface,
        llama_distilled_context_t     ctx) {
    if (!ctx) {
        return;
    }
    if (iface && iface->context_free) {
        iface->context_free(ctx);
    }
    if (model.distilled) {
        auto & st = *model.distilled;
        std::lock_guard<std::mutex> lock(st.mtx);
        if (st.active_contexts > 0) {
            st.active_contexts--;
        }
        if (st.fallback_loaded && st.active_contexts == 0 && st.in_flight_inits == 0 &&
                st.handle && st.iface && st.iface->model_free) {
            st.iface->model_free(st.handle);
            st.handle = nullptr;
        }
    }
}

bool llama_distilled_model_is_active(const llama_model & model) {
    if (!model.distilled) {
        return false;
    }
    std::lock_guard<std::mutex> lock(model.distilled->mtx);
    return !model.distilled->fallback_loaded;
}

bool llama_distilled_model_memory_breakdown(
        const llama_model                            & model,
        std::map<ggml_backend_buffer_type_t, size_t> & out) {
    if (!model.distilled) {
        return false;
    }
    std::lock_guard<std::mutex> lock(model.distilled->mtx);
    if (model.distilled->fallback_loaded || !model.distilled->handle ||
            !model.distilled->iface || !model.distilled->iface->get_footprint) {
        return false;
    }
    llama_distilled_mem_footprint fp = {};
    fp.struct_size = sizeof(fp);
    model.distilled->iface->get_footprint(model.distilled->handle, nullptr, &fp);
    if (fp.host_bytes + fp.device_model_bytes > 0) {
        out[ggml_backend_cpu_buffer_type()] += fp.host_bytes + fp.device_model_bytes;
    }
    return true;
}

bool llama_distilled_context_compute_bytes(
        const llama_model           & model,
        const llama_distilled_iface * iface,
        llama_distilled_context_t     dctx,
        size_t                      & out_bytes) {
    if (!dctx || !iface || !iface->get_footprint || !model.distilled) {
        return false;
    }
    std::lock_guard<std::mutex> lock(model.distilled->mtx);
    llama_distilled_mem_footprint fp = {};
    fp.struct_size = sizeof(fp);
    iface->get_footprint(model.distilled->handle, dctx, &fp);
    out_bytes = fp.device_compute_bytes;
    return true;
}

bool llama_distilled_can_apply_cvec(
        const llama_model         & model,
        llama_distilled_context_t   dctx) {
    if (dctx != nullptr) {
        LLAMA_LOG_ERROR("%s: control vectors are not supported on an active distilled context\n", __func__);
        return false;
    }
    if (llama_distilled_model_is_active(model)) {
        LLAMA_LOG_ERROR("%s: control vectors require loaded ggml model tensors\n", __func__);
        return false;
    }
    return true;
}

int llama_distilled_decode(
        const llama_model           & model,
        const llama_cparams         & cparams,
        const llama_distilled_iface * iface,
        llama_distilled_context_t     dctx,
        ggml_type                     type_k,
        ggml_type                     type_v,
        uint32_t                    & guard_mask,
        const llama_batch_ext       & batch_inp,
        llama_batch_allocr          & balloc,
        const llama_adapter_cvec    & cvec,
        bool                          has_lora,
        bool                          has_samplers,
        ggml_abort_callback           abort_callback,
        void                        * abort_callback_data,
        float                       * logits_dst) {
    bool has_einp       = !batch_inp.embd.empty() || !batch_inp.state.empty();
    bool has_mnd        = false;
    bool has_span       = false;
    bool has_attn_scope = false;
    for (const auto & tok : batch_inp.tokens) {
        if (tok.has_embd || tok.has_state || tok.embd_row >= 0 || tok.state_row >= 0) {
            has_einp = true;
        }
        if (tok.id == LLAMA_TOKEN_NULL && (tok.pos[1] != tok.pos[0] || tok.pos[2] != tok.pos[0] || tok.pos[3] != 0)) {
            has_mnd = true;
        }
        if (tok.span != 0) {
            has_span = true;
        }
        if (tok.attn_scope != 0) {
            has_attn_scope = true;
        }
    }
    if (has_span || has_attn_scope) {
        LLAMA_LOG_ERROR("%s: active distilled variant '%s' does not support pool spans or attention scopes\n",
                __func__, iface->name);
        return -1;
    }
    bool has_cvec = false;
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        if (cvec.tensor_for((int) il) != nullptr) {
            has_cvec = true;
            break;
        }
    }
    const bool has_nextn = cparams.embeddings_nextn || cparams.embeddings_nextn_dev;
    bool has_linp = cparams.embeddings_layer_inp_dev;
    if (!has_linp) {
        for (bool en : cparams.embeddings_layer_inp) {
            if (en) {
                has_linp = true;
                break;
            }
        }
    }
    const uint32_t cur_mask =
            ((uint32_t) (cparams.embeddings || cparams.pooling_type != LLAMA_POOLING_TYPE_NONE) << 0) |
            ((uint32_t) cparams.causal_attn << 1) |
            ((uint32_t) has_einp << 2) |
            ((uint32_t) has_mnd << 3) |
            ((uint32_t) has_lora << 4) |
            ((uint32_t) has_cvec << 5) |
            ((uint32_t) has_samplers << 6) |
            ((uint32_t) has_nextn << 7) |
            ((uint32_t) has_linp << 8);
    if (cur_mask != guard_mask) {
        const std::string cur_exec = llama_distilled_build_exec_spec(
                cparams, type_k, type_v,
                has_einp, has_mnd, has_lora, has_cvec, has_samplers);
        const std::string combined = model.distilled->model_spec + ";" + cur_exec;
        std::string reason;
        if (llama_distilled_match_spec(combined.c_str(), iface->spec, &reason) < 0) {
            LLAMA_LOG_ERROR("%s: active distilled variant '%s' rejected runtime state (%s)\n",
                    __func__, iface->name, reason.c_str());
            return -1;
        }
        guard_mask = cur_mask;
    }

    balloc.split_reset();
    // pass the full batch (<= n_batch) so each distilled plugin chunks at its own internal ubatch size
    llama_ubatch ubatch = balloc.split_simple(cparams.n_batch);
    if (ubatch.n_tokens == 0) {
        return 0;
    }
    if (abort_callback && abort_callback(abort_callback_data)) {
        return 2;
    }

    int32_t ub_outputs = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        ub_outputs += (int32_t) (ubatch.output[i] != 0);
    }

    llama_distilled_batch_view view = {};
    view.struct_size = sizeof(view);
    view.n_tokens    = (int32_t) ubatch.n_tokens;
    view.n_outputs   = ub_outputs;
    view.tokens      = ubatch.token;
    view.pos         = ubatch.pos;
    view.n_seq_id    = ubatch.n_seq_id;
    view.seq_id      = ubatch.seq_id;
    view.output      = ubatch.output;

    return iface->decode(dctx, &view, ub_outputs > 0 ? logits_dst : nullptr);
}

bool llama_distilled_has_mtp(const struct llama_context * ctx) {
    if (!ctx) {
        return false;
    }
    const auto * iface = ctx->get_distilled_iface();
    auto * dctx        = ctx->get_distilled_ctx();
    if (!dctx || !LLAMA_DISTILLED_HAS_CB(iface, mtp_draft)) {
        return false;
    }
    if (LLAMA_DISTILLED_HAS_CB(iface, has_mtp)) {
        return iface->has_mtp(dctx);
    }
    return true;
}

int32_t llama_distilled_mtp_draft(
        struct llama_context                       * ctx,
        const struct llama_distilled_mtp_draft_req * req,
        struct llama_distilled_mtp_draft_out       * out) {
    if (!llama_distilled_has_mtp(ctx) || !req || !out) {
        return -1;
    }
    return ctx->get_distilled_iface()->mtp_draft(ctx->get_distilled_ctx(), req, out);
}

void llama_distilled_mtp_accept(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        uint32_t               n_accepted) {
    if (!ctx) {
        return;
    }
    const auto * iface = ctx->get_distilled_iface();
    auto * dctx        = ctx->get_distilled_ctx();
    if (dctx && LLAMA_DISTILLED_HAS_CB(iface, mtp_accept)) {
        iface->mtp_accept(dctx, seq_id, n_accepted);
    }
}

int32_t llama_distilled_repack_model(
        const char * path_in,
        const char * path_out,
        const char * plugin_name,
        const char * options,
        bool         in_place,
        char       * out_path_buf,
        size_t       out_path_cap,
        char       * err_buf,
        size_t       err_cap) {
    auto set_err = [&](const std::string & msg) -> int32_t {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "%s", msg.c_str());
        }
        return -1;
    };

    if (!path_in || path_in[0] == '\0') {
        return set_err("path_in is empty");
    }

    const std::vector<plugin_module> modules_snapshot = snapshot_plugins();

    distilled_filter_mode env_mode = distilled_filter_mode::AUTO;
    std::regex env_rx;
    const std::string want_plugin = plugin_name ? std::string(plugin_name) : std::string();
    if (want_plugin.empty()) {
        if (!compile_env_filter(env_mode, env_rx)) {
            return set_err("distilled plugins disabled by LLAMA_DISTILLED");
        }
    }

    std::string arch;
    const llama_distilled_iface * chosen       = nullptr;
    const llama_distilled_iface * substr_match = nullptr;

    {
        gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
        gguf_context * gctx = gguf_init_from_file(path_in, gp);
        if (!gctx) {
            return set_err("failed to open GGUF header: " + std::string(path_in));
        }
        const int64_t key = gguf_find_key(gctx, "general.architecture");
        if (key >= 0 && gguf_get_kv_type(gctx, key) == GGUF_TYPE_STRING) {
            const char * s = gguf_get_val_str(gctx, key);
            if (s) {
                arch = s;
            }
        }

        if (!want_plugin.empty()) {
            for (const auto & mod : modules_snapshot) {
                for (const auto * iface : mod.variants) {
                    if (!LLAMA_DISTILLED_HAS_CB(iface, repack_model)) {
                        continue;
                    }
                    if (iface->name && want_plugin == iface->name) {
                        chosen = iface;
                        break;
                    }
                    if (!substr_match && iface->name && std::string(iface->name).find(want_plugin) != std::string::npos) {
                        substr_match = iface;
                    }
                }
                if (chosen) {
                    break;
                }
            }
            if (!chosen) {
                chosen = substr_match;
            }
        } else {
            // load metadata directly to skip backend init, distilled.layout rejection, and tensor allocation
            llama_model_params meta_params = llama_model_default_params();
            meta_params.no_alloc     = true;
            meta_params.load_mode    = LLAMA_LOAD_MODE_NONE;
            meta_params.n_gpu_layers = 0;

            std::unique_ptr<llama_model> meta_model;
            try {
                std::vector<std::string> empty_splits;
                llama_model_loader ml(
                        nullptr, nullptr, nullptr,
                        std::string(path_in), empty_splits, nullptr,
                        meta_params.load_mode,
                        /*check_tensors=*/false,
                        /*no_alloc=*/true,
                        /*load_mtp=*/false,
                        nullptr, nullptr);
                meta_model.reset(llama_model_create(ml, meta_params));
                if (!meta_model) {
                    gguf_free(gctx);
                    return set_err("failed to create model metadata object: " + std::string(path_in));
                }
                meta_model->hparams.vocab_only = false;
                meta_model->load_hparams(ml);
                meta_model->load_vocab(ml);
            } catch (const std::exception & e) {
                gguf_free(gctx);
                return set_err(std::string("failed to load GGUF model metadata: ") + e.what());
            }

            if (meta_model->hparams.n_layer_all == 0) {
                gguf_free(gctx);
                return set_err("GGUF model has zero layers: " + std::string(path_in));
            }

            const std::string arch_str = meta_model->arch_name();
            const llama_model_params probe_params = llama_model_default_params();

            auto match_repack_candidate = [&](bool load_mtp) {
                const std::string model_spec = llama_distilled_build_model_spec(*meta_model, gctx, load_mtp);
                const llama_distilled_model_sig sig = build_model_sig(*meta_model, gctx, model_spec, arch_str);
                int best_score = -1;
                for (const auto & mod : modules_snapshot) {
                    for (const auto * iface : mod.variants) {
                        if (!LLAMA_DISTILLED_HAS_CB(iface, repack_model)) {
                            continue;
                        }
                        if (env_mode == distilled_filter_mode::REGEX && !std::regex_search(iface->spec, env_rx)) {
                            continue;
                        }
                        const int score = llama_distilled_match_spec(model_spec.c_str(), iface->spec, nullptr);
                        if (score < 0) {
                            continue;
                        }
                        if (iface->probe_model && !iface->probe_model(&sig, gctx, &probe_params)) {
                            continue;
                        }
                        if (score > best_score) {
                            best_score = score;
                            chosen = iface;
                        }
                    }
                }
            };

            match_repack_candidate(false);
            if (!chosen && meta_model->hparams.n_layer_nextn > 0) {
                match_repack_candidate(true);
            }
        }

        gguf_free(gctx);
    }

    if (!chosen) {
        return set_err("no distilled plugin with repack_model matched" +
                       (want_plugin.empty() ? (" arch=" + arch) : (" plugin=" + want_plugin)));
    }

    std::string resolved_out;
    if (in_place) {
        resolved_out = path_in;
    } else if (path_out && path_out[0] != '\0') {
        resolved_out = path_out;
    } else {
        resolved_out = make_repack_sidecar_path(path_in, chosen).string();
    }
    if (out_path_buf && out_path_cap > 0) {
        std::snprintf(out_path_buf, out_path_cap, "%s", resolved_out.c_str());
    }

    std::string rep_err;
    const int32_t rc = repack_with_iface(chosen, path_in, resolved_out.c_str(), options, in_place, rep_err);
    if (rc < 0) {
        return set_err(rep_err);
    }
    return rc;
}
