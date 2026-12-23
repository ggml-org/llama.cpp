#include "moe-fit.h"

#include "log.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include "hash/sha256/sha256.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <intrin.h>
#define MOE_FIT_X86 1
#else
#define MOE_FIT_X86 0
#endif

namespace {

constexpr uint64_t MiB = 1024ull*1024ull;
constexpr uint64_t GiB = 1024ull*MiB;

std::optional<common_moe_fit_plan> g_last_plan;
std::mutex g_last_plan_mutex;

std::string sha256_hex(const void * data, size_t size) {
    sha256_t state;
    sha256_init(&state);
    sha256_update(&state, (const unsigned char *) data, size);
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&state, digest);
    std::string out(SHA256_DIGEST_SIZE*2, '0');
    static const char * hex = "0123456789abcdef";
    for (size_t i = 0; i < SHA256_DIGEST_SIZE; ++i) {
        out[2*i + 0] = hex[digest[i] >> 4];
        out[2*i + 1] = hex[digest[i] & 15];
    }
    return out;
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

std::string sha256_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("moe fit: cannot open model file: " + path);
    }
    sha256_t state;
    sha256_init(&state);
    std::vector<char> buf(8*MiB);
    while (f) {
        f.read(buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) {
            sha256_update(&state, (const unsigned char *) buf.data(), (size_t) n);
        }
    }
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&state, digest);
    std::string out(SHA256_DIGEST_SIZE*2, '0');
    static const char * hex = "0123456789abcdef";
    for (size_t i = 0; i < SHA256_DIGEST_SIZE; ++i) {
        out[2*i + 0] = hex[digest[i] >> 4];
        out[2*i + 1] = hex[digest[i] & 15];
    }
    return out;
}

// path+size+mtime -> sha256, so an unchanged multi-GB model is hashed once
struct model_probe_index {
    struct entry {
        uint64_t size  = 0;
        int64_t  mtime = 0;
        std::string sha256;
    };
    std::map<std::string, entry> entries;
};

std::string probe_index_path(const std::string & cache_dir) {
    return (std::filesystem::path(cache_dir) / "model-probes.json").u8string();
}

model_probe_index load_probe_index(const std::string & cache_dir) {
    model_probe_index idx;
    if (cache_dir.empty()) {
        return idx;
    }
    std::ifstream f(probe_index_path(cache_dir));
    if (!f) {
        return idx;
    }
    try {
        nlohmann::json j;
        f >> j;
        for (auto it = j.begin(); it != j.end(); ++it) {
            model_probe_index::entry e;
            e.size   = it->value("size", 0ull);
            e.mtime  = it->value("mtime", 0ll);
            e.sha256 = it->value("sha256", std::string());
            idx.entries[it.key()] = e;
        }
    } catch (...) {
        // a corrupt index is only a cache miss
    }
    return idx;
}

void store_probe_index(const std::string & cache_dir, const model_probe_index & idx) {
    if (cache_dir.empty()) {
        return;
    }
    try {
        std::filesystem::create_directories(cache_dir);
        nlohmann::json j = nlohmann::json::object();
        for (const auto & [path, e] : idx.entries) {
            j[path] = {{"size", e.size}, {"mtime", e.mtime}, {"sha256", e.sha256}};
        }
        const std::string target = probe_index_path(cache_dir);
        const std::string tmp = target + ".tmp";
        {
            std::ofstream f(tmp, std::ios::trunc);
            f << j.dump(2);
        }
        std::error_code ec;
        std::filesystem::rename(tmp, target, ec);
    } catch (...) {
        // best effort
    }
}

std::string model_sha256_cached(const std::string & path, const std::string & cache_dir) {
    std::error_code ec;
    const auto size  = (uint64_t) std::filesystem::file_size(path, ec);
    const int64_t mtime = ec ? 0 : (int64_t) std::filesystem::last_write_time(path, ec).time_since_epoch().count();

    model_probe_index idx = load_probe_index(cache_dir);
    const auto it = idx.entries.find(path);
    if (it != idx.entries.end() && it->second.size == size && it->second.mtime == mtime && !it->second.sha256.empty()) {
        return it->second.sha256;
    }
    const std::string sha = sha256_file(path);
    idx.entries[path] = { size, mtime, sha };
    store_probe_index(cache_dir, idx);
    return sha;
}

// scalar or first element of an array
bool gguf_u32(gguf_context * g, const std::string & key, uint32_t & out) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) {
        return false;
    }
    const gguf_type type = gguf_get_kv_type(g, id);
    if (type == GGUF_TYPE_UINT32) {
        out = gguf_get_val_u32(g, id);
        return true;
    }
    if (type == GGUF_TYPE_INT32) {
        out = (uint32_t) gguf_get_val_i32(g, id);
        return true;
    }
    if (type == GGUF_TYPE_ARRAY) {
        const gguf_type at = gguf_get_arr_type(g, id);
        const size_t n = gguf_get_arr_n(g, id);
        if (n == 0) {
            return false;
        }
        const void * data = gguf_get_arr_data(g, id);
        if (at == GGUF_TYPE_UINT32) {
            out = ((const uint32_t *) data)[0];
            return true;
        }
        if (at == GGUF_TYPE_INT32) {
            out = (uint32_t) ((const int32_t *) data)[0];
            return true;
        }
    }
    return false;
}

std::string human_mib(uint64_t bytes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.0f MiB", (double) bytes / MiB);
    return buf;
}

std::string cpu_brand_string() {
#if MOE_FIT_X86
    char brand[49] = {0};
    for (int i = 0; i < 3; ++i) {
        int regs[4] = {0};
        __cpuid(regs, 0x80000002 + i);
        std::memcpy(brand + 16*i, regs, 16);
    }
    std::string s(brand);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    return s.empty() ? "unknown x86 CPU" : s;
#else
    return "unknown CPU";
#endif
}

std::string cpu_isa_string() {
    std::string s;
    // Query through the backend registry instead of the ggml_cpu_has_* symbols:
    // with GGML_BACKEND_DL the CPU backend lives in a runtime-loaded DLL and
    // those symbols are not linkable from common.
    ggml_backend_reg_t cpu_reg = ggml_backend_reg_by_name("CPU");
    auto get_features = cpu_reg != nullptr
            ? reinterpret_cast<ggml_backend_get_features_t>(
                    ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_get_features"))
            : nullptr;
    if (get_features != nullptr) {
        const ggml_backend_feature * feature = get_features(cpu_reg);
        for (; feature != nullptr && feature->name != nullptr; ++feature) {
            if (!s.empty()) s += ",";
            s += feature->name;
        }
    }
    return s.empty() ? "baseline" : s;
}

} // namespace

uint64_t common_moe_fit_ram_budget(uint64_t ram_available_bytes) {
    const uint64_t headroom = ram_available_bytes > COMMON_MOE_FIT_RAM_FLOOR_BYTES
            ? ram_available_bytes - COMMON_MOE_FIT_RAM_FLOOR_BYTES : 0;
    const uint64_t allowance = (std::min)(COMMON_MOE_FIT_RAM_CEILING_BYTES, headroom);
    return allowance > COMMON_MOE_FIT_RAM_HEADROOM_BYTES
            ? allowance - COMMON_MOE_FIT_RAM_HEADROOM_BYTES : 0;
}

common_moe_fit_model_facts common_moe_fit_probe_model(const std::string & path, const std::string & cache_dir) {
    common_moe_fit_model_facts f;
    f.path = path;

    std::error_code ec;
    f.file_bytes = (uint64_t) std::filesystem::file_size(path, ec);
    if (ec) {
        throw std::runtime_error("moe fit: cannot stat model file: " + path);
    }
    f.sha256 = model_sha256_cached(path, cache_dir);

    struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        throw std::runtime_error("moe fit: cannot read GGUF header: " + path);
    }
    const auto close = [&]() { gguf_free(g); };

    const int64_t arch_id = gguf_find_key(g, "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(g, arch_id) != GGUF_TYPE_STRING) {
        close();
        throw std::runtime_error("moe fit: GGUF has no general.architecture");
    }
    f.architecture = gguf_get_val_str(g, arch_id);

    uint32_t ftype = 0;
    if (gguf_u32(g, "general.file_type", ftype)) {
        f.quant = "ftype_" + std::to_string(ftype);
    } else {
        f.quant = "unknown";
    }

    gguf_u32(g, f.architecture + ".block_count", f.n_layer);
    gguf_u32(g, f.architecture + ".expert_count", f.n_expert);
    gguf_u32(g, f.architecture + ".expert_used_count", f.n_expert_used);
    gguf_u32(g, f.architecture + ".embedding_length", f.n_embd);
    gguf_u32(g, f.architecture + ".expert_feed_forward_length", f.n_ff_exp);

    // attention shape for the KV estimate
    gguf_u32(g, f.architecture + ".attention.head_count", f.n_head);
    gguf_u32(g, f.architecture + ".attention.head_count_kv", f.n_head_kv);
    gguf_u32(g, f.architecture + ".attention.key_length", f.n_embd_head_k);
    gguf_u32(g, f.architecture + ".attention.value_length", f.n_embd_head_v);
    uint32_t kv_lora = 0;
    f.mla = gguf_u32(g, f.architecture + ".attention.kv_lora_rank", kv_lora);
    if (f.n_embd_head_k == 0 && f.n_head > 0 && f.n_embd > 0) {
        f.n_embd_head_k = f.n_embd / f.n_head;
    }
    if (f.n_embd_head_v == 0) {
        f.n_embd_head_v = f.n_embd_head_k;
    }
    if (f.n_head_kv == 0) {
        f.n_head_kv = f.n_head;
    }

    uint32_t n_full = f.n_layer;
    uint32_t interval = 0;
    if (gguf_u32(g, f.architecture + ".full_attention_interval", interval) && interval > 0) {
        n_full = (f.n_layer + interval - 1) / interval;
    }
    const int64_t rec_id = gguf_find_key(g, (f.architecture + ".attention.recurrent_layers").c_str());
    if (rec_id >= 0 && gguf_get_kv_type(g, rec_id) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(g, rec_id) == GGUF_TYPE_BOOL) {
        const bool * data = (const bool *) gguf_get_arr_data(g, rec_id);
        uint32_t full = 0;
        for (size_t i = 0; i < gguf_get_arr_n(g, rec_id); ++i) {
            if (!data[i]) full++;
        }
        if (full > 0) {
            n_full = full;
        }
    }
    f.n_attn_full_layers = n_full;
    uint32_t swa = 0;
    if (gguf_u32(g, f.architecture + ".attention.sliding_window", swa) && swa > 0) {
        f.n_swa_tokens = swa;
        const int64_t sw_id = gguf_find_key(g, (f.architecture + ".attention.sliding_window_pattern").c_str());
        if (sw_id >= 0 && gguf_get_kv_type(g, sw_id) == GGUF_TYPE_ARRAY &&
                gguf_get_arr_type(g, sw_id) == GGUF_TYPE_BOOL) {
            const bool * data = (const bool *) gguf_get_arr_data(g, sw_id);
            uint32_t n_swa = 0;
            for (size_t i = 0; i < gguf_get_arr_n(g, sw_id); ++i) {
                if (data[i]) n_swa++;
            }
            f.n_attn_swa_layers  = n_swa;
            f.n_attn_full_layers = (uint32_t) gguf_get_arr_n(g, sw_id) - n_swa;
        }
    }

    // hybrid / recurrent detection: any recurrent-state or linear-attention key
    const int64_t n_kv = gguf_get_n_kv(g);
    bool has_interval = false;
    for (int64_t i = 0; i < n_kv; ++i) {
        const std::string key = gguf_get_key(g, i);
        if (!key.empty() && key[0] == '.') {
            continue; // per-layer metadata
        }
        if (key.find("recurrent") != std::string::npos ||
            key.find("ssm") != std::string::npos ||
            key.find("linear_attn") != std::string::npos ||
            key.find("full_attention_interval") != std::string::npos) {
            f.hybrid = true;
        }
        if (key.find("full_attention_interval") != std::string::npos) {
            has_interval = true;
        }
    }
    (void) has_interval;

    // expert storage: the routed FFN expert tensors (weights, biases, scales),
    // not the shared experts and not ffn_norm_exps
    const int64_t n_tensors = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        if (name.find("ffn_norm_exps") != std::string::npos || name.find("shexp") != std::string::npos) {
            continue;
        }
        if (std::regex_search(name, std::regex("\\.ffn_(up|down|gate|gate_up)_(ch)?exps\\."))) {
            f.expert_bytes += gguf_get_tensor_size(g, i);
            f.expert_tensors++;
        }
    }
    close();
    return f;
}

common_moe_fit_machine_facts common_moe_fit_probe_machine(const std::string & model_path) {
    common_moe_fit_machine_facts m;

    // GPU: the first GPU device of the backend registry (one device on this machine)
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) {
        gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (gpu) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(gpu, &free_b, &total_b);
        m.gpu_name        = ggml_backend_dev_name(gpu);
        m.gpu_description = ggml_backend_dev_description(gpu);
        m.gpu_free_bytes  = free_b;
        m.gpu_total_bytes = total_b;
    }
    // Driver version: no portable query is linked into this build. Kept as an
    // explicit component so a fingerprint written by a build that can query it
    // is never mistaken for one of ours.
    m.gpu_driver = "unavailable";

#if defined(_WIN32)
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        m.ram_total_bytes     = ms.ullTotalPhys;
        m.ram_available_bytes = ms.ullAvailPhys;
    }
    PERFORMANCE_INFORMATION pi = {};
    pi.cb = sizeof(pi);
    if (GetPerformanceInfo(&pi, sizeof(pi))) {
        m.commit_total_bytes = pi.CommitTotal * (uint64_t) pi.PageSize;
        m.commit_limit_bytes = pi.CommitLimit * (uint64_t) pi.PageSize;
    }
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long avail = sysconf(_SC_AVPHYS_PAGES);
    const long page  = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page > 0) m.ram_total_bytes = (uint64_t) pages * (uint64_t) page;
    if (avail > 0 && page > 0) m.ram_available_bytes = (uint64_t) avail * (uint64_t) page;
#endif

    m.cpu_threads = (std::max)(1u, std::thread::hardware_concurrency());
    m.cpu_model   = cpu_brand_string();
    m.cpu_isa     = cpu_isa_string();

    // disk: bounded sequential read of the model volume (the Part 2 profile is
    // private to the storage engine, so the class is measured here)
    std::error_code ec;
    const auto path = std::filesystem::path(model_path);
    const std::string root = path.root_name().u8string();
    m.volumes.push_back({ root.empty() ? std::string(".") : root, "fixed", 0.0 });
    auto & vol = m.volumes.back();
    if (!model_path.empty() && std::filesystem::exists(model_path, ec)) {
        std::ifstream f(model_path, std::ios::binary);
        if (f) {
            std::vector<char> buf(4*MiB);
            uint64_t total = 0;
            const auto t0 = std::chrono::steady_clock::now();
            while (total < 64*MiB && f) {
                f.read(buf.data(), (std::streamsize) buf.size());
                total += (uint64_t) f.gcount();
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (sec > 0 && total > 0) {
                vol.read_mib_s = (double) total / MiB / sec;
            }
        }
    }
#if defined(_WIN32)
    if (!root.empty()) {
        const std::wstring wroot(root.begin(), root.end());
        switch (GetDriveTypeW(wroot.c_str())) {
            case DRIVE_REMOVABLE: vol.drive_class = "removable"; break;
            case DRIVE_FIXED:     vol.drive_class = "fixed";     break;
            case DRIVE_REMOTE:    vol.drive_class = "network";   break;
            case DRIVE_CDROM:     vol.drive_class = "cdrom";     break;
            case DRIVE_RAMDISK:   vol.drive_class = "ramdisk";   break;
            default:              vol.drive_class = "unknown";   break;
        }
    }
#endif
    if (vol.read_mib_s >= 1500)      vol.drive_class += "+nvme-like";
    else if (vol.read_mib_s >= 300)  vol.drive_class += "+ssd-like";
    else if (vol.read_mib_s > 0)     vol.drive_class += "+hdd-like";

    std::ostringstream fp;
    fp << "gpu=" << m.gpu_name << "|vram=" << m.gpu_total_bytes
       << "|driver=" << m.gpu_driver
       << "|ram=" << m.ram_total_bytes
       << "|cpu=" << m.cpu_model
       << "|isa=" << m.cpu_isa;
    for (const auto & v : m.volumes) {
        // the drive class, not the measured rate: the rate varies with page
        // cache state and must not invalidate a plan between runs
        fp << "|vol=" << v.path << ":" << v.drive_class;
    }
    m.hardware_fingerprint = sha256_hex(fp.str());
    return m;
}

namespace {

uint64_t estimate_kv_bytes(const common_moe_fit_model_facts & model, uint32_t context) {
    if (model.n_layer == 0 || context == 0) {
        return 0;
    }
    // q8_0-like KV: 1 byte per element plus 2/32 for the scales
    const uint64_t hk = model.n_head_kv ? model.n_head_kv : (model.n_head ? model.n_head : 8);
    const uint64_t per_tok_layer = model.mla
            ? model.n_embd_head_k * 17 / 16 // compressed latent + rope part
            : hk * ((uint64_t) model.n_embd_head_k + model.n_embd_head_v) * 17 / 16;
    const uint64_t full = model.n_attn_full_layers ? model.n_attn_full_layers : model.n_layer;
    const uint64_t swa  = model.n_attn_swa_layers;
    const uint64_t swa_tokens = model.n_swa_tokens ? (std::min)((uint64_t) context, (uint64_t) model.n_swa_tokens)
                                                  : (uint64_t) context;
    return per_tok_layer * (full * context + swa * swa_tokens);
}

std::string make_plan_key(const common_moe_fit_machine_facts & machine,
        const common_moe_fit_model_facts & model, uint32_t context) {
    std::ostringstream s;
    s << machine.hardware_fingerprint << "|" << model.sha256 << "|" << model.quant << "|" << context;
    return sha256_hex(s.str());
}

} // namespace

common_moe_fit_plan common_moe_fit_make_plan(
        const common_moe_fit_machine_facts & machine,
        const common_moe_fit_model_facts & model,
        uint32_t context) {
    common_moe_fit_plan p;
    p.hardware_fingerprint = machine.hardware_fingerprint;
    p.model_sha256         = model.sha256;
    p.quant                = model.quant;
    p.context              = context;
    p.plan_key             = make_plan_key(machine, model, context);
    p.created_unix         = (uint64_t) std::time(nullptr);
    p.architecture         = model.architecture;
    p.gpu_free_bytes       = machine.gpu_free_bytes;
    p.gpu_total_bytes      = machine.gpu_total_bytes;
    p.ram_available_bytes  = machine.ram_available_bytes;
    p.ram_total_bytes      = machine.ram_total_bytes;
    p.ram_budget_bytes     = common_moe_fit_ram_budget(machine.ram_available_bytes);
    p.file_bytes           = model.file_bytes;
    p.expert_bytes         = model.expert_bytes;
    p.non_expert_bytes     = model.file_bytes > model.expert_bytes ? model.file_bytes - model.expert_bytes : 0;
    p.n_layer              = model.n_layer;
    p.n_expert             = model.n_expert;
    p.n_expert_used        = model.n_expert_used;
    p.per_expert_bytes     = (model.n_expert && model.n_layer)
            ? model.expert_bytes / ((uint64_t) model.n_expert * model.n_layer) : 0;
    p.per_layer_expert_bytes = model.n_layer ? model.expert_bytes / model.n_layer : model.expert_bytes;

    p.reasons.push_back("GPU " + machine.gpu_name + ": " + human_mib(machine.gpu_free_bytes) +
            " free of " + human_mib(machine.gpu_total_bytes));
    p.reasons.push_back("RAM: " + human_mib(machine.ram_available_bytes) + " available of " +
            human_mib(machine.ram_total_bytes) + "; planner budget " + human_mib(p.ram_budget_bytes) +
            " (14 GiB guard ceiling, 2 GiB floor, 2 GiB headroom)");

    p.kv_vram_bytes      = estimate_kv_bytes(model, context);
    p.weights_vram_bytes = p.non_expert_bytes;
    const int64_t vram_budget = (int64_t) machine.gpu_free_bytes - (int64_t) COMMON_MOE_FIT_VRAM_MARGIN_BYTES;
    int64_t surplus = vram_budget - (int64_t) (p.kv_vram_bytes + p.weights_vram_bytes);
    p.vram_surplus_bytes = surplus;
    p.reasons.push_back("VRAM: " + human_mib(machine.gpu_free_bytes) + " free - 1 GiB margin - " +
            human_mib(p.weights_vram_bytes) + " non-expert weights - " + human_mib(p.kv_vram_bytes) +
            " estimated KV at " + std::to_string(context) + " tokens => surplus " +
            (surplus >= 0 ? human_mib((uint64_t) surplus) : "-" + human_mib((uint64_t) -surplus)));

    if (model.n_expert == 0 || model.expert_bytes == 0) {
        p.fits_vram     = surplus >= 0;
        p.fits_vram_ram = true;
        p.reasons.push_back("no routed expert tensors: dense model, no MoE placement decision");
        return p;
    }

    uint64_t resident_experts = 0;
    uint64_t cache_bytes = 0;
    if (surplus > 0) {
        const uint64_t free_for_experts = (uint64_t) surplus;
        if (free_for_experts >= model.expert_bytes) {
            resident_experts = model.expert_bytes;
        } else {
            // hosts experts stay fully in RAM even when cached, so a cache is
            // only useful when not all experts can be resident; reserve a
            // quarter of the surplus for it (bounded to 2 GiB) and give the
            // rest to whole resident expert layers
            cache_bytes = std::min<uint64_t>(2048*MiB, free_for_experts / 4);
            resident_experts = free_for_experts - cache_bytes;
        }
    }
    p.fits_vram = resident_experts >= model.expert_bytes;
    p.host_expert_bytes = model.expert_bytes - resident_experts;

    // whole layers only: round the host set up to a layer
    const uint64_t per_layer = p.per_layer_expert_bytes ? p.per_layer_expert_bytes : 1;
    p.recommended_n_cpu_moe = (uint32_t) std::min<uint64_t>(model.n_layer,
            (p.host_expert_bytes + per_layer - 1) / per_layer);

    // the cache shares the VRAM surplus with the resident layers; round down to 64 MiB
    p.recommended_moe_cache_mib = (uint32_t) ((cache_bytes / MiB) / 64 * 64);

    p.reasons.push_back("experts " + human_mib(model.expert_bytes) + ": " +
            human_mib(resident_experts) + " resident on the GPU, " +
            human_mib(p.host_expert_bytes) + " host-resident (" +
            std::to_string(p.recommended_n_cpu_moe) + " of " + std::to_string(model.n_layer) +
            " layers), " + std::to_string(p.recommended_moe_cache_mib) + " MiB device cache");

    p.fits_vram_ram = p.host_expert_bytes <= p.ram_budget_bytes || p.host_expert_bytes == 0;
    p.stream_expert_bytes = p.host_expert_bytes > p.ram_budget_bytes
            ? p.host_expert_bytes - p.ram_budget_bytes : 0;
    p.needs_streaming = !p.fits_vram && !p.fits_vram_ram;
    if (p.fits_vram_ram) {
        p.reasons.push_back("all host-resident experts fit the RAM budget: no SSD streaming needed");
    } else {
        // the streamed experts are read through the page cache unless the
        // storage engine picks direct I/O, so bound how much of the RAM budget
        // the cache may grow into: half of it after a 2 GiB reserve, at least
        // 256 MiB and never more than the streamed set itself
        const uint64_t reserve = 2*GiB;
        const uint64_t room = p.ram_budget_bytes > reserve ? p.ram_budget_bytes - reserve : 0;
        p.page_cache_bound_bytes = std::min<uint64_t>(p.stream_expert_bytes,
                std::max<uint64_t>(256*MiB, room / 2));
        p.reasons.push_back(human_mib(p.stream_expert_bytes) + " of host experts exceed the RAM budget: "
                "the SSD expert tier is needed with a " + human_mib(p.page_cache_bound_bytes) +
                " page-cache bound, otherwise the CPU-expert path with a smaller context is selected");
    }
    if (p.fits_vram) {
        p.reasons.push_back("all experts fit in VRAM: keep --moe-cache-mib 0 (the cache has nothing to serve)");
        p.recommended_moe_cache_mib = 0;
    }
    return p;
}

namespace {

nlohmann::json plan_to_json(const common_moe_fit_plan & p) {
    return {
        {"schema", p.schema},
        {"hardware_fingerprint", p.hardware_fingerprint},
        {"model_sha256", p.model_sha256},
        {"quant", p.quant},
        {"context", p.context},
        {"plan_key", p.plan_key},
        {"created_unix", p.created_unix},
        {"machine", {
            {"gpu_free_bytes", p.gpu_free_bytes},
            {"gpu_total_bytes", p.gpu_total_bytes},
            {"ram_available_bytes", p.ram_available_bytes},
            {"ram_total_bytes", p.ram_total_bytes},
            {"ram_budget_bytes", p.ram_budget_bytes},
        }},
        {"model", {
            {"architecture", p.architecture},
            {"file_bytes", p.file_bytes},
            {"expert_bytes", p.expert_bytes},
            {"non_expert_bytes", p.non_expert_bytes},
            {"per_expert_bytes", p.per_expert_bytes},
            {"per_layer_expert_bytes", p.per_layer_expert_bytes},
            {"n_layer", p.n_layer},
            {"n_expert", p.n_expert},
            {"n_expert_used", p.n_expert_used},
        }},
        {"decision", {
            {"kv_vram_bytes", p.kv_vram_bytes},
            {"weights_vram_bytes", p.weights_vram_bytes},
            {"vram_surplus_bytes", p.vram_surplus_bytes},
            {"recommended_moe_cache_mib", p.recommended_moe_cache_mib},
            {"recommended_n_cpu_moe", p.recommended_n_cpu_moe},
            {"host_expert_bytes", p.host_expert_bytes},
            {"stream_expert_bytes", p.stream_expert_bytes},
            {"page_cache_bound_bytes", p.page_cache_bound_bytes},
            {"fallback_cpu_expert", p.fallback_cpu_expert},
            {"fits_vram", p.fits_vram},
            {"fits_vram_ram", p.fits_vram_ram},
            {"needs_streaming", p.needs_streaming},
            {"guard_checked", p.guard_checked},
            {"guard_agrees", p.guard_agrees},
            {"guard_reason", p.guard_reason},
        }},
        {"reasons", p.reasons},
    };
}

common_moe_fit_plan plan_from_json(const nlohmann::json & j) {
    common_moe_fit_plan p;
    p.schema               = j.value("schema", 0);
    p.hardware_fingerprint = j.value("hardware_fingerprint", std::string());
    p.model_sha256         = j.value("model_sha256", std::string());
    p.quant                = j.value("quant", std::string());
    p.context              = j.value("context", 0u);
    p.plan_key             = j.value("plan_key", std::string());
    p.created_unix         = j.value("created_unix", 0ull);
    if (j.contains("machine")) {
        const auto & m = j.at("machine");
        p.gpu_free_bytes      = m.value("gpu_free_bytes", 0ull);
        p.gpu_total_bytes     = m.value("gpu_total_bytes", 0ull);
        p.ram_available_bytes = m.value("ram_available_bytes", 0ull);
        p.ram_total_bytes     = m.value("ram_total_bytes", 0ull);
        p.ram_budget_bytes    = m.value("ram_budget_bytes", 0ull);
    }
    if (j.contains("model")) {
        const auto & m = j.at("model");
        p.architecture          = m.value("architecture", std::string());
        p.file_bytes            = m.value("file_bytes", 0ull);
        p.expert_bytes          = m.value("expert_bytes", 0ull);
        p.non_expert_bytes      = m.value("non_expert_bytes", 0ull);
        p.per_expert_bytes      = m.value("per_expert_bytes", 0ull);
        p.per_layer_expert_bytes= m.value("per_layer_expert_bytes", 0ull);
        p.n_layer               = m.value("n_layer", 0u);
        p.n_expert              = m.value("n_expert", 0u);
        p.n_expert_used         = m.value("n_expert_used", 0u);
    }
    if (j.contains("decision")) {
        const auto & d = j.at("decision");
        p.kv_vram_bytes              = d.value("kv_vram_bytes", 0ull);
        p.weights_vram_bytes         = d.value("weights_vram_bytes", 0ull);
        p.vram_surplus_bytes         = d.value("vram_surplus_bytes", 0ll);
        p.recommended_moe_cache_mib  = d.value("recommended_moe_cache_mib", 0u);
        p.recommended_n_cpu_moe      = d.value("recommended_n_cpu_moe", 0u);
        p.host_expert_bytes          = d.value("host_expert_bytes", 0ull);
        p.stream_expert_bytes        = d.value("stream_expert_bytes", 0ull);
        p.page_cache_bound_bytes     = d.value("page_cache_bound_bytes", 0ull);
        p.fallback_cpu_expert        = d.value("fallback_cpu_expert", false);
        p.fits_vram                  = d.value("fits_vram", false);
        p.fits_vram_ram              = d.value("fits_vram_ram", false);
        p.needs_streaming            = d.value("needs_streaming", false);
        p.guard_checked              = d.value("guard_checked", false);
        p.guard_agrees               = d.value("guard_agrees", false);
        p.guard_reason               = d.value("guard_reason", std::string());
    }
    if (j.contains("reasons") && j.at("reasons").is_array()) {
        for (const auto & r : j.at("reasons")) {
            p.reasons.push_back(r.get<std::string>());
        }
    }
    return p;
}

} // namespace

bool common_moe_fit_store(const std::string & dir, const common_moe_fit_plan & plan, std::string * error) {
    if (dir.empty()) {
        if (error) *error = "no plan directory";
        return false;
    }
    try {
        std::filesystem::create_directories(dir);
        const std::string target = (std::filesystem::path(dir) / (plan.plan_key + ".json")).u8string();
        const std::string tmp = target + ".tmp";
        {
            std::ofstream f(tmp, std::ios::trunc);
            if (!f) throw std::runtime_error("cannot write " + tmp);
            f << plan_to_json(plan).dump(2);
        }
        std::error_code ec;
        std::filesystem::rename(tmp, target, ec);
        if (ec) throw std::runtime_error("rename failed: " + ec.message());
        return true;
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return false;
    }
}

bool common_moe_fit_load(const std::string & dir, const std::string & plan_key,
        const common_moe_fit_machine_facts & machine, common_moe_fit_plan & plan, std::string * error) {
    if (dir.empty()) {
        if (error) *error = "no plan directory";
        return false;
    }
    try {
        const std::string path = (std::filesystem::path(dir) / (plan_key + ".json")).u8string();
        std::ifstream f(path);
        if (!f) {
            if (error) *error = "no stored plan";
            return false;
        }
        nlohmann::json j;
        f >> j;
        common_moe_fit_plan p = plan_from_json(j);
        if (p.schema != 1 || p.plan_key != plan_key) {
            if (error) *error = "stored plan does not match the key";
            return false;
        }
        if (p.hardware_fingerprint != machine.hardware_fingerprint) {
            if (error) *error = "hardware fingerprint changed";
            return false;
        }
        // automatic invalidation on a free-VRAM drop: a plan made with more free
        // memory is not valid when something else now holds the GPU
        if (machine.gpu_free_bytes + 512*MiB < p.gpu_free_bytes) {
            if (error) *error = "free VRAM dropped below the planned value";
            return false;
        }
        plan = std::move(p);
        return true;
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return false;
    }
}

uint32_t common_moe_fit_apply(const common_moe_fit_plan & plan, common_params & params,
        llama_model_params & mparams, llama_context_params & cparams) {
    // One run only: these are in-memory parameters. No preset file is read or
    // written here.
    //
    // The device MoE cache is gated on host expert placement: it caches expert
    // weights that would otherwise be copied from the host, so it has nothing
    // to serve when every expert is resident on the GPU. Host placement is
    // "forced" either by the plan itself or by the user's own -cmoe / -ncmoe
    // overrides, which the planner cannot see when it sized the surplus.
    const bool user_forced_host =
            std::any_of(params.tensor_buft_overrides.begin(), params.tensor_buft_overrides.end(),
                    [](const llama_model_tensor_buft_override & o) {
                        return o.pattern != nullptr && o.buft == ggml_backend_cpu_buffer_type();
                    });
    const uint32_t want = plan.fallback_cpu_expert ? 0 : plan.recommended_n_cpu_moe;
    const bool host_placement = want > 0 || user_forced_host;
    uint32_t cache_mib = host_placement && !plan.fallback_cpu_expert ? plan.recommended_moe_cache_mib : 0;
    if (host_placement && cache_mib == 0 && user_forced_host && plan.vram_surplus_bytes > 0) {
        // The plan saw the experts as resident because the user's overrides were
        // not part of its surplus: size the cache from the free surplus instead,
        // bounded like the planner's own reservation.
        cache_mib = (uint32_t) ((std::min<uint64_t>(2048*MiB, (uint64_t) plan.vram_surplus_bytes / 4) / MiB) / 64 * 64);
    }
    params.moe_cache_size  = (size_t) cache_mib * MiB;
    cparams.moe_cache_size = params.moe_cache_size;

    if (want == 0) {
        return 0;
    }

    // Insert the host-expert overrides before the first terminating entry,
    // keeping the terminator that the model loader expects.
    size_t term = params.tensor_buft_overrides.size();
    for (size_t i = 0; i < params.tensor_buft_overrides.size(); ++i) {
        if (params.tensor_buft_overrides[i].pattern == nullptr) {
            term = i;
            break;
        }
    }
    if (params.tensor_buft_overrides.size() < term + want + 1) {
        params.tensor_buft_overrides.resize(term + want + 1);
    }
    // keep the pattern strings alive for the lifetime of the process
    static std::list<std::string> patterns;
    for (uint32_t i = 0; i < want; ++i) {
        patterns.push_back(llm_ffn_block_regex((int) i, LLM_FFN_EXPS_REGEX));
        params.tensor_buft_overrides[term + i] = { patterns.back().c_str(), ggml_backend_cpu_buffer_type() };
    }
    params.tensor_buft_overrides[term + want] = { nullptr, nullptr };
    // the vector may have grown: re-point the model params at it
    mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
    return want;
}

void common_moe_fit_run(common_params & params, llama_model_params & mparams, llama_context_params & cparams) {
    if (!params.moe_fit_plan) {
        return;
    }
    try {
        const std::vector<std::string> paths = params.model.get_paths();
        if (paths.empty()) {
            return;
        }
        const std::string & model_path = paths.front();
        const auto machine = common_moe_fit_probe_machine(model_path);
        const auto model   = common_moe_fit_probe_model(model_path, params.moe_fit_plan_dir);
        const uint32_t context = cparams.n_ctx ? cparams.n_ctx : (std::max)(4096u, (uint32_t) params.n_ctx);

        std::string key;
        {
            std::ostringstream s;
            s << machine.hardware_fingerprint << "|" << model.sha256 << "|" << model.quant << "|" << context;
            key = sha256_hex(s.str());
        }

        common_moe_fit_plan plan;
        std::string error;
        bool reused = false;
        if (!params.moe_fit_remeasure) {
            reused = common_moe_fit_load(params.moe_fit_plan_dir, key, machine, plan, &error);
        }
        if (reused) {
            COM_INF("moe fit: reused plan %s\n", key.c_str());
        } else {
            plan = common_moe_fit_make_plan(machine, model, context);
            if (!params.moe_fit_plan_dir.empty()) {
                std::string store_error;
                if (!common_moe_fit_store(params.moe_fit_plan_dir, plan, &store_error)) {
                    COM_WRN("moe fit: could not store the plan: %s\n", store_error.c_str());
                }
            }
            COM_INF("moe fit: new plan %s (%s)\n", key.c_str(), error.empty() ? "measured" : error.c_str());
        }
        for (const auto & reason : plan.reasons) {
            COM_INF("moe fit: %s\n", reason.c_str());
        }
        if (params.moe_fit_apply) {
            const uint32_t applied_host = common_moe_fit_apply(plan, params, mparams, cparams);
            COM_INF("moe fit: applied --moe-cache-mib %u for this run only (preset unchanged)\n",
                    (unsigned) (params.moe_cache_size / MiB));
            if (plan.recommended_n_cpu_moe > 0 && !plan.fallback_cpu_expert) {
                if (applied_host == plan.recommended_n_cpu_moe) {
                    COM_INF("moe fit: applied -ncmoe %u for this run only (preset unchanged)\n",
                            applied_host);
                } else {
                    COM_WRN("moe fit: could not apply -ncmoe %u (applied %u)\n",
                            plan.recommended_n_cpu_moe, applied_host);
                }
            }
        }
        std::lock_guard<std::mutex> lock(g_last_plan_mutex);
        g_last_plan = plan;
    } catch (const std::exception & e) {
        COM_ERR("moe fit: %s\n", e.what());
    }
}

const std::optional<common_moe_fit_plan> & common_moe_fit_last_plan() {
    return g_last_plan;
}

void common_moe_fit_record_guard(const std::string & dir, bool admitted, const std::string & reason, bool fallback_cpu_expert) {
    std::lock_guard<std::mutex> lock(g_last_plan_mutex);
    if (!g_last_plan) {
        return;
    }
    g_last_plan->guard_checked = true;
    g_last_plan->guard_agrees  = admitted == g_last_plan->fits_vram_ram;
    g_last_plan->guard_reason  = reason;
    if (fallback_cpu_expert && !g_last_plan->fallback_cpu_expert) {
        g_last_plan->fallback_cpu_expert = true;
        g_last_plan->recommended_moe_cache_mib = 0;
        g_last_plan->reasons.push_back("the RAM guard refused the page-cache bound: falling back to the "
                "CPU-expert path (no device cache)");
    }
    if (!dir.empty()) {
        std::string error;
        common_moe_fit_store(dir, *g_last_plan, &error);
    }
}

std::string common_moe_fit_last_plan_json() {
    std::lock_guard<std::mutex> lock(g_last_plan_mutex);
    if (!g_last_plan) {
        return "{\"enabled\":false}";
    }
    nlohmann::json j = plan_to_json(*g_last_plan);
    j["enabled"] = true;
    return j.dump();
}
