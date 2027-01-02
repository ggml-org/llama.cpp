#include "llama-moe-residency.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/sysinfo.h>
#endif

namespace {

// one managed expert weight slice inside the mmap of the GGUF file
struct expert {
    uint8_t * addr = nullptr;
    size_t    size = 0; // bytes of the expert slice
    uint32_t  res  = 0; // resident pages in the last sample
    uint64_t  seen = 0; // last sample with resident pages
    uint64_t  usage = 0; // historical usage count, loaded from and saved to the usage file
    int32_t   il = -1; // layer index this expert belongs to
    int32_t   e  = -1; // expert index within the layer
    bool      pinned = false;
};

// madvise(MADV_DONTNEED) destroys anonymous memory, so only experts inside a file mapping may be managed
static std::vector<std::pair<uintptr_t, uintptr_t>> load_file_mappings() {
    std::vector<std::pair<uintptr_t, uintptr_t>> res;

    FILE * f = fopen("/proc/self/maps", "r");
    if (f == nullptr) {
        return res;
    }

    char line[512];
    while (fgets(line, sizeof(line), f)) {
        uintptr_t start = 0;
        uintptr_t last  = 0;
        char path[256] = {};
        // start-end perms offset dev inode pathname, the pathname is empty for anonymous mappings
        if (sscanf(line, "%lx-%lx %*4s %*s %*s %*s %255s", &start, &last, path) == 3 && path[0] == '/') {
            res.emplace_back(start, last);
        }
    }
    fclose(f);

    std::sort(res.begin(), res.end());

    return res;
}

static bool in_mapping(uintptr_t addr, uintptr_t last, const std::vector<std::pair<uintptr_t, uintptr_t>> & maps) {
    auto it = std::upper_bound(maps.begin(), maps.end(), std::make_pair(addr, (uintptr_t) 0));
    if (it == maps.begin()) {
        return false;
    }
    --it;
    return it->first <= addr && last <= it->second;
}

// total RAM of the system, used to clamp the budget so the pinned experts cannot cause an OOM kill
static size_t system_mem_total() {
#if defined(__linux__)
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        return (size_t) info.totalram*info.mem_unit;
    }
#endif
    return 0;
}

}

struct llama_moe_residency::impl {
    std::vector<expert> experts;
    std::vector<unsigned char> pages; // scratch buffer for mincore
    std::vector<size_t> layer_start; // [n_layers+1] start index of each layer's expert entries in experts

    size_t page = 0;

    size_t budget = 0;
    size_t pinned_bytes = 0;

    uint64_t gen = 0;

    bool can_pin = true;

    int64_t last_ms = 0;

    std::string usage_file; // sidecar file next to the model, persisted usage counts

    // stats
    uint64_t n_samples  = 0;
    uint64_t n_evicted  = 0;
    uint64_t bytes_out  = 0;

    static int64_t now_ms() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (int64_t) ts.tv_sec*1000 + ts.tv_nsec/1000000;
    }

    impl(const llama_model & model, size_t budget, const char * usage_file) : budget(budget), usage_file(usage_file ? usage_file : "") {
        page = (size_t) sysconf(_SC_PAGESIZE);

        const size_t mem_total = system_mem_total();
        if (mem_total > 0 && this->budget > mem_total/2) {
            LLAMA_LOG_WARN("%s: budget %zu MiB is more than half of the system memory, clamping to %zu MiB\n",
                "llama_moe_residency", this->budget/1024/1024, mem_total/2/1024/1024);
            this->budget = mem_total/2;
        }

        const auto maps = load_file_mappings();

        // load persisted usage counts from the sidecar file
        std::vector<uint64_t> usage;
        if (!this->usage_file.empty()) {
            std::ifstream f(usage_file, std::ios::binary);
            if (f) {
                uint64_t n = 0;
                f.read((char *) &n, sizeof(n));
                usage.resize(n);
                f.read((char *) usage.data(), n*sizeof(uint64_t));
                if (f) {
                    LLAMA_LOG_INFO("%s: loaded usage counts for %llu experts from %s\n",
                        "llama_moe_residency", (unsigned long long) n, usage_file);
                } else {
                    usage.clear();
                    LLAMA_LOG_WARN("%s: failed to read usage file %s\n", "llama_moe_residency", usage_file);
                }
            }
        }

        size_t total = 0;
        size_t seen  = 0;
        layer_start.push_back(0);
        for (const llama_layer & layer : model.layers) {
            for (const ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
                if (t == nullptr || t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                    continue;
                }
                seen++;
                const size_t sz = (size_t) t->nb[2];
                for (int64_t e = 0; e < t->ne[2]; ++e) {
                    uint8_t * addr = (uint8_t *) t->data + e*t->nb[2];
                    if (!in_mapping((uintptr_t) addr, (uintptr_t) addr + sz, maps)) {
                        // the weights are not in a file mapping (no-mmap or direct io), madvise would destroy them
                        continue;
                    }
                    expert ex;
                    ex.addr  = addr;
                    ex.size  = sz;
                    ex.il    = -1; // fixed below after layer_start is complete
                    ex.e     = (int32_t) e;
                    experts.push_back(ex);
                    total += sz;
                }
            }
            layer_start.push_back(experts.size());
        }

        // fix the layer index of each expert entry
        {
            size_t ei = 0;
            for (size_t il = 0; il + 1 < layer_start.size(); ++il) {
                for (; ei < layer_start[il + 1]; ++ei) {
                    experts[ei].il = (int32_t) il;
                }
            }
        }

        // apply persisted usage counts to the matching expert entries, one count per expert slice
        if (!usage.empty()) {
            const size_t n = std::min(usage.size(), experts.size());
            for (size_t ei = 0; ei < n; ++ei) {
                experts[ei].usage = usage[ei];
            }
        }

        if (experts.empty()) {
            // the params-fit probe loads the model with load_mode=none (anonymous buffers), stay quiet at default verbosity
            if (seen > 0) {
                LLAMA_LOG_INFO("%s: MoE expert weights are not in a file mapping (no-mmap or direct io), the residency cache is inactive\n", "llama_moe_residency");
            }
            return;
        }

        LLAMA_LOG_INFO("%s: managing %zu expert slices (%.2f GiB), pinning up to %.2f GiB of the hottest ones\n",
            "llama_moe_residency", experts.size(), total/1024.0/1024.0/1024.0, this->budget/1024.0/1024.0/1024.0);
    }

    ~impl() {
        // persist usage counts so the next startup can auto-pin the hot experts
        if (!usage_file.empty() && !experts.empty()) {
            std::ofstream f(usage_file, std::ios::binary | std::ios::trunc);
            if (f) {
                uint64_t n = (uint64_t) experts.size();
                f.write((const char *) &n, sizeof(n));
                for (const expert & ex : experts) {
                    f.write((const char *) &ex.usage, sizeof(ex.usage));
                }
                if (f) {
                    LLAMA_LOG_INFO("%s: saved usage counts for %llu experts to %s\n",
                        "llama_moe_residency", (unsigned long long) n, usage_file.c_str());
                } else {
                    LLAMA_LOG_WARN("%s: failed to write usage file %s\n", "llama_moe_residency", usage_file.c_str());
                }
            } else {
                LLAMA_LOG_WARN("%s: failed to open usage file %s for writing\n", "llama_moe_residency", usage_file.c_str());
            }
        }
        if (n_samples > 0) {
            LLAMA_LOG_INFO("%s: samples = %llu, evicted = %llu, released = %.2f GiB\n",
                "llama_moe_residency", (unsigned long long) n_samples, (unsigned long long) n_evicted, bytes_out/1024.0/1024.0/1024.0);
        }
        for (expert & ex : experts) {
            if (ex.pinned) {
                munlock(ex.addr, ex.size);
            }
        }
    }

    void record_usage(int32_t il, const int32_t * ids, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            for (expert & ex : experts) {
                if (ex.il == il && ex.e == e) {
                    ex.usage++;
                }
            }
        }
    }

    uint32_t count_resident(const expert & ex) {
        const uintptr_t start = llama_moe_residency_detail::page_out_start((uintptr_t) ex.addr, page);
        const uintptr_t last  = llama_moe_residency_detail::page_out_last((uintptr_t) ex.addr, ex.size, page);
        const size_t n = (last - start)/page;
        if (pages.size() < n) {
            pages.resize(n);
        }
        if (mincore((void *) start, n, pages.data()) != 0) {
            return 0;
        }
        uint32_t res = 0;
        for (size_t i = 0; i < n; ++i) {
            res += pages[i] & 1;
        }
        return res;
    }

    void update() {
        if (experts.empty()) {
            return;
        }

        // at most ~10 samples per second, the routing of consecutive tokens is similar so a coarse LRU still tracks the hot experts
        const int64_t now = now_ms();
        if (now - last_ms < 100) {
            return;
        }
        last_ms = now;

        gen++;
        n_samples++;

        size_t resident = 0;
        for (expert & ex : experts) {
            ex.res = count_resident(ex);
            if (ex.res > 0) {
                ex.seen = gen;
                resident += (size_t) ex.res*page;
            }
        }

        std::vector<size_t> ord(experts.size());
        for (size_t i = 0; i < ord.size(); ++i) {
            ord[i] = i;
        }

        // release the coldest experts until the resident ones fit the budget
        if (resident > budget) {
            std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return experts[a].seen < experts[b].seen; });
            for (size_t i : ord) {
                if (resident <= budget) {
                    break;
                }
                expert & ex = experts[i];
                if (ex.res == 0) {
                    continue;
                }
                if (ex.pinned) {
                    munlock(ex.addr, ex.size);
                    pinned_bytes -= ex.size;
                    ex.pinned = false;
                }
                // inward rounding keeps madvise inside the slice so the neighbor slices stay untouched
                const uintptr_t start = llama_moe_residency_detail::page_in_start((uintptr_t) ex.addr, page);
                const uintptr_t last  = llama_moe_residency_detail::page_in_last((uintptr_t) ex.addr, ex.size, page);
                if (last > start && madvise((void *) start, last - start, MADV_DONTNEED) == 0) {
                    resident -= (size_t) ex.res*page;
                    bytes_out += (size_t) ex.res*page;
                    n_evicted++;
                    ex.res = 0;
                } else {
                    LLAMA_LOG_WARN("%s: madvise(DONTNEED) failed for %p +%zu (errno = %d)\n", "llama_moe_residency", (void *) start, (size_t)(last - start), errno);
                }
            }
        }

        if (!can_pin) {
            return;
        }

        // prefetch hot experts not yet resident, to avoid page-fault stalls on next access
        {
            std::vector<llama_memory_range> prefetch_ranges;
            for (size_t i : ord) {
                expert & ex = experts[i];
                if (ex.res > 0 || ex.pinned) continue;
                if (pinned_bytes + ex.size > budget) break;
                const uintptr_t start = llama_moe_residency_detail::page_out_start((uintptr_t) ex.addr, page);
                const uintptr_t last  = llama_moe_residency_detail::page_out_last((uintptr_t) ex.addr, ex.size, page);
                prefetch_ranges.push_back({(const void *) start, last - start});
            }
            if (!prefetch_ranges.empty()) {
                llama_prefetch(prefetch_ranges);
            }
        }

        // pin the hot experts that fit the budget: historical usage first (auto-pin from the usage file),
        // then recency as tiebreaker so recently used experts are not starved
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
            if (experts[a].usage != experts[b].usage) {
                return experts[a].usage > experts[b].usage;
            }
            return experts[a].seen > experts[b].seen;
        });
        for (size_t i : ord) {
            expert & ex = experts[i];
            if (ex.res == 0 || ex.pinned) {
                continue;
            }
            if (pinned_bytes + ex.size > budget) {
                break;
            }
            if (mlock(ex.addr, ex.size) != 0) {
                can_pin = false;
                LLAMA_LOG_WARN("%s: mlock failed, the hot experts are not protected from memory pressure (raise RLIMIT_MEMLOCK, e.g. ulimit -l)\n", "llama_moe_residency");
                return;
            }
            ex.pinned = true;
            pinned_bytes += ex.size;
        }
    }
};

llama_moe_residency::llama_moe_residency(const llama_model & model, size_t budget, const char * usage_file) :
    pimpl(new impl(model, budget, usage_file)) {
}

llama_moe_residency::~llama_moe_residency() = default;

void llama_moe_residency::record_usage(int32_t il, const int32_t * ids, size_t n) {
    pimpl->record_usage(il, ids, n);
}

void llama_moe_residency::update() {
    pimpl->update();
}
