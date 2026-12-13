#include "expert-cache.h"
#include "repack.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace q4_hex {
namespace {

static inline void cpu_relax() {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static size_t read_linux_mem_available_mb() {
#if defined(__linux__)
    std::FILE * fp = std::fopen("/proc/meminfo", "r");
    if (!fp) {
        return 0u;
    }
    char line[256];
    size_t avail_kb = 0u;
    while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long val = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            avail_kb = (size_t) val;
            break;
        }
    }
    std::fclose(fp);
    return avail_kb / 1024u;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms {};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return 0u;
    }
    return (size_t) (ms.ullAvailPhys / (1024ull * 1024ull));
#else
    return 0u;
#endif
}

} // namespace

expert_cache::~expert_cache() {
    stop_doorbell_thread();
    stop_io_pool();
    if (const char * v = std::getenv("GGML_HEXAGON_VERBOSE");
        v && std::atoi(v) > 0 &&
        (stat_hits_ + stat_misses_ + stat_ring_layers_read_ + stat_ring_layers_cached_) > 0u) {
        const uint64_t tot = stat_hits_ + stat_misses_;
        const double hit_pct = tot > 0u ? (100.0 * (double) stat_hits_ / (double) tot) : 0.0;
        std::fprintf(stderr,
                     "qwen4-hexagon: slots=%u stride=%u B hits=%llu misses=%llu (%.1f%% hit) evictions=%llu ring_read=%llu ring_cached=%llu harvested=%llu (%.1f ms)\n",
                     n_slots_, slot_stride_,
                     (unsigned long long) stat_hits_, (unsigned long long) stat_misses_,
                     hit_pct,
                     (unsigned long long) stat_evictions_,
                     (unsigned long long) stat_ring_layers_read_,
                     (unsigned long long) stat_ring_layers_cached_,
                     (unsigned long long) stat_harvested_,
                     stat_harvest_ms_);
    }
    release(0);
}

static size_t parse_cache_size_mb(const char * str) {
    if (!str || str[0] == '\0') {
        return 0u;
    }
    char * end = nullptr;
    const double val = std::strtod(str, &end);
    if (end == str || !(val > 0.0) || !std::isfinite(val)) {
        return 0u;
    }
    while (*end == ' ' || *end == '\t') {
        ++end;
    }
    double mb = val; // bare number defaults to MiB (matching ggml-hexagon parse_size)
    if (*end == 'g' || *end == 'G') {
        mb = val * 1024.0;
    } else if (*end == 'm' || *end == 'M') {
        mb = val;
    } else if (*end == 'k' || *end == 'K') {
        mb = val / 1024.0;
    }
    return (mb >= 1.0) ? (size_t) mb : 1u;
}

size_t expert_cache::select_budget_mb(uint64_t reserved_other_bytes, bool already_allocated) {
    constexpr size_t k_min_mb      = 512u;
    constexpr size_t k_max_mb      = (size_t) Q4_MAX_EXP_SLABS * 2048u;
    constexpr size_t k_os_headroom = 1536u;
    constexpr size_t k_default_res = 3686u; // ~3.6 GB hot trunk + KV/GDN/scratch

    if (const char * env_sz = std::getenv("LLAMA_DISTILLED_EXPERT_CACHE_SIZE"); env_sz && *env_sz) {
        const size_t mb = parse_cache_size_mb(env_sz);
        if (mb > 0u) {
            return std::clamp<size_t>(mb, k_min_mb, k_max_mb);
        }
    }

    const size_t avail_mb = read_linux_mem_available_mb();
    if (avail_mb == 0u) {
        return 2048u;
    }

    // When already_allocated is true, weights and io are already reflected in MemAvailable;
    // reserved_other_bytes holds remaining unallocated arenas (state/scratch/comm).
    const size_t other_mb  = (size_t) (reserved_other_bytes / (1024ull * 1024ull));
    const size_t res_mb    = already_allocated ? other_mb : std::max<size_t>(k_default_res, other_mb);
    const size_t total_res = res_mb + k_os_headroom;
    if (avail_mb <= total_res + k_min_mb) {
        return k_min_mb;
    }
    return std::clamp<size_t>(avail_mb - total_res, k_min_mb, k_max_mb);
}

bool expert_cache::init(
        const distilled_weights * weights,
        uint64_t                  reserved_other_bytes,
        bool                      no_alloc,
        std::string &             err) {
    weights_ = weights;
    if (!weights_) {
        err = "expert_cache: null weights";
        return false;
    }

    slot_stride_    = 0u;
    ring_one_bytes_ = 0u;
    ring_slab_[0]   = -1;
    ring_slab_[1]   = -1;
    ring_off_[0]    = 0u;
    ring_off_[1]    = 0u;
    pin_max_il_     = -1;
    total_units_    = 0u;
    std::memset(slab_units_, 0, sizeof(slab_units_));

    const uint32_t n_main  = std::min<uint32_t>(weights_->dir.n_layer, Q4_MAX_LAYER);
    const uint32_t n_layer = (weights_->n_exp_layers > 0u) ? weights_->n_exp_layers : n_main;
    uint32_t layer_strides[Q4_MAX_EXP_LAYER] = {};
    uint64_t layer_ring_bytes[Q4_MAX_LAYER]  = {};
    uint32_t max_stride     = 0u;
    uint32_t max_ring_il    = 0u;
    uint64_t max_ring_bytes = 0u;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t s = (uint32_t) q4_align_up(weights_->exp_layout[il].expert_stride, Q4_ODIRECT_ALIGN);
        layer_strides[il] = s;
        if (s > max_stride) {
            max_stride = s;
        }
        if (il < n_main) {
            uint64_t lb = q4_align_up64(weights_->exp_file_bytes[il], Q4_ODIRECT_ALIGN);
            if (lb == 0u) {
                lb = (uint64_t) Q4_N_EXPERT * s;
            }
            layer_ring_bytes[il] = lb;
            if (lb > max_ring_bytes) {
                max_ring_bytes = lb;
                max_ring_il    = il;
            }
        }
    }
    if (max_stride == 0u) {
        max_stride = Q4_ODIRECT_ALIGN;
    }

    // Use median layer stride as base slot unit so 1-2 high-precision layers do not bloat every slot
    uint32_t sorted_strides[Q4_MAX_EXP_LAYER];
    std::memcpy(sorted_strides, layer_strides, (size_t) n_layer * sizeof(uint32_t));
    std::sort(sorted_strides, sorted_strides + n_layer);
    slot_stride_ = (n_layer > 0u && sorted_strides[n_layer / 2u] > 0u) ? sorted_strides[n_layer / 2u] : max_stride;

    uint32_t n_big_layers = 0u;
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (layer_strides[il] > slot_stride_) {
            ++n_big_layers;
        }
    }

    constexpr size_t k_slab_max_bytes = 2048ull * 1024ull * 1024ull; // 2 GiB max per DMA-BUF slab
    big_slot_units_ = (n_big_layers > 0u && max_stride > slot_stride_)
                          ? ((max_stride + slot_stride_ - 1u) / slot_stride_)
                          : 1u;

    auto compute_units_for_cap = [&](size_t cap_bytes) -> uint32_t {
        uint32_t u = (uint32_t) (cap_bytes / slot_stride_);
        u -= (u % big_slot_units_);
        while (u > big_slot_units_ &&
               q4_align_up((size_t) u * slot_stride_, Q4_ARENA_ALIGN_2MB) > cap_bytes) {
            u -= big_slot_units_;
        }
        return u;
    };

    const uint32_t res_units_per_slab = compute_units_for_cap(k_slab_max_bytes);
    if (res_units_per_slab == 0u) {
        err = "expert_cache: expert slot stride exceeds 2 GiB slab limit";
        return false;
    }
    units_per_slab_ = res_units_per_slab;

    const size_t budget_mb    = select_budget_mb(reserved_other_bytes, /*already_allocated=*/!no_alloc);
    const size_t budget_bytes = q4_align_up(budget_mb * 1024ull * 1024ull, Q4_ARENA_ALIGN_2MB);

    // Check whether all layers' experts fit directly in <= Q4_MAX_EXP_SLABS slabs (zero-IO resident mode)
    resident_ = false;
    std::memset(layer_unit_base_, 0, sizeof(layer_unit_base_));
    std::memset(layer_unit_step_, 0, sizeof(layer_unit_step_));

    uint64_t resident_units = 0u;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t step = (layer_strides[il] > slot_stride_) ? big_slot_units_ : 1u;
        if (step > 1u && (resident_units % step) != 0u) {
            resident_units += step - (resident_units % step);
        }
        layer_unit_base_[il] = (uint32_t) resident_units;
        layer_unit_step_[il] = step;
        resident_units += (uint64_t) Q4_N_EXPERT * step;
    }

    bool allow_resident = true;
    if (const char * env_res = std::getenv("LLAMA_DISTILLED_EXPERT_RESIDENT"); env_res && *env_res) {
        allow_resident = (std::atoi(env_res) != 0);
    }

    size_t   res_bytes  = 0u;
    uint32_t res_slabs  = 0u;
    bool     res_fits   = allow_resident && (resident_units > 0u) &&
                          (resident_units <= (uint64_t) Q4_MAX_EXP_SLABS * units_per_slab_);
    if (res_fits) {
        uint64_t rem_u = resident_units;
        while (rem_u > 0u) {
            const uint32_t u = (uint32_t) std::min<uint64_t>(rem_u, units_per_slab_);
            res_bytes += q4_align_up((size_t) u * slot_stride_, Q4_ARENA_ALIGN_2MB);
            rem_u -= u;
            ++res_slabs;
        }
        res_fits = (res_slabs <= Q4_MAX_EXP_SLABS && res_bytes <= budget_bytes);
    }

    if (res_fits) {
        has_ring_      = false;
        ring_slab_[0]  = -1;
        ring_slab_[1]  = -1;
        ring_off_[0]   = 0u;
        ring_off_[1]   = 0u;
        n_slabs_       = 0u;
        total_units_   = 0u;
        bool alloc_ok  = true;
        uint64_t rem_u = resident_units;
        while (rem_u > 0u) {
            const uint32_t u          = (uint32_t) std::min<uint64_t>(rem_u, units_per_slab_);
            const size_t   this_bytes = q4_align_up((size_t) u * slot_stride_, Q4_ARENA_ALIGN_2MB);
            if (no_alloc) {
                slabs_[n_slabs_].size = this_bytes;
            } else {
                std::string slab_err;
                if (!slabs_[n_slabs_].alloc(this_bytes, /*pin_va=*/false, /*align_2mb=*/true, slab_err)) {
                    alloc_ok = false;
                    break;
                }
            }
            slab_units_[n_slabs_] = u;
            total_units_         += u;
            ++n_slabs_;
            rem_u -= u;
        }
        if (alloc_ok) {
            resident_      = true;
            n_small_slots_ = 0u;
            n_big_slots_   = 0u;
            n_slots_       = n_layer * Q4_N_EXPERT;
            if (no_alloc) {
                return true;
            }
            const auto t0 = std::chrono::steady_clock::now();
            start_io_pool();
            pread_job jobs[Q4_N_EXPERT];
            for (uint32_t il = 0; il < n_layer; ++il) {
                const uint32_t base_u = layer_unit_base_[il];
                const uint32_t step   = layer_unit_step_[il];
                const uint32_t stride = weights_->exp_layout[il].expert_stride;
                bool           ok     = true;
                if (weights_->is_vanilla_gguf) {
                    const uint32_t n_exp = weights_->exp_vanilla[il].n_experts;
                    size_t         nj    = 0u;
                    for (uint32_t e = 0; e < n_exp; ++e) {
                        jobs[nj++] = { k_invalid_file_handle, false, unit_ptr(base_u + e * step), 0u, 0u, 0u, 2u, 0u, (uint16_t) il, (uint16_t) e, 1u };
                    }
                    ok = dispatch_pread_jobs(jobs, nj);
                } else {
                    const auto &   df     = weights_->files[weights_->exp_file_idx[il]];
                    const uint64_t f_base = weights_->exp_file_off[il];
                    if (stride == step * slot_stride_) {
                        uint32_t e = 0u;
                        while (e < Q4_N_EXPERT && ok) {
                            const uint32_t u0       = base_u + e * step;
                            const uint32_t in_slab  = u0 % units_per_slab_;
                            const uint32_t max_run  = (units_per_slab_ - in_slab) / step;
                            const uint32_t run_exps = std::min<uint32_t>(Q4_N_EXPERT - e, max_run);
                            const uint32_t per_thr  = std::max<uint32_t>(1u, (run_exps + n_io_threads_ - 1u) / n_io_threads_);
                            size_t         nj       = 0u;
                            for (uint32_t off = 0u; off < run_exps; off += per_thr) {
                                const uint32_t cnt = std::min<uint32_t>(per_thr, run_exps - off);
                                const uint32_t e0  = e + off;
                                jobs[nj++] = {
                                    df.fd, df.is_direct,
                                    unit_ptr(base_u + e0 * step),
                                    (size_t) cnt * stride,
                                    f_base + (uint64_t) e0 * stride,
                                    0u, 0u, 0u, (uint16_t) il, (uint16_t) e0, (uint16_t) cnt
                                };
                            }
                            ok = dispatch_pread_jobs(jobs, nj);
                            e += run_exps;
                        }
                    } else {
                        size_t nj = 0u;
                        for (uint32_t e = 0; e < Q4_N_EXPERT; ++e) {
                            jobs[nj++] = {
                                df.fd, df.is_direct,
                                unit_ptr(base_u + e * step),
                                (size_t) stride,
                                f_base + (uint64_t) e * stride,
                                0u, 0u, 0u, (uint16_t) il, (uint16_t) e, 1u
                            };
                        }
                        ok = dispatch_pread_jobs(jobs, nj);
                    }
                }
                if (!ok) {
                    release(0);
                    err = "expert_cache: resident preload failed on layer " + std::to_string(il);
                    return false;
                }
            }
            stop_io_pool();
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (const char * v = std::getenv("GGML_HEXAGON_VERBOSE"); v && std::atoi(v) > 0) {
                std::fprintf(stderr, "qwen4-hexagon: resident experts=%.1f MiB (%u slabs, %u layers, %u experts) preloaded in %.2f s\n",
                             (double) total_bytes() / (1024.0 * 1024.0), n_slabs_, n_layer, n_slots_, sec);
            }
            return true;
        }
        // Partial slab alloc failure -> release and fall back to LRU cache mode
        release(0);
    }

    // Streaming mode: allocate all budget bytes into slabs_[] and alias the 2 ring buffers onto the tail
    const uint32_t n_target_slabs = std::clamp<uint32_t>(
        (uint32_t) ((budget_bytes + k_slab_max_bytes - 1u) / k_slab_max_bytes),
        1u, Q4_MAX_EXP_SLABS);
    const size_t bal_slab_bytes = std::min<size_t>(
        k_slab_max_bytes,
        (budget_bytes / n_target_slabs) & ~(size_t) (Q4_ARENA_ALIGN_2MB - 1u));
    const uint32_t bal_units = compute_units_for_cap(bal_slab_bytes);
    units_per_slab_ = (bal_units >= big_slot_units_) ? bal_units : res_units_per_slab;

    size_t rem_bytes = budget_bytes;
    total_units_     = 0u;
    n_slabs_         = 0u;

    while (n_slabs_ < n_target_slabs && rem_bytes >= (size_t) big_slot_units_ * slot_stride_) {
        uint32_t this_units = std::min<uint32_t>(units_per_slab_, (uint32_t) (rem_bytes / slot_stride_));
        this_units -= (this_units % big_slot_units_);
        while (this_units > big_slot_units_ &&
               q4_align_up((size_t) this_units * slot_stride_, Q4_ARENA_ALIGN_2MB) > std::min(rem_bytes, k_slab_max_bytes)) {
            this_units -= big_slot_units_;
        }
        if (this_units == 0u) {
            break;
        }
        const size_t this_bytes = q4_align_up((size_t) this_units * slot_stride_, Q4_ARENA_ALIGN_2MB);
        if (no_alloc) {
            slabs_[n_slabs_].size = this_bytes;
        } else {
            std::string slab_err;
            if (!slabs_[n_slabs_].alloc(this_bytes, /*pin_va=*/false, /*align_2mb=*/true, slab_err)) {
                if (n_slabs_ == 0u) {
                    has_ring_ = false;
                    err       = slab_err;
                    return false;
                }
                if (const char * v = std::getenv("GGML_HEXAGON_VERBOSE"); v && std::atoi(v) > 0) {
                    std::fprintf(stderr, "qwen4-hexagon: expert_cache stopped at %u slabs (%.1f MiB): %s\n",
                                 n_slabs_, (double) total_bytes() / (1024.0 * 1024.0), slab_err.c_str());
                }
                break;
            }
        }
        slab_units_[n_slabs_] = this_units;
        total_units_         += this_units;
        ++n_slabs_;
        rem_bytes = (rem_bytes > this_bytes) ? (rem_bytes - this_bytes) : 0u;
    }

    if (n_big_layers > 0u && max_stride > slot_stride_) {
        const uint32_t n_small_layers = n_layer - n_big_layers;
        const uint32_t denom          = n_small_layers + n_big_layers * big_slot_units_;
        uint32_t want_big = (denom > 0u) ? (uint32_t) (((uint64_t) total_units_ * n_big_layers) / denom) : 0u;
        want_big = std::max<uint32_t>(want_big, std::min<uint32_t>(Q4_MAX_UNIQUE_EXPS, n_big_layers * Q4_N_EXPERT));
        want_big = std::min<uint32_t>(want_big, n_big_layers * Q4_N_EXPERT);
        const uint32_t max_big = (total_units_ > Q4_MAX_UNIQUE_EXPS) ? ((total_units_ - Q4_MAX_UNIQUE_EXPS) / big_slot_units_) : 0u;
        n_big_slots_   = std::min(want_big, max_big);
        n_small_slots_ = total_units_ - n_big_slots_ * big_slot_units_;
    } else {
        n_big_slots_   = 0u;
        n_small_slots_ = total_units_;
    }
    n_slots_ = n_small_slots_ + n_big_slots_;

    if (n_big_layers > 0u && n_big_slots_ < Q4_MAX_UNIQUE_EXPS) {
        if (!no_alloc) {
            release(0);
        }
        err = "expert_cache: insufficient budget for big-layer expert pool (" +
              std::to_string(n_big_slots_) + " slots < " + std::to_string(Q4_MAX_UNIQUE_EXPS) + " required)";
        return false;
    }
    if (n_layer > n_big_layers && n_small_slots_ < Q4_MAX_UNIQUE_EXPS) {
        if (!no_alloc) {
            release(0);
        }
        err = "expert_cache: insufficient budget for small-layer expert pool (" +
              std::to_string(n_small_slots_) + " slots < " + std::to_string(Q4_MAX_UNIQUE_EXPS) + " required)";
        return false;
    }

    const size_t total_alloc_bytes = total_bytes();

    auto configure_ring = [&](bool big_at_tail, int32_t excl_il) {
        if (n_big_slots_ == 0u || big_at_tail) {
            small_unit_base_ = 0u;
            big_unit_base_   = n_small_slots_;
        } else {
            big_unit_base_   = 0u;
            small_unit_base_ = n_big_slots_ * big_slot_units_;
        }

        uint64_t need_ring = 0u;
        for (uint32_t il = 0u; il < n_main; ++il) {
            if ((int32_t) il != excl_il && layer_ring_bytes[il] > need_ring) {
                need_ring = layer_ring_bytes[il];
            }
        }
        const uint64_t r_bytes = q4_align_up64(need_ring, Q4_ODIRECT_ALIGN);
        const uint32_t r_units = (r_bytes > 0u) ? (uint32_t) ((r_bytes + slot_stride_ - 1u) / slot_stride_) : 0u;

        has_ring_       = false;
        ring_slab_[0]   = -1;
        ring_slab_[1]   = -1;
        ring_off_[0]    = 0u;
        ring_off_[1]    = 0u;
        ring_one_bytes_ = 0u;
        ring_tail_unit_ = total_units_;

        if (n_slabs_ > 0u && r_units > 0u && total_alloc_bytes >= 2u * r_bytes + 448ull * 1024ull * 1024ull) {
            const uint32_t last       = n_slabs_ - 1u;
            const uint32_t last_units = slab_units_[last];
            const uint32_t last_ubase = last * units_per_slab_;

            if (last_units >= 2u * r_units) {
                has_ring_       = true;
                ring_slab_[0]   = (int32_t) last;
                ring_slab_[1]   = (int32_t) last;
                ring_off_[0]    = (uint64_t) (last_units - 2u * r_units) * slot_stride_;
                ring_off_[1]    = (uint64_t) (last_units - 1u * r_units) * slot_stride_;
                ring_tail_unit_ = last_ubase + (last_units - 2u * r_units);
            } else if (n_slabs_ >= 2u && last_units >= r_units && units_per_slab_ >= r_units) {
                has_ring_       = true;
                ring_slab_[0]   = (int32_t) (last - 1u);
                ring_slab_[1]   = (int32_t) last;
                ring_off_[0]    = (uint64_t) (units_per_slab_ - r_units) * slot_stride_;
                ring_off_[1]    = 0u;
                ring_tail_unit_ = last_ubase - r_units;
            } else if (n_slabs_ >= 2u && last_units < r_units && units_per_slab_ >= 2u * r_units) {
                has_ring_       = true;
                ring_slab_[0]   = (int32_t) (last - 1u);
                ring_slab_[1]   = (int32_t) (last - 1u);
                ring_off_[0]    = (uint64_t) (units_per_slab_ - 2u * r_units) * slot_stride_;
                ring_off_[1]    = (uint64_t) (units_per_slab_ - 1u * r_units) * slot_stride_;
                ring_tail_unit_ = last_ubase - 2u * r_units;
            }
            if (has_ring_) {
                ring_one_bytes_ = (uint64_t) r_units * slot_stride_;
            }
        }

        if (!has_ring_) {
            n_small_non_ring_ = n_small_slots_;
            n_big_non_ring_   = n_big_slots_;
        } else {
            n_small_non_ring_ = (small_unit_base_ >= ring_tail_unit_)
                ? 0u
                : std::min<uint32_t>(n_small_slots_, ring_tail_unit_ - small_unit_base_);
            n_big_non_ring_ = (big_unit_base_ >= ring_tail_unit_)
                ? 0u
                : std::min<uint32_t>(n_big_slots_, (ring_tail_unit_ - big_unit_base_) / big_slot_units_);
        }
    };

    // Test both pool orderings and outlier max-ring layer pinning to maximize non-ring Bresenham cache
    bool     best_big_at_tail = true;
    int32_t  best_pin_max_il  = -1;
    uint64_t best_score       = 0u;
    bool     found_ring       = false;
    const uint32_t n_cands    = (n_big_slots_ > 0u) ? 2u : 1u;
    const bool l0_is_big      = (n_main > 0u) && is_big_layer(0u);
    const bool max_is_big     = (n_main > 0u) && is_big_layer(max_ring_il);

    for (uint32_t c = 0u; c < n_cands; ++c) {
        const bool cand_big_tail = (c == 0u);
        int32_t    cand_pin      = -1;
        if (n_main > 1u) {
            configure_ring(cand_big_tail, (int32_t) max_ring_il);
            const uint32_t max_nr = max_is_big ? n_big_non_ring_ : n_small_non_ring_;
            if (has_ring_ && max_nr >= Q4_N_EXPERT) {
                cand_pin = (int32_t) max_ring_il;
            } else {
                configure_ring(cand_big_tail, -1);
            }
        } else {
            configure_ring(cand_big_tail, -1);
        }
        if (!has_ring_) {
            continue;
        }
        const uint32_t cap_s = n_small_non_ring_ / Q4_N_EXPERT;
        const uint32_t cap_b = n_big_non_ring_   / Q4_N_EXPERT;
        const uint64_t cached_bytes =
            (uint64_t) cap_s * Q4_N_EXPERT * slot_stride_ +
            (uint64_t) cap_b * Q4_N_EXPERT * big_slot_units_ * slot_stride_;
        const uint32_t cap_l0  = l0_is_big  ? cap_b : cap_s;
        const uint32_t cap_max = max_is_big ? cap_b : cap_s;
        const bool both_ok = (l0_is_big == max_is_big) ? (cap_l0 >= 2u) : (cap_l0 >= 1u && cap_max >= 1u);
        const uint64_t score = cached_bytes + (both_ok ? (512ull * 1024ull * 1024ull) : 0ull);
        if (!found_ring || score > best_score) {
            found_ring       = true;
            best_score       = score;
            best_big_at_tail = cand_big_tail;
            best_pin_max_il  = cand_pin;
        }
    }

    if (found_ring) {
        pin_max_il_ = best_pin_max_il;
        configure_ring(best_big_at_tail, pin_max_il_);
    } else {
        pin_max_il_ = -1;
        configure_ring(true, -1);
    }

    if (no_alloc) {
        return true;
    }

    for (uint32_t l = 0; l < Q4_MAX_EXP_LAYER; ++l) {
        ring_layer_base_slot_[l] = -1;
        ring_plan_cache_[l]      = false;
        for (uint32_t e = 0; e < Q4_N_EXPERT; ++e) {
            slot_of_[l][e] = -1;
        }
    }

    // Bresenham evenly-spaced full-layer slab caching per pool (both repacked and vanilla GGUFs)
    uint32_t n_plan_cached = 0u;
    if (has_ring_) {
        uint32_t cap_small = n_small_non_ring_ / Q4_N_EXPERT;
        uint32_t cap_big   = n_big_non_ring_   / Q4_N_EXPERT;
        if (pin_max_il_ >= 0 && (uint32_t) pin_max_il_ < n_main) {
            if (is_big_layer((uint32_t) pin_max_il_)) {
                if (cap_big > 0u) {
                    ring_plan_cache_[pin_max_il_] = true;
                    --cap_big;
                    ++n_plan_cached;
                }
            } else {
                if (cap_small > 0u) {
                    ring_plan_cache_[pin_max_il_] = true;
                    --cap_small;
                    ++n_plan_cached;
                }
            }
        }
        uint32_t tot_small = 0u;
        uint32_t tot_big   = 0u;
        for (uint32_t il = 0u; il < n_main; ++il) {
            if (ring_plan_cache_[il]) {
                continue;
            }
            if (is_big_layer(il)) {
                ++tot_big;
            } else {
                ++tot_small;
            }
        }
        uint32_t idx_small  = 0u;
        uint32_t idx_big    = 0u;
        uint32_t pick_small = 0u;
        uint32_t pick_big   = 0u;
        for (uint32_t il = 0u; il < n_main; ++il) {
            if (ring_plan_cache_[il]) {
                continue;
            }
            if (is_big_layer(il)) {
                if (pick_big < cap_big && pick_big * tot_big < (idx_big + 1u) * cap_big) {
                    ring_plan_cache_[il] = true;
                    ++pick_big;
                    ++n_plan_cached;
                }
                ++idx_big;
            } else {
                if (pick_small < cap_small && pick_small * tot_small < (idx_small + 1u) * cap_small) {
                    ring_plan_cache_[il] = true;
                    ++pick_small;
                    ++n_plan_cached;
                }
                ++idx_small;
            }
        }
    }

    if (const char * v = std::getenv("GGML_HEXAGON_VERBOSE"); v && std::atoi(v) > 0) {
        std::fprintf(stderr,
                     "qwen4-hexagon: init cache=%.1f MiB (%u slabs, %u units/slab) ring=%.1f MiB (aliased, has_ring=%d, bresenham=%u/%u, pin_max=%d) small_slots=%u (%u non-ring) big_slots=%u (%u non-ring, x%u units) base_stride=%u B max_stride=%u B big_layers=%u/%u\n",
                     (double) total_alloc_bytes / (1024.0 * 1024.0), n_slabs_, units_per_slab_,
                     has_ring_ ? (double) (2u * ring_one_bytes_) / (1024.0 * 1024.0) : 0.0,
                     has_ring_ ? 1 : 0, n_plan_cached, n_main, pin_max_il_,
                     n_small_slots_, n_small_non_ring_, n_big_slots_, n_big_non_ring_, big_slot_units_,
                     slot_stride_, max_stride, n_big_layers, n_layer);
    }

    slot_layer_.assign(n_slots_, 0xFFFFu);
    slot_exp_.assign(n_slots_, 0xFFFFu);
    clock_ref_.assign(n_slots_, 0u);
    slot_pin_gen_.assign(n_slots_, 0u);
    free_slots_small_.clear();
    free_slots_big_.clear();
    clock_hand_         = 0u;
    next_free_slot_     = 0u;
    big_clock_hand_     = 0u;
    big_next_free_slot_ = 0u;
    pinned_gen_         = 0u;

    start_io_pool();
    start_doorbell_thread();
    return true;
}

bool expert_cache::map_to_domains(const int * domains, const uint64_t * handles, uint32_t n_npu, std::string & err) {
    for (uint32_t s = 0; s < n_slabs_; ++s) {
        for (uint32_t r = 0; r < n_npu; ++r) {
            const uint64_t h = handles ? handles[r] : 0u;
            if (!slabs_[s].map_to_domain(domains[r], h, err)) {
                return false;
            }
        }
    }
    return true;
}

bool expert_cache::map_to_domain(int domain, uint64_t htp_handle, std::string & err) {
    return map_to_domains(&domain, &htp_handle, 1u, err);
}

size_t expert_cache::total_bytes() const {
    size_t tot = 0u;
    for (uint32_t s = 0; s < n_slabs_; ++s) {
        tot += slabs_[s].size;
    }
    return tot;
}

uint32_t expert_cache::slot_to_unit(uint32_t s) const {
    return (s < n_small_slots_)
        ? (small_unit_base_ + s)
        : (big_unit_base_ + (s - n_small_slots_) * big_slot_units_);
}

uint8_t * expert_cache::unit_ptr(uint32_t u) const {
    const uint32_t slab    = u / units_per_slab_;
    const uint32_t in_slab = u % units_per_slab_;
    return slabs_[slab].base + (size_t) in_slab * slot_stride_;
}

uint8_t * expert_cache::ring_ptr(uint32_t idx) const {
    const int32_t sb = ring_slab_[idx & 1u];
    if (sb < 0 || (uint32_t) sb >= n_slabs_ || !slabs_[sb].base) {
        return nullptr;
    }
    return slabs_[sb].base + ring_off_[idx & 1u];
}

bool expert_cache::is_big_layer(uint32_t il) const {
    return (n_big_slots_ > 0u && weights_ && weights_->exp_layout[il].expert_stride > slot_stride_);
}

void expert_cache::release_all(const uint64_t * handles, uint32_t n_handles) {
    stop_doorbell_thread();
    stop_io_pool();
    for (uint32_t s = 0; s < n_slabs_; ++s) {
        slabs_[s].release_all(handles, n_handles);
        slab_units_[s] = 0u;
    }
    n_slabs_        = 0u;
    total_units_    = 0u;
    ring_slab_[0]   = -1;
    ring_slab_[1]   = -1;
    ring_off_[0]    = 0u;
    ring_off_[1]    = 0u;
    ring_one_bytes_ = 0u;
    free_slots_small_.clear();
    free_slots_big_.clear();
    has_ring_ = false;
    resident_ = false;
}

void expert_cache::release(uint64_t htp_handle) {
    if (htp_handle != 0u) {
        release_all(&htp_handle, 1u);
    } else {
        release_all(nullptr, 0u);
    }
}

bool expert_cache::exec_pread_job(const pread_job & j) const {
    if (j.vanilla_mode == 0u) {
        return pread_direct_exact(j.fd, j.is_direct, j.dst, j.nbytes, j.file_off);
    }
    if (j.vanilla_mode == 4u) {
        std::memcpy(j.dst, j.src, j.nbytes);
        return true;
    }
    const auto & vs  = weights_->exp_vanilla[j.layer];
    const auto & lay = weights_->exp_layout[j.layer];

    if (j.vanilla_mode == 1u) {
        const vanilla_exp_tensor & vt   = (j.vanilla_role == 0u) ? vs.gate : ((j.vanilla_role == 1u) ? vs.up : vs.down);
        const uint32_t             doff = (j.vanilla_role == 0u) ? lay.gate_off : ((j.vanilla_role == 1u) ? lay.up_off : lay.down_off);
        const auto &               df   = weights_->files[vt.file_idx];
        const uint8_t *            raw  = pread_direct_aligned_view(
            df.fd, df.is_direct, (size_t) vt.slice_bytes,
            vt.file_off + (uint64_t) j.exp_begin * vt.slice_bytes);
        if (!raw) {
            return false;
        }
        return repack_2d_to_htp(j.dst + doff, raw, vt.ggml_type, (int64_t) vt.ne0, (int64_t) vt.ne1);
    }

    const bool   to_cache = (j.vanilla_mode == 3u);
    const size_t stride   = (size_t) lay.expert_stride;
    constexpr uint32_t k_batch = 4u;

    const auto & df_g = weights_->files[vs.gate.file_idx];
    const auto & df_u = weights_->files[vs.up.file_idx];
    const auto & df_d = weights_->files[vs.down.file_idx];

    for (uint32_t off_e = 0u; off_e < j.exp_count; off_e += k_batch) {
        const uint32_t cur = std::min<uint32_t>(k_batch, (uint32_t) j.exp_count - off_e);
        const uint32_t e0  = (uint32_t) j.exp_begin + off_e;

        // 1. gate
        const uint8_t * raw_g = pread_direct_aligned_view(
            df_g.fd, df_g.is_direct, (size_t) (cur * vs.gate.slice_bytes),
            vs.gate.file_off + (uint64_t) e0 * vs.gate.slice_bytes);
        if (!raw_g) {
            return false;
        }
        for (uint32_t k = 0u; k < cur; ++k) {
            uint8_t * dst_e = to_cache
                ? unit_ptr(j.base_unit + (e0 + k) * j.unit_step)
                : (j.dst + (size_t) (off_e + k) * stride);
            if (!repack_2d_to_htp(dst_e + lay.gate_off, raw_g + (size_t) (k * vs.gate.slice_bytes),
                                  vs.gate.ggml_type, (int64_t) vs.gate.ne0, (int64_t) vs.gate.ne1)) {
                return false;
            }
        }

        // 2. up
        const uint8_t * raw_u = pread_direct_aligned_view(
            df_u.fd, df_u.is_direct, (size_t) (cur * vs.up.slice_bytes),
            vs.up.file_off + (uint64_t) e0 * vs.up.slice_bytes);
        if (!raw_u) {
            return false;
        }
        for (uint32_t k = 0u; k < cur; ++k) {
            uint8_t * dst_e = to_cache
                ? unit_ptr(j.base_unit + (e0 + k) * j.unit_step)
                : (j.dst + (size_t) (off_e + k) * stride);
            if (!repack_2d_to_htp(dst_e + lay.up_off, raw_u + (size_t) (k * vs.up.slice_bytes),
                                  vs.up.ggml_type, (int64_t) vs.up.ne0, (int64_t) vs.up.ne1)) {
                return false;
            }
        }

        // 3. down
        const uint8_t * raw_d = pread_direct_aligned_view(
            df_d.fd, df_d.is_direct, (size_t) (cur * vs.down.slice_bytes),
            vs.down.file_off + (uint64_t) e0 * vs.down.slice_bytes);
        if (!raw_d) {
            return false;
        }
        for (uint32_t k = 0u; k < cur; ++k) {
            uint8_t * dst_e = to_cache
                ? unit_ptr(j.base_unit + (e0 + k) * j.unit_step)
                : (j.dst + (size_t) (off_e + k) * stride);
            if (!repack_2d_to_htp(dst_e + lay.down_off, raw_d + (size_t) (k * vs.down.slice_bytes),
                                  vs.down.ggml_type, (int64_t) vs.down.ne0, (int64_t) vs.down.ne1)) {
                return false;
            }
        }
    }
    return true;
}

void expert_cache::start_io_pool() {
    if (io_pool_started_) {
        return;
    }
    n_io_threads_ = (weights_ && weights_->is_vanilla_gguf) ? 12u : 8u;
    if (const char * env_t = std::getenv("LLAMA_DISTILLED_IO_THREADS"); env_t && *env_t) {
        const long v = std::atol(env_t);
        if (v > 0) {
            n_io_threads_ = std::clamp<uint32_t>((uint32_t) v, 1u, k_max_io_threads);
        }
    }
    io_quit_ = false;
    for (uint32_t t = 0; t < n_io_threads_; ++t) {
        io_threads_[t] = std::thread([this]() {
            uint64_t seen_epoch = 0u;
            for (;;) {
                const pread_job * jobs      = nullptr;
                size_t            n_jobs    = 0u;
                q4_exp_doorbell * notify_db = nullptr;
                {
                    std::unique_lock<std::mutex> lk(io_mtx_);
                    io_cv_start_.wait(lk, [&]() { return io_quit_ || io_epoch_ != seen_epoch; });
                    if (io_quit_) {
                        return;
                    }
                    seen_epoch = io_epoch_;
                    jobs       = io_jobs_;
                    n_jobs     = io_n_jobs_;
                    notify_db  = io_notify_db_;
                }

                for (;;) {
                    const size_t idx = io_next_job_.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= n_jobs) {
                        break;
                    }
                    const pread_job & j = jobs[idx];
                    const bool job_ok = exec_pread_job(j);
                    if (!job_ok) {
                        io_failed_.store(true, std::memory_order_relaxed);
                        if (notify_db) {
                            __atomic_store_n(&notify_db->io_error, 1u, __ATOMIC_RELEASE);
                        }
                    } else if (notify_db) {
                        const bool use_rem  = (j.vanilla_mode == 1u) || (j.exp_count > 1u);
                        const bool exp_done = !use_rem ||
                            (io_miss_rem_[j.req_idx].fetch_sub(1u, std::memory_order_acq_rel) == 1u);
                        if (exp_done && !io_failed_.load(std::memory_order_relaxed)) {
                            if (j.req_idx < 32u) {
                                __atomic_fetch_or(&notify_db->miss_ready_lo, 1u << j.req_idx, __ATOMIC_RELEASE);
                            } else {
                                __atomic_fetch_or(&notify_db->miss_ready_hi, 1u << (j.req_idx - 32u), __ATOMIC_RELEASE);
                            }
                        }
                    }
                }

                {
                    std::lock_guard<std::mutex> lk(io_mtx_);
                    ++io_done_workers_;
                    if (io_done_workers_ == n_io_threads_) {
                        io_cv_done_.notify_one();
                    }
                }
            }
        });
    }
    io_pool_started_ = true;
}

void expert_cache::stop_io_pool() {
    if (!io_pool_started_) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        io_quit_ = true;
    }
    io_cv_start_.notify_all();
    for (uint32_t t = 0; t < n_io_threads_; ++t) {
        if (io_threads_[t].joinable()) {
            io_threads_[t].join();
        }
    }
    io_pool_started_ = false;
}

bool expert_cache::dispatch_pread_jobs(const pread_job * jobs, size_t n_jobs, q4_exp_doorbell * notify_db) {
    if (n_jobs == 0u) {
        return true;
    }
    if (!io_pool_started_ || n_jobs == 1u) {
        bool ok = true;
        for (size_t i = 0; i < n_jobs; ++i) {
            const pread_job & j = jobs[i];
            if (!exec_pread_job(j)) {
                ok = false;
                if (notify_db) {
                    __atomic_store_n(&notify_db->io_error, 1u, __ATOMIC_RELEASE);
                }
            } else if (notify_db) {
                const bool use_rem  = (j.vanilla_mode == 1u) || (j.exp_count > 1u);
                const bool exp_done = !use_rem ||
                    (io_miss_rem_[j.req_idx].fetch_sub(1u, std::memory_order_acq_rel) == 1u);
                if (exp_done && ok) {
                    if (j.req_idx < 32u) {
                        __atomic_fetch_or(&notify_db->miss_ready_lo, 1u << j.req_idx, __ATOMIC_RELEASE);
                    } else {
                        __atomic_fetch_or(&notify_db->miss_ready_hi, 1u << (j.req_idx - 32u), __ATOMIC_RELEASE);
                    }
                }
            }
        }
        return ok;
    }

    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        io_jobs_         = jobs;
        io_n_jobs_       = n_jobs;
        io_notify_db_    = notify_db;
        io_next_job_.store(0u, std::memory_order_relaxed);
        io_failed_.store(false, std::memory_order_relaxed);
        io_done_workers_ = 0u;
        ++io_epoch_;
    }
    io_cv_start_.notify_all();

    {
        std::unique_lock<std::mutex> lk(io_mtx_);
        io_cv_done_.wait(lk, [&]() { return io_done_workers_ == n_io_threads_; });
    }
    return !io_failed_.load(std::memory_order_relaxed);
}

uint32_t expert_cache::alloc_or_evict_slot(uint16_t layer, uint16_t exp_id) {
    const bool is_big        = is_big_layer(layer);
    const uint32_t pool_base = is_big ? n_small_slots_ : 0u;
    const uint32_t pool_len  = is_big ? n_big_slots_   : n_small_slots_;
    uint32_t &     next_free = is_big ? big_next_free_slot_ : next_free_slot_;
    uint32_t &     hand      = is_big ? big_clock_hand_     : clock_hand_;
    auto &         free_vec  = is_big ? free_slots_big_     : free_slots_small_;

    if (next_free < pool_len) {
        const uint32_t s = pool_base + next_free++;
        slot_layer_[s] = layer;
        slot_exp_[s]   = exp_id;
        clock_ref_[s]  = 1u;
        slot_of_[layer][exp_id] = (int32_t) s;
        return s;
    }

    if (!free_vec.empty()) {
        const uint32_t s = free_vec.back();
        free_vec.pop_back();
        slot_layer_[s] = layer;
        slot_exp_[s]   = exp_id;
        clock_ref_[s]  = 1u;
        slot_of_[layer][exp_id] = (int32_t) s;
        return s;
    }

    // 4-bit saturating LFU-CLOCK eviction, skipping slots pinned by active request
    for (;;) {
        const uint32_t s = pool_base + hand;
        hand = (hand + 1u == pool_len) ? 0u : (hand + 1u);
        if (slot_pin_gen_[s] == pinned_gen_) {
            continue;
        }
        if (clock_ref_[s] > 0u) {
            --clock_ref_[s];
            continue;
        }
        const uint16_t old_l = slot_layer_[s];
        const uint16_t old_e = slot_exp_[s];
        if (old_l < Q4_MAX_EXP_LAYER && old_e < Q4_N_EXPERT) {
            if (slot_of_[old_l][old_e] == (int32_t) s) {
                slot_of_[old_l][old_e] = -1;
            }
            ++stat_evictions_;
        }
        slot_layer_[s] = layer;
        slot_exp_[s]   = exp_id;
        clock_ref_[s]  = 1u;
        slot_of_[layer][exp_id] = (int32_t) s;
        return s;
    }
}

void expert_cache::start_doorbell_thread() {
    if (db_thread_started_) {
        return;
    }
    db_quit_   = false;
    db_active_ = false;
    db_thread_ = std::thread([this]() {
        uint64_t seen_epoch = 0u;
        for (;;) {
            q4_exp_doorbell * db   = nullptr;
            uint32_t          mode = 0u;
            {
                std::unique_lock<std::mutex> lk(db_mtx_);
                db_cv_start_.wait(lk, [&]() { return db_quit_ || db_epoch_ != seen_epoch; });
                if (db_quit_) {
                    return;
                }
                seen_epoch = db_epoch_;
                db         = db_ptr_;
                mode       = db_mode_;
            }

            run_doorbell_loop(db, mode);

            {
                std::lock_guard<std::mutex> lk(db_mtx_);
                db_active_ = false;
            }
            db_cv_done_.notify_one();
        }
    });
    db_thread_started_ = true;
}

void expert_cache::stop_doorbell_thread() {
    stop_doorbell();
    if (!db_thread_started_) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(db_mtx_);
        db_quit_ = true;
    }
    db_cv_start_.notify_all();
    if (db_thread_.joinable()) {
        db_thread_.join();
    }
    db_thread_started_ = false;
}

void expert_cache::evict_ring_tail_slots() {
    if (!has_ring_) {
        return;
    }
    for (uint32_t i = n_small_non_ring_; i < n_small_slots_; ++i) {
        const uint32_t s     = i;
        const uint16_t old_l = slot_layer_[s];
        const uint16_t old_e = slot_exp_[s];
        if (old_l < Q4_MAX_EXP_LAYER && old_e < Q4_N_EXPERT) {
            if (slot_of_[old_l][old_e] == (int32_t) s) {
                slot_of_[old_l][old_e] = -1;
            }
            slot_layer_[s] = 0xFFFFu;
            slot_exp_[s]   = 0xFFFFu;
        }
        clock_ref_[s] = 0u;
    }
    if (next_free_slot_ > n_small_non_ring_) {
        next_free_slot_ = n_small_non_ring_;
    }

    for (uint32_t i = n_big_non_ring_; i < n_big_slots_; ++i) {
        const uint32_t s     = n_small_slots_ + i;
        const uint16_t old_l = slot_layer_[s];
        const uint16_t old_e = slot_exp_[s];
        if (old_l < Q4_MAX_EXP_LAYER && old_e < Q4_N_EXPERT) {
            if (slot_of_[old_l][old_e] == (int32_t) s) {
                slot_of_[old_l][old_e] = -1;
            }
            slot_layer_[s] = 0xFFFFu;
            slot_exp_[s]   = 0xFFFFu;
        }
        clock_ref_[s] = 0u;
    }
    if (big_next_free_slot_ > n_big_non_ring_) {
        big_next_free_slot_ = n_big_non_ring_;
    }

    for (uint32_t il = 0u; il < Q4_MAX_EXP_LAYER; ++il) {
        const int32_t bs = ring_layer_base_slot_[il];
        if (bs >= 0) {
            const bool     is_big = is_big_layer(il);
            const uint32_t p_base = is_big ? n_small_slots_   : 0u;
            const uint32_t p_nr   = is_big ? n_big_non_ring_  : n_small_non_ring_;
            if ((uint32_t) bs < p_base || (uint32_t) bs + Q4_N_EXPERT > p_base + p_nr) {
                ring_layer_base_slot_[il] = -1;
            }
        }
    }
    free_slots_small_.clear();
    free_slots_big_.clear();
}

void expert_cache::prepare_ring_cache(q4_exp_doorbell * db) {
    if (!db || !weights_) {
        return;
    }
    db->ring_unit_base[0] = 0xFFFFFFFFu;
    db->ring_unit_base[1] = 0xFFFFFFFFu;
    db->ring_unit_step[0] = 0u;
    db->ring_unit_step[1] = 0u;
    db->ring_cached_mask  = 0ull;
    for (uint32_t il = 0u; il < Q4_MAX_LAYER; ++il) {
        db->ring_cached_unit_base[il] = 0xFFFFFFFFu;
        db->ring_cached_unit_step[il] = 0u;
        ring_plan_[il]                = {};
    }
    if (resident_ || n_slabs_ == 0u || !slabs_[0].base) {
        return;
    }

    evict_ring_tail_slots();

    const uint32_t n_layer = std::min<uint32_t>(weights_->dir.n_layer, Q4_MAX_LAYER);
    const uint32_t pool_cap[2] = {
        std::min<uint32_t>(64u, n_small_non_ring_ / Q4_N_EXPERT),
        std::min<uint32_t>(64u, n_big_non_ring_   / Q4_N_EXPERT),
    };
    uint64_t slab_used_mask[2] = {};

    // Pass 1: preserve intact Bresenham cached layers and reserve their 256-slot slabs
    bool is_hit[Q4_MAX_LAYER] = {};
    for (uint32_t il = 0u; il < n_layer; ++il) {
        const int32_t base_slot = ring_layer_base_slot_[il];
        if (base_slot < 0) {
            continue;
        }
        bool intact = true;
        for (uint32_t e = 0u; e < Q4_N_EXPERT; ++e) {
            if (slot_of_[il][e] != base_slot + (int32_t) e) {
                intact = false;
                break;
            }
        }
        if (!intact) {
            ring_layer_base_slot_[il] = -1;
            continue;
        }
        const bool     is_big = is_big_layer(il);
        const uint32_t p      = is_big ? 1u : 0u;
        const uint32_t p_base = is_big ? n_small_slots_ : 0u;
        const uint32_t rel    = (uint32_t) base_slot - p_base;
        const uint32_t s_lo   = rel / Q4_N_EXPERT;
        const uint32_t s_hi   = (rel + Q4_N_EXPERT - 1u) / Q4_N_EXPERT;
        for (uint32_t sb = s_lo; sb <= s_hi && sb < pool_cap[p]; ++sb) {
            slab_used_mask[p] |= (1ull << sb);
        }
        is_hit[il]                     = true;
        ring_plan_[il].src             = ring_layer_src::CACHED_HIT;
        ring_plan_[il].cache_base_slot = base_slot;
        db->ring_cached_mask          |= (1ull << il);
        db->ring_cached_unit_base[il]  = slot_to_unit((uint32_t) base_slot);
        db->ring_cached_unit_step[il]  = (uint8_t) (is_big ? big_slot_units_ : 1u);
    }

    // Pass 2: assign Bresenham CACHE_FILL slabs (pinned outlier layer first so it never overflows ring)
    auto try_assign_cache_fill = [&](uint32_t il) {
        if (is_hit[il] || !ring_plan_cache_[il] || ring_plan_[il].src == ring_layer_src::CACHE_FILL) {
            return;
        }
        const bool     is_big = is_big_layer(il);
        const uint32_t p      = is_big ? 1u : 0u;
        if (pool_cap[p] == 0u) {
            return;
        }
        int32_t chosen_slab = -1;
        for (uint32_t sb = 0u; sb < pool_cap[p]; ++sb) {
            if ((slab_used_mask[p] & (1ull << sb)) == 0ull) {
                chosen_slab = (int32_t) sb;
                slab_used_mask[p] |= (1ull << sb);
                break;
            }
        }
        if (chosen_slab < 0) {
            return;
        }
        const uint32_t p_base = is_big ? n_small_slots_ : 0u;
        const uint32_t rel_bs = (uint32_t) chosen_slab * Q4_N_EXPERT;
        const uint32_t bs     = p_base + rel_bs;
        for (uint32_t e = 0u; e < Q4_N_EXPERT; ++e) {
            const uint32_t s     = bs + e;
            const uint16_t old_l = slot_layer_[s];
            const uint16_t old_e = slot_exp_[s];
            if (old_l < Q4_MAX_EXP_LAYER && old_e < Q4_N_EXPERT) {
                if (slot_of_[old_l][old_e] == (int32_t) s) {
                    slot_of_[old_l][old_e] = -1;
                }
                slot_layer_[s] = 0xFFFFu;
                slot_exp_[s]   = 0xFFFFu;
            }
            clock_ref_[s] = 0u;
        }
        uint32_t & next_free = is_big ? big_next_free_slot_ : next_free_slot_;
        if (next_free < rel_bs + Q4_N_EXPERT) {
            next_free = rel_bs + Q4_N_EXPERT;
        }
        ring_plan_[il].src             = ring_layer_src::CACHE_FILL;
        ring_plan_[il].cache_base_slot = (int32_t) bs;
    };

    if (pin_max_il_ >= 0 && (uint32_t) pin_max_il_ < n_layer) {
        try_assign_cache_fill((uint32_t) pin_max_il_);
    }
    for (uint32_t il = 0u; il < n_layer; ++il) {
        try_assign_cache_fill(il);
    }
}

void expert_cache::start_doorbell(
        q4_exp_doorbell * db,
        uint32_t          mode,
        uint16_t *        tok_embd_dst,
        bool              is_final_ring_chunk,
        const uint32_t *  prefill_hist) {
    stop_doorbell();
    if (!db_thread_started_) {
        start_doorbell_thread();
    }
    db_stop_.store(false, std::memory_order_release);
    db_io_error_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(db_mtx_);
        db_ptr_            = db;
        db_mode_           = mode;
        db_tok_embd_dst_   = tok_embd_dst;
        db_is_final_chunk_ = is_final_ring_chunk;
        db_prefill_hist_   = prefill_hist;
        db_active_         = true;
        ++db_epoch_;
    }
    db_cv_start_.notify_one();
}

void expert_cache::finish_ring_prefill() {
    std::unique_lock<std::mutex> lk(db_mtx_);
    db_cv_done_.wait(lk, [&]() { return !db_active_; });
}

void expert_cache::stop_doorbell() {
    db_stop_.store(true, std::memory_order_release);
    std::unique_lock<std::mutex> lk(db_mtx_);
    db_cv_done_.wait(lk, [&]() { return !db_active_; });
}

void expert_cache::run_doorbell_loop(q4_exp_doorbell * db, uint32_t mode) {
    if (!db || !weights_ || n_slabs_ == 0u || !slabs_[0].base) {
        return;
    }

    if (mode == Q4_EXP_MODE_CACHE) {
        uint32_t last_req_seq = 0u;
        uint32_t spin_cnt     = 0u;
        pread_job miss_jobs[Q4_MAX_UNIQUE_EXPS * 4u];

        while (!db_stop_.load(std::memory_order_acquire)) {
            if (__atomic_load_n(&db->step_done_seq, __ATOMIC_ACQUIRE) != 0u) {
                break;
            }
            const uint32_t cur_seq = __atomic_load_n(&db->req_seq, __ATOMIC_ACQUIRE);
            if (cur_seq == last_req_seq) {
                if (++spin_cnt < 64u) {
                    cpu_relax();
                } else {
                    std::this_thread::yield();
                    spin_cnt = 0u;
                }
                continue;
            }
            spin_cnt     = 0u;
            last_req_seq = cur_seq;

            const uint16_t layer    = db->req_layer;
            if (layer == Q4_DB_LAYER_TOK_EMBD) {
                if (db_tok_embd_dst_ != nullptr) {
                    const uint32_t utok = (uint32_t) db->req_exp_ids[0] | ((uint32_t) db->req_exp_ids[1] << 16);
                    const int32_t  tok  = (int32_t) utok;
                    if (!gather_tok_embd_f16(*weights_, &tok, 1u, db_tok_embd_dst_)) {
                        db_io_error_.store(true, std::memory_order_release);
                        __atomic_store_n(&db->io_error, 1u, __ATOMIC_RELEASE);
                    }
                }
                __atomic_store_n(&db->miss_ready_seq, cur_seq, __ATOMIC_RELEASE);
                continue;
            }
            const uint16_t n_unique = std::min<uint16_t>(db->req_n_unique, Q4_MAX_UNIQUE_EXPS);
            const uint32_t n_exp_layers = (weights_->n_exp_layers > 0u) ? weights_->n_exp_layers : weights_->dir.n_layer;
            if (layer >= n_exp_layers) {
                db->hit_mask_lo = 0u;
                db->hit_mask_hi = 0u;
                __atomic_store_n(&db->hit_seq, cur_seq, __ATOMIC_RELEASE);
                __atomic_store_n(&db->miss_ready_seq, cur_seq, __ATOMIC_RELEASE);
                continue;
            }

            ++pinned_gen_;
            uint64_t hit_mask = 0u;
            uint16_t miss_idx[Q4_MAX_UNIQUE_EXPS];
            uint16_t miss_exp[Q4_MAX_UNIQUE_EXPS];
            uint32_t n_miss = 0u;

            // Pass 1: resolve hits and pin them so eviction cannot touch them
            for (uint16_t i = 0; i < n_unique; ++i) {
                const uint16_t eid = db->req_exp_ids[i];
                if (eid >= Q4_N_EXPERT) {
                    db->slot_idx[i] = 0u;
                    continue;
                }
                const int32_t s = slot_of_[layer][eid];
                if (s >= 0) {
                    hit_mask |= (1ull << i);
                    db->slot_idx[i]   = slot_to_unit((uint32_t) s);
                    if (clock_ref_[s] < 15u) {
                        clock_ref_[s] = (uint8_t) std::min<uint32_t>(15u, (uint32_t) clock_ref_[s] + 2u);
                    }
                    slot_pin_gen_[s]  = pinned_gen_;
                    ++stat_hits_;
                } else {
                    miss_idx[n_miss] = i;
                    miss_exp[n_miss] = eid;
                    ++n_miss;
                    ++stat_misses_;
                }
            }

            // Pass 2: assign slots for misses and prepare O_DIRECT pread jobs
            const auto &   df     = weights_->files[weights_->exp_file_idx[layer]];
            const uint64_t f_base = weights_->exp_file_off[layer];
            const uint32_t stride = weights_->exp_layout[layer].expert_stride;

            // Split small miss counts into aligned parallel chunks so 1-4 misses still saturate UFS queue depth
            const uint32_t k_chunks = (!weights_->is_vanilla_gguf && io_pool_started_ && n_io_threads_ >= 4u &&
                                       n_miss > 0u && n_miss <= 4u && stride >= 512u * 1024u)
                                          ? ((n_miss <= 2u) ? 4u : 2u)
                                          : 1u;

            uint32_t n_miss_jobs = 0u;
            for (uint32_t m = 0; m < n_miss; ++m) {
                const uint16_t i   = miss_idx[m];
                const uint16_t eid = miss_exp[m];
                const uint32_t s   = alloc_or_evict_slot(layer, eid);
                slot_pin_gen_[s]   = pinned_gen_;
                const uint32_t u   = slot_to_unit(s);
                db->slot_idx[i]    = u;
                uint8_t * slot_ptr = unit_ptr(u);
                if (weights_->is_vanilla_gguf) {
                    io_miss_rem_[i].store(3u, std::memory_order_relaxed);
                    miss_jobs[n_miss_jobs++] = { k_invalid_file_handle, false, slot_ptr, 0u, 0u, i, 1u, 0u, layer, eid, 1u };
                    miss_jobs[n_miss_jobs++] = { k_invalid_file_handle, false, slot_ptr, 0u, 0u, i, 1u, 1u, layer, eid, 1u };
                    miss_jobs[n_miss_jobs++] = { k_invalid_file_handle, false, slot_ptr, 0u, 0u, i, 1u, 2u, layer, eid, 1u };
                } else if (k_chunks > 1u) {
                    const size_t chunk_b = q4_align_up(((size_t) stride + k_chunks - 1u) / k_chunks, Q4_ODIRECT_ALIGN);
                    uint32_t     actual_c = 0u;
                    for (uint32_t c = 0u; c < k_chunks; ++c) {
                        if ((size_t) c * chunk_b < (size_t) stride) {
                            ++actual_c;
                        }
                    }
                    io_miss_rem_[i].store(actual_c, std::memory_order_relaxed);
                    const uint64_t exp_off = f_base + (uint64_t) eid * stride;
                    for (uint32_t c = 0u; c < actual_c; ++c) {
                        const size_t off = (size_t) c * chunk_b;
                        const size_t len = std::min(chunk_b, (size_t) stride - off);
                        miss_jobs[n_miss_jobs++] = {
                            df.fd, df.is_direct, slot_ptr + off, len, exp_off + off,
                            i, 0u, 0u, layer, eid, (uint16_t) actual_c,
                        };
                    }
                } else {
                    miss_jobs[n_miss_jobs++] = {
                        df.fd,
                        df.is_direct,
                        slot_ptr,
                        (size_t) stride,
                        f_base + (uint64_t) eid * stride,
                        i,
                        0u,
                        0u,
                        layer,
                        eid,
                        1u,
                    };
                }
            }

            // Publish hits and all assigned slots immediately so NPU can run hits while misses stream from UFS
            db->hit_mask_lo   = (uint32_t) (hit_mask & 0xFFFFFFFFull);
            db->hit_mask_hi   = (uint32_t) (hit_mask >> 32);
            db->miss_ready_lo = 0u;
            db->miss_ready_hi = 0u;
            __atomic_store_n(&db->hit_seq, cur_seq, __ATOMIC_RELEASE);

            if (n_miss_jobs > 0u) {
                if (!dispatch_pread_jobs(miss_jobs, n_miss_jobs, db)) {
                    db_io_error_.store(true, std::memory_order_release);
                    std::fprintf(stderr, "qwen4-hexagon: expert cache pread failed on layer %u\n", (unsigned) layer);
                    for (uint32_t m = 0; m < n_miss; ++m) {
                        const uint16_t eid = miss_exp[m];
                        const int32_t  s   = slot_of_[layer][eid];
                        if (s >= 0) {
                            slot_of_[layer][eid] = -1;
                            slot_layer_[s]       = 0xFFFFu;
                            slot_exp_[s]         = 0xFFFFu;
                            clock_ref_[s]        = 0u;
                        }
                    }
                    __atomic_store_n(&db->io_error, 1u, __ATOMIC_RELEASE);
                }
            }
            __atomic_store_n(&db->miss_ready_seq, cur_seq, __ATOMIC_RELEASE);
        }
        return;
    }

    // Q4_EXP_MODE_RING: 2-layer double-buffered sequential prefill streaming with Bresenham slab caching and top-k harvest
    if (!has_ring_ || !ring_ptr(0u) || !ring_ptr(1u)) {
        return;
    }
    const uint32_t n_layer      = std::min<uint32_t>(weights_->dir.n_layer, Q4_MAX_LAYER);
    uint32_t       uncached_idx = 0u;
    int32_t        prev_ring_layer[2] = { -1, -1 };
    uint32_t       prev_ring_seq[2]   = { 0u, 0u };
    pread_job      chunks[k_max_io_threads * 2u];
    pread_job      exp_jobs[Q4_N_EXPERT];

    const bool do_harvest = db_is_final_chunk_ && db_prefill_hist_ != nullptr;
    uint32_t K_warm[2] = {};
    std::vector<uint32_t> harvest_free[2];
    bool bresenham_trimmed[Q4_MAX_LAYER] = {};

    const uint32_t pool_base[2] = { 0u, n_small_slots_ };
    const uint32_t pool_nr[2]   = { n_small_non_ring_, n_big_non_ring_ };

    if (do_harvest) {
        uint32_t pool_main_layers[2] = {};
        uint32_t pool_total_b[2]     = {};
        for (uint32_t il = 0u; il < n_layer; ++il) {
            const uint32_t p = is_big_layer(il) ? 1u : 0u;
            ++pool_main_layers[p];
            if (ring_plan_[il].src == ring_layer_src::CACHED_HIT ||
                ring_plan_[il].src == ring_layer_src::CACHE_FILL) {
                ++pool_total_b[p];
            }
        }
        // Each RING_BUF layer is harvested 2 uncached (RING_BUF or CACHE_FILL) layers later, or at tail drain (n_layer)
        uint32_t harvest_limit[Q4_MAX_LAYER];
        for (uint32_t il = 0u; il < n_layer; ++il) {
            uint32_t rem_u = 2u;
            uint32_t lim   = n_layer;
            for (uint32_t jl = il + 1u; jl < n_layer; ++jl) {
                if (ring_plan_[jl].src == ring_layer_src::RING_BUF ||
                    ring_plan_[jl].src == ring_layer_src::CACHE_FILL) {
                    if (--rem_u == 0u) {
                        lim = jl;
                        break;
                    }
                }
            }
            harvest_limit[il] = lim;
        }
        for (uint32_t p = 0u; p < 2u; ++p) {
            if (pool_main_layers[p] > 0u) {
                uint32_t b_prefix[Q4_MAX_LAYER + 1u] = {};
                for (uint32_t il = 0u; il < n_layer; ++il) {
                    const bool is_b = ((is_big_layer(il) ? 1u : 0u) == p) &&
                        (ring_plan_[il].src == ring_layer_src::CACHED_HIT ||
                         ring_plan_[il].src == ring_layer_src::CACHE_FILL);
                    b_prefix[il + 1u] = b_prefix[il] + (is_b ? 1u : 0u);
                }
                uint32_t kw     = std::min<uint32_t>(Q4_N_EXPERT, pool_nr[p] / pool_main_layers[p]);
                uint32_t r_seen = 0u;
                for (uint32_t il = 0u; il < n_layer; ++il) {
                    if ((is_big_layer(il) ? 1u : 0u) != p) {
                        continue;
                    }
                    if (ring_plan_[il].src == ring_layer_src::RING_BUF) {
                        ++r_seen;
                        const uint32_t lim      = harvest_limit[il];
                        const uint32_t b_before = b_prefix[lim];
                        const uint32_t unfin_b  = pool_total_b[p] - b_before;
                        if (unfin_b > 0u) {
                            const uint32_t avail_slots = (pool_nr[p] > unfin_b * Q4_N_EXPERT)
                                ? (pool_nr[p] - unfin_b * Q4_N_EXPERT)
                                : 0u;
                            kw = std::min<uint32_t>(kw, avail_slots / (b_before + r_seen));
                        }
                    }
                }
                K_warm[p] = kw;
            }
            std::vector<uint8_t> slab_reserved(pool_nr[p], 0u);
            for (uint32_t il = 0u; il < n_layer; ++il) {
                if ((is_big_layer(il) ? 1u : 0u) != p) {
                    continue;
                }
                const auto & pl = ring_plan_[il];
                if (pl.src == ring_layer_src::CACHED_HIT || pl.src == ring_layer_src::CACHE_FILL) {
                    const uint32_t rel = (uint32_t) pl.cache_base_slot - pool_base[p];
                    for (uint32_t e = 0u; e < Q4_N_EXPERT && rel + e < pool_nr[p]; ++e) {
                        slab_reserved[rel + e] = 1u;
                    }
                }
            }
            harvest_free[p].reserve(pool_nr[p]);
            for (uint32_t i = 0u; i < pool_nr[p]; ++i) {
                if (slab_reserved[i]) {
                    continue;
                }
                const uint32_t s     = pool_base[p] + i;
                const uint16_t old_l = slot_layer_[s];
                const uint16_t old_e = slot_exp_[s];
                if (old_l < Q4_MAX_EXP_LAYER && old_e < Q4_N_EXPERT) {
                    if (slot_of_[old_l][old_e] == (int32_t) s) {
                        slot_of_[old_l][old_e] = -1;
                    }
                    slot_layer_[s] = 0xFFFFu;
                    slot_exp_[s]   = 0xFFFFu;
                }
                clock_ref_[s] = 0u;
                harvest_free[p].push_back(s);
            }
        }
    }

    auto finalize_harvest = [&]() {
        if (!do_harvest) {
            return;
        }
        if (next_free_slot_ < n_small_non_ring_) {
            next_free_slot_ = n_small_non_ring_;
        }
        if (big_next_free_slot_ < n_big_non_ring_) {
            big_next_free_slot_ = n_big_non_ring_;
        }
        free_slots_small_.assign(harvest_free[0].begin(), harvest_free[0].end());
        free_slots_big_.assign(harvest_free[1].begin(), harvest_free[1].end());
    };

    auto wait_cond = [&](auto && pred) -> bool {
        uint32_t spin_cnt = 0u;
        while (!db_stop_.load(std::memory_order_acquire)) {
            if (pred()) {
                return true;
            }
            if (__atomic_load_n(&db->step_done_seq, __ATOMIC_ACQUIRE) != 0u) {
                return pred();
            }
            if (++spin_cnt < 64u) {
                cpu_relax();
            } else {
                std::this_thread::yield();
                spin_cnt = 0u;
            }
        }
        return false;
    };

    auto sort_hist_desc = [](const uint32_t * hist, uint16_t order[Q4_N_EXPERT]) -> uint32_t {
        uint32_t n_active = 0u;
        for (uint32_t e = 0u; e < Q4_N_EXPERT; ++e) {
            order[e] = (uint16_t) e;
            if (hist[e] > 0u) {
                ++n_active;
            }
        }
        std::sort(order, order + Q4_N_EXPERT, [&](uint16_t a, uint16_t b) {
            if (hist[a] != hist[b]) {
                return hist[a] > hist[b];
            }
            return a < b;
        });
        return n_active;
    };

    // Rank-tiered initial LFU-CLOCK weights: protect hot backbone experts while letting cold tail yield to decode
    auto calc_warm_ref = [](uint32_t cnt, uint32_t rank, uint32_t n_take) -> uint8_t {
        if (n_take == 0u || cnt == 0u) {
            return 0u;
        }
        const uint32_t q = (rank * 4u) / n_take;
        if (q == 0u) return 6u;
        if (q == 1u) return 3u;
        if (q == 2u) return 1u;
        return 0u;
    };

    auto trim_finished_bresenham = [&](uint32_t published_limit) {
        if (!do_harvest) {
            return;
        }
        const uint32_t done_layers = __atomic_load_n(&db->ring_layer_done, __ATOMIC_ACQUIRE);
        uint16_t order[Q4_N_EXPERT];
        for (uint32_t bl = 0u; bl < published_limit; ++bl) {
            if (bresenham_trimmed[bl]) {
                continue;
            }
            const auto & bpl = ring_plan_[bl];
            if (bpl.src != ring_layer_src::CACHED_HIT && bpl.src != ring_layer_src::CACHE_FILL) {
                continue;
            }
            if (done_layers < bl + 1u) {
                continue;
            }
            bresenham_trimmed[bl] = true;
            const uint32_t   p        = is_big_layer(bl) ? 1u : 0u;
            const uint32_t   kw       = K_warm[p];
            const uint32_t * hist     = db_prefill_hist_ + (size_t) bl * Q4_N_EXPERT;
            const uint32_t   n_active = sort_hist_desc(hist, order);
            const uint32_t   n_keep   = (n_active > 0u) ? std::min<uint32_t>(kw, n_active) : kw;

            for (uint32_t i = 0u; i < n_keep; ++i) {
                const uint16_t e = order[i];
                const int32_t  s = slot_of_[bl][e];
                if (s >= 0) {
                    clock_ref_[(uint32_t) s] = calc_warm_ref(hist[e], i, n_keep);
                }
            }
            for (uint32_t i = n_keep; i < Q4_N_EXPERT; ++i) {
                const uint16_t e = order[i];
                const int32_t  s = slot_of_[bl][e];
                if (s >= 0) {
                    slot_of_[bl][e]           = -1;
                    slot_layer_[(uint32_t) s] = 0xFFFFu;
                    slot_exp_[(uint32_t) s]   = 0xFFFFu;
                    clock_ref_[(uint32_t) s]  = 0u;
                    harvest_free[p].push_back((uint32_t) s);
                }
            }
            if (n_keep < Q4_N_EXPERT) {
                ring_layer_base_slot_[bl] = -1;
            }
        }
    };

    auto harvest_ring_layer = [&](uint32_t prev_il, uint32_t buf, uint32_t published_limit) {
        if (!do_harvest) {
            return;
        }
        const uint32_t p  = is_big_layer(prev_il) ? 1u : 0u;
        const uint32_t kw = K_warm[p];
        if (kw == 0u) {
            return;
        }

        const uint32_t * hist = db_prefill_hist_ + (size_t) prev_il * Q4_N_EXPERT;
        uint16_t order[Q4_N_EXPERT];
        const uint32_t n_active = sort_hist_desc(hist, order);
        const uint32_t n_want   = std::min<uint32_t>(kw, n_active);
        if (n_want == 0u) {
            return;
        }

        trim_finished_bresenham(published_limit);

        // If temporarily short of free slots, wait for an already-published Bresenham layer in this pool
        while (harvest_free[p].size() < n_want) {
            int32_t next_bl = -1;
            for (uint32_t bl = 0u; bl < published_limit; ++bl) {
                if (bresenham_trimmed[bl] || (is_big_layer(bl) ? 1u : 0u) != p) {
                    continue;
                }
                const auto & bpl = ring_plan_[bl];
                if (bpl.src == ring_layer_src::CACHED_HIT || bpl.src == ring_layer_src::CACHE_FILL) {
                    next_bl = (int32_t) bl;
                    break;
                }
            }
            if (next_bl < 0) {
                break;
            }
            const uint32_t want_done = (uint32_t) next_bl + 1u;
            if (!wait_cond([&]() { return __atomic_load_n(&db->ring_layer_done, __ATOMIC_ACQUIRE) >= want_done; })) {
                return;
            }
            trim_finished_bresenham(published_limit);
        }

        const uint32_t n_take = (uint32_t) std::min<size_t>(n_want, harvest_free[p].size());
        if (n_take == 0u) {
            return;
        }

        const uint8_t * rbase  = ring_ptr(buf);
        const size_t    stride = (size_t) weights_->exp_layout[prev_il].expert_stride;
        for (uint32_t i = 0u; i < n_take; ++i) {
            const uint16_t e = order[i];
            const uint32_t s = harvest_free[p].back();
            harvest_free[p].pop_back();
            exp_jobs[i] = {
                k_invalid_file_handle, false,
                unit_ptr(slot_to_unit(s)),
                stride, 0u, 0u, 4u, 0u,
                (uint16_t) prev_il, e, 1u,
                rbase + (size_t) e * stride,
                0u, 1u,
            };
            slot_of_[prev_il][e] = (int32_t) s;
            slot_layer_[s]       = (uint16_t) prev_il;
            slot_exp_[s]         = e;
            clock_ref_[s]        = calc_warm_ref(hist[e], i, n_take);
        }

        const auto ht0 = std::chrono::steady_clock::now();
        dispatch_pread_jobs(exp_jobs, n_take);
        stat_harvest_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
        stat_harvested_  += n_take;
    };

    for (uint32_t il = 0u; il < n_layer; ++il) {
        if (db_stop_.load(std::memory_order_acquire)) {
            finalize_harvest();
            return;
        }
        if (__atomic_load_n(&db->step_done_seq, __ATOMIC_ACQUIRE) != 0u) {
            break;
        }
        const auto & pl = ring_plan_[il];
        if (pl.src == ring_layer_src::CACHED_HIT) {
            ++stat_ring_layers_cached_;
            continue;
        }

        const uint32_t buf = uncached_idx & 1u;
        const uint32_t seq = (uncached_idx / 2u) + 1u;
        ++uncached_idx;

        // Wait for NPU to finish consuming the previous uncached layer in this ring slot
        if (seq > 1u) {
            if (!wait_cond([&]() { return __atomic_load_n(&db->ring_done_seq[buf], __ATOMIC_ACQUIRE) >= (seq - 1u); })) {
                finalize_harvest();
                return;
            }
            if (do_harvest && prev_ring_layer[buf] >= 0) {
                harvest_ring_layer((uint32_t) prev_ring_layer[buf], buf, il);
                prev_ring_layer[buf] = -1;
                prev_ring_seq[buf]   = 0u;
                if (db_stop_.load(std::memory_order_acquire)) {
                    finalize_harvest();
                    return;
                }
            }
        }

        if (pl.src == ring_layer_src::CACHE_FILL) {
            const uint32_t base_slot = (uint32_t) pl.cache_base_slot;
            const uint32_t base_u    = slot_to_unit(base_slot);
            const bool     is_big    = is_big_layer(il);
            const uint32_t step      = is_big ? big_slot_units_ : 1u;
            const uint32_t stride    = weights_->exp_layout[il].expert_stride;

            bool ok = false;
            if (weights_->is_vanilla_gguf) {
                const uint32_t n_exp   = weights_->exp_vanilla[il].n_experts;
                const uint32_t per_thr = (n_exp + n_io_threads_ - 1u) / n_io_threads_;
                size_t         n_jobs  = 0u;
                for (uint32_t t = 0u; t < n_io_threads_; ++t) {
                    const uint32_t e0 = t * per_thr;
                    if (e0 >= n_exp) {
                        break;
                    }
                    const uint32_t ec = std::min(per_thr, n_exp - e0);
                    chunks[n_jobs++] = {
                        k_invalid_file_handle, false, nullptr, 0u, 0u, 0u,
                        3u, 0u, (uint16_t) il, (uint16_t) e0, (uint16_t) ec,
                        nullptr, base_u, step,
                    };
                }
                ok = dispatch_pread_jobs(chunks, n_jobs);
            } else {
                const auto &   df     = weights_->files[weights_->exp_file_idx[il]];
                const uint64_t f_base = weights_->exp_file_off[il];
                if (step == 1u && stride == slot_stride_) {
                    // Split at most 1 slab boundary into contiguous spans, then chunk across IO threads
                    size_t   n_jobs = 0u;
                    uint32_t e_cur  = 0u;
                    while (e_cur < Q4_N_EXPERT) {
                        const uint32_t u_cur   = base_u + e_cur;
                        const uint32_t in_slab = u_cur % units_per_slab_;
                        const uint32_t take    = std::min<uint32_t>(Q4_N_EXPERT - e_cur, units_per_slab_ - in_slab);
                        const size_t   s_bytes = (size_t) take * stride;
                        const uint32_t n_thr   = std::max<uint32_t>(1u, (n_io_threads_ * take + Q4_N_EXPERT - 1u) / Q4_N_EXPERT);
                        const size_t   chunk_b = q4_align_up((s_bytes + n_thr - 1u) / n_thr, Q4_ODIRECT_ALIGN);
                        uint8_t *      s_ptr   = unit_ptr(u_cur);
                        const uint64_t s_foff  = f_base + (uint64_t) e_cur * stride;
                        for (uint32_t t = 0u; t < n_thr; ++t) {
                            const size_t off = (size_t) t * chunk_b;
                            if (off >= s_bytes) {
                                break;
                            }
                            const size_t len = std::min(chunk_b, s_bytes - off);
                            chunks[n_jobs++] = { df.fd, df.is_direct, s_ptr + off, len, s_foff + off, 0u, 0u, 0u, (uint16_t) il, 0u, 1u };
                        }
                        e_cur += take;
                    }
                    ok = dispatch_pread_jobs(chunks, n_jobs);
                } else {
                    for (uint32_t e = 0u; e < Q4_N_EXPERT; ++e) {
                        exp_jobs[e] = {
                            df.fd, df.is_direct,
                            unit_ptr(base_u + e * step),
                            (size_t) stride,
                            f_base + (uint64_t) e * stride,
                            0u, 0u, 0u, (uint16_t) il, (uint16_t) e, 1u,
                        };
                    }
                    ok = dispatch_pread_jobs(exp_jobs, Q4_N_EXPERT);
                }
            }

            if (ok) {
                for (uint32_t e = 0u; e < Q4_N_EXPERT; ++e) {
                    const int32_t prev_s = slot_of_[il][e];
                    if (prev_s >= 0 && (uint32_t) prev_s < n_slots_) {
                        slot_layer_[(uint32_t) prev_s] = 0xFFFFu;
                        slot_exp_[(uint32_t) prev_s]   = 0xFFFFu;
                        clock_ref_[(uint32_t) prev_s]  = 0u;
                    }
                    const uint32_t s = base_slot + e;
                    slot_layer_[s]   = (uint16_t) il;
                    slot_exp_[s]     = (uint16_t) e;
                    clock_ref_[s]    = 0u;
                    slot_of_[il][e]  = (int32_t) s;
                }
                ring_layer_base_slot_[il] = (int32_t) base_slot;
                ++stat_ring_layers_read_;
                db->ring_unit_base[buf]   = base_u;
                db->ring_unit_step[buf]   = step;
                prev_ring_layer[buf]      = -1;
                prev_ring_seq[buf]        = 0u;
            } else {
                db_io_error_.store(true, std::memory_order_release);
                std::fprintf(stderr, "qwen4-hexagon: expert ring slab pread failed on layer %u\n", (unsigned) il);
                db->ring_unit_base[buf] = 0xFFFFFFFFu;
                db->ring_unit_step[buf] = 0u;
                __atomic_store_n(&db->io_error, 1u, __ATOMIC_RELEASE);
                db->ring_layer[buf] = il;
                __atomic_store_n(&db->ring_ready_seq[buf], seq, __ATOMIC_RELEASE);
                finalize_harvest();
                return;
            }

            db->ring_layer[buf] = il;
            __atomic_store_n(&db->ring_ready_seq[buf], seq, __ATOMIC_RELEASE);
            continue;
        }

        const size_t l_bytes = (size_t) weights_->exp_file_bytes[il];
        uint8_t *    dst_ptr = ring_ptr(buf);
        if (!dst_ptr || l_bytes > ring_one_bytes_) {
            db_io_error_.store(true, std::memory_order_release);
            std::fprintf(stderr, "qwen4-hexagon: layer %u ring overflow (%zu > %llu)\n",
                         (unsigned) il, l_bytes, (unsigned long long) ring_one_bytes_);
            db->ring_unit_base[buf] = 0xFFFFFFFFu;
            db->ring_unit_step[buf] = 0u;
            __atomic_store_n(&db->io_error, 1u, __ATOMIC_RELEASE);
            db->ring_layer[buf] = il;
            __atomic_store_n(&db->ring_ready_seq[buf], seq, __ATOMIC_RELEASE);
            finalize_harvest();
            return;
        }

        size_t n_jobs = 0u;
        if (weights_->is_vanilla_gguf) {
            const uint32_t n_exp   = weights_->exp_vanilla[il].n_experts;
            const uint32_t stride  = weights_->exp_layout[il].expert_stride;
            const uint32_t per_thr = (n_exp + n_io_threads_ - 1u) / n_io_threads_;
            for (uint32_t t = 0u; t < n_io_threads_; ++t) {
                const uint32_t e0 = t * per_thr;
                if (e0 >= n_exp) {
                    break;
                }
                const uint32_t ec = std::min(per_thr, n_exp - e0);
                chunks[n_jobs++] = { k_invalid_file_handle, false, dst_ptr + (size_t) e0 * stride, 0u, 0u, 0u, 2u, 0u, (uint16_t) il, (uint16_t) e0, (uint16_t) ec };
            }
        } else {
            const auto &   df      = weights_->files[weights_->exp_file_idx[il]];
            const uint64_t f_base  = weights_->exp_file_off[il];
            const size_t   chunk_b = q4_align_up((l_bytes + n_io_threads_ - 1u) / n_io_threads_, Q4_ODIRECT_ALIGN);
            for (uint32_t t = 0u; t < n_io_threads_; ++t) {
                const size_t off = (size_t) t * chunk_b;
                if (off >= l_bytes) {
                    break;
                }
                const size_t len = std::min(chunk_b, l_bytes - off);
                chunks[n_jobs++] = { df.fd, df.is_direct, dst_ptr + off, len, f_base + off, 0u, 0u, 0u, (uint16_t) il, 0u, 1u };
            }
        }

        if (!dispatch_pread_jobs(chunks, n_jobs)) {
            db_io_error_.store(true, std::memory_order_release);
            std::fprintf(stderr, "qwen4-hexagon: expert ring pread failed on layer %u\n", (unsigned) il);
            db->ring_unit_base[buf] = 0xFFFFFFFFu;
            db->ring_unit_step[buf] = 0u;
            __atomic_store_n(&db->io_error, 1u, __ATOMIC_RELEASE);
            db->ring_layer[buf]     = il;
            __atomic_store_n(&db->ring_ready_seq[buf], seq, __ATOMIC_RELEASE);
            finalize_harvest();
            return;
        }

        ++stat_ring_layers_read_;
        prev_ring_layer[buf]    = (int32_t) il;
        prev_ring_seq[buf]      = seq;
        db->ring_unit_base[buf] = 0xFFFFFFFFu;
        db->ring_unit_step[buf] = 0u;
        db->ring_layer[buf]     = il;
        __atomic_store_n(&db->ring_ready_seq[buf], seq, __ATOMIC_RELEASE);
    }

    // Drain remaining ring buffers and trailing Bresenham layers in ascending layer order
    if (do_harvest) {
        uint32_t tail_bufs[2];
        uint32_t n_tail = 0u;
        for (uint32_t b = 0u; b < 2u; ++b) {
            if (prev_ring_layer[b] >= 0) {
                tail_bufs[n_tail++] = b;
            }
        }
        if (n_tail == 2u && prev_ring_layer[tail_bufs[0]] > prev_ring_layer[tail_bufs[1]]) {
            std::swap(tail_bufs[0], tail_bufs[1]);
        }
        for (uint32_t i = 0u; i < n_tail; ++i) {
            const uint32_t buf      = tail_bufs[i];
            const uint32_t want_seq = prev_ring_seq[buf];
            if (!wait_cond([&]() { return __atomic_load_n(&db->ring_done_seq[buf], __ATOMIC_ACQUIRE) >= want_seq; })) {
                finalize_harvest();
                return;
            }
            harvest_ring_layer((uint32_t) prev_ring_layer[buf], buf, n_layer);
            prev_ring_layer[buf] = -1;
            prev_ring_seq[buf]   = 0u;
            if (db_stop_.load(std::memory_order_acquire)) {
                finalize_harvest();
                return;
            }
        }

        // Keep any remaining trailing Bresenham layers intact (cold tail clock_ref=0 so CLOCK evicts on demand)
        uint16_t order[Q4_N_EXPERT];
        for (uint32_t bl = 0u; bl < n_layer; ++bl) {
            if (bresenham_trimmed[bl]) {
                continue;
            }
            const auto & bpl = ring_plan_[bl];
            if (bpl.src == ring_layer_src::CACHED_HIT || bpl.src == ring_layer_src::CACHE_FILL) {
                const uint32_t want_done = bl + 1u;
                if (!wait_cond([&]() { return __atomic_load_n(&db->ring_layer_done, __ATOMIC_ACQUIRE) >= want_done; })) {
                    finalize_harvest();
                    return;
                }
                const uint32_t   p        = is_big_layer(bl) ? 1u : 0u;
                const uint32_t   kw       = K_warm[p];
                const uint32_t * hist     = db_prefill_hist_ + (size_t) bl * Q4_N_EXPERT;
                const uint32_t   n_active = sort_hist_desc(hist, order);
                const uint32_t   n_keep   = (n_active > 0u) ? std::min<uint32_t>(kw, n_active) : kw;
                for (uint32_t i = 0u; i < n_keep; ++i) {
                    const uint16_t e = order[i];
                    const int32_t  s = slot_of_[bl][e];
                    if (s >= 0) {
                        clock_ref_[(uint32_t) s] = calc_warm_ref(hist[e], i, n_keep);
                    }
                }
                for (uint32_t i = n_keep; i < Q4_N_EXPERT; ++i) {
                    const uint16_t e = order[i];
                    const int32_t  s = slot_of_[bl][e];
                    if (s >= 0) {
                        clock_ref_[(uint32_t) s] = 0u;
                    }
                }
                bresenham_trimmed[bl] = true;
            }
        }
        finalize_harvest();
    }

    // Wait for NPU to finish step
    uint32_t spin_cnt = 0u;
    while (!db_stop_.load(std::memory_order_acquire)) {
        if (__atomic_load_n(&db->step_done_seq, __ATOMIC_ACQUIRE) != 0u) {
            break;
        }
        if (++spin_cnt < 64u) {
            cpu_relax();
        } else {
            std::this_thread::yield();
            spin_cnt = 0u;
        }
    }
}

} // namespace q4_hex
