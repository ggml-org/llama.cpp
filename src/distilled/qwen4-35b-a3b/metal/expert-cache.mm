#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "expert-cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/resource.h>
#endif

namespace q4_metal {
namespace {

constexpr size_t Q4M_CACHE_PAGE_ALIGN = 16384u;

static inline void cpu_relax() {
#if defined(__aarch64__)
    __asm__ __volatile__("isb" ::: "memory");
#elif defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

} // namespace

expert_cache::~expert_cache() {
    shutdown();
}

void expert_cache::shutdown() {
    stop_doorbell_thread();
    stop_io_pool();

    if (q4m_is_verbose() && (stat_hits_ + stat_misses_ + stat_ring_layers_read_ + stat_ring_layers_cached_) > 0u) {
        const uint64_t tot = stat_hits_ + stat_misses_;
        const double hit_pct = tot > 0u ? (100.0 * (double) stat_hits_ / (double) tot) : 0.0;
        std::fprintf(stderr,
                     "qwen4-metal: expert_cache stats: slots=%u (%u pools) hits=%llu misses=%llu (%.1f%% hit) evictions=%llu ring_read=%llu ring_cached=%llu harvested=%llu (%.1f ms) io_wait=%.2f ms\n",
                     n_slots_, n_pools_,
                     (unsigned long long) stat_hits_,
                     (unsigned long long) stat_misses_,
                     hit_pct,
                     (unsigned long long) stat_evictions_,
                     (unsigned long long) stat_ring_layers_read_,
                     (unsigned long long) stat_ring_layers_cached_,
                     (unsigned long long) stat_harvested_,
                     stat_harvest_ms_,
                     stat_io_wait_ms_);
    }
    stat_hits_               = 0u;
    stat_misses_             = 0u;
    stat_evictions_          = 0u;
    stat_ring_layers_read_   = 0u;
    stat_ring_layers_cached_ = 0u;
    stat_harvested_          = 0u;
    stat_harvest_ms_         = 0.0;
    stat_io_wait_ms_         = 0.0;
    for (uint32_t p = 0; p < k_max_pools; ++p) {
        free_slots_[p].clear();
    }

    @autoreleasepool {
        cache_buf_ = nil;
        db_ev_g2c_ = nil;
        db_ev_c2g_ = nil;
    }
    cache_base_    = nullptr;
    cache_bytes_   = 0;
    ring_bytes_    = 0;
    ring_tail_off_ = 0;
    n_ring_bufs_   = 0;
    for (uint32_t i = 0; i < k_max_ring_bufs; ++i) {
        ring_base_[i]      = nullptr;
        ring_buf_off_[i]   = 0;
        ring_one_bytes_[i] = 0;
    }
    has_ring_ = false;
}

uint64_t expert_cache::slot_byte_off(uint32_t s) const {
    const uint32_t p = slot_pool_[s];
    return pools_[p].base_byte_off + (uint64_t) (s - pools_[p].slot_base) * (uint64_t) pools_[p].stride;
}

uint8_t * expert_cache::slot_ptr(uint32_t s) const {
    return cache_base_ + slot_byte_off(s);
}

bool expert_cache::init(
        id<MTLDevice>         device,
        const model_weights * weights,
        bool                  no_alloc,
        std::string         & err) {
    weights_ = weights;
    if (!weights_) {
        err = "expert_cache: null weights";
        return false;
    }

    n_exp_layers_ = std::min<uint32_t>(weights_->n_exp_layers, Q4M_MAX_EXP_LAYER);
    if (n_exp_layers_ == 0u) {
        n_exp_layers_ = Q4M_N_LAYER;
    }

    // Collect per-layer aligned slot strides and ring sizes
    uint32_t layer_stride[Q4M_MAX_EXP_LAYER] = {};
    size_t   layer_ring_sz[Q4M_N_LAYER]      = {};
    std::vector<uint32_t> unique_strides;
    uint32_t max_ring_il = 0u;
    size_t   max_ring_sz = 0u;

    for (uint32_t il = 0; il < n_exp_layers_; ++il) {
        const uint32_t s = (uint32_t) q4m_align_up(weights_->exp_desc[il].slot_exp_bytes, Q4M_CACHE_PAGE_ALIGN);
        if (s == 0u) {
            err = "expert_cache: zero expert slot size on layer " + std::to_string(il);
            return false;
        }
        layer_stride[il] = s;
        if (std::find(unique_strides.begin(), unique_strides.end(), s) == unique_strides.end()) {
            unique_strides.push_back(s);
        }
        if (il < Q4M_N_LAYER) {
            const size_t rb = q4m_align_up(weights_->exp_desc[il].ring_bytes, Q4M_CACHE_PAGE_ALIGN);
            layer_ring_sz[il] = rb;
            if (rb > max_ring_sz) {
                max_ring_sz = rb;
                max_ring_il = il;
            }
        }
    }

    std::sort(unique_strides.begin(), unique_strides.end());
    // Collapse into at most k_max_pools buckets (merging largest classes if > k_max_pools)
    while (unique_strides.size() > k_max_pools) {
        unique_strides[unique_strides.size() - 2u] = unique_strides.back();
        unique_strides.pop_back();
    }

    const size_t budget_mb    = std::clamp<size_t>(weights_->expert_cache_budget_mb ? weights_->expert_cache_budget_mb : 8192u, 512u, 65536u);
    const size_t budget_bytes = budget_mb * 1024ull * 1024ull;
    const size_t max_buf      = device ? (size_t) [device maxBufferLength] : (32ull * 1024ull * 1024ull * 1024ull);
    const size_t avail_cache  = std::min(budget_bytes, max_buf);

    auto assign_and_size_pools = [&]() -> uint32_t {
        n_pools_ = (uint32_t) unique_strides.size();
        for (uint32_t p = 0; p < n_pools_; ++p) {
            pools_[p] = {};
            pools_[p].stride = unique_strides[p];
        }
        for (uint32_t il = 0; il < n_exp_layers_; ++il) {
            uint32_t pid = n_pools_ - 1u;
            for (uint32_t p = 0; p < n_pools_; ++p) {
                if (layer_stride[il] <= pools_[p].stride) {
                    pid = p;
                    break;
                }
            }
            layer_pool_[il] = pid;
            ++pools_[pid].n_layers;
        }

        // Balance pools for equal slots-per-layer across size classes
        double weighted_stride = 0.0;
        for (uint32_t p = 0; p < n_pools_; ++p) {
            weighted_stride += (double) pools_[p].n_layers * (double) pools_[p].stride;
        }
        const double target_spl = weighted_stride > 0.0 ? ((double) avail_cache / weighted_stride) : 0.0;

        size_t used_bytes = 0u;
        for (uint32_t p = 0; p < n_pools_; ++p) {
            const uint32_t max_possible = pools_[p].n_layers * Q4M_N_EXPERT;
            uint32_t want = (uint32_t) (target_spl * (double) pools_[p].n_layers);
            want = std::max<uint32_t>(want, std::min<uint32_t>(32u, max_possible));
            want = std::min<uint32_t>(want, max_possible);
            pools_[p].n_slots = want;
            used_bytes += (size_t) want * pools_[p].stride;
        }

        while (used_bytes > avail_cache) {
            bool trimmed = false;
            for (uint32_t p = n_pools_; p-- > 0u; ) {
                if (pools_[p].n_slots > 32u) {
                    --pools_[p].n_slots;
                    used_bytes -= pools_[p].stride;
                    trimmed = true;
                    if (used_bytes <= avail_cache) break;
                }
            }
            if (!trimmed) break;
        }
        for (;;) {
            int best_p = -1;
            double best_spl = 1e18;
            for (uint32_t p = 0; p < n_pools_; ++p) {
                if (pools_[p].n_slots < pools_[p].n_layers * Q4M_N_EXPERT &&
                    used_bytes + pools_[p].stride <= avail_cache) {
                    const double spl = (double) pools_[p].n_slots / (double) pools_[p].n_layers;
                    if (spl < best_spl) {
                        best_spl = spl;
                        best_p = (int) p;
                    }
                }
            }
            if (best_p < 0) break;
            ++pools_[best_p].n_slots;
            used_bytes += pools_[best_p].stride;
        }

        uint32_t min_p = UINT32_MAX;
        for (uint32_t p = 0; p < n_pools_; ++p) {
            if (pools_[p].n_slots < min_p) {
                min_p = pools_[p].n_slots;
            }
        }
        return min_p;
    };

    // Merge undersized pools (< 256 slots) so cache prefill supports high T without falling into ring
    const size_t min_pools = 1u;
    uint32_t min_pool = assign_and_size_pools();
    while (unique_strides.size() > min_pools && min_pool < Q4M_N_EXPERT) {
        int bad_p = -1;
        for (uint32_t p = (uint32_t) unique_strides.size(); p-- > 0u; ) {
            if (pools_[p].n_slots < Q4M_N_EXPERT) {
                bad_p = (int) p;
                break;
            }
        }
        if (bad_p < 0) break;
        if (bad_p > 0) {
            unique_strides[(size_t) bad_p - 1u] = unique_strides[(size_t) bad_p];
            unique_strides.erase(unique_strides.begin() + bad_p);
        } else {
            unique_strides.erase(unique_strides.begin());
        }
        min_pool = assign_and_size_pools();
    }

    // Try each pool as the tail pool (where ring_tail_off_ lives) and pick the layout
    // that maximizes cached prefill bytes while keeping Layer 0 and the outlier max-ring layer cached.
    uint32_t slot_cur = 0u;
    for (uint32_t p = 0; p < n_pools_; ++p) {
        if (pools_[p].n_slots < 32u) {
            err = "expert_cache: insufficient budget for pool " + std::to_string(p);
            return false;
        }
        pools_[p].slot_base = slot_cur;
        slot_cur += pools_[p].n_slots;
    }
    n_slots_ = slot_cur;

    auto layout_pools_with_tail = [&](uint32_t tail_p) {
        uint64_t bc = 0u;
        for (uint32_t p = 0; p < n_pools_; ++p) {
            if (p == tail_p) continue;
            pools_[p].base_byte_off = bc;
            bc = q4m_align_up(bc + (uint64_t) pools_[p].n_slots * pools_[p].stride, Q4M_CACHE_PAGE_ALIGN);
        }
        if (tail_p < n_pools_) {
            pools_[tail_p].base_byte_off = bc;
            bc = q4m_align_up(bc + (uint64_t) pools_[tail_p].n_slots * pools_[tail_p].stride, Q4M_CACHE_PAGE_ALIGN);
        }
        cache_bytes_ = (size_t) bc;
    };

    auto configure_ring = [&](int32_t excl_il, uint32_t max_ring_slots) -> uint32_t {
        std::vector<size_t> rem;
        rem.reserve(Q4M_N_LAYER);
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            if ((int32_t) il != excl_il) {
                rem.push_back(layer_ring_sz[il]);
            }
        }
        std::sort(rem.begin(), rem.end(), std::greater<size_t>());
        size_t slot_sz[k_max_ring_bufs] = {};
        if (!rem.empty()) {
            slot_sz[0] = rem[0];
            slot_sz[1] = rem[std::min<size_t>(1u, rem.size() - 1u)];
            const size_t med = rem[rem.size() / 2u];
            for (uint32_t b = 2u; b < k_max_ring_bufs; ++b) {
                slot_sz[b] = med;
            }
        }
        if (weights_->has_mtp && !weights_->pin_mtp_exps) {
            const size_t mtp_rb = q4m_align_up(weights_->exp_desc[Q4M_N_LAYER].ring_bytes, Q4M_CACHE_PAGE_ALIGN);
            if (mtp_rb > slot_sz[0]) {
                slot_sz[0] = mtp_rb;
            }
        }

        const size_t ring_2 = slot_sz[0] + slot_sz[1];
        has_ring_    = (slot_sz[0] > 0u && cache_bytes_ >= ring_2 + 512ull * 1024ull * 1024ull);
        n_ring_bufs_ = 0u;
        ring_bytes_  = 0u;
        for (uint32_t b = 0u; b < k_max_ring_bufs; ++b) {
            ring_one_bytes_[b] = 0u;
            ring_buf_off_[b]   = 0u;
        }
        if (has_ring_) {
            n_ring_bufs_       = 2u;
            ring_bytes_        = ring_2;
            ring_one_bytes_[0] = slot_sz[0];
            ring_one_bytes_[1] = slot_sz[1];
            for (uint32_t b = 2u; b < std::min<uint32_t>(max_ring_slots, k_max_ring_bufs); ++b) {
                if (slot_sz[b] > 0u && cache_bytes_ >= ring_bytes_ + slot_sz[b] + 2048ull * 1024ull * 1024ull) {
                    ring_one_bytes_[n_ring_bufs_] = slot_sz[b];
                    ring_bytes_ += slot_sz[b];
                    ++n_ring_bufs_;
                }
            }
        }
        ring_tail_off_ = has_ring_ ? (cache_bytes_ - ring_bytes_) : cache_bytes_;
        size_t r_cur = ring_tail_off_;
        for (uint32_t b = 0u; b < n_ring_bufs_; ++b) {
            ring_buf_off_[b] = r_cur;
            r_cur += ring_one_bytes_[b];
        }
        uint32_t total_caps = 0u;
        for (uint32_t p = 0; p < n_pools_; ++p) {
            if (!has_ring_) {
                pools_[p].n_slots_non_ring = pools_[p].n_slots;
            } else if (pools_[p].base_byte_off >= ring_tail_off_) {
                pools_[p].n_slots_non_ring = 0u;
            } else {
                const uint64_t avail_nr = ring_tail_off_ - pools_[p].base_byte_off;
                pools_[p].n_slots_non_ring = std::min<uint32_t>(
                    pools_[p].n_slots, (uint32_t) (avail_nr / (uint64_t) pools_[p].stride));
            }
            total_caps += pools_[p].n_slots_non_ring / Q4M_N_EXPERT;
        }
        return total_caps;
    };

    int32_t  pin_max_il  = -1;
    uint32_t best_tail_p = n_pools_ - 1u;
    uint32_t best_rings  = 2u;
    if (n_pools_ > 1u) {
        bool     found      = false;
        uint64_t best_score = 0u;
        for (uint32_t cand_tail = 0u; cand_tail < n_pools_; ++cand_tail) {
            layout_pools_with_tail(cand_tail);
            uint32_t caps2 = configure_ring((int32_t) max_ring_il, 2u);
            int32_t cand_pin = -1;
            if (has_ring_ && pools_[layer_pool_[max_ring_il]].n_slots_non_ring >= Q4M_N_EXPERT) {
                cand_pin = (int32_t) max_ring_il;
            } else {
                caps2 = configure_ring(-1, 2u);
            }
            if (!has_ring_) continue;
            uint64_t cached_bytes = 0u;
            for (uint32_t p = 0; p < n_pools_; ++p) {
                const uint32_t cap_p = pools_[p].n_slots_non_ring / Q4M_N_EXPERT;
                cached_bytes += (uint64_t) cap_p * (uint64_t) Q4M_N_EXPERT * (uint64_t) pools_[p].stride;
            }
            const uint32_t cap_l0  = pools_[layer_pool_[0]].n_slots_non_ring / Q4M_N_EXPERT;
            const uint32_t cap_max = pools_[layer_pool_[max_ring_il]].n_slots_non_ring / Q4M_N_EXPERT;
            const bool both_ok = (layer_pool_[0] == layer_pool_[max_ring_il]) ? (cap_l0 >= 2u) : (cap_l0 >= 1u && cap_max >= 1u);
            const uint64_t score = cached_bytes + (both_ok ? (512ull * 1024ull * 1024ull) : 0ull);
            if (!found || score > best_score) {
                found       = true;
                best_score  = score;
                best_tail_p = cand_tail;
                pin_max_il  = cand_pin;
                // Add a 3rd aliased ring buffer only if it costs zero Bresenham slabs
                const uint32_t caps3 = configure_ring(cand_pin, 3u);
                const bool pin_ok3 = (cand_pin < 0 || pools_[layer_pool_[cand_pin]].n_slots_non_ring >= Q4M_N_EXPERT);
                best_rings = (has_ring_ && pin_ok3 && caps3 >= caps2) ? 3u : 2u;
            }
        }
        layout_pools_with_tail(best_tail_p);
        configure_ring(pin_max_il, best_rings);
    } else {
        layout_pools_with_tail(0u);
        uint32_t caps2 = configure_ring((int32_t) max_ring_il, 2u);
        if (has_ring_ && pools_[0].n_slots_non_ring >= Q4M_N_EXPERT) {
            pin_max_il = (int32_t) max_ring_il;
        } else {
            caps2 = configure_ring(-1, 2u);
            pin_max_il = -1;
        }
        const uint32_t caps3 = configure_ring(pin_max_il, 3u);
        if (!(has_ring_ && caps3 >= caps2 && (pin_max_il < 0 || pools_[0].n_slots_non_ring >= Q4M_N_EXPERT))) {
            configure_ring(pin_max_il, 2u);
        }
    }

    max_cache_prefill_T_ = (min_pool >= Q4M_N_EXPERT)
        ? 32u
        : std::max<uint32_t>(4u, std::min<uint32_t>(32u, min_pool / Q4M_N_EXPERT_USED));

    if (no_alloc) {
        return true;
    }

    if (!device) {
        err = "expert_cache: null Metal device";
        return false;
    }

    @autoreleasepool {
        cache_buf_ = [device newBufferWithLength:cache_bytes_ options:MTLResourceStorageModeShared];
        if (!cache_buf_) {
            err = "expert_cache: failed to allocate Metal cache_buf (" +
                  std::to_string(cache_bytes_ / (1024u * 1024u)) + " MiB)";
            return false;
        }
        cache_base_ = (uint8_t *) [cache_buf_ contents];
        for (uint32_t b = 0u; b < n_ring_bufs_; ++b) {
            ring_base_[b] = has_ring_ ? (cache_base_ + ring_buf_off_[b]) : nullptr;
        }
    }

    for (uint32_t l = 0; l < Q4M_MAX_EXP_LAYER; ++l) {
        ring_layer_base_slot_[l] = -1;
        ring_plan_cache_[l]      = false;
        for (uint32_t e = 0; e < Q4M_N_EXPERT; ++e) {
            slot_of_[l][e] = -1;
        }
    }

    // Bresenham evenly-spaced full-layer slab caching per pool (non-ring head region only)
    if (has_ring_) {
        uint32_t cap[k_max_pools]  = {};
        uint32_t tot[k_max_pools]  = {};
        uint32_t idx[k_max_pools]  = {};
        uint32_t pick[k_max_pools] = {};
        for (uint32_t p = 0; p < n_pools_; ++p) {
            cap[p] = pools_[p].n_slots_non_ring / Q4M_N_EXPERT;
        }
        if (pin_max_il >= 0 && cap[layer_pool_[pin_max_il]] > 0u) {
            ring_plan_cache_[pin_max_il] = true;
            --cap[layer_pool_[pin_max_il]];
        }
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            if (!ring_plan_cache_[il]) {
                ++tot[layer_pool_[il]];
            }
        }
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            if (ring_plan_cache_[il]) {
                continue;
            }
            const uint32_t p = layer_pool_[il];
            if (pick[p] < cap[p] && pick[p] * tot[p] < (idx[p] + 1u) * cap[p]) {
                ring_plan_cache_[il] = true;
                ++pick[p];
            }
            ++idx[p];
        }
    }

    slot_layer_.assign(n_slots_, 0xFFFFu);
    slot_exp_.assign(n_slots_, 0xFFFFu);
    slot_pool_.assign(n_slots_, 0u);
    for (uint32_t p = 0; p < k_max_pools; ++p) {
        free_slots_[p].clear();
    }
    for (uint32_t p = 0; p < n_pools_; ++p) {
        for (uint32_t i = 0; i < pools_[p].n_slots; ++i) {
            slot_pool_[pools_[p].slot_base + i] = (uint8_t) p;
        }
    }
    clock_ref_.assign(n_slots_, 0u);
    slot_pin_gen_.assign(n_slots_, 0u);
    pinned_gen_ = 0u;

    start_io_pool();
    start_doorbell_thread();

    if (q4m_is_verbose()) {
        uint32_t n_plan_cached = 0u;
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            if (ring_plan_cache_[il]) ++n_plan_cached;
        }
        std::fprintf(stderr,
                     "qwen4-metal: expert_cache init budget=%zu MiB cache=%.1f MiB ring=%.1f MiB (has_ring=%d, ring_bufs=%u, bresenham=%u/40, max_cache_T=%u) total_slots=%u (%.1f/layer) pools=%u io_threads=%u exp_layers=%u\n",
                     budget_mb,
                     (double) cache_bytes_ / (1024.0 * 1024.0),
                     (double) ring_bytes_ / (1024.0 * 1024.0),
                     has_ring_ ? 1 : 0,
                     n_ring_bufs_,
                     n_plan_cached,
                     max_cache_prefill_T_,
                     n_slots_,
                     (double) n_slots_ / (double) n_exp_layers_,
                     n_pools_, n_io_threads_, n_exp_layers_);
    }

    return true;
}

bool expert_cache::exec_io_job(const io_job & j, std::vector<uint8_t> & scratch) const {
    if (j.kind == job_kind::PREAD_RAW) {
        return q4m_pread_exact(j.fd, j.dst, j.nbytes, j.file_off);
    }

    const auto & d = weights_->exp_desc[j.layer];
    if (j.kind == job_kind::RING_HARVEST_COPY) {
        const uint8_t * ring = ring_base_[j.role];
        const uint32_t e = j.exp_begin;
        std::memcpy(j.dst,
                    ring + d.ring_gate_off + (size_t) e * d.gate_exp_bytes,
                    d.gate_exp_bytes);
        if (!d.is_merged_gu) {
            std::memcpy(j.dst + d.slot_up_off,
                        ring + d.ring_up_off + (size_t) e * d.up_exp_bytes,
                        d.up_exp_bytes);
        }
        std::memcpy(j.dst + d.slot_down_off,
                    ring + d.ring_down_off + (size_t) e * d.down_exp_bytes,
                    d.down_exp_bytes);
        return true;
    }

    auto fd_of = [&](uint32_t fidx) -> int {
        return (fidx < weights_->exp_files.size()) ? weights_->exp_files[fidx].fd : -1;
    };

    if (j.kind == job_kind::VANILLA_SLICE) {
        int      fd     = -1;
        uint64_t foff   = 0;
        size_t   nb     = 0;
        uint32_t dtype  = 0;
        uint32_t ne0    = 0;
        uint32_t ne1    = 0;
        uint32_t doff   = 0;
        if (j.role == 0u) {
            fd = fd_of(d.gate_file_idx); foff = d.gate_file_off + (uint64_t) j.exp_begin * d.gate_exp_bytes;
            nb = d.gate_exp_bytes; dtype = d.gate_dtype; ne0 = d.gate_ne0; ne1 = d.gate_ne1; doff = 0u;
        } else if (j.role == 1u) {
            fd = fd_of(d.up_file_idx); foff = d.up_file_off + (uint64_t) j.exp_begin * d.up_exp_bytes;
            nb = d.up_exp_bytes; dtype = d.up_dtype; ne0 = d.up_ne0; ne1 = d.up_ne1; doff = d.slot_up_off;
        } else {
            fd = fd_of(d.down_file_idx); foff = d.down_file_off + (uint64_t) j.exp_begin * d.down_exp_bytes;
            nb = d.down_exp_bytes; dtype = d.down_dtype; ne0 = d.down_ne0; ne1 = d.down_ne1; doff = d.slot_down_off;
        }
        if (scratch.size() < nb) {
            scratch.resize(nb);
        }
        if (!q4m_pread_exact(fd, scratch.data(), nb, foff)) {
            return false;
        }
        q4m_repack_tensor_to_soa(j.dst + doff, scratch.data(), dtype, ne0, ne1);
        return true;
    }

    if (j.kind == job_kind::REPACKED_CACHE_BATCH) {
        const int fd_g = fd_of(d.gate_file_idx);
        const int fd_u = fd_of(d.up_file_idx);
        const int fd_d = fd_of(d.down_file_idx);
        constexpr uint32_t k_batch = 4u;
        const size_t max_slice = std::max({ d.gate_exp_bytes, d.up_exp_bytes, d.down_exp_bytes });
        if (scratch.size() < max_slice * k_batch) {
            scratch.resize(max_slice * k_batch);
        }
        for (uint32_t off_e = 0u; off_e < j.exp_count; off_e += k_batch) {
            const uint32_t cur = std::min<uint32_t>(k_batch, j.exp_count - off_e);
            const uint32_t e0  = j.exp_begin + off_e;
            if (!q4m_pread_exact(fd_g, scratch.data(), (size_t) cur * d.gate_exp_bytes,
                             d.gate_file_off + (uint64_t) e0 * d.gate_exp_bytes)) {
                return false;
            }
            for (uint32_t k = 0; k < cur; ++k) {
                std::memcpy(slot_ptr(j.base_slot + e0 + k),
                            scratch.data() + (size_t) k * d.gate_exp_bytes, d.gate_exp_bytes);
            }
            if (!d.is_merged_gu) {
                if (!q4m_pread_exact(fd_u, scratch.data(), (size_t) cur * d.up_exp_bytes,
                                 d.up_file_off + (uint64_t) e0 * d.up_exp_bytes)) {
                    return false;
                }
                for (uint32_t k = 0; k < cur; ++k) {
                    std::memcpy(slot_ptr(j.base_slot + e0 + k) + d.slot_up_off,
                                scratch.data() + (size_t) k * d.up_exp_bytes, d.up_exp_bytes);
                }
            }
            if (!q4m_pread_exact(fd_d, scratch.data(), (size_t) cur * d.down_exp_bytes,
                             d.down_file_off + (uint64_t) e0 * d.down_exp_bytes)) {
                return false;
            }
            for (uint32_t k = 0; k < cur; ++k) {
                std::memcpy(slot_ptr(j.base_slot + e0 + k) + d.slot_down_off,
                            scratch.data() + (size_t) k * d.down_exp_bytes, d.down_exp_bytes);
            }
        }
        return true;
    }

    // VANILLA_RING_BATCH or VANILLA_CACHE_BATCH: read sub-batches of 4 experts and NEON-repack
    const bool to_cache = (j.kind == job_kind::VANILLA_CACHE_BATCH);
    const int fd_g = fd_of(d.gate_file_idx);
    const int fd_u = fd_of(d.up_file_idx);
    const int fd_d = fd_of(d.down_file_idx);
    constexpr uint32_t k_batch = 4u;
    const size_t max_slice = std::max({ d.gate_exp_bytes, d.up_exp_bytes, d.down_exp_bytes });
    if (scratch.size() < max_slice * k_batch) {
        scratch.resize(max_slice * k_batch);
    }

    for (uint32_t off_e = 0u; off_e < j.exp_count; off_e += k_batch) {
        const uint32_t cur = std::min<uint32_t>(k_batch, j.exp_count - off_e);
        const uint32_t e0  = j.exp_begin + off_e;

        if (!q4m_pread_exact(fd_g, scratch.data(), (size_t) cur * d.gate_exp_bytes,
                         d.gate_file_off + (uint64_t) e0 * d.gate_exp_bytes)) {
            return false;
        }
        for (uint32_t k = 0; k < cur; ++k) {
            const uint32_t e = e0 + k;
            uint8_t * dst_e = to_cache
                ? slot_ptr(j.base_slot + e)
                : (j.dst + d.ring_gate_off + (size_t) e * d.gate_exp_bytes);
            q4m_repack_tensor_to_soa(dst_e, scratch.data() + (size_t) k * d.gate_exp_bytes,
                                     d.gate_dtype, d.gate_ne0, d.gate_ne1);
        }

        if (!d.is_merged_gu) {
            if (!q4m_pread_exact(fd_u, scratch.data(), (size_t) cur * d.up_exp_bytes,
                             d.up_file_off + (uint64_t) e0 * d.up_exp_bytes)) {
                return false;
            }
            for (uint32_t k = 0; k < cur; ++k) {
                const uint32_t e = e0 + k;
                uint8_t * dst_e = to_cache
                    ? (slot_ptr(j.base_slot + e) + d.slot_up_off)
                    : (j.dst + d.ring_up_off + (size_t) e * d.up_exp_bytes);
                q4m_repack_tensor_to_soa(dst_e, scratch.data() + (size_t) k * d.up_exp_bytes,
                                         d.up_dtype, d.up_ne0, d.up_ne1);
            }
        }

        if (!q4m_pread_exact(fd_d, scratch.data(), (size_t) cur * d.down_exp_bytes,
                         d.down_file_off + (uint64_t) e0 * d.down_exp_bytes)) {
            return false;
        }
        for (uint32_t k = 0; k < cur; ++k) {
            const uint32_t e = e0 + k;
            uint8_t * dst_e = to_cache
                ? (slot_ptr(j.base_slot + e) + d.slot_down_off)
                : (j.dst + d.ring_down_off + (size_t) e * d.down_exp_bytes);
            q4m_repack_tensor_to_soa(dst_e, scratch.data() + (size_t) k * d.down_exp_bytes,
                                     d.down_dtype, d.down_ne0, d.down_ne1);
        }
    }
    return true;
}

void expert_cache::start_io_pool() {
    if (io_pool_started_) {
        return;
    }
    n_io_threads_ = 8u;
    if (const char * env_t = std::getenv("LLAMA_DISTILLED_IO_THREADS"); env_t && env_t[0] != '\0') {
        char * endp = nullptr;
        const long v = std::strtol(env_t, &endp, 10);
        if (endp != env_t && v > 0L) {
            n_io_threads_ = (uint32_t) std::clamp<long>(v, 1L, (long) k_max_io_threads);
        }
    }
    io_quit_ = false;
    for (uint32_t t = 0; t < n_io_threads_; ++t) {
        io_threads_[t] = std::thread([this]() {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
            setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
#endif
            std::vector<uint8_t> scratch;
            uint64_t seen_epoch = 0u;
            for (;;) {
                io_batch * b = nullptr;
                {
                    std::unique_lock<std::mutex> lk(io_mtx_);
                    io_cv_start_.wait(lk, [&]() { return io_quit_ || io_epoch_ != seen_epoch; });
                    if (io_quit_) {
                        return;
                    }
                    seen_epoch = io_epoch_;
                    b = &io_batches_[seen_epoch & (k_io_batch_ring - 1u)];
                    b->refs.fetch_add(1u, std::memory_order_acq_rel);
                }

                const size_t n_jobs = b->jobs.size();
                for (;;) {
                    const size_t idx = b->next_job.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= n_jobs) {
                        break;
                    }
                    if (!exec_io_job(b->jobs[idx], scratch)) {
                        b->failed.store(true, std::memory_order_relaxed);
                    }
                    b->jobs_done.fetch_add(1u, std::memory_order_release);
                }

                b->refs.fetch_sub(1u, std::memory_order_acq_rel);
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

bool expert_cache::dispatch_io_jobs(const io_job * jobs, size_t n_jobs) {
    if (n_jobs == 0u) {
        return true;
    }
    if (!io_pool_started_ || n_jobs == 1u) {
        bool ok = true;
        for (size_t i = 0; i < n_jobs; ++i) {
            if (!exec_io_job(jobs[i], db_scratch_)) {
                ok = false;
            }
        }
        return ok;
    }

    const uint64_t next_ep = io_epoch_ + 1u;
    io_batch & b = io_batches_[next_ep & (k_io_batch_ring - 1u)];
    while (b.refs.load(std::memory_order_acquire) != 0u) {
        cpu_relax();
    }

    b.jobs.assign(jobs, jobs + n_jobs);
    b.next_job.store(0u, std::memory_order_relaxed);
    b.jobs_done.store(0u, std::memory_order_relaxed);
    b.failed.store(false, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        io_epoch_ = next_ep;
    }

    // Wake only as many workers as needed (doorbell thread itself executes jobs immediately)
    const size_t want_workers = std::min<size_t>(n_io_threads_, n_jobs - 1u);
    if (want_workers >= n_io_threads_) {
        io_cv_start_.notify_all();
    } else {
        for (size_t w = 0; w < want_workers; ++w) {
            io_cv_start_.notify_one();
        }
    }

    // Doorbell thread executes jobs directly with zero wakeup latency
    for (;;) {
        const size_t idx = b.next_job.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= n_jobs) {
            break;
        }
        if (!exec_io_job(b.jobs[idx], db_scratch_)) {
            b.failed.store(true, std::memory_order_relaxed);
        }
        b.jobs_done.fetch_add(1u, std::memory_order_release);
    }

    // Wait only for active jobs to finish (never wait for idle unwoken threads)
    uint32_t spin = 0u;
    while (b.jobs_done.load(std::memory_order_acquire) < n_jobs) {
        if (++spin < 128u) {
            cpu_relax();
        } else {
            std::this_thread::yield();
            spin = 0u;
        }
    }
    return !b.failed.load(std::memory_order_relaxed);
}

uint32_t expert_cache::alloc_or_evict_slot(uint16_t layer, uint16_t exp_id) {
    const uint32_t p = layer_pool_[layer];
    slot_pool & pool = pools_[p];

    if (pool.next_free < pool.n_slots) {
        const uint32_t s = pool.slot_base + pool.next_free++;
        slot_layer_[s]          = layer;
        slot_exp_[s]            = exp_id;
        clock_ref_[s]           = 1u;
        slot_of_[layer][exp_id] = (int32_t) s;
        return s;
    }

    if (!free_slots_[p].empty()) {
        const uint32_t s = free_slots_[p].back();
        free_slots_[p].pop_back();
        slot_layer_[s]          = layer;
        slot_exp_[s]            = exp_id;
        clock_ref_[s]           = 1u;
        slot_of_[layer][exp_id] = (int32_t) s;
        return s;
    }

    // 4-bit saturating LFU-CLOCK eviction, skipping slots pinned by active layer
    for (;;) {
        const uint32_t s = pool.slot_base + pool.clock_hand;
        pool.clock_hand = (pool.clock_hand + 1u == pool.n_slots) ? 0u : (pool.clock_hand + 1u);
        if (slot_pin_gen_[s] == pinned_gen_) {
            continue;
        }
        if (clock_ref_[s] > 0u) {
            --clock_ref_[s];
            continue;
        }
        const uint16_t old_l = slot_layer_[s];
        const uint16_t old_e = slot_exp_[s];
        if (old_l < Q4M_MAX_EXP_LAYER && old_e < Q4M_N_EXPERT) {
            if (slot_of_[old_l][old_e] == (int32_t) s) {
                slot_of_[old_l][old_e] = -1;
            }
            ++stat_evictions_;
        }
        slot_layer_[s]          = layer;
        slot_exp_[s]            = exp_id;
        clock_ref_[s]           = 1u;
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
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
#endif
        uint64_t seen_epoch = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(db_mtx_);
                db_cv_start_.wait(lk, [&]() { return db_quit_ || db_epoch_ != seen_epoch; });
                if (db_quit_) {
                    return;
                }
                seen_epoch = db_epoch_;
            }

            run_doorbell_step();

            {
                std::lock_guard<std::mutex> lk(db_mtx_);
                db_active_ = false;
            }
            db_cv_done_.notify_one();
            {
                std::lock_guard<std::mutex> rlk(ring_mtx_);
            }
            ring_cv_.notify_all();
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

void expert_cache::finish_ring_prefill() {
    std::unique_lock<std::mutex> lk(db_mtx_);
    db_cv_done_.wait(lk, [&]() { return !db_active_; });
}

void expert_cache::stop_doorbell() {
    db_stop_.store(true, std::memory_order_release);
    std::unique_lock<std::mutex> lk(db_mtx_);
    db_cv_done_.wait(lk, [&]() { return !db_active_; });
}

void expert_cache::start_decode_doorbell(
        id<MTLSharedEvent>    ev_g2c,
        id<MTLSharedEvent>    ev_c2g,
        uint64_t              base_g2c,
        uint64_t              base_c2g,
        const uint8_t       * dedup_base,
        const uint32_t      * moe_ids_ptr,
        uint8_t             * slot_tbl_base,
        const doorbell_step * steps,
        uint32_t              n_steps) {
    stop_doorbell();
    if (!db_thread_started_) {
        start_doorbell_thread();
    }
    db_stop_.store(false, std::memory_order_release);
    db_abort_->store(false, std::memory_order_release);
    db_io_error_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(db_mtx_);
        db_mode_          = db_mode::DECODE_2PHASE;
        db_ev_g2c_        = ev_g2c;
        db_ev_c2g_        = ev_c2g;
        db_base_g2c_      = base_g2c;
        db_base_c2g_      = base_c2g;
        db_dedup_base_    = dedup_base;
        db_moe_ids_ptr_   = moe_ids_ptr;
        db_slot_tbl_base_ = slot_tbl_base;
        db_steps_.assign(steps, steps + n_steps);
        db_active_        = true;
        ++db_epoch_;
    }
    db_cv_start_.notify_one();
}

void expert_cache::start_cache_prefill_doorbell(
        id<MTLSharedEvent>    ev_g2c,
        id<MTLSharedEvent>    ev_c2g,
        uint64_t              base_g2c,
        uint64_t              base_c2g,
        const uint32_t      * moe_ids_ptr,
        uint32_t              n_tokens,
        uint8_t             * slot_tbl_base,
        const doorbell_step * steps,
        uint32_t              n_steps) {
    stop_doorbell();
    if (!db_thread_started_) {
        start_doorbell_thread();
    }
    db_stop_.store(false, std::memory_order_release);
    db_abort_->store(false, std::memory_order_release);
    db_io_error_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(db_mtx_);
        db_mode_          = db_mode::CACHE_PREFILL;
        db_ev_g2c_        = ev_g2c;
        db_ev_c2g_        = ev_c2g;
        db_base_g2c_      = base_g2c;
        db_base_c2g_      = base_c2g;
        db_moe_ids_ptr_   = moe_ids_ptr;
        db_n_tokens_      = n_tokens;
        db_slot_tbl_base_ = slot_tbl_base;
        db_steps_.assign(steps, steps + n_steps);
        db_active_        = true;
        ++db_epoch_;
    }
    db_cv_start_.notify_one();
}

void expert_cache::evict_ring_tail_slots() {
    if (!has_ring_) {
        return;
    }
    for (uint32_t p = 0; p < n_pools_; ++p) {
        slot_pool & pool = pools_[p];
        for (uint32_t i = pool.n_slots_non_ring; i < pool.n_slots; ++i) {
            const uint32_t s = pool.slot_base + i;
            const uint16_t old_l = slot_layer_[s];
            const uint16_t old_e = slot_exp_[s];
            if (old_l < Q4M_MAX_EXP_LAYER && old_e < Q4M_N_EXPERT) {
                if (slot_of_[old_l][old_e] == (int32_t) s) {
                    slot_of_[old_l][old_e] = -1;
                }
                slot_layer_[s] = 0xFFFFu;
                slot_exp_[s]   = 0xFFFFu;
            }
            clock_ref_[s] = 0u;
        }
        if (pool.next_free > pool.n_slots_non_ring) {
            pool.next_free = pool.n_slots_non_ring;
        }
    }
    for (uint32_t il = 0; il < Q4M_MAX_EXP_LAYER; ++il) {
        const int32_t bs = ring_layer_base_slot_[il];
        if (bs >= 0) {
            const slot_pool & pool = pools_[layer_pool_[il]];
            if ((uint32_t) bs + Q4M_N_EXPERT > pool.slot_base + pool.n_slots_non_ring) {
                ring_layer_base_slot_[il] = -1;
            }
        }
    }
}

void expert_cache::build_ring_plan(
        ring_layer_plan   plan[Q4M_N_LAYER],
        uint64_t        & ev_g2c_cursor,
        uint8_t         * slot_tbl_base,
        bool              is_final_chunk) {
    evict_ring_tail_slots();
    for (uint32_t p = 0; p < n_pools_; ++p) {
        free_slots_[p].clear();
    }

    uint32_t pool_cap[k_max_pools]       = {};
    uint64_t slab_used_mask[k_max_pools] = {};
    for (uint32_t p = 0; p < n_pools_; ++p) {
        pool_cap[p] = std::min<uint32_t>(64u, pools_[p].n_slots_non_ring / Q4M_N_EXPERT);
    }

    // Pass 1: preserve intact cached layers and reserve their 256-slot slabs
    bool is_hit[Q4M_N_LAYER] = {};
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        plan[il] = {};
        const int32_t base_slot = ring_layer_base_slot_[il];
        if (base_slot >= 0) {
            bool intact = true;
            for (uint32_t e = 0; e < Q4M_N_EXPERT; ++e) {
                if (slot_of_[il][e] != base_slot + (int32_t) e) {
                    intact = false;
                    break;
                }
            }
            if (intact) {
                is_hit[il]               = true;
                plan[il].src             = ring_layer_src::CACHED_HIT;
                plan[il].cache_base_slot = base_slot;
                const uint32_t p    = layer_pool_[il];
                const uint32_t rel  = (uint32_t) base_slot - pools_[p].slot_base;
                const uint32_t s_lo = rel / Q4M_N_EXPERT;
                const uint32_t s_hi = (rel + Q4M_N_EXPERT - 1u) / Q4M_N_EXPERT;
                for (uint32_t sb = s_lo; sb <= s_hi && sb < pool_cap[p]; ++sb) {
                    slab_used_mask[p] |= (1ull << sb);
                }
                auto * tbl = (q4m_layer_slot_table *) (slot_tbl_base + (size_t) il * Q4M_LAYER_SLOT_TBL_STRIDE);
                for (uint32_t e = 0; e < Q4M_N_EXPERT; ++e) {
                    tbl->off[e] = slot_byte_off((uint32_t) base_slot + e) | Q4M_EXP_HIT_BIT;
                }
                tbl->hit_cnt  = Q4M_N_EXPERT;
                tbl->miss_cnt = 0u;
                continue;
            }
            ring_layer_base_slot_[il] = -1;
        }
    }

    // Pass 2: assign Bresenham CACHE_FILL slabs (reclaiming scattered slots if needed) or ring buffers
    uint32_t ring_idx = 0u;
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        if (is_hit[il]) {
            continue;
        }

        const uint32_t p = layer_pool_[il];
        slot_pool & pool = pools_[p];
        if (ring_plan_cache_[il] && pool_cap[p] > 0u) {
            int32_t chosen_slab = -1;
            for (uint32_t sb = 0; sb < pool_cap[p]; ++sb) {
                if ((slab_used_mask[p] & (1ull << sb)) == 0ull) {
                    chosen_slab = (int32_t) sb;
                    slab_used_mask[p] |= (1ull << sb);
                    break;
                }
            }
            if (chosen_slab >= 0) {
                const uint32_t rel_bs = (uint32_t) chosen_slab * Q4M_N_EXPERT;
                const uint32_t bs     = pool.slot_base + rel_bs;
                for (uint32_t e = 0; e < Q4M_N_EXPERT; ++e) {
                    const uint32_t s     = bs + e;
                    const uint16_t old_l = slot_layer_[s];
                    const uint16_t old_e = slot_exp_[s];
                    if (old_l < Q4M_MAX_EXP_LAYER && old_e < Q4M_N_EXPERT) {
                        if (slot_of_[old_l][old_e] == (int32_t) s) {
                            slot_of_[old_l][old_e] = -1;
                        }
                        slot_layer_[s] = 0xFFFFu;
                        slot_exp_[s]   = 0xFFFFu;
                    }
                    clock_ref_[s] = 0u;
                }
                if (pool.next_free < rel_bs + Q4M_N_EXPERT) {
                    pool.next_free = rel_bs + Q4M_N_EXPERT;
                }
                plan[il].src             = ring_layer_src::CACHE_FILL;
                plan[il].cache_base_slot = (int32_t) bs;
                continue;
            }
        }

        // Round-robin across ring slots that fit this layer (slot 0 always fits largest layer)
        const size_t need_ring = q4m_align_up(weights_->exp_desc[il].ring_bytes, Q4M_CACHE_PAGE_ALIGN);
        uint32_t use_buf = 0u;
        for (uint32_t off = 0u; off < n_ring_bufs_; ++off) {
            const uint32_t cand = (ring_idx + off) % n_ring_bufs_;
            if (need_ring <= ring_one_bytes_[cand]) {
                use_buf = cand;
                break;
            }
        }
        plan[il].src            = ring_layer_src::RING_BUF;
        plan[il].ring_buf_idx   = (uint8_t) use_buf;
        ring_idx = (use_buf + 1u) % n_ring_bufs_;
    }

    // Assign monotonic GPU->CPU event values; on the final ring chunk signal every layer for trim/harvest
    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        if (plan[il].src == ring_layer_src::RING_BUF || is_final_chunk) {
            plan[il].done_event_val = ++ev_g2c_cursor;
        }
    }
}

void expert_cache::start_ring_prefill(
        id<MTLSharedEvent>    ev_g2c,
        const ring_layer_plan plan[Q4M_N_LAYER],
        uint8_t             * slot_tbl_base,
        bool                  is_final_chunk,
        const uint32_t      * prefill_hist) {
    stop_doorbell();
    if (!db_thread_started_) {
        start_doorbell_thread();
    }
    db_stop_.store(false, std::memory_order_release);
    db_abort_->store(false, std::memory_order_release);
    db_io_error_.store(false, std::memory_order_release);
    ring_ready_layer_.store(0u, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(db_mtx_);
        db_mode_           = db_mode::RING_PREFILL;
        db_ev_g2c_         = ev_g2c;
        db_slot_tbl_base_  = slot_tbl_base;
        db_is_final_chunk_ = is_final_chunk;
        db_prefill_hist_   = prefill_hist;
        std::memcpy(db_ring_plan_, plan, sizeof(db_ring_plan_));
        db_active_         = true;
        ++db_epoch_;
    }
    db_cv_start_.notify_one();
}

bool expert_cache::wait_ring_layer_ready(uint32_t il) {
    const uint32_t want = il + 1u;
    if (ring_ready_layer_.load(std::memory_order_acquire) >= want) {
        return !db_io_error_.load(std::memory_order_acquire);
    }
    std::unique_lock<std::mutex> lk(ring_mtx_);
    ring_cv_.wait(lk, [&]() {
        return ring_ready_layer_.load(std::memory_order_acquire) >= want ||
               db_io_error_.load(std::memory_order_acquire) ||
               db_abort_->load(std::memory_order_acquire) ||
               db_stop_.load(std::memory_order_acquire);
    });
    return !db_io_error_.load(std::memory_order_acquire) &&
           ring_ready_layer_.load(std::memory_order_acquire) >= want;
}

bool expert_cache::load_layer_to_ring(uint32_t layer, uint32_t ring_idx) {
    if (!has_ring_ || ring_idx >= n_ring_bufs_ || !ring_base_[ring_idx] || layer >= Q4M_MAX_EXP_LAYER) {
        return false;
    }
    const auto & d = weights_->exp_desc[layer];
    if (d.ring_bytes > ring_one_bytes_[ring_idx]) {
        return false;
    }
    uint8_t * dst_ptr = ring_base_[ring_idx];
    io_job jobs[k_max_io_threads * 2u];
    size_t n_jobs = 0u;

    const auto t0 = std::chrono::steady_clock::now();
    if (d.is_repacked) {
        const int    fd      = (d.gate_file_idx < weights_->exp_files.size()) ? weights_->exp_files[d.gate_file_idx].fd : -1;
        const size_t l_bytes = d.arena_bytes;
        const size_t chunk_b = q4m_align_up((l_bytes + n_io_threads_ - 1u) / n_io_threads_, Q4M_CACHE_PAGE_ALIGN);
        for (uint32_t t = 0; t < n_io_threads_; ++t) {
            const size_t off = (size_t) t * chunk_b;
            if (off >= l_bytes) break;
            const size_t len = std::min(chunk_b, l_bytes - off);
            jobs[n_jobs++] = { job_kind::PREAD_RAW, 0u, fd, dst_ptr + off, len, d.arena_file_off + off, layer, 0u, 0u, 0u };
        }
    } else {
        const uint32_t per_thr = (Q4M_N_EXPERT + n_io_threads_ - 1u) / n_io_threads_;
        for (uint32_t t = 0; t < n_io_threads_; ++t) {
            const uint32_t e0 = t * per_thr;
            if (e0 >= Q4M_N_EXPERT) break;
            const uint32_t ec = std::min(per_thr, Q4M_N_EXPERT - e0);
            jobs[n_jobs++] = { job_kind::VANILLA_RING_BATCH, 0u, -1, dst_ptr, 0u, 0u, layer, e0, ec, 0u };
        }
    }
    const bool ok = dispatch_io_jobs(jobs, n_jobs);
    stat_io_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (ok) {
        ++stat_ring_layers_read_;
    }
    return ok;
}

void expert_cache::run_doorbell_step() {
    if (db_mode_ == db_mode::DECODE_2PHASE) {
        run_decode_2phase();
    } else if (db_mode_ == db_mode::CACHE_PREFILL) {
        run_cache_prefill();
    } else {
        run_ring_prefill();
    }
}

void expert_cache::run_decode_2phase() {
    const uint32_t n_steps   = (uint32_t) db_steps_.size();
    const uint64_t final_c2g = db_base_c2g_ + (uint64_t) n_steps * 2u;
    io_job miss_jobs[32u * 3u];

    for (uint32_t k = 0; k < n_steps; ++k) {
        const uint64_t want_g2c = db_base_g2c_ + (uint64_t) k + 1u;
        uint32_t spin = 0u;
        const auto wait_t0 = std::chrono::steady_clock::now();
        while (db_ev_g2c_.signaledValue < want_g2c) {
            if (db_stop_.load(std::memory_order_acquire) || db_abort_->load(std::memory_order_acquire)) {
                db_ev_c2g_.signaledValue = final_c2g;
                return;
            }
            if (++spin < 2048u) {
                cpu_relax();
            } else {
                std::this_thread::yield();
                spin = 0u;
                if (std::chrono::steady_clock::now() - wait_t0 > std::chrono::seconds(30)) {
                    std::fprintf(stderr, "qwen4-metal: doorbell timed out waiting for GPU layer %u\n", db_steps_[k].layer);
                    db_io_error_.store(true, std::memory_order_release);
                    db_ev_c2g_.signaledValue = final_c2g;
                    return;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);

        const uint32_t layer = db_steps_[k].layer;
        auto * tbl = (q4m_layer_slot_table *) (db_slot_tbl_base_ + db_steps_[k].slot_off);

        const uint32_t * exp_list = nullptr;
        uint32_t         n_uniq   = 0u;
        if (db_steps_[k].use_ids_t1) {
            exp_list = db_moe_ids_ptr_;
            n_uniq   = Q4M_N_EXPERT_USED;
        } else {
            const auto * dd = (const q4m_moe_dedup *) (db_dedup_base_ + db_steps_[k].dedup_off);
            exp_list = dd->uniq_exp;
            n_uniq   = std::min<uint32_t>(dd->uniq_cnt, 32u);
        }

        ++pinned_gen_;
        uint16_t miss_exp[32];
        uint32_t hit_cnt = 0u;
        uint32_t n_miss  = 0u;

        // Pass 1: resolve hits and pin them before allocating miss slots
        for (uint32_t i = 0; i < n_uniq; ++i) {
            const uint32_t eid = exp_list[i];
            if (eid >= Q4M_N_EXPERT) {
                continue;
            }
            if (db_steps_[k].use_ids_t1) {
                bool dup = false;
                for (uint32_t j = 0; j < i; ++j) {
                    if (exp_list[j] == eid) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    continue;
                }
            }
            const int32_t s = slot_of_[layer][eid];
            if (s >= 0) {
                if (clock_ref_[(uint32_t) s] < 15u) {
                    clock_ref_[(uint32_t) s] = (uint8_t) std::min<uint32_t>(15u, (uint32_t) clock_ref_[(uint32_t) s] + 2u);
                }
                slot_pin_gen_[(uint32_t) s] = pinned_gen_;
                tbl->off[eid] = slot_byte_off((uint32_t) s) | Q4M_EXP_HIT_BIT;
                ++hit_cnt;
                ++stat_hits_;
            } else {
                miss_exp[n_miss++] = (uint16_t) eid;
                ++stat_misses_;
            }
        }

        tbl->hit_cnt  = hit_cnt;
        tbl->miss_cnt = n_miss;
        const uint32_t active_y = (!db_steps_[k].use_ids_t1 && db_steps_[k].routed_z == 1u)
            ? std::min<uint32_t>(n_uniq, db_steps_[k].routed_y)
            : db_steps_[k].routed_y;
        if (hit_cnt > 0u) {
            tbl->ind_hit_gu[0] = Q4M_N_FF_EXP / 4u;
            tbl->ind_hit_gu[1] = active_y;
            tbl->ind_hit_gu[2] = db_steps_[k].routed_z;
        } else {
            tbl->ind_hit_gu[0] = 0u;
            tbl->ind_hit_gu[1] = 0u;
            tbl->ind_hit_gu[2] = 0u;
        }

        // Fast path: 0 misses -> satisfy both hit and miss waits in one signal
        if (n_miss == 0u) {
            tbl->ind_miss_gu[0] = 0u;
            tbl->ind_miss_gu[1] = 0u;
            tbl->ind_miss_gu[2] = 0u;
            tbl->ind_miss_dn[0] = 0u;
            tbl->ind_miss_dn[1] = 0u;
            tbl->ind_miss_dn[2] = 0u;
            std::atomic_thread_fence(std::memory_order_release);
            db_ev_c2g_.signaledValue = db_base_c2g_ + (uint64_t) k * 2u + 2u;
            continue;
        }
        tbl->ind_miss_gu[0] = Q4M_N_FF_EXP / 4u;
        tbl->ind_miss_gu[1] = active_y;
        tbl->ind_miss_gu[2] = db_steps_[k].routed_z;
        tbl->ind_miss_dn[0] = Q4M_N_EMBD / 8u;
        tbl->ind_miss_dn[1] = db_steps_[k].dn_y;
        tbl->ind_miss_dn[2] = 1u;

        // Allocate/pin miss slots and clear stale HIT bits before waking Phase 2
        const auto & d = weights_->exp_desc[layer];
        const int fd_g = (d.gate_file_idx < weights_->exp_files.size()) ? weights_->exp_files[d.gate_file_idx].fd : -1;
        const int fd_u = (d.up_file_idx   < weights_->exp_files.size()) ? weights_->exp_files[d.up_file_idx].fd   : -1;
        const int fd_d = (d.down_file_idx < weights_->exp_files.size()) ? weights_->exp_files[d.down_file_idx].fd : -1;

        size_t n_jobs = 0u;
        for (uint32_t m = 0; m < n_miss; ++m) {
            const uint16_t eid = miss_exp[m];
            const uint32_t s   = alloc_or_evict_slot((uint16_t) layer, eid);
            slot_pin_gen_[s]   = pinned_gen_;
            const uint64_t off = slot_byte_off(s);
            tbl->off[eid]      = off; // bit 63 = 0 (miss)
            uint8_t * dst      = cache_base_ + off;

            if (d.is_repacked) {
                miss_jobs[n_jobs++] = { job_kind::PREAD_RAW, 0u, fd_g, dst, d.gate_exp_bytes,
                                        d.gate_file_off + (uint64_t) eid * d.gate_exp_bytes, layer, eid, 1u, 0u };
                if (!d.is_merged_gu) {
                    miss_jobs[n_jobs++] = { job_kind::PREAD_RAW, 1u, fd_u, dst + d.slot_up_off, d.up_exp_bytes,
                                            d.up_file_off + (uint64_t) eid * d.up_exp_bytes, layer, eid, 1u, 0u };
                }
                miss_jobs[n_jobs++] = { job_kind::PREAD_RAW, 2u, fd_d, dst + d.slot_down_off, d.down_exp_bytes,
                                        d.down_file_off + (uint64_t) eid * d.down_exp_bytes, layer, eid, 1u, 0u };
            } else {
                miss_jobs[n_jobs++] = { job_kind::VANILLA_SLICE, 0u, -1, dst, 0u, 0u, layer, eid, 1u, 0u };
                if (!d.is_merged_gu) {
                    miss_jobs[n_jobs++] = { job_kind::VANILLA_SLICE, 1u, -1, dst, 0u, 0u, layer, eid, 1u, 0u };
                }
                miss_jobs[n_jobs++] = { job_kind::VANILLA_SLICE, 2u, -1, dst, 0u, 0u, layer, eid, 1u, 0u };
            }
        }

        // Publish hits and cleared miss entries so GPU runs Phase 2 while misses stream from SSD
        std::atomic_thread_fence(std::memory_order_release);
        db_ev_c2g_.signaledValue = db_base_c2g_ + (uint64_t) k * 2u + 1u;

        const auto io_t0 = std::chrono::steady_clock::now();
        const bool ok = dispatch_io_jobs(miss_jobs, n_jobs);
        stat_io_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - io_t0).count();

        if (!ok) {
            std::fprintf(stderr, "qwen4-metal: expert cache pread failed on layer %u\n", layer);
            for (uint32_t m = 0; m < n_miss; ++m) {
                const uint16_t eid = miss_exp[m];
                const int32_t  s   = slot_of_[layer][eid];
                if (s >= 0) {
                    slot_of_[layer][eid]      = -1;
                    slot_layer_[(uint32_t) s] = 0xFFFFu;
                    slot_exp_[(uint32_t) s]   = 0xFFFFu;
                    clock_ref_[(uint32_t) s]  = 0u;
                }
            }
            db_io_error_.store(true, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_release);
            db_ev_c2g_.signaledValue = final_c2g;
            return;
        }

        std::atomic_thread_fence(std::memory_order_release);
        db_ev_c2g_.signaledValue = db_base_c2g_ + (uint64_t) k * 2u + 2u;
    }
}

void expert_cache::run_cache_prefill() {
    const uint32_t n_steps   = (uint32_t) db_steps_.size();
    const uint64_t final_c2g = db_base_c2g_ + (uint64_t) n_steps;
    std::vector<io_job> miss_jobs;
    miss_jobs.reserve(Q4M_N_EXPERT * 3u);

    for (uint32_t k = 0; k < n_steps; ++k) {
        const uint64_t want_g2c = db_base_g2c_ + (uint64_t) k + 1u;
        uint32_t spin = 0u;
        const auto wait_t0 = std::chrono::steady_clock::now();
        while (db_ev_g2c_.signaledValue < want_g2c) {
            if (db_stop_.load(std::memory_order_acquire) || db_abort_->load(std::memory_order_acquire)) {
                db_ev_c2g_.signaledValue = final_c2g;
                return;
            }
            if (++spin < 2048u) {
                cpu_relax();
            } else {
                std::this_thread::yield();
                spin = 0u;
                if (std::chrono::steady_clock::now() - wait_t0 > std::chrono::seconds(30)) {
                    std::fprintf(stderr, "qwen4-metal: cache prefill doorbell timed out on layer %u\n", db_steps_[k].layer);
                    db_io_error_.store(true, std::memory_order_release);
                    db_ev_c2g_.signaledValue = final_c2g;
                    return;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);

        const uint32_t layer = db_steps_[k].layer;
        auto * tbl = (q4m_layer_slot_table *) (db_slot_tbl_base_ + db_steps_[k].slot_off);

        uint64_t seen[4] = {};
        uint16_t uniq_exp[Q4M_N_EXPERT];
        uint32_t n_uniq = 0u;
        const uint32_t n_pairs = db_n_tokens_ * Q4M_N_EXPERT_USED;
        for (uint32_t p = 0; p < n_pairs; ++p) {
            const uint32_t e = db_moe_ids_ptr_[p];
            if (e < Q4M_N_EXPERT) {
                const uint64_t bit = 1ull << (e & 63u);
                if ((seen[e >> 6] & bit) == 0ull) {
                    seen[e >> 6] |= bit;
                    uniq_exp[n_uniq++] = (uint16_t) e;
                }
            }
        }

        ++pinned_gen_;
        uint16_t miss_exp[Q4M_N_EXPERT];
        uint32_t hit_cnt = 0u;
        uint32_t n_miss  = 0u;

        for (uint32_t i = 0; i < n_uniq; ++i) {
            const uint16_t eid = uniq_exp[i];
            const int32_t s = slot_of_[layer][eid];
            if (s >= 0) {
                if (clock_ref_[(uint32_t) s] < 15u) {
                    clock_ref_[(uint32_t) s] = (uint8_t) std::min<uint32_t>(15u, (uint32_t) clock_ref_[(uint32_t) s] + 2u);
                }
                slot_pin_gen_[(uint32_t) s] = pinned_gen_;
                tbl->off[eid] = slot_byte_off((uint32_t) s) | Q4M_EXP_HIT_BIT;
                ++hit_cnt;
                ++stat_hits_;
            } else {
                miss_exp[n_miss++] = eid;
                ++stat_misses_;
            }
        }

        tbl->hit_cnt  = hit_cnt;
        tbl->miss_cnt = n_miss;

        if (n_miss > 0u) {
            std::sort(miss_exp, miss_exp + n_miss);

            const auto & d = weights_->exp_desc[layer];
            const int fd_g = (d.gate_file_idx < weights_->exp_files.size()) ? weights_->exp_files[d.gate_file_idx].fd : -1;
            const int fd_u = (d.up_file_idx   < weights_->exp_files.size()) ? weights_->exp_files[d.up_file_idx].fd   : -1;
            const int fd_d = (d.down_file_idx < weights_->exp_files.size()) ? weights_->exp_files[d.down_file_idx].fd : -1;

            uint8_t * miss_dst[Q4M_N_EXPERT];
            for (uint32_t m = 0; m < n_miss; ++m) {
                const uint16_t eid = miss_exp[m];
                const uint32_t s   = alloc_or_evict_slot((uint16_t) layer, eid);
                slot_pin_gen_[s]   = pinned_gen_;
                const uint64_t off = slot_byte_off(s);
                tbl->off[eid]      = off;
                miss_dst[m]        = cache_base_ + off;
            }

            miss_jobs.clear();
            // Group gate, up, and down sweeps in ascending file-offset order
            for (uint32_t role = 0u; role < 3u; ++role) {
                if (role == 1u && d.is_merged_gu) {
                    continue;
                }
                for (uint32_t m = 0; m < n_miss; ++m) {
                    const uint16_t eid = miss_exp[m];
                    uint8_t * dst      = miss_dst[m];
                    if (d.is_repacked) {
                        if (role == 0u) {
                            miss_jobs.push_back({ job_kind::PREAD_RAW, 0u, fd_g, dst, d.gate_exp_bytes,
                                                  d.gate_file_off + (uint64_t) eid * d.gate_exp_bytes, layer, eid, 1u, 0u });
                        } else if (role == 1u) {
                            miss_jobs.push_back({ job_kind::PREAD_RAW, 1u, fd_u, dst + d.slot_up_off, d.up_exp_bytes,
                                                  d.up_file_off + (uint64_t) eid * d.up_exp_bytes, layer, eid, 1u, 0u });
                        } else {
                            miss_jobs.push_back({ job_kind::PREAD_RAW, 2u, fd_d, dst + d.slot_down_off, d.down_exp_bytes,
                                                  d.down_file_off + (uint64_t) eid * d.down_exp_bytes, layer, eid, 1u, 0u });
                        }
                    } else {
                        miss_jobs.push_back({ job_kind::VANILLA_SLICE, (uint8_t) role, -1, dst, 0u, 0u, layer, eid, 1u, 0u });
                    }
                }
            }

            const auto io_t0 = std::chrono::steady_clock::now();
            const bool ok = dispatch_io_jobs(miss_jobs.data(), miss_jobs.size());
            stat_io_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - io_t0).count();
            if (!ok) {
                std::fprintf(stderr, "qwen4-metal: cache prefill pread failed on layer %u\n", layer);
                for (uint32_t m = 0; m < n_miss; ++m) {
                    const uint16_t eid = miss_exp[m];
                    const int32_t  s   = slot_of_[layer][eid];
                    if (s >= 0) {
                        slot_of_[layer][eid]      = -1;
                        slot_layer_[(uint32_t) s] = 0xFFFFu;
                        slot_exp_[(uint32_t) s]   = 0xFFFFu;
                        clock_ref_[(uint32_t) s]  = 0u;
                    }
                }
                db_io_error_.store(true, std::memory_order_release);
                std::atomic_thread_fence(std::memory_order_release);
                db_ev_c2g_.signaledValue = final_c2g;
                return;
            }
        }

        std::atomic_thread_fence(std::memory_order_release);
        db_ev_c2g_.signaledValue = db_base_c2g_ + (uint64_t) k + 1u;
    }
}

void expert_cache::run_ring_prefill() {
    uint64_t prev_ring_done[k_max_ring_bufs] = {};
    int32_t  prev_ring_layer[k_max_ring_bufs];
    for (uint32_t b = 0; b < k_max_ring_bufs; ++b) {
        prev_ring_layer[b] = -1;
    }
    io_job jobs[k_max_io_threads * 2u];

    const bool do_harvest = db_is_final_chunk_ && db_prefill_hist_ != nullptr;
    uint32_t K_warm[k_max_pools] = {};
    std::vector<uint32_t> harvest_free[k_max_pools];
    bool bresenham_trimmed[Q4M_N_LAYER] = {};

    if (do_harvest) {
        uint32_t pool_main_layers[k_max_pools] = {};
        uint32_t pool_total_b[k_max_pools]     = {};
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            const uint32_t p = layer_pool_[il];
            ++pool_main_layers[p];
            const auto src = db_ring_plan_[il].src;
            if (src == ring_layer_src::CACHED_HIT || src == ring_layer_src::CACHE_FILL) {
                ++pool_total_b[p];
            }
        }
        for (uint32_t p = 0; p < n_pools_; ++p) {
            if (pool_main_layers[p] > 0u) {
                K_warm[p] = std::min<uint32_t>(Q4M_N_EXPERT, pools_[p].n_slots_non_ring / pool_main_layers[p]);
            }
        }
        // Simulate exact ring-harvest points; tail-drained ring slots harvest after all Bresenham layers finish
        int32_t sim_prev_layer[k_max_ring_bufs];
        for (uint32_t b = 0; b < k_max_ring_bufs; ++b) {
            sim_prev_layer[b] = -1;
        }
        uint32_t b_pub[k_max_pools]  = {};
        uint32_t r_harv[k_max_pools] = {};
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            const auto & pl = db_ring_plan_[il];
            if (pl.src == ring_layer_src::CACHED_HIT || pl.src == ring_layer_src::CACHE_FILL) {
                ++b_pub[layer_pool_[il]];
            } else {
                const uint32_t buf = (uint32_t) pl.ring_buf_idx;
                if (sim_prev_layer[buf] >= 0) {
                    const uint32_t p = layer_pool_[(uint32_t) sim_prev_layer[buf]];
                    ++r_harv[p];
                    const uint32_t unfin_b = pool_total_b[p] - b_pub[p];
                    const uint32_t avail_slots = (pools_[p].n_slots_non_ring > unfin_b * Q4M_N_EXPERT)
                        ? (pools_[p].n_slots_non_ring - unfin_b * Q4M_N_EXPERT)
                        : 0u;
                    K_warm[p] = std::min<uint32_t>(K_warm[p], avail_slots / (b_pub[p] + r_harv[p]));
                }
                sim_prev_layer[buf] = (int32_t) il;
            }
        }
        for (uint32_t p = 0; p < n_pools_; ++p) {
            std::vector<uint8_t> slab_reserved(pools_[p].n_slots_non_ring, 0u);
            for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
                if (layer_pool_[il] != p) continue;
                const auto & pl = db_ring_plan_[il];
                if (pl.src == ring_layer_src::CACHED_HIT || pl.src == ring_layer_src::CACHE_FILL) {
                    const uint32_t rel = (uint32_t) pl.cache_base_slot - pools_[p].slot_base;
                    for (uint32_t e = 0; e < Q4M_N_EXPERT && rel + e < pools_[p].n_slots_non_ring; ++e) {
                        slab_reserved[rel + e] = 1u;
                    }
                }
            }
            harvest_free[p].reserve(pools_[p].n_slots_non_ring);
            for (uint32_t i = 0; i < pools_[p].n_slots_non_ring; ++i) {
                if (slab_reserved[i]) continue;
                const uint32_t s = pools_[p].slot_base + i;
                const uint16_t old_l = slot_layer_[s];
                const uint16_t old_e = slot_exp_[s];
                if (old_l < Q4M_MAX_EXP_LAYER && old_e < Q4M_N_EXPERT) {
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
        if (!do_harvest) return;
        for (uint32_t p = 0; p < n_pools_; ++p) {
            if (pools_[p].next_free < pools_[p].n_slots_non_ring) {
                pools_[p].next_free = pools_[p].n_slots_non_ring;
            }
            free_slots_[p].assign(harvest_free[p].begin(), harvest_free[p].end());
        }
    };

    auto publish_layer = [&](uint32_t il) {
        {
            std::lock_guard<std::mutex> lk(ring_mtx_);
            ring_ready_layer_.store(il + 1u, std::memory_order_release);
        }
        ring_cv_.notify_all();
    };

    auto wait_gpu_event = [&](uint64_t want_val, uint32_t ctx_il) -> bool {
        if (want_val == 0u) return true;
        uint32_t spin = 0u;
        const auto wait_t0 = std::chrono::steady_clock::now();
        while (db_ev_g2c_.signaledValue < want_val) {
            if (db_stop_.load(std::memory_order_acquire) || db_abort_->load(std::memory_order_acquire)) {
                return false;
            }
            if (++spin < 256u) {
                cpu_relax();
            } else {
                std::this_thread::yield();
                spin = 0u;
                if (std::chrono::steady_clock::now() - wait_t0 > std::chrono::seconds(60)) {
                    std::fprintf(stderr, "qwen4-metal: ring prefill timed out waiting for GPU on layer %u\n", ctx_il);
                    db_io_error_.store(true, std::memory_order_release);
                    ring_cv_.notify_all();
                    return false;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    };

    auto sort_hist_desc = [](const uint32_t * hist, uint16_t order[Q4M_N_EXPERT]) -> uint32_t {
        uint32_t n_active = 0u;
        for (uint32_t e = 0; e < Q4M_N_EXPERT; ++e) {
            order[e] = (uint16_t) e;
            if (hist[e] > 0u) ++n_active;
        }
        std::sort(order, order + Q4M_N_EXPERT, [&](uint16_t a, uint16_t b) {
            if (hist[a] != hist[b]) return hist[a] > hist[b];
            return a < b;
        });
        return n_active;
    };

    // Rank-tiered initial LFU-CLOCK weights: protect hot backbone experts while letting cold tail yield to decode
    auto calc_warm_ref = [](uint32_t cnt, uint32_t rank, uint32_t n_take) -> uint8_t {
        if (n_take == 0u || cnt == 0u) return 0u;
        const uint32_t q = (rank * 4u) / n_take;
        if (q == 0u) return 6u;
        if (q == 1u) return 3u;
        if (q == 2u) return 1u;
        return 0u;
    };

    auto trim_finished_bresenham = [&](uint32_t published_limit) {
        if (!do_harvest) return;
        const uint64_t gpu_val = db_ev_g2c_.signaledValue;
        std::atomic_thread_fence(std::memory_order_acquire);
        uint16_t order[Q4M_N_EXPERT];
        for (uint32_t bl = 0; bl < published_limit; ++bl) {
            if (bresenham_trimmed[bl]) continue;
            const auto & bpl = db_ring_plan_[bl];
            if (bpl.src != ring_layer_src::CACHED_HIT && bpl.src != ring_layer_src::CACHE_FILL) continue;
            if (bpl.done_event_val == 0u || gpu_val < bpl.done_event_val) continue;

            bresenham_trimmed[bl] = true;
            const uint32_t p  = layer_pool_[bl];
            const uint32_t kw = K_warm[p];
            const uint32_t * hist = db_prefill_hist_ + (size_t) bl * Q4M_N_EXPERT;
            const uint32_t n_active = sort_hist_desc(hist, order);
            const uint32_t n_keep = (n_active > 0u) ? std::min<uint32_t>(kw, n_active) : kw;

            for (uint32_t i = 0; i < n_keep; ++i) {
                const uint16_t e = order[i];
                const int32_t s  = slot_of_[bl][e];
                if (s >= 0) {
                    clock_ref_[(uint32_t) s] = calc_warm_ref(hist[e], i, n_keep);
                }
            }
            for (uint32_t i = n_keep; i < Q4M_N_EXPERT; ++i) {
                const uint16_t e = order[i];
                const int32_t s  = slot_of_[bl][e];
                if (s >= 0) {
                    slot_of_[bl][e]            = -1;
                    slot_layer_[(uint32_t) s]  = 0xFFFFu;
                    slot_exp_[(uint32_t) s]    = 0xFFFFu;
                    clock_ref_[(uint32_t) s]   = 0u;
                    harvest_free[p].push_back((uint32_t) s);
                }
            }
            if (n_keep < Q4M_N_EXPERT) {
                ring_layer_base_slot_[bl] = -1;
            }
        }
    };

    auto harvest_ring_layer = [&](uint32_t prev_il, uint32_t buf, uint32_t published_limit) {
        if (!do_harvest) return;
        const uint32_t p  = layer_pool_[prev_il];
        const uint32_t kw = K_warm[p];
        if (kw == 0u) return;

        const uint32_t * hist = db_prefill_hist_ + (size_t) prev_il * Q4M_N_EXPERT;
        uint16_t order[Q4M_N_EXPERT];
        const uint32_t n_active = sort_hist_desc(hist, order);
        const uint32_t n_want   = std::min<uint32_t>(kw, n_active);
        if (n_want == 0u) return;

        trim_finished_bresenham(published_limit);

        // If temporarily short of free slots, wait for an already-published Bresenham layer in this pool
        while (harvest_free[p].size() < n_want) {
            uint64_t next_bl_val = 0u;
            uint32_t next_bl     = 0u;
            for (uint32_t bl = 0; bl < published_limit; ++bl) {
                if (bresenham_trimmed[bl] || layer_pool_[bl] != p) continue;
                const auto & bpl = db_ring_plan_[bl];
                if (bpl.src == ring_layer_src::CACHED_HIT || bpl.src == ring_layer_src::CACHE_FILL) {
                    next_bl_val = bpl.done_event_val;
                    next_bl     = bl;
                    break;
                }
            }
            if (next_bl_val == 0u) break;
            if (!wait_gpu_event(next_bl_val, next_bl)) return;
            trim_finished_bresenham(published_limit);
        }

        const uint32_t n_take = (uint32_t) std::min<size_t>(n_want, harvest_free[p].size());
        if (n_take == 0u) return;

        io_job hjobs[Q4M_N_EXPERT];
        for (uint32_t i = 0; i < n_take; ++i) {
            const uint16_t e = order[i];
            const uint32_t s = harvest_free[p].back();
            harvest_free[p].pop_back();
            hjobs[i] = { job_kind::RING_HARVEST_COPY, (uint8_t) buf, -1, slot_ptr(s), 0u, 0u, prev_il, e, 1u, 0u };
            slot_of_[prev_il][e] = (int32_t) s;
            slot_layer_[s]       = (uint16_t) prev_il;
            slot_exp_[s]         = e;
            clock_ref_[s]        = calc_warm_ref(hist[e], i, n_take);
        }

        const auto ht0 = std::chrono::steady_clock::now();
        dispatch_io_jobs(hjobs, n_take);
        stat_harvest_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
        stat_harvested_  += n_take;
    };

    for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
        if (db_stop_.load(std::memory_order_acquire) || db_abort_->load(std::memory_order_acquire)) {
            finalize_harvest();
            return;
        }
        const auto & pl = db_ring_plan_[il];
        if (pl.src == ring_layer_src::CACHED_HIT) {
            ++stat_ring_layers_cached_;
            publish_layer(il);
            continue;
        }

        if (pl.src == ring_layer_src::CACHE_FILL) {
            const uint32_t base_slot = (uint32_t) pl.cache_base_slot;
            const auto & d = weights_->exp_desc[il];
            const uint32_t per_thr = (Q4M_N_EXPERT + n_io_threads_ - 1u) / n_io_threads_;
            size_t n_jobs = 0u;
            for (uint32_t t = 0; t < n_io_threads_; ++t) {
                const uint32_t e0 = t * per_thr;
                if (e0 >= Q4M_N_EXPERT) break;
                const uint32_t ec = std::min(per_thr, Q4M_N_EXPERT - e0);
                jobs[n_jobs++] = {
                    d.is_repacked ? job_kind::REPACKED_CACHE_BATCH : job_kind::VANILLA_CACHE_BATCH,
                    0u, -1, nullptr, 0u, 0u, il, e0, ec, base_slot
                };
            }
            const auto io_t0 = std::chrono::steady_clock::now();
            const bool ok = dispatch_io_jobs(jobs, n_jobs);
            stat_io_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - io_t0).count();
            if (!ok) {
                std::fprintf(stderr, "qwen4-metal: ring cache_fill failed on layer %u\n", il);
                db_io_error_.store(true, std::memory_order_release);
                ring_cv_.notify_all();
                finalize_harvest();
                return;
            }
            auto * tbl = (q4m_layer_slot_table *) (db_slot_tbl_base_ + (size_t) il * Q4M_LAYER_SLOT_TBL_STRIDE);
            for (uint32_t e = 0; e < Q4M_N_EXPERT; ++e) {
                const int32_t prev_s = slot_of_[il][e];
                if (prev_s >= 0 && (uint32_t) prev_s < n_slots_) {
                    slot_layer_[(uint32_t) prev_s] = 0xFFFFu;
                    slot_exp_[(uint32_t) prev_s]   = 0xFFFFu;
                    clock_ref_[(uint32_t) prev_s]  = 0u;
                }
                const uint32_t s = base_slot + e;
                slot_layer_[s]  = (uint16_t) il;
                slot_exp_[s]    = (uint16_t) e;
                clock_ref_[s]   = 0u;
                slot_of_[il][e] = (int32_t) s;
                tbl->off[e]     = slot_byte_off(s) | Q4M_EXP_HIT_BIT;
            }
            tbl->hit_cnt  = Q4M_N_EXPERT;
            tbl->miss_cnt = 0u;
            ring_layer_base_slot_[il] = (int32_t) base_slot;
            ++stat_ring_layers_read_;
            publish_layer(il);
            continue;
        }

        const uint32_t buf = (uint32_t) pl.ring_buf_idx;
        if (prev_ring_done[buf] > 0u) {
            if (!wait_gpu_event(prev_ring_done[buf], il)) {
                finalize_harvest();
                return;
            }
            if (do_harvest && prev_ring_layer[buf] >= 0) {
                harvest_ring_layer((uint32_t) prev_ring_layer[buf], buf, il);
                prev_ring_layer[buf] = -1;
                if (db_stop_.load(std::memory_order_acquire) || db_abort_->load(std::memory_order_acquire) ||
                    db_io_error_.load(std::memory_order_acquire)) {
                    finalize_harvest();
                    return;
                }
            }
        }

        if (!load_layer_to_ring(il, buf)) {
            std::fprintf(stderr, "qwen4-metal: ring pread failed on layer %u\n", il);
            db_io_error_.store(true, std::memory_order_release);
            ring_cv_.notify_all();
            finalize_harvest();
            return;
        }
        prev_ring_done[buf]  = pl.done_event_val;
        prev_ring_layer[buf] = (int32_t) il;
        publish_layer(il);
    }

    // Drain remaining ring buffers and trailing Bresenham layers in ascending layer order
    if (do_harvest) {
        uint32_t tail_bufs[k_max_ring_bufs];
        uint32_t n_tail = 0u;
        for (uint32_t b = 0; b < n_ring_bufs_; ++b) {
            if (prev_ring_layer[b] >= 0) {
                tail_bufs[n_tail++] = b;
            }
        }
        std::sort(tail_bufs, tail_bufs + n_tail, [&](uint32_t a, uint32_t b) {
            return prev_ring_layer[a] < prev_ring_layer[b];
        });
        for (uint32_t i = 0; i < n_tail; ++i) {
            const uint32_t buf = tail_bufs[i];
            if (!wait_gpu_event(prev_ring_done[buf], (uint32_t) prev_ring_layer[buf])) {
                finalize_harvest();
                return;
            }
            harvest_ring_layer((uint32_t) prev_ring_layer[buf], buf, Q4M_N_LAYER);
            prev_ring_layer[buf] = -1;
            if (db_stop_.load(std::memory_order_acquire) || db_abort_->load(std::memory_order_acquire) ||
                db_io_error_.load(std::memory_order_acquire)) {
                finalize_harvest();
                return;
            }
        }
        // Keep any remaining trailing Bresenham layers intact (set cold tail clock_ref=0 so CLOCK evicts them on demand)
        uint16_t order[Q4M_N_EXPERT];
        for (uint32_t bl = 0; bl < Q4M_N_LAYER; ++bl) {
            if (bresenham_trimmed[bl]) continue;
            const auto & bpl = db_ring_plan_[bl];
            if (bpl.src == ring_layer_src::CACHED_HIT || bpl.src == ring_layer_src::CACHE_FILL) {
                if (!wait_gpu_event(bpl.done_event_val, bl)) {
                    finalize_harvest();
                    return;
                }
                const uint32_t p  = layer_pool_[bl];
                const uint32_t kw = K_warm[p];
                const uint32_t * hist = db_prefill_hist_ + (size_t) bl * Q4M_N_EXPERT;
                const uint32_t n_active = sort_hist_desc(hist, order);
                const uint32_t n_keep = (n_active > 0u) ? std::min<uint32_t>(kw, n_active) : kw;
                for (uint32_t i = 0; i < n_keep; ++i) {
                    const uint16_t e = order[i];
                    const int32_t s  = slot_of_[bl][e];
                    if (s >= 0) {
                        clock_ref_[(uint32_t) s] = calc_warm_ref(hist[e], i, n_keep);
                    }
                }
                for (uint32_t i = n_keep; i < Q4M_N_EXPERT; ++i) {
                    const uint16_t e = order[i];
                    const int32_t s  = slot_of_[bl][e];
                    if (s >= 0) {
                        clock_ref_[(uint32_t) s] = 0u;
                    }
                }
                bresenham_trimmed[bl] = true;
            }
        }
        finalize_harvest();
    }
}

} // namespace q4_metal
