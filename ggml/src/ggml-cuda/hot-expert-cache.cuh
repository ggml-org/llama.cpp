#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

struct ggml_hot_expert_key {
    const void * src0_data;
    int32_t      expert_id;

    bool operator==(const ggml_hot_expert_key & o) const {
        return src0_data == o.src0_data && expert_id == o.expert_id;
    }
};

struct ggml_hot_expert_key_hash {
    size_t operator()(const ggml_hot_expert_key & k) const noexcept {
        size_t h1 = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.src0_data));
        size_t h2 = std::hash<int32_t>{}(k.expert_id);
        return h1 ^ (h2 * 2654435761ULL + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

struct ggml_hot_slot {
    char *              dev_ptr      = nullptr;
    int                 chunk_idx    = -1;
    size_t              slot_stride  = 0;
    ggml_hot_expert_key key          = { nullptr, -1 };
    bool                valid        = false;
    uint64_t            pinned_batch = 0;
    uint64_t            last_epoch   = 0;
    std::list<ggml_hot_slot *>::iterator lru_it;
};

struct ggml_hot_chunk {
    char *                       base = nullptr;
    std::vector<ggml_hot_slot *> slots;
};

struct ggml_hot_size_class {
    size_t                       slot_stride = 0;
    std::list<ggml_hot_slot *>   lru;
    std::vector<ggml_hot_slot *> free_slots;
    std::vector<int>             chunk_indices;
    uint64_t                     recent_reqs = 0;
};

struct ggml_hot_expert_cache_state {
    static constexpr size_t CHUNK_BYTES        = 64ULL * 1024ULL * 1024ULL;
    static constexpr int    NUM_EVENTS         = 64;
    static constexpr int    PREFILL_RING_SLOTS = 4;

    std::mutex mutex;
    bool       initialized = false;
    int        device      = -1;

    ggml_backend_buffer_t pool_buf = nullptr;

    std::vector<ggml_hot_chunk> chunks;
    size_t next_free_chunk = 0;
    std::unordered_map<size_t, ggml_hot_size_class> classes;
    std::unordered_map<ggml_hot_expert_key, ggml_hot_slot *, ggml_hot_expert_key_hash> map;
    std::unordered_map<ggml_hot_expert_key, uint32_t, ggml_hot_expert_key_hash> freq_map;

    cudaStream_t stream_copy             = nullptr;
    cudaEvent_t  copy_events[NUM_EVENTS] = {};
    cudaEvent_t  promo_ev                = nullptr;
    bool         promo_pending           = false;

    float *               h_src1       = nullptr;
    size_t                h_src1_bytes = 0;
    float *               h_dst        = nullptr;
    size_t                h_dst_bytes  = 0;
    ggml_backend_buffer_t d_src1_buf   = nullptr;
    void *                d_src1_ptr   = nullptr;
    size_t                d_src1_bytes = 0;
    ggml_backend_buffer_t d_dst_buf    = nullptr;
    void *                d_dst_ptr    = nullptr;
    size_t                d_dst_bytes  = 0;

    // The staging ring keeps large prefill batches from evicting cached experts.
    ggml_backend_buffer_t d_stage_buf        = nullptr;
    char *                d_stage_ptr        = nullptr;
    size_t                d_stage_slot_bytes = 0;
    cudaEvent_t           stage_done_ev[PREFILL_RING_SLOTS] = {};

    uint64_t epoch          = 1;
    uint64_t batch_id       = 1;
    uint64_t total_reqs     = 0;
    uint64_t rebalance_tick = 0;

    uint64_t calls_decode   = 0;
    uint64_t hits_decode    = 0;
    uint64_t misses_decode  = 0;
    double   ms_decode      = 0.0;
    uint64_t calls_prefill  = 0;
    uint64_t hits_prefill   = 0;
    uint64_t misses_prefill = 0;
    double   ms_prefill     = 0.0;
    std::chrono::steady_clock::time_point last_log = std::chrono::steady_clock::now();

    void ensure_scratch(size_t need_src1, size_t need_dst) {
        if (need_src1 > h_src1_bytes) {
            if (h_src1) {
                cudaFreeHost(h_src1);
                h_src1 = nullptr;
            }
            size_t alloc = std::max(need_src1, size_t(4 * 1024 * 1024));
            CUDA_CHECK(cudaHostAlloc(&h_src1, alloc, cudaHostAllocDefault));
            h_src1_bytes = alloc;
        }
        if (need_dst > h_dst_bytes) {
            if (h_dst) {
                cudaFreeHost(h_dst);
                h_dst = nullptr;
            }
            size_t alloc = std::max(need_dst, size_t(4 * 1024 * 1024));
            CUDA_CHECK(cudaHostAlloc(&h_dst, alloc, cudaHostAllocDefault));
            h_dst_bytes = alloc;
        }
        if (need_src1 > d_src1_bytes) {
            if (d_src1_buf) {
                ggml_backend_buffer_free(d_src1_buf);
                d_src1_buf = nullptr;
                d_src1_ptr = nullptr;
            }
            size_t alloc = std::max(need_src1, size_t(4 * 1024 * 1024));
            d_src1_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), alloc);
            GGML_ASSERT(d_src1_buf != nullptr);
            ggml_backend_buffer_set_usage(d_src1_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            d_src1_ptr   = ggml_backend_buffer_get_base(d_src1_buf);
            d_src1_bytes = alloc;
        }
        if (need_dst > d_dst_bytes) {
            if (d_dst_buf) {
                ggml_backend_buffer_free(d_dst_buf);
                d_dst_buf = nullptr;
                d_dst_ptr = nullptr;
            }
            size_t alloc = std::max(need_dst, size_t(4 * 1024 * 1024));
            d_dst_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), alloc);
            GGML_ASSERT(d_dst_buf != nullptr);
            ggml_backend_buffer_set_usage(d_dst_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            d_dst_ptr   = ggml_backend_buffer_get_base(d_dst_buf);
            d_dst_bytes = alloc;
        }
    }

    void ensure_prefill_stage(size_t slot_stride) {
        if (slot_stride <= d_stage_slot_bytes && d_stage_buf != nullptr) {
            return;
        }
        if (d_stage_buf) {
            ggml_backend_buffer_free(d_stage_buf);
            d_stage_buf = nullptr;
            d_stage_ptr = nullptr;
        }
        size_t alloc_slot = std::max(slot_stride, size_t(8 * 1024 * 1024));
        d_stage_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), alloc_slot * PREFILL_RING_SLOTS);
        GGML_ASSERT(d_stage_buf != nullptr);
        ggml_backend_buffer_set_usage(d_stage_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        d_stage_ptr = (char *) ggml_backend_buffer_get_base(d_stage_buf);
        d_stage_slot_bytes = alloc_slot;
        CUDA_CHECK(cudaMemset(d_stage_ptr, 0, alloc_slot * PREFILL_RING_SLOTS));
    }

    void assign_chunk_to_class(int cidx, ggml_hot_size_class & sc) {
        ggml_hot_chunk & ch = chunks[cidx];
        ch.slots.clear();
        const size_t n_slots = CHUNK_BYTES / sc.slot_stride;
        ch.slots.reserve(n_slots);
        for (size_t i = 0; i < n_slots; i++) {
            ggml_hot_slot * s = new ggml_hot_slot();
            s->dev_ptr     = ch.base + i * sc.slot_stride;
            s->chunk_idx   = cidx;
            s->slot_stride = sc.slot_stride;
            ch.slots.push_back(s);
            sc.free_slots.push_back(s);
        }
        sc.chunk_indices.push_back(cidx);
    }

    bool try_steal_chunk(ggml_hot_size_class & dst_sc, uint64_t cur_batch, bool force_need_one) {
        const size_t n_total_chunks = chunks.size();
        if (n_total_chunks < 2 || total_reqs == 0) {
            return false;
        }
        double dst_share  = double(dst_sc.recent_reqs) / double(total_reqs);
        double dst_target = std::max(1.0, dst_share * double(n_total_chunks));
        if (!force_need_one && double(dst_sc.chunk_indices.size()) + 1.5 >= dst_target) {
            return false;
        }

        ggml_hot_size_class * best_donor = nullptr;
        double best_surplus = -1e9;
        for (auto & kv : classes) {
            ggml_hot_size_class & cand = kv.second;
            if (&cand == &dst_sc || cand.chunk_indices.size() < 2) {
                continue;
            }
            double cand_share  = double(cand.recent_reqs) / double(total_reqs);
            double cand_target = std::max(1.0, cand_share * double(n_total_chunks));
            double surplus = force_need_one ? double(cand.chunk_indices.size()) : (double(cand.chunk_indices.size()) - cand_target);
            if (surplus > best_surplus) {
                best_surplus = surplus;
                best_donor = &cand;
            }
        }
        if (!best_donor || (!force_need_one && best_surplus < 1.0)) {
            return false;
        }

        int best_cidx = -1;
        uint64_t best_max_epoch = UINT64_MAX;
        for (int cidx : best_donor->chunk_indices) {
            const ggml_hot_chunk & ch = chunks[cidx];
            bool pinned = false;
            uint64_t mx = 0;
            for (const ggml_hot_slot * s : ch.slots) {
                if (s->pinned_batch == cur_batch) {
                    pinned = true;
                    break;
                }
                if (s->valid && s->last_epoch > mx) {
                    mx = s->last_epoch;
                }
            }
            if (!pinned && mx < best_max_epoch) {
                best_max_epoch = mx;
                best_cidx = cidx;
            }
        }
        if (best_cidx < 0) {
            return false;
        }

        ggml_hot_chunk & ch = chunks[best_cidx];
        for (ggml_hot_slot * s : ch.slots) {
            if (s->valid) {
                map.erase(s->key);
                best_donor->lru.erase(s->lru_it);
            }
        }
        best_donor->free_slots.erase(
            std::remove_if(best_donor->free_slots.begin(), best_donor->free_slots.end(),
                [best_cidx](ggml_hot_slot * s) { return s->chunk_idx == best_cidx; }),
            best_donor->free_slots.end());
        best_donor->chunk_indices.erase(
            std::remove(best_donor->chunk_indices.begin(), best_donor->chunk_indices.end(), best_cidx),
            best_donor->chunk_indices.end());
        for (ggml_hot_slot * s : ch.slots) {
            delete s;
        }
        ch.slots.clear();
        assign_chunk_to_class(best_cidx, dst_sc);
        return true;
    }

    ggml_hot_slot * acquire_slot(ggml_hot_size_class & sc, uint64_t & cur_batch, cudaStream_t stream_compute) {
        if (sc.free_slots.empty() && next_free_chunk < chunks.size()) {
            assign_chunk_to_class((int) next_free_chunk++, sc);
        }
        if (sc.free_slots.empty()) {
            if (sc.chunk_indices.empty()) {
                try_steal_chunk(sc, cur_batch, true);
            } else if ((++rebalance_tick & 63ULL) == 0) {
                try_steal_chunk(sc, cur_batch, false);
            }
        }
        if (!sc.free_slots.empty()) {
            ggml_hot_slot * s = sc.free_slots.back();
            sc.free_slots.pop_back();
            return s;
        }
        for (auto it = sc.lru.rbegin(); it != sc.lru.rend(); ++it) {
            ggml_hot_slot * s = *it;
            if (s->pinned_batch != cur_batch) {
                map.erase(s->key);
                sc.lru.erase(s->lru_it);
                s->valid = false;
                return s;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_compute));
        cur_batch = ++batch_id;
        if (!sc.lru.empty()) {
            ggml_hot_slot * s = sc.lru.back();
            map.erase(s->key);
            sc.lru.pop_back();
            s->valid = false;
            return s;
        }
        return nullptr;
    }

    void maybe_log_stats() {
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - last_log).count();
        if (dt < 5.0) {
            return;
        }
        last_log = now;
        const uint64_t dec_tot = hits_decode + misses_decode;
        const uint64_t pre_tot = hits_prefill + misses_prefill;
        const double dec_hr = dec_tot ? (100.0 * double(hits_decode) / double(dec_tot)) : 0.0;
        const double pre_hr = pre_tot ? (100.0 * double(hits_prefill) / double(pre_tot)) : 0.0;
        const double dec_avg = calls_decode ? (ms_decode / double(calls_decode)) : 0.0;
        const double pre_avg = calls_prefill ? (ms_prefill / double(calls_prefill)) : 0.0;
        size_t total_slots = 0;
        for (const auto & ch : chunks) {
            total_slots += ch.slots.size();
        }
        GGML_LOG_DEBUG("%s: cached=%zu/%zu | decode: calls=%llu hit=%.1f%% avg=%.2f ms | prefill: calls=%llu hit=%.1f%% avg=%.2f ms\n",
                       __func__, map.size(), total_slots,
                       (unsigned long long) calls_decode, dec_hr, dec_avg,
                       (unsigned long long) calls_prefill, pre_hr, pre_avg);
    }
};

static ggml_hot_expert_cache_state & ggml_hot_expert_state_for_dev(int dev) {
    static ggml_hot_expert_cache_state states[GGML_CUDA_MAX_DEVICES];
    GGML_ASSERT(dev >= 0 && dev < GGML_CUDA_MAX_DEVICES);
    return states[dev];
}

static bool ggml_cuda_hot_expert_init(ggml_backend_t cuda_backend, size_t cache_bytes) {
    if (!cuda_backend || !ggml_backend_is_cuda(cuda_backend) || cache_bytes < ggml_hot_expert_cache_state::CHUNK_BYTES) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) cuda_backend->context;
    const int dev = cuda_ctx->device;
    ggml_hot_expert_cache_state & st = ggml_hot_expert_state_for_dev(dev);
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.initialized) {
        return true;
    }

    ggml_cuda_set_device(dev);
    size_t n_chunks = cache_bytes / ggml_hot_expert_cache_state::CHUNK_BYTES;
    size_t aligned_bytes = n_chunks * ggml_hot_expert_cache_state::CHUNK_BYTES;

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(dev), aligned_bytes);
    if (!buf) {
        GGML_LOG_WARN("%s: failed to allocate %zu MiB on CUDA%d\n", __func__, aligned_bytes / (1024 * 1024), dev);
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    CUDA_CHECK(cudaMemset(ggml_backend_buffer_get_base(buf), 0, aligned_bytes));

    st.device   = dev;
    st.pool_buf = buf;
    char * pool_base = (char *) ggml_backend_buffer_get_base(buf);
    st.chunks.resize(n_chunks);
    for (size_t i = 0; i < n_chunks; i++) {
        st.chunks[i].base = pool_base + i * ggml_hot_expert_cache_state::CHUNK_BYTES;
    }
    st.next_free_chunk = 0;

    CUDA_CHECK(cudaStreamCreateWithFlags(&st.stream_copy, cudaStreamNonBlocking));
    for (int i = 0; i < ggml_hot_expert_cache_state::NUM_EVENTS; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.copy_events[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < ggml_hot_expert_cache_state::PREFILL_RING_SLOTS; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.stage_done_ev[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&st.promo_ev, cudaEventDisableTiming));

    st.initialized = true;
    GGML_LOG_INFO("%s: initialized %zu MiB (%zu chunks) on %s\n",
                  __func__, aligned_bytes / (1024 * 1024), n_chunks, ggml_backend_name(cuda_backend));
    return true;
}

static void ggml_cuda_hot_expert_invalidate(ggml_backend_t cuda_backend, void * base_ptr, size_t size) {
    if (!cuda_backend || !ggml_backend_is_cuda(cuda_backend)) {
        return;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) cuda_backend->context;
    ggml_hot_expert_cache_state & st = ggml_hot_expert_state_for_dev(cuda_ctx->device);
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.initialized) {
        return;
    }

    ggml_cuda_set_device(st.device);
    CUDA_CHECK(cudaStreamSynchronize(st.stream_copy));
    st.promo_pending = false;

    const uintptr_t lo = reinterpret_cast<uintptr_t>(base_ptr);
    const uintptr_t hi = (size == 0) ? UINTPTR_MAX : (lo + size);
    size_t evicted = 0;
    for (auto it = st.map.begin(); it != st.map.end(); ) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(it->first.src0_data);
        if (base_ptr == nullptr || (p >= lo && p < hi)) {
            ggml_hot_slot * s = it->second;
            auto & sc = st.classes[s->slot_stride];
            sc.lru.erase(s->lru_it);
            s->valid = false;
            sc.free_slots.push_back(s);
            it = st.map.erase(it);
            evicted++;
        } else {
            ++it;
        }
    }
    for (auto it = st.freq_map.begin(); it != st.freq_map.end(); ) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(it->first.src0_data);
        if (base_ptr == nullptr || (p >= lo && p < hi)) {
            it = st.freq_map.erase(it);
        } else {
            ++it;
        }
    }

    if (evicted > 0) {
        GGML_LOG_DEBUG("%s: invalidated %zu cached experts (base=%p, size=%zu)\n", __func__, evicted, base_ptr, size);
    }
}

// copies one expert to the GPU and zeroes the row padding after it: quantized kernels such as MMQ read up to
// MATRIX_ROW_PADDING elements past the last row, and a reused slot still holds data of another expert there
static void ggml_hot_expert_upload(char * dst, const char * src, size_t bytes, size_t pad_bytes, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    if (pad_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(dst + bytes, 0, pad_bytes, stream));
    }
}

static bool ggml_cuda_hot_expert_mul_mat_id(ggml_backend_t cuda_backend, ggml_backend_t cpu_backend, ggml_tensor * dst) {
    if (!cuda_backend || !ggml_backend_is_cuda(cuda_backend) || !dst || dst->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (!src0 || !src1 || !ids || src0->ne[2] <= 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    if (ne10 != ne00 || dst->ne[0] != ne01 || dst->ne[1] != n_expert_used || dst->ne[2] != n_tokens || ne12 != n_tokens) {
        return false;
    }
    if (src0->nb[1] != ggml_row_size(src0->type, ne00)) {
        return false;
    }

    const size_t slice_bytes = (size_t) src0->nb[1] * (size_t) ne01;
    const size_t slot_stride = ((slice_bytes + 4096ULL + 4095ULL) / 4096ULL) * 4096ULL;
    const size_t pad_bytes   = ne00 % MATRIX_ROW_PADDING == 0 ? 0 : ggml_row_size(src0->type, MATRIX_ROW_PADDING - ne00 % MATRIX_ROW_PADDING);
    GGML_ASSERT(slice_bytes + pad_bytes <= slot_stride);
    if (slot_stride > ggml_hot_expert_cache_state::CHUNK_BYTES) {
        return false;
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) cuda_backend->context;
    ggml_hot_expert_cache_state & st = ggml_hot_expert_state_for_dev(cuda_ctx->device);
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.initialized) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ggml_cuda_set_device(st.device);
    cudaStream_t stream_compute = cuda_ctx->stream();

    struct pair_idx {
        int32_t tok;
        int32_t iex;
    };
    struct expert_group {
        int32_t               expert_id;
        ggml_hot_slot *       lru_slot;
        size_t                row_off;
        std::vector<pair_idx> pairs;
    };

    const int64_t n_pairs = n_tokens * n_expert_used;
    std::vector<int32_t> exp_to_grp((size_t) ne02, -1);
    std::vector<expert_group> groups;
    groups.reserve((size_t) std::min(ne02, n_pairs));

    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const char * id_row = (const char *) ids->data + tok * ids->nb[1];
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t e = *(const int32_t *) (id_row + iex * ids->nb[0]);
            if (e < 0 || e >= ne02) {
                return false;
            }
            int32_t gidx = exp_to_grp[(size_t) e];
            if (gidx < 0) {
                gidx = (int32_t) groups.size();
                exp_to_grp[(size_t) e] = gidx;
                groups.push_back({ e, nullptr, 0, {} });
            }
            groups[(size_t) gidx].pairs.push_back({ (int32_t) tok, (int32_t) iex });
        }
    }

    auto & sc = st.classes[slot_stride];
    sc.slot_stride = slot_stride;
    uint64_t cur_batch = ++st.batch_id;

    std::vector<size_t> hit_indices;
    std::vector<size_t> miss_indices;
    hit_indices.reserve(groups.size());
    miss_indices.reserve(groups.size());

    for (size_t gi = 0; gi < groups.size(); ++gi) {
        sc.recent_reqs++;
        st.total_reqs++;
        ggml_hot_expert_key key { src0->data, groups[gi].expert_id };
        auto it = st.map.find(key);
        if (it != st.map.end()) {
            ggml_hot_slot * s = it->second;
            s->pinned_batch = cur_batch;
            s->last_epoch   = ++st.epoch;
            sc.lru.splice(sc.lru.begin(), sc.lru, s->lru_it);
            groups[gi].lru_slot = s;
            hit_indices.push_back(gi);
            continue;
        }
        miss_indices.push_back(gi);
    }

    if (st.promo_pending) {
        CUDA_CHECK(cudaStreamWaitEvent(stream_compute, st.promo_ev, 0));
        st.promo_pending = false;
    }

    auto launch_expert = [&](ggml_backend_buffer_t w_buf, char * w_ptr, size_t row_off, int64_t n_rows) {
        ggml_tensor src0_slice;
        memset(&src0_slice, 0, sizeof(src0_slice));
        src0_slice.type   = src0->type;
        src0_slice.buffer = w_buf;
        src0_slice.ne[0]  = ne00;
        src0_slice.ne[1]  = ne01;
        src0_slice.ne[2]  = 1;
        src0_slice.ne[3]  = 1;
        src0_slice.nb[0]  = src0->nb[0];
        src0_slice.nb[1]  = src0->nb[1];
        src0_slice.nb[2]  = src0->nb[1] * ne01;
        src0_slice.nb[3]  = src0_slice.nb[2];
        src0_slice.data   = w_ptr;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.type   = GGML_TYPE_F32;
        src1_slice.buffer = st.d_src1_buf;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = n_rows;
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = sizeof(float);
        src1_slice.nb[1]  = ne10 * sizeof(float);
        src1_slice.nb[2]  = n_rows * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.nb[2];
        src1_slice.data   = (char *) st.d_src1_ptr + row_off * (size_t) ne10 * sizeof(float);

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op      = GGML_OP_MUL_MAT;
        dst_slice.type    = GGML_TYPE_F32;
        dst_slice.buffer  = st.d_dst_buf;
        dst_slice.ne[0]   = ne01;
        dst_slice.ne[1]   = n_rows;
        dst_slice.ne[2]   = 1;
        dst_slice.ne[3]   = 1;
        dst_slice.nb[0]   = sizeof(float);
        dst_slice.nb[1]   = ne01 * sizeof(float);
        dst_slice.nb[2]   = n_rows * dst_slice.nb[1];
        dst_slice.nb[3]   = dst_slice.nb[2];
        dst_slice.data    = (char *) st.d_dst_ptr + row_off * (size_t) ne01 * sizeof(float);
        dst_slice.src[0]  = &src0_slice;
        dst_slice.src[1]  = &src1_slice;

        ggml_cuda_mul_mat(*cuda_ctx, &src0_slice, &src1_slice, &dst_slice);
    };

    const bool hybrid_decode = (n_tokens <= 8) && (cpu_backend != nullptr);
    if (hybrid_decode) {
        // Promote the most frequently missed experts first.
        for (size_t gi : miss_indices) {
            st.freq_map[{ src0->data, groups[gi].expert_id }]++;
        }
        std::sort(miss_indices.begin(), miss_indices.end(), [&](size_t a, size_t b) {
            return st.freq_map[{ src0->data, groups[a].expert_id }] > st.freq_map[{ src0->data, groups[b].expert_id }];
        });

        size_t n_gpu_rows = 0;
        for (size_t gi : hit_indices) {
            n_gpu_rows += groups[gi].pairs.size();
        }

        const size_t need_dst = n_gpu_rows * (size_t) ne01 * sizeof(float);
        std::vector<pair_idx> gpu_row_to_pair;
        if (n_gpu_rows > 0) {
            const size_t need_src1 = n_gpu_rows * (size_t) ne10 * sizeof(float);
            st.ensure_scratch(need_src1, need_dst);
            gpu_row_to_pair.reserve(n_gpu_rows);
            size_t cur_row = 0;
            for (size_t gi : hit_indices) {
                expert_group & g = groups[gi];
                g.row_off = cur_row;
                for (const pair_idx & p : g.pairs) {
                    const float * src_row = (const float *) ((const char *) src1->data + (size_t) p.tok * src1->nb[2] + (size_t) (p.iex % ne11) * src1->nb[1]);
                    memcpy(st.h_src1 + cur_row * (size_t) ne10, src_row, (size_t) ne10 * sizeof(float));
                    gpu_row_to_pair.push_back(p);
                    cur_row++;
                }
            }

            CUDA_CHECK(cudaMemcpyAsync(st.d_src1_ptr, st.h_src1, need_src1, cudaMemcpyHostToDevice, stream_compute));
            for (size_t gi : hit_indices) {
                const expert_group & g = groups[gi];
                launch_expert(st.pool_buf, g.lru_slot->dev_ptr, g.row_off, (int64_t) g.pairs.size());
            }
        }

        struct promotion_job {
            char * dev_ptr;
            const char * host_ptr;
        };
        std::vector<promotion_job> promotion_jobs;
        const bool filling = st.next_free_chunk < st.chunks.size();
        // Seed an extra expert while filling the cache if there are no GPU hits.
        const int max_promotions = filling ? (n_gpu_rows > 0 ? 3 : 4) : 1;
        int n_promotions = 0;
        for (size_t gi : miss_indices) {
            if (n_promotions >= max_promotions) {
                break;
            }
            ggml_hot_expert_key key { src0->data, groups[gi].expert_id };
            if (!filling && st.freq_map[key] < 2) {
                continue;
            }
            ggml_hot_slot * slot = st.acquire_slot(sc, cur_batch, stream_compute);
            if (slot) {
                slot->key          = key;
                slot->valid        = true;
                slot->pinned_batch = cur_batch;
                slot->last_epoch   = ++st.epoch;
                sc.lru.push_front(slot);
                slot->lru_it       = sc.lru.begin();
                st.map[key]        = slot;
                const char * host_w = (const char *) src0->data + (size_t) groups[gi].expert_id * src0->nb[2];
                if (n_gpu_rows > 0) {
                    promotion_jobs.push_back({ slot->dev_ptr, host_w });
                } else {
                    ggml_hot_expert_upload((char *) slot->dev_ptr, (const char *) host_w, slice_bytes, pad_bytes, st.stream_copy);
                }
                n_promotions++;
            }
        }

        std::thread gpu_worker;
        if (n_gpu_rows > 0) {
            // Queue GPU readback and cache promotions while the CPU computes the misses.
            gpu_worker = std::thread([&]() {
                ggml_cuda_set_device(st.device);
                CUDA_CHECK(cudaMemcpyAsync(st.h_dst, st.d_dst_ptr, need_dst, cudaMemcpyDeviceToHost, stream_compute));
                for (const auto & job : promotion_jobs) {
                    ggml_hot_expert_upload((char *) job.dev_ptr, (const char *) job.host_ptr, slice_bytes, pad_bytes, st.stream_copy);
                }
                if (!promotion_jobs.empty()) {
                    CUDA_CHECK(cudaEventRecord(st.promo_ev, st.stream_copy));
                    st.promo_pending = true;
                }
            });
        } else if (n_promotions > 0) {
            CUDA_CHECK(cudaEventRecord(st.promo_ev, st.stream_copy));
            st.promo_pending = true;
        }

        if (!miss_indices.empty()) {
            size_t actual_cpu_rows = 0;
            for (size_t gi : miss_indices) {
                actual_cpu_rows += groups[gi].pairs.size();
            }
            std::vector<float>    cpu_src1(actual_cpu_rows * (size_t) ne10);
            std::vector<int32_t>  cpu_ids(actual_cpu_rows);
            std::vector<float>    cpu_dst(actual_cpu_rows * (size_t) ne01);
            std::vector<pair_idx> miss_row_to_pair;
            miss_row_to_pair.reserve(actual_cpu_rows);
            size_t r = 0;
            for (size_t gi : miss_indices) {
                const expert_group & g = groups[gi];
                for (const pair_idx & p : g.pairs) {
                    const float * src_row = (const float *) ((const char *) src1->data + (size_t) p.tok * src1->nb[2] + (size_t) (p.iex % ne11) * src1->nb[1]);
                    memcpy(cpu_src1.data() + r * (size_t) ne10, src_row, (size_t) ne10 * sizeof(float));
                    cpu_ids[r] = g.expert_id;
                    miss_row_to_pair.push_back(p);
                    r++;
                }
            }
            ggml_tensor t_s1;
            memset(&t_s1, 0, sizeof(t_s1));
            t_s1.type  = GGML_TYPE_F32;
            t_s1.ne[0] = ne10;
            t_s1.ne[1] = 1;
            t_s1.ne[2] = (int64_t) actual_cpu_rows;
            t_s1.ne[3] = 1;
            t_s1.nb[0] = sizeof(float);
            t_s1.nb[1] = ne10 * sizeof(float);
            t_s1.nb[2] = t_s1.nb[1];
            t_s1.nb[3] = t_s1.nb[2] * (size_t) actual_cpu_rows;
            t_s1.data  = cpu_src1.data();

            ggml_tensor t_ids;
            memset(&t_ids, 0, sizeof(t_ids));
            t_ids.type  = GGML_TYPE_I32;
            t_ids.ne[0] = 1;
            t_ids.ne[1] = (int64_t) actual_cpu_rows;
            t_ids.ne[2] = 1;
            t_ids.ne[3] = 1;
            t_ids.nb[0] = sizeof(int32_t);
            t_ids.nb[1] = sizeof(int32_t);
            t_ids.nb[2] = sizeof(int32_t) * (size_t) actual_cpu_rows;
            t_ids.nb[3] = t_ids.nb[2];
            t_ids.data  = cpu_ids.data();

            ggml_tensor t_dst;
            memset(&t_dst, 0, sizeof(t_dst));
            memcpy(t_dst.op_params, dst->op_params, sizeof(t_dst.op_params));
            t_dst.op     = GGML_OP_MUL_MAT_ID;
            t_dst.flags  = dst->flags | GGML_TENSOR_FLAG_COMPUTE;
            t_dst.type   = GGML_TYPE_F32;
            t_dst.ne[0]  = ne01;
            t_dst.ne[1]  = 1;
            t_dst.ne[2]  = (int64_t) actual_cpu_rows;
            t_dst.ne[3]  = 1;
            t_dst.nb[0]  = sizeof(float);
            t_dst.nb[1]  = ne01 * sizeof(float);
            t_dst.nb[2]  = t_dst.nb[1];
            t_dst.nb[3]  = t_dst.nb[2] * (size_t) actual_cpu_rows;
            t_dst.src[0] = dst->src[0];
            t_dst.src[1] = &t_s1;
            t_dst.src[2] = &t_ids;
            t_dst.data   = cpu_dst.data();

            ggml_tensor * node_ptr = &t_dst;
            ggml_cgraph miss_graph;
            memset(&miss_graph, 0, sizeof(miss_graph));
            miss_graph.size    = 1;
            miss_graph.n_nodes = 1;
            miss_graph.nodes   = &node_ptr;

            ggml_status cst = ggml_backend_graph_compute(cpu_backend, &miss_graph);
            GGML_ASSERT(cst == GGML_STATUS_SUCCESS);

            for (size_t i = 0; i < miss_row_to_pair.size(); ++i) {
                const pair_idx & p = miss_row_to_pair[i];
                float * dst_row = (float *) ((char *) dst->data + (size_t) p.tok * dst->nb[2] + (size_t) p.iex * dst->nb[1]);
                memcpy(dst_row, cpu_dst.data() + i * (size_t) ne01, (size_t) ne01 * sizeof(float));
            }
        }

        if (n_gpu_rows > 0) {
            gpu_worker.join();
            CUDA_CHECK(cudaStreamSynchronize(stream_compute));
            for (size_t r = 0; r < gpu_row_to_pair.size(); ++r) {
                const pair_idx & p = gpu_row_to_pair[r];
                float * dst_row = (float *) ((char *) dst->data + (size_t) p.tok * dst->nb[2] + (size_t) p.iex * dst->nb[1]);
                memcpy(dst_row, st.h_dst + r * (size_t) ne01, (size_t) ne01 * sizeof(float));
            }
        }

        st.calls_decode++;
        st.hits_decode   += hit_indices.size();
        st.misses_decode += miss_indices.size();
        st.ms_decode     += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } else {
        const size_t need_src1 = (size_t) n_pairs * (size_t) ne10 * sizeof(float);
        const size_t need_dst  = (size_t) n_pairs * (size_t) ne01 * sizeof(float);
        st.ensure_scratch(need_src1, need_dst);

        std::vector<pair_idx> row_to_pair;
        row_to_pair.reserve((size_t) n_pairs);

        size_t cur_row = 0;
        auto pack_group = [&](size_t gi) {
            expert_group & g = groups[gi];
            g.row_off = cur_row;
            for (const pair_idx & p : g.pairs) {
                const float * src_row = (const float *) ((const char *) src1->data + (size_t) p.tok * src1->nb[2] + (size_t) (p.iex % ne11) * src1->nb[1]);
                memcpy(st.h_src1 + cur_row * (size_t) ne10, src_row, (size_t) ne10 * sizeof(float));
                row_to_pair.push_back(p);
                cur_row++;
            }
        };
        for (size_t gi : hit_indices) {
            pack_group(gi);
        }
        for (size_t gi : miss_indices) {
            pack_group(gi);
        }
        GGML_ASSERT((int64_t) cur_row == n_pairs);

        CUDA_CHECK(cudaMemcpyAsync(st.d_src1_ptr, st.h_src1, need_src1, cudaMemcpyHostToDevice, stream_compute));

        for (size_t gi : hit_indices) {
            const expert_group & g = groups[gi];
            launch_expert(st.pool_buf, g.lru_slot->dev_ptr, g.row_off, (int64_t) g.pairs.size());
        }

        const bool bypass_lru = (n_tokens > 32) && (st.next_free_chunk >= st.chunks.size());
        if (bypass_lru && !miss_indices.empty()) {
            st.ensure_prefill_stage(slot_stride);
            for (size_t mi = 0; mi < miss_indices.size(); ++mi) {
                expert_group & g = groups[miss_indices[mi]];
                const int rslot = (int) (mi % ggml_hot_expert_cache_state::PREFILL_RING_SLOTS);
                char * dst_w = st.d_stage_ptr + (size_t) rslot * st.d_stage_slot_bytes;
                if (mi >= (size_t) ggml_hot_expert_cache_state::PREFILL_RING_SLOTS) {
                    CUDA_CHECK(cudaStreamWaitEvent(st.stream_copy, st.stage_done_ev[rslot], 0));
                }
                const char * host_w = (const char *) src0->data + (size_t) g.expert_id * src0->nb[2];
                ggml_hot_expert_upload((char *) dst_w, (const char *) host_w, slice_bytes, pad_bytes, st.stream_copy);
                cudaEvent_t ev = st.copy_events[mi % ggml_hot_expert_cache_state::NUM_EVENTS];
                CUDA_CHECK(cudaEventRecord(ev, st.stream_copy));
                CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev, 0));
                launch_expert(st.d_stage_buf, dst_w, g.row_off, (int64_t) g.pairs.size());
                CUDA_CHECK(cudaEventRecord(st.stage_done_ev[rslot], stream_compute));
            }
        } else {
            for (size_t mi = 0; mi < miss_indices.size(); ++mi) {
                expert_group & g = groups[miss_indices[mi]];
                ggml_hot_slot * slot = st.acquire_slot(sc, cur_batch, stream_compute);
                if (!slot) {
                    CUDA_CHECK(cudaStreamSynchronize(stream_compute));
                    return false;
                }
                slot->key          = { src0->data, g.expert_id };
                slot->valid        = true;
                slot->pinned_batch = cur_batch;
                slot->last_epoch   = ++st.epoch;
                sc.lru.push_front(slot);
                slot->lru_it      = sc.lru.begin();
                st.map[slot->key] = slot;
                const char * host_w = (const char *) src0->data + (size_t) g.expert_id * src0->nb[2];
                ggml_hot_expert_upload((char *) slot->dev_ptr, (const char *) host_w, slice_bytes, pad_bytes, st.stream_copy);
                cudaEvent_t ev = st.copy_events[mi % ggml_hot_expert_cache_state::NUM_EVENTS];
                CUDA_CHECK(cudaEventRecord(ev, st.stream_copy));
                CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev, 0));
                launch_expert(st.pool_buf, slot->dev_ptr, g.row_off, (int64_t) g.pairs.size());
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(st.h_dst, st.d_dst_ptr, need_dst, cudaMemcpyDeviceToHost, stream_compute));
        CUDA_CHECK(cudaStreamSynchronize(stream_compute));

        for (size_t r = 0; r < row_to_pair.size(); ++r) {
            const pair_idx & p = row_to_pair[r];
            float * dst_row = (float *) ((char *) dst->data + (size_t) p.tok * dst->nb[2] + (size_t) p.iex * dst->nb[1]);
            memcpy(dst_row, st.h_dst + r * (size_t) ne01, (size_t) ne01 * sizeof(float));
        }

        st.calls_prefill++;
        st.hits_prefill   += hit_indices.size();
        st.misses_prefill += miss_indices.size();
        st.ms_prefill     += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    st.maybe_log_stats();
    return true;
}
