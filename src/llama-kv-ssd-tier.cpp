// 3-tier lossless sparse KV cache implementation (VRAM staging -> shared aligned RAM L2 -> NVMe SSD L3).
#include "llama-kv-ssd-tier.h"

#ifdef LLAMA_KV_SSD_UNIT_TEST
#    include <cstdio>
#    define KV_SSD_LOG_INFO(...)  do { (void) 0; } while (0)
#    define KV_SSD_LOG_ERROR(...) fprintf(stderr, __VA_ARGS__)
#else
#    include "llama-impl.h"
#    define KV_SSD_LOG_INFO(...)  LLAMA_LOG_INFO(__VA_ARGS__)
#    define KV_SSD_LOG_ERROR(...) LLAMA_LOG_ERROR(__VA_ARGS__)
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#    include <malloc.h>
#endif

namespace {

constexpr size_t kAlign = 4096;

size_t align_up(size_t x, size_t a) {
    return (x + a - 1) / a * a;
}

void * alloc_aligned_4k(size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
#ifdef _WIN32
    return _aligned_malloc(bytes, kAlign);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, kAlign, bytes) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void free_aligned_4k(void * ptr) {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

uint64_t now_us() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

} // namespace

llama_kv_ssd_tier::~llama_kv_ssd_tier() {
    if (ready_) {
        const stats st = get_stats();
        const uint64_t total_lookups = st.ram_hits + st.ssd_misses;
        const double hit_pct = total_lookups > 0 ? (100.0 * (double) st.ram_hits / (double) total_lookups) : 100.0;
        KV_SSD_LOG_INFO("%s: summary: ram_hits=%llu ssd_misses=%llu (L2 hit=%.1f%%) "
                       "ssd_reads=%llu (%.2f MiB, %.2f ms) ssd_writes=%llu (%.2f MiB, %.2f ms) stage_truncs=%llu\n",
                       __func__,
                       (unsigned long long) st.ram_hits,
                       (unsigned long long) st.ssd_misses,
                       hit_pct,
                       (unsigned long long) st.ssd_reads,
                       (double) st.ssd_read_bytes / (1024.0 * 1024.0),
                       (double) st.ssd_read_us / 1000.0,
                       (unsigned long long) st.ssd_writes,
                       (double) st.ssd_write_bytes / (1024.0 * 1024.0),
                       (double) st.ssd_write_us / 1000.0,
                       (unsigned long long) st.stage_truncs);
    }
    for (auto & s : stores_) {
        if (s && s->is_open()) {
            s->register_read_buffer(nullptr, 0);
            s->close();
        }
    }
    stores_.clear();
    free_aligned_4k(write_stage_);
    write_stage_ = nullptr;
    free_aligned_4k(ram_base_);
    ram_base_ = nullptr;
}

bool llama_kv_ssd_tier::init(const params & p, std::string * err) {
    if (p.n_layers == 0 || p.kv_size == 0 || p.n_stream == 0 || p.cells_per_blk == 0 ||
        p.n_embd_k_gqa == 0 || p.n_embd_v_gqa == 0) {
        if (err) {
            *err = "llama_kv_ssd_tier: invalid geometry parameters";
        }
        return false;
    }

    p_              = p;
    k_row_bytes_    = ggml_row_size(p.type_k, p.n_embd_k_gqa);
    v_row_bytes_    = ggml_row_size(p.type_v, p.n_embd_v_gqa);
    cell_stride_    = k_row_bytes_ + v_row_bytes_;
    block_bytes_    = align_up((size_t) p.cells_per_blk * cell_stride_, kAlign);
    total_cells_    = p.kv_size * p.n_stream;
    blocks_per_lyr_ = (total_cells_ + p.cells_per_blk - 1) / p.cells_per_blk;

    // Ensure L2 RAM has at least enough slots to hold a full prefill chunk's working set.
    const size_t min_slots  = std::max<size_t>(4096, (size_t) p.n_layers * 512);
    const size_t req_bytes  = std::max<size_t>(p.ram_mib, 16) * 1024ULL * 1024ULL;
    n_ram_slots_            = std::max<size_t>(min_slots, req_bytes / block_bytes_);
    // Win11 IoRing buffer registration takes UINT32 length, cap single buffer to <= 3.5 GiB.
    const size_t max_reg_slots = (3584ULL * 1024ULL * 1024ULL) / block_bytes_;
    if (n_ram_slots_ > max_reg_slots) {
        n_ram_slots_ = max_reg_slots;
    }
    ram_bytes_ = n_ram_slots_ * block_bytes_;

    ram_base_ = static_cast<uint8_t *>(alloc_aligned_4k(ram_bytes_));
    if (!ram_base_) {
        if (err) {
            *err = "llama_kv_ssd_tier: failed to allocate L2 RAM pool";
        }
        return false;
    }
    std::memset(ram_base_, 0, ram_bytes_);

    write_stage_ = static_cast<uint8_t *>(alloc_aligned_4k(write_stage_blocks_ * block_bytes_));
    if (!write_stage_) {
        if (err) {
            *err = "llama_kv_ssd_tier: failed to allocate SSD write staging buffer";
        }
        return false;
    }

    slots_.assign(n_ram_slots_, slot_meta{});
    blocks_.assign(p.n_layers, std::vector<block_meta>(blocks_per_lyr_, block_meta{}));
    stage_.resize(p.n_layers);
    cell_to_stage_.assign(total_cells_, -1);
    cell_gen_.assign(total_cells_, 0);
    dedup_gen_  = 1;
    clock_hand_ = 0;
    pin_gen_    = 1;

    stores_.resize(p.n_layers);
    uint32_t n_ioring = 0;
    uint32_t n_reg    = 0;
    for (uint32_t l = 0; l < p.n_layers; ++l) {
        stores_[l] = std::make_unique<llama_kv_ssd_store>();
        std::string store_err;
        if (!stores_[l]->open(p.ssd_dir, block_bytes_, blocks_per_lyr_, &store_err)) {
            if (err) {
                *err = store_err;
            }
            return false;
        }
        if (stores_[l]->using_ioring()) {
            ++n_ioring;
            if (stores_[l]->register_read_buffer(ram_base_, ram_bytes_) && stores_[l]->ioring_registered()) {
                ++n_reg;
            }
        }
    }

    ready_ = true;

    KV_SSD_LOG_INFO("%s: initialized 3-tier sparse KV SSD cache: %u layers, %u cells/stream x %u streams, "
                   "block=%zu B (%u cells/blk, K=%s %zu B, V=%s %zu B), L2 RAM=%.1f MiB (%zu slots), "
                   "IoRing=%u/%u (pre-reg=%u/%u), dir=%s\n",
                   __func__, p.n_layers, p.kv_size, p.n_stream,
                   block_bytes_, p.cells_per_blk,
                   ggml_type_name(p.type_k), k_row_bytes_,
                   ggml_type_name(p.type_v), v_row_bytes_,
                   (double) ram_bytes_ / (1024.0 * 1024.0), n_ram_slots_,
                   n_ioring, p.n_layers, n_reg, p.n_layers,
                   p.ssd_dir.empty() ? "<default temp>" : p.ssd_dir.c_str());

    return true;
}

void llama_kv_ssd_tier::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!ready_) {
        return;
    }
    for (auto & s : slots_) {
        s = slot_meta{};
    }
    for (auto & lb : blocks_) {
        std::fill(lb.begin(), lb.end(), block_meta{});
    }
    clock_hand_ = 0;
    ++pin_gen_;
}

llama_kv_ssd_tier::op_ctx * llama_kv_ssd_tier::get_op_ctx(
        uint32_t layer_idx, int64_t q_start, int64_t n_q, int64_t n_kv, int64_t n_stage, int64_t kpool) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & c : op_ctxs_) {
        if (c.layer_idx == layer_idx && c.q_start == q_start && c.n_q == n_q &&
            c.n_kv == n_kv && c.n_stage == n_stage && c.kpool == kpool) {
            return &c;
        }
    }
    op_ctxs_.push_back(op_ctx{ this, layer_idx, q_start, n_q, n_kv, n_stage, kpool });
    return &op_ctxs_.back();
}

llama_kv_ssd_tier::stats llama_kv_ssd_tier::get_stats() const {
    stats st{};
    st.ram_hits        = stat_ram_hits_.load(std::memory_order_relaxed);
    st.ssd_misses      = stat_ssd_misses_.load(std::memory_order_relaxed);
    st.ssd_reads       = stat_ssd_reads_.load(std::memory_order_relaxed);
    st.ssd_writes      = stat_ssd_writes_.load(std::memory_order_relaxed);
    st.ssd_read_bytes  = stat_ssd_read_bytes_.load(std::memory_order_relaxed);
    st.ssd_write_bytes = stat_ssd_write_bytes_.load(std::memory_order_relaxed);
    st.ssd_read_us     = stat_ssd_read_us_.load(std::memory_order_relaxed);
    st.ssd_write_us    = stat_ssd_write_us_.load(std::memory_order_relaxed);
    st.stage_truncs    = stat_stage_truncs_.load(std::memory_order_relaxed);
    for (const auto & s : stores_) {
        if (s) {
            if (s->using_ioring()) {
                ++st.ioring_layers;
            }
            if (s->ioring_registered()) {
                ++st.reg_layers;
            }
        }
    }
    return st;
}

bool llama_kv_ssd_tier::flush_dirty_batch_locked(int32_t start_slot, uint64_t cur_gen) {
    slot_meta & sm0 = slots_[start_slot];
    if (sm0.layer_idx < 0) {
        return true;
    }
    const int32_t target_layer = sm0.layer_idx;
    if ((blocks_[target_layer][sm0.block_id].flags & FLAG_DIRTY) == 0) {
        return true;
    }

    // Gather up to write_stage_blocks_ contiguous dirty blocks in target_layer starting from sm0.block_id
    // (scanning both backward and forward in block_id space for sequential NVMe write coalescing).
    auto & lblocks = blocks_[target_layer];
    uint32_t b_start = sm0.block_id;
    uint32_t b_end   = sm0.block_id + 1;

    while (b_end < blocks_per_lyr_ && (size_t) (b_end - b_start) < write_stage_blocks_) {
        const block_meta & bm = lblocks[b_end];
        if (bm.ram_slot < 0 || (bm.flags & FLAG_DIRTY) == 0) {
            break;
        }
        if (slots_[bm.ram_slot].pin_gen == cur_gen) {
            break;
        }
        ++b_end;
    }
    while (b_start > 0 && (size_t) (b_end - b_start) < write_stage_blocks_) {
        const block_meta & bm = lblocks[b_start - 1];
        if (bm.ram_slot < 0 || (bm.flags & FLAG_DIRTY) == 0) {
            break;
        }
        if (slots_[bm.ram_slot].pin_gen == cur_gen) {
            break;
        }
        --b_start;
    }

    const uint32_t run_len = b_end - b_start;
    const void * src_ptr = nullptr;
    if (run_len == 1) {
        src_ptr = slot_ptr(start_slot);
    } else {
        for (uint32_t i = 0; i < run_len; ++i) {
            const int32_t s = lblocks[b_start + i].ram_slot;
            std::memcpy(write_stage_ + (size_t) i * block_bytes_, slot_ptr(s), block_bytes_);
        }
        src_ptr = write_stage_;
    }

    const uint64_t t0 = now_us();
    const bool ok = stores_[target_layer]->write_blocks(b_start, src_ptr, run_len);
    const uint64_t dt = now_us() - t0;
    if (!ok) {
        KV_SSD_LOG_ERROR("%s: SSD write failed (layer=%d block=%u len=%u)\n", __func__, target_layer, b_start, run_len);
        return false;
    }

    for (uint32_t i = 0; i < run_len; ++i) {
        block_meta & bm = lblocks[b_start + i];
        bm.flags = (bm.flags | FLAG_ON_SSD) & ~FLAG_DIRTY;
    }
    stat_ssd_writes_.fetch_add(1, std::memory_order_relaxed);
    stat_ssd_write_bytes_.fetch_add((uint64_t) run_len * block_bytes_, std::memory_order_relaxed);
    stat_ssd_write_us_.fetch_add(dt, std::memory_order_relaxed);
    return true;
}

int32_t llama_kv_ssd_tier::alloc_ram_slot_locked(uint64_t cur_gen) {
    const size_t n = n_ram_slots_;
    // Two-pass clock scan: first prefer clean or unreferenced unpinned slots.
    for (size_t pass = 0; pass < 3; ++pass) {
        for (size_t step = 0; step < n; ++step) {
            const size_t idx = clock_hand_;
            clock_hand_ = (clock_hand_ + 1) % n;

            slot_meta & sm = slots_[idx];
            if (sm.layer_idx < 0) {
                return (int32_t) idx;
            }
            if (sm.pin_gen == cur_gen) {
                continue;
            }
            if (pass == 0 && sm.ref_bit) {
                sm.ref_bit = 0;
                continue;
            }
            // Evict this slot (flushing a contiguous dirty run to SSD first if dirty).
            if (!flush_dirty_batch_locked((int32_t) idx, cur_gen)) {
                return -1;
            }
            blocks_[sm.layer_idx][sm.block_id].ram_slot = -1;
            sm.layer_idx = -1;
            sm.block_id  = 0;
            sm.ref_bit   = 0;
            return (int32_t) idx;
        }
    }
    return -1;
}

bool llama_kv_ssd_tier::ensure_blocks_in_ram_locked(
        uint32_t layer_idx, const uint32_t * block_ids, size_t count, uint64_t cur_gen) {
    tmp_miss_blocks_.clear();
    auto & lblocks = blocks_[layer_idx];

    for (size_t i = 0; i < count; ++i) {
        const uint32_t bid = block_ids[i];
        block_meta & bm = lblocks[bid];
        if (bm.ram_slot >= 0) {
            slots_[bm.ram_slot].pin_gen = cur_gen;
            slots_[bm.ram_slot].ref_bit = 1;
            stat_ram_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            tmp_miss_blocks_.push_back(bid);
        }
    }

    if (tmp_miss_blocks_.empty()) {
        return true;
    }

    // Deduplicate and sort misses by block_id for sequential NVMe access order.
    std::sort(tmp_miss_blocks_.begin(), tmp_miss_blocks_.end());
    tmp_miss_blocks_.erase(std::unique(tmp_miss_blocks_.begin(), tmp_miss_blocks_.end()), tmp_miss_blocks_.end());

    tmp_reqs_.clear();
    tmp_reqs_.reserve(tmp_miss_blocks_.size());
    const uint32_t max_coal_blocks = std::max<uint32_t>(1u, (uint32_t) (65536u / block_bytes_));
    size_t n_miss_blocks_read = 0;

    for (uint32_t bid : tmp_miss_blocks_) {
        block_meta & bm = lblocks[bid];
        if (bm.ram_slot >= 0) {
            slots_[bm.ram_slot].pin_gen = cur_gen;
            slots_[bm.ram_slot].ref_bit = 1;
            continue;
        }
        const int32_t slot = alloc_ram_slot_locked(cur_gen);
        if (slot < 0) {
            KV_SSD_LOG_ERROR("%s: L2 RAM pool exhausted (all %zu slots pinned)\n", __func__, n_ram_slots_);
            return false;
        }
        bm.ram_slot            = slot;
        slots_[slot].layer_idx = (int32_t) layer_idx;
        slots_[slot].block_id  = bid;
        slots_[slot].pin_gen   = cur_gen;
        slots_[slot].ref_bit   = 1;

        if (bm.flags & FLAG_ON_SSD) {
            ++n_miss_blocks_read;
            uint8_t * dst = slot_ptr(slot);
            // Coalesce contiguous block_id + contiguous L2 RAM slot into a single <= 64 KiB read SQE.
            if (!tmp_reqs_.empty()) {
                auto & prev = tmp_reqs_.back();
                const uint8_t * prev_end = static_cast<const uint8_t *>(prev.dst_aligned) + (size_t) prev.n_blocks * block_bytes_;
                if (prev.block_id + prev.n_blocks == bid && prev_end == dst && prev.n_blocks < max_coal_blocks) {
                    ++prev.n_blocks;
                    continue;
                }
            }
            llama_kv_ssd_store::read_req req{};
            req.block_id    = bid;
            req.dst_aligned = dst;
            req.n_blocks    = 1;
            tmp_reqs_.push_back(req);
        } else {
            std::memset(slot_ptr(slot), 0, block_bytes_);
        }
    }

    if (!tmp_reqs_.empty()) {
        const uint64_t t0 = now_us();
        const bool ok = stores_[layer_idx]->read_blocks_batch(tmp_reqs_.data(), tmp_reqs_.size());
        const uint64_t dt = now_us() - t0;
        if (!ok) {
            KV_SSD_LOG_ERROR("%s: SSD read_blocks_batch failed (layer=%u count=%zu)\n",
                            __func__, layer_idx, tmp_reqs_.size());
            return false;
        }
        stat_ssd_misses_.fetch_add(n_miss_blocks_read, std::memory_order_relaxed);
        stat_ssd_reads_.fetch_add(1, std::memory_order_relaxed);
        stat_ssd_read_bytes_.fetch_add((uint64_t) n_miss_blocks_read * block_bytes_, std::memory_order_relaxed);
        stat_ssd_read_us_.fetch_add(dt, std::memory_order_relaxed);
    }

    return true;
}

bool llama_kv_ssd_tier::store_rows(
        uint32_t layer_idx,
        const void * k_src,
        const void * v_src,
        const int64_t * k_idxs,
        int64_t n_tokens) {
    if (!ready_ || layer_idx >= p_.n_layers || n_tokens <= 0) {
        return ready_;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t cur_gen = ++pin_gen_;
    const uint32_t cpb     = p_.cells_per_blk;

    // Collect unique blocks touched by this write batch.
    std::vector<uint32_t> touched;
    touched.reserve((size_t) n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t cell = k_idxs[t];
        if (cell < 0 || (uint64_t) cell >= total_cells_) {
            continue;
        }
        touched.push_back((uint32_t) cell / cpb);
    }

    if (!ensure_blocks_in_ram_locked(layer_idx, touched.data(), touched.size(), cur_gen)) {
        return false;
    }

    const uint8_t * k_bytes = static_cast<const uint8_t *>(k_src);
    const uint8_t * v_bytes = static_cast<const uint8_t *>(v_src);
    auto & lblocks          = blocks_[layer_idx];

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t cell = k_idxs[t];
        if (cell < 0 || (uint64_t) cell >= total_cells_) {
            continue;
        }
        const uint32_t bid = (uint32_t) cell / cpb;
        const uint32_t off = (uint32_t) cell % cpb;
        block_meta & bm    = lblocks[bid];
        GGML_ASSERT(bm.ram_slot >= 0);

        uint8_t * dst = slot_ptr(bm.ram_slot) + (size_t) off * cell_stride_;
        std::memcpy(dst, k_bytes + (size_t) t * k_row_bytes_, k_row_bytes_);
        std::memcpy(dst + k_row_bytes_, v_bytes + (size_t) t * v_row_bytes_, v_row_bytes_);
        bm.flags |= FLAG_DIRTY;
    }

    return true;
}

bool llama_kv_ssd_tier::prepare_and_gather_k(
        uint32_t layer_idx,
        const int32_t * top_k,
        int64_t n_top_pool,
        const float * score,
        int64_t n_pool,
        const int32_t * pool_idxs,
        int64_t kpool,
        const int32_t * tail_idxs,
        int64_t n_kv,
        int64_t q_start,
        int64_t n_q,
        int64_t n_stage,
        void * k_stage_dst) {
    if (!ready_ || layer_idx >= p_.n_layers) {
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t cur_gen = ++pin_gen_;
    const uint32_t cpb     = p_.cells_per_blk;

    if (++dedup_gen_ == 0) {
        std::fill(cell_gen_.begin(), cell_gen_.end(), 0);
        dedup_gen_ = 1;
    }
    const uint32_t dgen = dedup_gen_;

    auto & st = stage_[layer_idx];
    st.stage_cells.clear();
    st.stage_slots.clear();
    st.n_q = n_q;

    const int64_t n_tail = kpool - 1;

    // Pass 1: collect all unique live selected cells across queries [q_start, q_start + n_q).
    std::vector<uint32_t> needed_blocks;
    needed_blocks.reserve((size_t) std::min<int64_t>(n_stage, n_q * (n_top_pool + 2)));

    auto add_cell = [&](int32_t cell) {
        if (cell < 0 || cell >= n_kv || (uint32_t) cell >= total_cells_) {
            return;
        }
        if (cell_gen_[cell] != dgen) {
            if ((int64_t) st.stage_cells.size() >= n_stage) {
                stat_stage_truncs_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            const int32_t sidx   = (int32_t) st.stage_cells.size();
            cell_gen_[cell]      = dgen;
            cell_to_stage_[cell] = sidx;
            st.stage_cells.push_back((uint32_t) cell);
            needed_blocks.push_back((uint32_t) cell / cpb);
        }
    };

    for (int64_t qi = 0; qi < n_q; ++qi) {
        const int64_t  qt      = q_start + qi;
        const int32_t * tk_row = top_k + qt * n_top_pool;
        const float *   sc_row = score + qt * n_pool;
        for (int64_t p = 0; p < n_top_pool; ++p) {
            const int32_t pid = tk_row[p];
            if (pid < 0 || pid >= n_pool) {
                continue;
            }
            // A picked pool is live when its score is finite (visible score >= 0, invisible is -inf).
            if (!std::isfinite(sc_row[pid])) {
                continue;
            }
            const int32_t * p_cells = pool_idxs + (int64_t) pid * kpool;
            for (int64_t m = 0; m < kpool; ++m) {
                add_cell(p_cells[m]);
            }
        }
        const int32_t * tl_row = tail_idxs + qt * n_tail;
        for (int64_t m = 0; m < n_tail; ++m) {
            add_cell(tl_row[m]);
        }
    }

    st.n_active = (int64_t) st.stage_cells.size();

    // Sort stage_cells by ascending cell index so FlashAttention reduces in the exact same order
    // as the contiguous VRAM KV cache (improves numerical parity and memory locality).
    std::sort(st.stage_cells.begin(), st.stage_cells.end());
    for (int64_t i = 0; i < st.n_active; ++i) {
        cell_to_stage_[st.stage_cells[i]] = (int32_t) i;
    }

    // Build per-query bitmask over [0 .. n_active).
    st.query_mask.assign((size_t) (n_q * st.n_active), 0);
    for (int64_t qi = 0; qi < n_q; ++qi) {
        const int64_t  qt      = q_start + qi;
        const int32_t * tk_row = top_k + qt * n_top_pool;
        const float *   sc_row = score + qt * n_pool;
        uint8_t *       qm_row = st.query_mask.data() + (size_t) (qi * st.n_active);

        for (int64_t p = 0; p < n_top_pool; ++p) {
            const int32_t pid = tk_row[p];
            if (pid < 0 || pid >= n_pool || !std::isfinite(sc_row[pid])) {
                continue;
            }
            const int32_t * p_cells = pool_idxs + (int64_t) pid * kpool;
            for (int64_t m = 0; m < kpool; ++m) {
                const int32_t cell = p_cells[m];
                if (cell >= 0 && cell < n_kv && (uint32_t) cell < total_cells_ && cell_gen_[cell] == dgen) {
                    qm_row[cell_to_stage_[cell]] = 1;
                }
            }
        }
        const int32_t * tl_row = tail_idxs + qt * n_tail;
        for (int64_t m = 0; m < n_tail; ++m) {
            const int32_t cell = tl_row[m];
            if (cell >= 0 && cell < n_kv && (uint32_t) cell < total_cells_ && cell_gen_[cell] == dgen) {
                qm_row[cell_to_stage_[cell]] = 1;
            }
        }
    }

    // Ensure every needed block is resident in L2 RAM (fetching misses from NVMe SSD in 1 batch).
    if (!ensure_blocks_in_ram_locked(layer_idx, needed_blocks.data(), needed_blocks.size(), cur_gen)) {
        return false;
    }

    // Gather K rows into k_stage_dst and cache slot indices for gather_v_stage.
    st.stage_slots.resize((size_t) st.n_active);
    auto & lblocks = blocks_[layer_idx];
    uint8_t * k_dst = static_cast<uint8_t *>(k_stage_dst);

    for (int64_t i = 0; i < st.n_active; ++i) {
        const uint32_t cell = st.stage_cells[i];
        const uint32_t bid  = cell / cpb;
        const uint32_t off  = cell % cpb;
        const int32_t  slot = lblocks[bid].ram_slot;
        GGML_ASSERT(slot >= 0);
        st.stage_slots[i] = slot;

        const uint8_t * src = slot_ptr(slot) + (size_t) off * cell_stride_;
        std::memcpy(k_dst + (size_t) i * k_row_bytes_, src, k_row_bytes_);
    }

    // Zero any padded trailing rows so FlashAttention never sees NaN/garbage.
    if (st.n_active < n_stage) {
        std::memset(k_dst + (size_t) st.n_active * k_row_bytes_, 0, (size_t) (n_stage - st.n_active) * k_row_bytes_);
    }

    return true;
}

bool llama_kv_ssd_tier::gather_v_stage(uint32_t layer_idx, int64_t n_stage, void * v_stage_dst, int ith, int nth) {
    if (!ready_ || layer_idx >= p_.n_layers) {
        return false;
    }
    const auto & st    = stage_[layer_idx];
    const uint32_t cpb = p_.cells_per_blk;
    uint8_t * v_dst    = static_cast<uint8_t *>(v_stage_dst);

    const int64_t i0 = (st.n_active * ith) / nth;
    const int64_t i1 = (st.n_active * (ith + 1)) / nth;

    for (int64_t i = i0; i < i1; ++i) {
        const uint32_t off  = st.stage_cells[i] % cpb;
        const int32_t  slot = st.stage_slots[i];
        const uint8_t * src = slot_ptr(slot) + (size_t) off * cell_stride_ + k_row_bytes_;
        std::memcpy(v_dst + (size_t) i * v_row_bytes_, src, v_row_bytes_);
    }

    if (ith == 0 && st.n_active < n_stage) {
        std::memset(v_dst + (size_t) st.n_active * v_row_bytes_, 0, (size_t) (n_stage - st.n_active) * v_row_bytes_);
    }

    return true;
}

bool llama_kv_ssd_tier::fill_mask_stage(
        uint32_t layer_idx, int64_t n_stage, int64_t n_q, ggml_type mask_type, void * mask_dst, int ith, int nth) {
    if (!ready_ || layer_idx >= p_.n_layers) {
        return false;
    }
    const auto & st = stage_[layer_idx];
    GGML_ASSERT(st.n_q == n_q);

    // Decode fast-path: single query attends to every active stage cell [0 .. n_active).
    if (n_q == 1) {
        if (ith != 0) {
            return true;
        }
        if (mask_type == GGML_TYPE_F16) {
            const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
            auto * row = static_cast<ggml_fp16_t *>(mask_dst);
            std::fill(row, row + st.n_active, zero);
            std::fill(row + st.n_active, row + n_stage, ninf);
        } else {
            auto * row = static_cast<float *>(mask_dst);
            std::fill(row, row + st.n_active, 0.0f);
            std::fill(row + st.n_active, row + n_stage, -INFINITY);
        }
        return true;
    }

    const int64_t q0 = (n_q * ith) / nth;
    const int64_t q1 = (n_q * (ith + 1)) / nth;

    if (mask_type == GGML_TYPE_F16) {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        auto * dst             = static_cast<ggml_fp16_t *>(mask_dst);
        for (int64_t qi = q0; qi < q1; ++qi) {
            const uint8_t * qm  = st.query_mask.data() + (size_t) (qi * st.n_active);
            ggml_fp16_t *   row = dst + (size_t) (qi * n_stage);
            for (int64_t i = 0; i < st.n_active; ++i) {
                row[i] = qm[i] ? zero : ninf;
            }
            std::fill(row + st.n_active, row + n_stage, ninf);
        }
    } else {
        auto * dst = static_cast<float *>(mask_dst);
        for (int64_t qi = q0; qi < q1; ++qi) {
            const uint8_t * qm  = st.query_mask.data() + (size_t) (qi * st.n_active);
            float *         row = dst + (size_t) (qi * n_stage);
            for (int64_t i = 0; i < st.n_active; ++i) {
                row[i] = qm[i] ? 0.0f : -INFINITY;
            }
            std::fill(row + st.n_active, row + n_stage, -INFINITY);
        }
    }

    return true;
}

bool llama_kv_ssd_tier::read_cell_range(
        uint32_t layer_idx, bool is_v, uint32_t cell_from, uint32_t cell_to, void * dst) {
    if (!ready_ || layer_idx >= p_.n_layers || cell_to <= cell_from || cell_to > total_cells_) {
        return cell_to <= cell_from && ready_;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t cpb       = p_.cells_per_blk;
    const size_t   row_bytes = is_v ? v_row_bytes_ : k_row_bytes_;
    const size_t   row_off   = is_v ? k_row_bytes_ : 0;
    uint8_t *      out       = static_cast<uint8_t *>(dst);

    const uint32_t max_blk_chunk  = (uint32_t) std::max<size_t>(1, std::min<size_t>(1024, n_ram_slots_ / 2));
    const uint32_t max_cell_chunk = max_blk_chunk * cpb;

    std::vector<uint32_t> bids;
    uint32_t cur = cell_from;
    while (cur < cell_to) {
        const uint32_t end = std::min<uint32_t>(cell_to, cur + max_cell_chunk);
        const uint32_t b0  = cur / cpb;
        const uint32_t b1  = (end - 1) / cpb;
        bids.clear();
        bids.reserve((size_t) (b1 - b0 + 1));
        for (uint32_t b = b0; b <= b1; ++b) {
            bids.push_back(b);
        }

        const uint64_t cur_gen = ++pin_gen_;
        if (!ensure_blocks_in_ram_locked(layer_idx, bids.data(), bids.size(), cur_gen)) {
            return false;
        }

        const auto & lblocks = blocks_[layer_idx];
        for (uint32_t c = cur; c < end; ++c) {
            const uint32_t bid  = c / cpb;
            const uint32_t off  = c % cpb;
            const int32_t  slot = lblocks[bid].ram_slot;
            GGML_ASSERT(slot >= 0);
            const uint8_t * src = slot_ptr(slot) + (size_t) off * cell_stride_ + row_off;
            std::memcpy(out + (size_t) (c - cell_from) * row_bytes, src, row_bytes);
        }
        cur = end;
    }

    return true;
}

bool llama_kv_ssd_tier::write_cell_range(
        uint32_t layer_idx, bool is_v, uint32_t cell_from, uint32_t cell_to, const void * src) {
    if (!ready_ || layer_idx >= p_.n_layers || cell_to <= cell_from || cell_to > total_cells_) {
        return cell_to <= cell_from && ready_;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t  cpb       = p_.cells_per_blk;
    const size_t    row_bytes = is_v ? v_row_bytes_ : k_row_bytes_;
    const size_t    row_off   = is_v ? k_row_bytes_ : 0;
    const uint8_t * in        = static_cast<const uint8_t *>(src);

    const uint32_t max_blk_chunk  = (uint32_t) std::max<size_t>(1, std::min<size_t>(1024, n_ram_slots_ / 2));
    const uint32_t max_cell_chunk = max_blk_chunk * cpb;

    std::vector<uint32_t> bids;
    uint32_t cur = cell_from;
    while (cur < cell_to) {
        const uint32_t end = std::min<uint32_t>(cell_to, cur + max_cell_chunk);
        const uint32_t b0  = cur / cpb;
        const uint32_t b1  = (end - 1) / cpb;
        bids.clear();
        bids.reserve((size_t) (b1 - b0 + 1));
        for (uint32_t b = b0; b <= b1; ++b) {
            bids.push_back(b);
        }

        const uint64_t cur_gen = ++pin_gen_;
        if (!ensure_blocks_in_ram_locked(layer_idx, bids.data(), bids.size(), cur_gen)) {
            return false;
        }

        auto & lblocks = blocks_[layer_idx];
        for (uint32_t c = cur; c < end; ++c) {
            const uint32_t bid = c / cpb;
            const uint32_t off = c % cpb;
            block_meta &   bm  = lblocks[bid];
            GGML_ASSERT(bm.ram_slot >= 0);
            uint8_t * dst = slot_ptr(bm.ram_slot) + (size_t) off * cell_stride_ + row_off;
            if (in != nullptr) {
                std::memcpy(dst, in + (size_t) (c - cell_from) * row_bytes, row_bytes);
            } else {
                std::memset(dst, 0, row_bytes);
            }
            bm.flags |= FLAG_DIRTY;
        }
        cur = end;
    }

    return true;
}
