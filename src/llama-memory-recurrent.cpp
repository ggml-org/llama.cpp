#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>

//
// llama_memory_recurrent
//

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                 bool   no_alloc,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
    const layer_filter_cb & filter) : hparams(model.hparams), n_seq_max(n_seq_max), ctxs_bufs(no_alloc) {
    const int32_t n_layer = hparams.n_layer();

    head = 0;
    size = mem_size;
    used = 0;

    this->n_rs_seq  = n_rs_seq;
    this->rs_replay = rs_replay && n_rs_seq > 0;
    rs_idx.assign(n_seq_max, 0);

    cells.clear();
    cells.resize(mem_size);

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                // r and s per layer, plus the separate PLE conv row where the model has one
                /*.mem_size   =*/ size_t((hparams.ple_conv_state() > 0 ? 6u : 5u)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    r_l.resize(n_layer);
    s_l.resize(n_layer);
    p_l.resize(n_layer);
    spk_l.resize(n_layer);
    spv_l.resize(n_layer);
    spgb_l.resize(n_layer);

    for (int i = 0; i < n_layer; i++) {
        if (filter && !filter(i)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, i);
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(i);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, i, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }

        // rs_replay: r is the conv history [channels, d_conv - 1 + n_pend], the window then the pending columns,
        // and spk, spv, spgb hold the gdn k, v, gate and beta of up to n_pend pending tokens
        const int64_t n_pend     = n_rs_seq + 1;
        const int64_t n_steps    = hparams.ssm_householder_count > 0 ? hparams.ssm_householder_count : 1;
        const int64_t n_pend_gdn = n_pend*n_steps;
        const int64_t n_ch       = hparams.n_embd_r() / std::max<int64_t>(1, hparams.ssm_d_conv - 1);
        const int64_t n_embd_r   = this->rs_replay ? n_ch*(hparams.ssm_d_conv - 1 + n_pend) : hparams.n_embd_r();

        const uint32_t n_rows = mem_size * (this->rs_replay ? 1 : 1 + n_rs_seq);
        ggml_tensor * r = ggml_new_tensor_2d(ctx, type_r, n_embd_r, n_rows);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), n_rows);
        ggml_format_name(r, "cache_r_l%d", i);
        ggml_format_name(s, "cache_s_l%d", i);
        r_l[i] = r;
        s_l[i] = s;

        if (this->rs_replay) {
            // k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend]: separate rows, so that a split by heads
            // is one axis of each (-sm tensor). The gate is a scalar per head (g0 = 1), or per key dim for KDA (g0 = S_v)
            const bool    kda  = hparams.n_embd_head_kda != 0;
            const int64_t n_k  = kda ? (int64_t) hparams.n_embd_head_kda*hparams.n_head() : (int64_t) hparams.ssm_d_state*hparams.ssm_n_group;
            int64_t       n_v  = kda ? n_k : (int64_t) hparams.ssm_d_inner;
            if (!kda && n_steps > 1) {
                n_v = (int64_t) hparams.ssm_d_state*hparams.ssm_n_group;
            }
            const int64_t n_gb = kda ? n_k : (int64_t) hparams.ssm_dt_rank;
            ggml_tensor * spk  = ggml_new_tensor_2d(ctx, type_s, n_k*n_pend_gdn, mem_size);
            ggml_tensor * spv  = ggml_new_tensor_2d(ctx, type_s, n_v*n_pend_gdn, mem_size);
            ggml_tensor * spgb = ggml_new_tensor_2d(ctx, type_s, n_gb*2*n_pend_gdn, mem_size);
            ggml_format_name(spk,  "cache_spk_l%d",  i);
            ggml_format_name(spv,  "cache_spv_l%d",  i);
            ggml_format_name(spgb, "cache_spgb_l%d", i);
            spk_l[i]  = spk;
            spv_l[i]  = spv;
            spgb_l[i] = spgb;
        }

        // the PLE history needs its own row: Meta must mirror it while the delta-net conv state next door stays split
        if (hparams.ple_conv_state() > 0 && hparams.is_ple(i)) {
            // rs_replay: [channels, window + n_pend], like r
            const int64_t n_win_p  = (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size;
            const int64_t n_embd_p = this->rs_replay ? hparams.ple_conv_state()/n_win_p*(n_win_p + n_pend) : hparams.ple_conv_state();

            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, n_embd_p, n_rows);
            ggml_format_name(p, "cache_ple_r_l%d", i);
            p_l[i] = p;
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "rs cache");

        LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (is_empty()) {
        if (n_rs_seq > 0) {
            n_rs_seq  = 0;
            rs_replay = false;
            LLAMA_LOG_INFO("%s: disabling rollback snapshots because the memory module is empty\n", __func__);
        }
    }

    {
        const size_t memory_size_r = size_r_bytes();
        const size_t memory_size_s = size_s_bytes();
        const size_t memory_size_p = size_p_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq%s), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_r + memory_size_s + memory_size_p) / (1024.0f * 1024.0f), mem_size, n_layer, n_seq_max, n_rs_seq, rs_replay ? " replay" : "",
                ggml_type_name(type_r), (float)memory_size_r / (1024.0f * 1024.0f),
                ggml_type_name(type_s), (float)memory_size_s / (1024.0f * 1024.0f),
                ggml_type_name(type_r), (float)memory_size_p / (1024.0f * 1024.0f));
    }
}

void llama_memory_recurrent::clear(bool data) {
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].tail = -1;
        cells[i].rs_max = 0;
        cells[i].rs_pend = 0;
        cells[i].rs_rep = 0;
    }

    head = 0;
    used = 0;

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    std::fill(rs_idx.begin(), rs_idx.end(), 0);
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id >= this->n_seq_max) {
        LLAMA_LOG_ERROR("%s: invalid seq_id (%d) - larger than n_seq_max (%d)\n", __func__, seq_id, this->n_seq_max);
        return false;
    }

    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (rm_all) {
        set_rs_idx(seq_id, 0);
    }

    // models like Mamba or RWKV can't have a state partially erased at the end
    // of the sequence because their state isn't preserved for previous tokens
    if (seq_id >= (int64_t) size) {
        // could be fatal
        return false;
    }
    if (0 <= seq_id) {
        int32_t & tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];

            // partial rollback via per-token snapshot index (bounded by the snapshots of the last ubatch)
            if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
                // a cell shared by several sequences cannot move back for only one of them
                if (cell.seq_id.size() > 1) {
                    return false;
                }
                // the filter kept no layer (e.g. an MTP draft context), so only the position moves back
                if (is_empty()) {
                    cell.pos = p0 - 1;
                    return true;
                }
                const llama_pos rollback = cell.pos - (p0 - 1);
                // pending rollback is single-use
                const bool pending = rs_idx[seq_id] != 0;
                if (!pending && rollback >= 1 && rollback <= (llama_pos) cell.rs_max) {
                    if (rs_replay) {
                        // the next ubatch replays only the kept pending tokens
                        cell.rs_pend -= rollback;
                        cell.rs_max = 0;
                    } else {
                        set_rs_idx(seq_id, (uint32_t) rollback);
                    }
                    cell.pos = p0 - 1;
                    return true;
                }
                return false;
            }
            // invalidate tails which will be cleared
            if (p0 <= cell.pos && cell.pos < p1) {
                tail_id = -1;
            }
        }
    } else {
        // seq_id is negative, then the range should include everything or nothing
        if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
            //printf("[DEBUG] inside `llama_memory_recurrent::seq_rm`: `seq_id` is negative, so returning false\n");
            return false;
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].src = -1;
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return true;
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        auto & tail_src = cells[seq_id_src];
        auto & tail_dst = cells[seq_id_dst];
        if (tail_dst.tail >= 0) {
            // clear destination seq_id if it wasn't empty
            auto & cell_dst = cells[tail_dst.tail];

            cell_dst.seq_id.erase(seq_id_dst);
            tail_dst.tail = -1;
            if (cell_dst.seq_id.empty()) {
                cell_dst.pos = -1;
                cell_dst.src = -1;
                used -= 1;
            }
        }
        if (tail_src.tail >= 0) {
            auto & cell_src = cells[tail_src.tail];

            cell_src.seq_id.insert(seq_id_dst);
            tail_dst.tail = tail_src.tail;
        }
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        if ((llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be shifted
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos += shift;
            }
        }
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be changed
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos /= d;
            }
        }
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos result = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::min(result, cells[i].pos);
        }
    }

    if (result == std::numeric_limits<llama_pos>::max()) {
        result = -1;
    }

    return result;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos result = -1;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

void llama_memory_recurrent::set_rs_idx(llama_seq_id seq_id, uint32_t idx) {
    if (seq_id < 0) {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        return;
    }

    assert(n_seq_max == rs_idx.size());

    GGML_ASSERT((uint32_t) seq_id < n_seq_max);
    GGML_ASSERT(idx <= n_rs_seq);

    rs_idx[seq_id] = idx;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    return ctxs_bufs.memory_breakdown();
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // TODO: non-sequential equal split can be done if using unified KV cache
                //       for simplicity, we always use sequential equal split for now
                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                ubatch = balloc.split_equal(n_ubatch, true, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        if (!prepare(ubatches)) {
            break;
        }

        return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

bool llama_memory_recurrent::prepare(const std::vector<llama_ubatch> & ubatches) {
    // simply remember the full state because it is very small for this type of cache
    // TODO: optimize
    auto org_cells = cells;
    auto org_used = used;
    auto org_head = head;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        if (!find_slot(ubatch)) {
            success = false;
            break;
        }
    }

    // restore the original state
    cells = std::move(org_cells);
    used = org_used;
    head = org_head;

    return success;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;
    const uint32_t n_seqs       = ubatch.n_seqs;

    // if we have enough unused cells before the current head ->
    //   better to start searching from the beginning of the cache, hoping to fill it
    if (head > used + 2*n_seqs) {
        head = 0;
    }

    // For recurrent state architectures (like Mamba or RWKV),
    // each cache cell can store the state for a whole sequence.
    // A slot should be always be contiguous.

    // can only process batches with an equal number of new tokens in each sequence
    GGML_ASSERT(ubatch.equal_seqs());

    int32_t min = size - 1;
    int32_t max = 0;

    // everything should fit if all seq_ids are smaller than the max
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens; // first token of sequence set s
        const uint32_t n_seq_id = ubatch.n_seq_id[i];

        for (uint32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                // too big seq_id
                // TODO: would it be possible to resize the cache instead?
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }
            if (j > 0) {
                auto & seq = cells[seq_id];
                if (seq.tail >= 0) {
                    auto & cell = cells[seq.tail];
                    // clear cells from seq_ids that become shared
                    // (should not normally happen, but let's handle it anyway)
                    cell.seq_id.erase(seq_id);
                    seq.tail = -1;
                    if (cell.seq_id.empty()) {
                        cell.pos = -1;
                        cell.src = -1;
                        used -= 1;
                    }
                }
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails_verif;
        tails_verif.assign(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            auto & cell = cells[i];
            for (llama_seq_id seq_id : cell.seq_id) {
                if (tails_verif[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                }
                tails_verif[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails_verif[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
            }
        }
    }
#endif

    // find next empty cell
    uint32_t next_empty_cell = head;

    for (uint32_t i = 0; i < size; ++i) {
        if (next_empty_cell >= size) { next_empty_cell -= size; }
        auto & cell = cells[next_empty_cell];
        if (cell.is_empty()) { break; }
        next_empty_cell += 1;
    }

    // find usable cell range
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        auto & seq_meta = cells[seq_id];
        bool has_cell = false;
        if (seq_meta.tail >= 0) {
            auto & cell = cells[seq_meta.tail];
            GGML_ASSERT(cell.has_seq_id(seq_id));
            // does this seq_id "own" the cell?
            if (cell.seq_id.size() == 1) { has_cell = true; }
        }
        if (!has_cell) {
            auto & empty_cell = cells[next_empty_cell];
            GGML_ASSERT(empty_cell.is_empty());
            // copy old tail into the empty cell
            if (seq_meta.tail >= 0) {
                auto & orig_cell = cells[seq_meta.tail];
                empty_cell.pos = orig_cell.pos;
                empty_cell.src = orig_cell.src;
                empty_cell.rs_pend = orig_cell.rs_pend;
                orig_cell.seq_id.erase(seq_id);
                empty_cell.seq_id.insert(seq_id); // will be overwritten
                GGML_ASSERT(!orig_cell.is_empty()); // has at least one remaining seq_id
            }
            seq_meta.tail = next_empty_cell;
            // find next empty cell
            if (s + 1 < n_seqs) {
                for (uint32_t j = 0; j < size; ++j) {
                    next_empty_cell += 1;
                    if (next_empty_cell >= size) { next_empty_cell -= size; }
                    auto & cell = cells[next_empty_cell];
                    if (cell.is_empty()) { break; }
                }
            }
        }
        if (min > seq_meta.tail) { min = seq_meta.tail; }
        if (max < seq_meta.tail) { max = seq_meta.tail; }
    }

    // gather and re-order
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const int32_t dst_id = s + min;
        const int32_t src_id = cells[ubatch.seq_id[i][0]].tail;
        if (dst_id != src_id) {
            auto & dst_cell = cells[dst_id];
            auto & src_cell = cells[src_id];

            std::swap(dst_cell.pos, src_cell.pos);
            std::swap(dst_cell.src, src_cell.src);
            std::swap(dst_cell.rs_max, src_cell.rs_max);
            std::swap(dst_cell.rs_pend, src_cell.rs_pend);
            std::swap(dst_cell.seq_id, src_cell.seq_id);
            // the cell moved out only gets its final state copied, its rollback snapshots stay behind
            if (!rs_replay) {
                src_cell.rs_max = 0;
            }

            // swap tails
            for (uint32_t j = 0; j < size; ++j) {
                int32_t & tail = cells[j].tail;
                if (tail == src_id) {
                    tail = dst_id;
                } else if (tail == dst_id) {
                    tail = src_id;
                }
            }
        }
    }

    // update the pos of the used seqs
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_pos last_pos = ubatch.pos[i + n_seq_tokens - 1];
        const int32_t cell_id = s + min;
        auto & cell = cells[cell_id];

        if (ubatch.n_pos == 1 && cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
            // What should happen when the pos backtracks or skips a value?
            // Clearing the state mid-batch would require special-casing which isn't done.
            LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_seq_tokens);
        }
        cell.pos = last_pos;
        cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;
        if (rs_replay) {
            // replay what the last ubatch left pending, then keep this ubatch pending if it can be rolled back
            cell.rs_rep  = cell.src >= 0 ? cell.rs_pend : 0;
            cell.rs_pend = cell.rs_max > 0 ? n_seq_tokens : 0;
        }
        cell.seq_id.clear();
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];
            cell.seq_id.insert(seq_id);
            cells[seq_id].tail = cell_id;
        }
    }

    // Find first cell without src refs, to use as the zero-ed state
    {
        // TODO: bake-in src refcounts in the cell metadata
        std::vector<int32_t> refcounts(size, 0);
        for (size_t i = 0; i < size; ++i) {
            const int32_t src = cells[i].src;
            if (src >= 0) {
                refcounts[src] += 1;
            }
        }

        rs_z = -1;
        for (int i = min; i <= max; ++i) {
            if (refcounts[i] == 0) {
                rs_z = i;
                break;
            }
        }

        for (int i = min; i <= max; ++i) {
            if (cells[i].src < 0) {
                GGML_ASSERT(rs_z >= 0);
                cells[i].src0 = rs_z;
            } else {
                // Stage the source ids for all used cells to allow correct seq_* behavior
                // and still make these values available when setting the inputs
                cells[i].src0 = cells[i].src;
            }
            cells[i].src = i; // avoid moving or clearing twice
        }
    }

    // allow getting the range of used cells, from head to head + n
    head = min;
    n    = max - min + 1;
    used = std::count_if(cells.begin(), cells.end(),
        [](const mem_cell & cell){ return !cell.is_empty(); });

    // sanity check
    return n >= n_seqs;
}

bool llama_memory_recurrent::get_can_shift() const {
    // shifting the pos is trivial for recurrent models
    return true;
}

bool llama_memory_recurrent::is_empty() const {
    const bool res = ctxs_bufs.empty();
    assert(!res || total_size() == 0);
    return res;
}

size_t llama_memory_recurrent::total_size() const {
    size_t size = 0;
    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_memory_recurrent::size_r_bytes() const {
    size_t size_r_bytes = 0;

    for (const auto & r : r_l) {
        if (r != nullptr) {
            size_r_bytes += ggml_nbytes(r);
        }
    }


    return size_r_bytes;
}

size_t llama_memory_recurrent::size_s_bytes() const {
    size_t size_s_bytes = 0;

    for (const auto & s : s_l) {
        if (s != nullptr) {
            size_s_bytes += ggml_nbytes(s);
        }
    }

    for (const auto * sp : { &spk_l, &spv_l, &spgb_l }) {
        for (const auto & s : *sp) {
            if (s != nullptr) {
                size_s_bytes += ggml_nbytes(s);
            }
        }
    }

    return size_s_bytes;
}

size_t llama_memory_recurrent::size_p_bytes() const {
    size_t size_p_bytes = 0;

    for (const auto & p : p_l) {
        if (p != nullptr) {
            size_p_bytes += ggml_nbytes(p);
        }
    }

    return size_p_bytes;
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);

    if (io.layout_only()) {
        io.write(&rs_replay, sizeof(rs_replay));
        state_write_data(io, {});
        return;
    }

    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_data; // logical source row ranges
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
        if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            uint32_t rs_idx_cur = 0;

            if (n_rs_seq != 0) {
                if (seq_id != -1) {
                    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < rs_idx.size());
                    rs_idx_cur = rs_idx[seq_id];
                } else {
                    bool has_rs_idx = false;
                    for (const llama_seq_id cell_seq_id : cell.seq_id) {
                        GGML_ASSERT(cell_seq_id >= 0 && (size_t) cell_seq_id < rs_idx.size());

                        const uint32_t seq_rs_idx = rs_idx[cell_seq_id];
                        if (!has_rs_idx) {
                            rs_idx_cur = seq_rs_idx;
                            has_rs_idx = true;
                        } else if (rs_idx_cur != seq_rs_idx) {
                            GGML_ABORT("cannot write shared recurrent state with different rollback indices");
                        }
                    }
                }
            }

            const uint32_t cell_id = rs_idx_cur * size + (cell.src >= 0 ? cell.src : (int32_t) i);
            if (cell_ranges_data.empty() || cell_ranges_data.back().second != cell_id) {
                cell_ranges_data.emplace_back(cell_id, cell_id + 1);
            } else {
                cell_ranges_data.back().second++;
            }

            if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && cell_ranges.size() > 1) {
        GGML_ABORT("cannot save/load multiple ranges of cells to/from device memory\n");
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    cell_count_check = 0;
    for (const auto & range : cell_ranges_data) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    state_write_meta(io, cell_ranges, seq_id);
    state_write_data(io, cell_ranges_data);
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);

    uint32_t cell_count;
    io.read(&cell_count, sizeof(cell_count));

    bool res = true;

    // save the head of the restored cells - could be needed to clear the state
    // the head is valid only when state_read_meta() succeeded
    const bool meta_read = state_read_meta(io, cell_count, seq_id);
    const uint32_t cell_head = head;

    res = res && meta_read;

    try {
        res = res && state_read_data(io, cell_count);
    } catch (...) {
        res = false;
    }

    if (!res) {
        state_clear(seq_id, cell_head, meta_read ? cell_count : 0);
        throw std::runtime_error("failed to restore kv cache");
    }

    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }
}

void llama_memory_recurrent::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = cell.pos;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }

            if (rs_replay) {
                io.write(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }
    }
}

void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const {
    const uint32_t s_trans = 0;
    const uint32_t n_layer = hparams.n_layer();

    io.write(&s_trans, sizeof(s_trans));
    io.write(&n_layer, sizeof(n_layer));

    // Iterate and write all the R tensors first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
        if (r_l[il] == nullptr) continue;

        // Write R tensor type
        const int32_t r_type_i = (int32_t)r_l[il]->type;
        io.write(&r_type_i, sizeof(r_type_i));

        // Write row size of R tensor
        const uint64_t r_size_row = r_l[il]->nb[1];
        io.write(&r_size_row, sizeof(r_size_row));

        // Write each logical cell row range. With pending recurrent rollback,
        // the logical current state may live in a rollback snapshot plane.
        for (const auto & range : cell_ranges) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * r_size_row;
            io.write_tensor(r_l[il], range.first * r_size_row, buf_size);
        }

        // the PLE conv history is a second recurrent row, so it has to travel with the first
        if (p_l[il] != nullptr) {
            const uint64_t p_size_row = p_l[il]->nb[1];
            io.write(&p_size_row, sizeof(p_size_row));

            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor(p_l[il], range.first * p_size_row, range_size * p_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write row size of S tensor
            const uint64_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            io.write(&s_size_row, sizeof(s_size_row));

            // Write each logical cell row range. With pending recurrent rollback,
            // the logical current state may live in a rollback snapshot plane.
            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * s_size_row;
                io.write_tensor(s_l[il], range.first * s_size_row, buf_size);
            }
        }
    } else {
        // When S tensor is transposed, we also need the element size and get the element ranges from each row
        const uint32_t mem_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write element size
            const uint32_t s_size_el = ggml_type_size(s_l[il]->type);
            io.write(&s_size_el, sizeof(s_size_el));

            // Write GQA embedding size
            io.write(&n_embd_s, sizeof(n_embd_s));

            // For each row, we get the element values of each logical cell
            for (uint32_t j = 0; j < n_embd_s; ++j) {
                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * mem_size) * s_size_el;
                    const size_t buf_size = range_size * s_size_el;
                    io.write_tensor(s_l[il], src_offset, buf_size);
                }
            }
        }
    }

    // rs_replay pending inputs travel with their cells
    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t == nullptr) continue;

                const uint64_t size_row = t->nb[1];
                io.write(&size_row, sizeof(size_row));

                for (const auto & range : cell_ranges) {
                    io.write_tensor(t, range.first * size_row, (range.second - range.first) * size_row);
                }
            }
        }
    }
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        std::vector<uint32_t> rs_pend(cell_count, 0);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (rs_replay) {
                io.read(&rs_pend[i], sizeof(rs_pend[i]));
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0] = &dest_seq_id;

        if (!find_slot(ubatch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));

        for (uint32_t i = 0; i < cell_count; ++i) {
            cells[head + i].rs_pend = rs_pend[i];
            cells[head + i].rs_max  = 0;
        }
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= this->n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, this->n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }

            if (rs_replay) {
                io.read(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }

        head = 0;
        used = cell_count;
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t cell_id = head + i;
        // make sure the recurrent states will keep their restored state
        cells[cell_id].src = cell_id;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t s_trans;
    uint32_t n_layer;
    io.read(&s_trans, sizeof(s_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer());
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (false != (bool) s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers
        if (r_l[il] == nullptr) continue;

        // Read type of key
        int32_t r_type_i_ref;
        io.read(&r_type_i_ref, sizeof(r_type_i_ref));
        const int32_t r_type_i = (int32_t) r_l[il]->type;
        if (r_type_i != r_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r type (%d != %d, layer %d)\n", __func__, r_type_i, r_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t r_size_row_ref;
        io.read(&r_size_row_ref, sizeof(r_size_row_ref));
        const size_t r_size_row = r_l[il]->nb[1];
        if (r_size_row != r_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r row size (%zu != %zu, layer %d)\n", __func__, r_size_row, (size_t) r_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            // Read and set the keys for the whole cell range
            io.read_tensor(r_l[il], head * r_size_row, cell_count * r_size_row);
        }

        if (p_l[il] != nullptr) {
            uint64_t p_size_row_ref;
            io.read(&p_size_row_ref, sizeof(p_size_row_ref));
            const size_t p_size_row = p_l[il]->nb[1];
            if (p_size_row != p_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched ple row size (%zu != %zu, layer %d)\n", __func__, p_size_row, (size_t) p_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                io.read_tensor(p_l[il], head * p_size_row, cell_count * p_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;

            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t s_size_row_ref;
            io.read(&s_size_row_ref, sizeof(s_size_row_ref));
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            if (s_size_row != s_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s row size (%zu != %zu, layer %d)\n", __func__, s_size_row, (size_t) s_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                // Read and set the values for the whole cell range
                io.read_tensor(s_l[il], head * s_size_row, cell_count * s_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t s_size_el_ref;
            io.read(&s_size_el_ref, sizeof(s_size_el_ref));
            const size_t s_size_el = ggml_type_size(s_l[il]->type);
            if (s_size_el != s_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s element size (%zu != %zu, layer %d)\n", __func__, s_size_el, (size_t) s_size_el_ref, il);
                return false;
            }

            // Read state embedding size
            uint32_t n_embd_s_ref;
            io.read(&n_embd_s_ref, sizeof(n_embd_s_ref));
            if (n_embd_s != n_embd_s_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s embedding size (%u != %u, layer %d)\n", __func__, n_embd_s, n_embd_s_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_s; ++j) {
                    const size_t dst_offset = (head + j * size) * s_size_el;
                    io.read_tensor(s_l[il], dst_offset, cell_count * s_size_el);
                }
            }
        }
    }

    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t == nullptr) continue;

                uint64_t size_row_ref;
                io.read(&size_row_ref, sizeof(size_row_ref));
                if (size_row_ref != t->nb[1]) {
                    LLAMA_LOG_ERROR("%s: mismatched pending row size (%zu != %zu, layer %d)\n", __func__, t->nb[1], (size_t) size_row_ref, il);
                    return false;
                }

                if (cell_count) {
                    io.read_tensor(t, head * t->nb[1], cell_count * t->nb[1]);
                }
            }
        }
    }

    return true;
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
// the transposed s layout is not handled - state_read_data() rejects it before any write
void llama_memory_recurrent::state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count) {
    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    if (cell_count == 0) {
        return;
    }

    const uint32_t n_layer = hparams.n_layer();

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] != nullptr) {
            const size_t r_size_row = r_l[il]->nb[1];
            try {
                ggml_backend_tensor_memset(r_l[il], 0, cell_head * r_size_row, cell_count * r_size_row);
            } catch (...) {
            }
        }

        if (s_l[il] != nullptr) {
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            try {
                ggml_backend_tensor_memset(s_l[il], 0, cell_head * s_size_row, cell_count * s_size_row);
            } catch (...) {
            }
        }

        if (p_l[il] != nullptr) {
            const size_t p_size_row = p_l[il]->nb[1];
            try {
                ggml_backend_tensor_memset(p_l[il], 0, cell_head * p_size_row, cell_count * p_size_row);
            } catch (...) {
            }
        }

        if (rs_replay) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t != nullptr) {
                    const size_t size_row = t->nb[1];
                    try {
                        ggml_backend_tensor_memset(t, 0, cell_head * size_row, cell_count * size_row);
                    } catch (...) {
                    }
                }
            }
        }
    }
}

static bool rs_type_supports_f32_roundtrip(ggml_type type, uint32_t n_cols) {
    return llama_memory_type_supports_f32_roundtrip(type, n_cols);
}

static bool rs_validate_f32_for_type(ggml_type dst_type, const float * src, int64_t n_elems) {
    if (!src || n_elems <= 0) {
        return false;
    }
    if (dst_type == GGML_TYPE_F32) {
        for (int64_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(src[i])) {
                return false;
            }
        }
        return true;
    }
    if (dst_type == GGML_TYPE_F16) {
        for (int64_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(src[i])) {
                return false;
            }
            const ggml_fp16_t h = ggml_fp32_to_fp16(src[i]);
            if ((h & 0x7C00u) == 0x7C00u) {
                return false;
            }
        }
        return true;
    }
    if (dst_type == GGML_TYPE_BF16) {
        for (int64_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(src[i])) {
                return false;
            }
            const ggml_bf16_t b = ggml_fp32_to_bf16(src[i]);
            if ((b.bits & 0x7F80u) == 0x7F80u) {
                return false;
            }
        }
        return true;
    }
    const auto * traits = ggml_get_type_traits(dst_type);
    if (n_elems > (int64_t) std::numeric_limits<int>::max() ||
        !rs_type_supports_f32_roundtrip(dst_type, (uint32_t) n_elems) ||
        !traits || !traits->from_float_ref || !traits->to_float || traits->blck_size <= 0 || (n_elems % traits->blck_size) != 0) {
        return false;
    }
    if (!llama_memory_validate_quant_f32_blocks(dst_type, src, n_elems)) {
        return false;
    }
    const size_t row_bytes = ggml_row_size(dst_type, n_elems);
    std::vector<uint8_t> dst(row_bytes);
    traits->from_float_ref(src, dst.data(), n_elems);
    if (!ggml_validate_row_data(dst_type, dst.data(), row_bytes)) {
        return false;
    }
    std::vector<float> check((size_t) n_elems);
    traits->to_float(dst.data(), check.data(), n_elems);
    for (int64_t i = 0; i < n_elems; ++i) {
        if (!std::isfinite(check[(size_t) i])) {
            return false;
        }
    }
    return true;
}

static void rs_pack_conv_state_f32(
        const float * src,
        uint32_t n_elems,
        uint32_t n_taps,
        uint32_t dim,
        int64_t ne0,
        bool replay,
        std::vector<float> & out) {
    out.assign((size_t) ne0, 0.0f);
    if (!replay) {
        // Canonical [n_taps, dim] -> ggml [dim, n_taps] (tap fastest)
        for (uint32_t tap = 0; tap < n_taps; ++tap) {
            for (uint32_t ch = 0; ch < dim; ++ch) {
                out[(size_t) ch * n_taps + tap] = src[(size_t) tap * dim + ch];
            }
        }
    } else {
        // rs_replay stores [n_taps + n_pend, dim] (channel fastest); trailing n_pend rows stay zero
        std::memcpy(out.data(), src, (size_t) n_elems * sizeof(float));
    }
}

static bool rs_convert_from_f32(
        ggml_type dst_type,
        const float * src,
        uint8_t * dst,
        int64_t n_elems,
        bool prevalidated = false) {
    if (!src || !dst || n_elems <= 0) {
        return false;
    }
    if (!prevalidated) {
        for (int64_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(src[i])) {
                return false;
            }
        }
    }
    if (dst_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n_elems * sizeof(float));
        return true;
    }
    if (dst_type == GGML_TYPE_F16) {
        auto * dst_f16 = reinterpret_cast<ggml_fp16_t *>(dst);
        ggml_fp32_to_fp16_row(src, dst_f16, n_elems);
        if (!prevalidated) {
            for (int64_t i = 0; i < n_elems; ++i) {
                if ((dst_f16[i] & 0x7C00u) == 0x7C00u) {
                    return false;
                }
            }
        }
        return true;
    }
    if (dst_type == GGML_TYPE_BF16) {
        auto * dst_bf16 = reinterpret_cast<ggml_bf16_t *>(dst);
        ggml_fp32_to_bf16_row(src, dst_bf16, n_elems);
        if (!prevalidated) {
            for (int64_t i = 0; i < n_elems; ++i) {
                if ((dst_bf16[i].bits & 0x7F80u) == 0x7F80u) {
                    return false;
                }
            }
        }
        return true;
    }
    const auto * traits = ggml_get_type_traits(dst_type);
    if (n_elems > (int64_t) std::numeric_limits<int>::max() ||
        !rs_type_supports_f32_roundtrip(dst_type, (uint32_t) n_elems) ||
        !traits || !traits->from_float_ref || !traits->to_float || traits->blck_size <= 0 || (n_elems % traits->blck_size) != 0) {
        return false;
    }
    if (prevalidated) {
        traits->from_float_ref(src, dst, n_elems);
        return true;
    }
    if (!llama_memory_validate_quant_f32_blocks(dst_type, src, n_elems)) {
        return false;
    }
    const size_t row_bytes = ggml_row_size(dst_type, n_elems);
    traits->from_float_ref(src, dst, n_elems);
    if (!ggml_validate_row_data(dst_type, dst, row_bytes)) {
        return false;
    }
    std::vector<float> check((size_t) n_elems);
    traits->to_float(dst, check.data(), n_elems);
    for (int64_t i = 0; i < n_elems; ++i) {
        if (!std::isfinite(check[(size_t) i])) {
            return false;
        }
    }
    return true;
}

static bool rs_convert_to_f32(ggml_type src_type, const uint8_t * src, float * dst, int64_t n_elems) {
    if (!src || !dst || n_elems <= 0) {
        return false;
    }
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n_elems * sizeof(float));
        return true;
    }
    if (src_type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), dst, n_elems);
        return true;
    }
    if (src_type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), dst, n_elems);
        return true;
    }
    const auto * traits = ggml_get_type_traits(src_type);
    if (!traits || !traits->to_float || traits->blck_size <= 0 || (n_elems % traits->blck_size) != 0) {
        return false;
    }
    traits->to_float(src, dst, n_elems);
    return true;
}

bool llama_memory_recurrent::owns_layer(uint32_t il) const {
    return il < r_l.size() && r_l[il] != nullptr && s_l[il] != nullptr;
}

uint32_t llama_memory_recurrent::get_n_layers() const {
    uint32_t count = 0;
    for (size_t il = 0; il < r_l.size(); ++il) {
        if (r_l[il] != nullptr) {
            ++count;
        }
    }
    return count;
}

bool llama_memory_recurrent::supports_hybrid_recurrent() const {
    if (ctxs_bufs.no_alloc || size == 0 || n_seq_max == 0 || is_empty()) {
        return false;
    }
    // Only canonical Mamba/Mamba2/GDN recurrent state layouts are supported here; fail closed on RWKV, ShortConv, CCA, KDA, MiniMax-LA, and Householder variants.
    if (hparams.wkv_head_size != 0 ||
        hparams.n_sconv_channels != 0 ||
        hparams.n_shortconv_l_cache != 0 ||
        hparams.n_cca_qk != 0 ||
        hparams.n_embd_head_kda != 0 ||
        hparams.n_embd_head_la != 0 ||
        hparams.ssm_householder_count != 0) {
        return false;
    }

    const uint32_t n_taps = hparams.ssm_d_conv > 1 ? hparams.ssm_d_conv - 1 : 0;
    const uint32_t r_elems = hparams.n_embd_r();
    const uint32_t s_elems = hparams.n_embd_s();
    if (n_taps == 0 || r_elems == 0 || s_elems == 0 || (r_elems % n_taps) != 0) {
        return false;
    }
    if (n_rs_seq >= std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    const uint32_t conv_dim = r_elems / n_taps;
    const uint64_t n_pend64 = (uint64_t) n_rs_seq + 1u;
    const uint64_t r_rows64 = (uint64_t) n_taps + n_pend64;
    if (rs_replay && r_rows64 > std::numeric_limits<uint32_t>::max() / conv_dim) {
        return false;
    }
    const uint64_t exp_r_ne0_u64 = rs_replay ? ((uint64_t) conv_dim * r_rows64) : (uint64_t) r_elems;
    if (exp_r_ne0_u64 == 0u || exp_r_ne0_u64 > std::numeric_limits<uint32_t>::max() ||
        exp_r_ne0_u64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }
    const int64_t exp_r_ne0 = (int64_t) exp_r_ne0_u64;

    const uint32_t p_elems = hparams.ple_conv_state();
    uint32_t n_win_p = 0;
    int64_t  exp_p_ne0 = 0;
    if (p_elems > 0) {
        if (hparams.ple_conv_kernel < 2 || hparams.ple_ngram_size == 0) {
            return false;
        }
        const uint64_t n_win_p64 = (uint64_t) (hparams.ple_conv_kernel - 1) * (uint64_t) hparams.ple_ngram_size;
        if (n_win_p64 == 0u || n_win_p64 > std::numeric_limits<uint32_t>::max() || (p_elems % (uint32_t) n_win_p64) != 0) {
            return false;
        }
        n_win_p = (uint32_t) n_win_p64;
        const uint32_t p_ch = p_elems / n_win_p;
        const uint64_t p_rows64 = (uint64_t) n_win_p + n_pend64;
        if (rs_replay && p_rows64 > std::numeric_limits<uint32_t>::max() / p_ch) {
            return false;
        }
        const uint64_t exp_p_ne0_u64 = rs_replay ? ((uint64_t) p_ch * p_rows64) : (uint64_t) p_elems;
        if (exp_p_ne0_u64 == 0u || exp_p_ne0_u64 > std::numeric_limits<uint32_t>::max() ||
            exp_p_ne0_u64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
            return false;
        }
        exp_p_ne0 = (int64_t) exp_p_ne0_u64;
    }

    uint32_t n_owned = 0;
    for (size_t il = 0; il < r_l.size(); ++il) {
        if (!r_l[il] && !s_l[il] && !p_l[il]) {
            continue;
        }
        if (!r_l[il] || !s_l[il] || !r_l[il]->data || !s_l[il]->data) {
            return false;
        }
        if (r_l[il]->ne[0] != exp_r_ne0 || s_l[il]->ne[0] != (int64_t) s_elems) {
            return false;
        }
        if (ggml_needs_scale(r_l[il]->type) || ggml_needs_scale(s_l[il]->type)) {
            return false;
        }
        if (!rs_type_supports_f32_roundtrip(r_l[il]->type, (uint32_t) exp_r_ne0) ||
            !rs_type_supports_f32_roundtrip(r_l[il]->type, r_elems) ||
            !rs_type_supports_f32_roundtrip(s_l[il]->type, s_elems)) {
            return false;
        }
        if (rs_replay) {
            if (!spk_l[il] || !spv_l[il] || !spgb_l[il] ||
                !spk_l[il]->data || !spv_l[il]->data || !spgb_l[il]->data) {
                return false;
            }
        }
        if (p_l[il] != nullptr) {
            if (p_elems == 0 || !p_l[il]->data || p_l[il]->ne[0] != exp_p_ne0 ||
                ggml_needs_scale(p_l[il]->type) ||
                !rs_type_supports_f32_roundtrip(p_l[il]->type, (uint32_t) exp_p_ne0) ||
                !rs_type_supports_f32_roundtrip(p_l[il]->type, p_elems)) {
                return false;
            }
        }
        ++n_owned;
    }

    return n_owned > 0;
}

int32_t llama_memory_recurrent::validate_hybrid_inject(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_recurrent_layer_view * req_layers,
        uint32_t n_layers) const {
    hybrid_inject_validate_count.fetch_add(1u, std::memory_order_relaxed);
    if (!supports_hybrid_recurrent()) {
        LLAMA_LOG_ERROR("%s: recurrent memory does not support hybrid state injection\n", __func__);
        return -1;
    }
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max || (uint32_t) seq_id >= size) {
        LLAMA_LOG_ERROR("%s: invalid seq_id %d (n_seq_max=%u, size=%u)\n", __func__, seq_id, n_seq_max, size);
        return -1;
    }
    if (pos_offset != 0 || n_tokens == 0 || !req_layers) {
        LLAMA_LOG_ERROR("%s: hybrid recurrent injection requires pos_offset==0, n_tokens>0, non-null layers (pos_offset=%d, n_tokens=%u)\n",
                __func__, pos_offset, n_tokens);
        return -1;
    }
    if ((int64_t) pos_offset + (int64_t) n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        return -1;
    }
    const uint32_t exp_n_layers = get_n_layers();
    if (n_layers != exp_n_layers) {
        LLAMA_LOG_ERROR("%s: recurrent layer count mismatch (%u != %u)\n", __func__, n_layers, exp_n_layers);
        return -1;
    }

    // Check capacity BEFORE mutating state (preserve existing seq_id on -2)
    const uint32_t free_cells = size - used;
    uint32_t seq_exclusive = 0;
    if (cells[seq_id].tail >= 0) {
        const auto & c = cells[cells[seq_id].tail];
        if (c.has_seq_id(seq_id) && c.seq_id.size() == 1) {
            seq_exclusive = 1;
        }
    }
    if (free_cells + seq_exclusive < 1) {
        LLAMA_LOG_ERROR("%s: no free recurrent cell for seq_id=%d (used=%u, size=%u)\n", __func__, seq_id, used, size);
        return -2;
    }

    const uint32_t exp_r_elems = hparams.n_embd_r();
    const uint32_t exp_s_elems = hparams.n_embd_s();
    const uint32_t exp_p_elems = hparams.ple_conv_state();
    const uint32_t n_taps      = hparams.ssm_d_conv - 1;
    const uint32_t conv_dim    = exp_r_elems / n_taps;
    const uint32_t n_win_p     = exp_p_elems > 0 ? (hparams.ple_conv_kernel - 1) * hparams.ple_ngram_size : 0;
    const uint32_t p_ch        = n_win_p > 0 ? exp_p_elems / n_win_p : 0;

    constexpr size_t VAL_MIN_PARALLEL_BYTES = 4u * 1024u * 1024u;
    constexpr size_t VAL_CHUNK_BYTES        = 1u * 1024u * 1024u;
    constexpr size_t VAL_CHUNK_ELEMS        = VAL_CHUNK_BYTES / sizeof(float);

    struct rs_val_task {
        ggml_type     type;
        const float * ptr;
        int64_t       n_elems;
        uint32_t      layer_idx;
        const char *  field_name;
        bool          conv_packed;
        uint32_t      src_elems;
        uint32_t      n_taps;
        uint32_t      dim;
    };
    std::vector<rs_val_task> val_tasks;
    val_tasks.reserve((size_t) n_layers * 2u);
    size_t total_val_bytes = 0u;

    auto add_val_bytes = [&](size_t nb) {
        total_val_bytes = (nb > std::numeric_limits<size_t>::max() - total_val_bytes)
                ? std::numeric_limits<size_t>::max()
                : (total_val_bytes + nb);
    };

    auto enqueue_rs_val = [&](ggml_type type, const float * ptr, uint32_t n_elems, uint32_t il, const char * field_name) -> bool {
        if (!ptr || n_elems == 0u || (size_t) n_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
            return false;
        }
        const size_t nb = (size_t) n_elems * sizeof(float);
        size_t chunk_elems = VAL_CHUNK_ELEMS;
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
            if (!rs_type_supports_f32_roundtrip(type, n_elems)) {
                return false;
            }
            const auto * traits = ggml_get_type_traits(type);
            if (!traits || traits->blck_size <= 0) {
                return false;
            }
            const size_t blck = (size_t) traits->blck_size;
            chunk_elems = std::max<size_t>(blck, (VAL_CHUNK_ELEMS / blck) * blck);
        }
        for (size_t off = 0u; off < (size_t) n_elems; off += chunk_elems) {
            const size_t cnt = std::min(chunk_elems, (size_t) n_elems - off);
            val_tasks.push_back({ type, ptr + off, (int64_t) cnt, il, field_name, false, 0u, 0u, 0u });
        }
        add_val_bytes(nb);
        return true;
    };

    // Quantized conv states (r_l / p_l) change block grouping under transpose (!rs_replay) or
    // trailing zero-padding (rs_replay), so validate the exact Phase 2 packed layout in Phase 1.
    auto enqueue_rs_conv_val = [&](ggml_type type, const float * ptr, uint32_t src_elems,
                                   uint32_t taps, uint32_t dim, int64_t ne0, uint32_t il, const char * field_name) -> bool {
        if (!ptr || src_elems == 0u || ne0 <= 0 ||
            (uint64_t) ne0 < (uint64_t) src_elems ||
            (size_t) src_elems > std::numeric_limits<size_t>::max() / sizeof(float) ||
            (uint64_t) ne0 > std::numeric_limits<size_t>::max() / sizeof(float)) {
            return false;
        }
        if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
            return enqueue_rs_val(type, ptr, src_elems, il, field_name);
        }
        if (ne0 > (int64_t) std::numeric_limits<int>::max() ||
            !rs_type_supports_f32_roundtrip(type, (uint32_t) ne0)) {
            return false;
        }
        val_tasks.push_back({ type, ptr, ne0, il, field_name, true, src_elems, taps, dim });
        add_val_bytes((size_t) ne0 * sizeof(float));
        return true;
    };

    std::unordered_set<uint32_t> seen_layers;
    seen_layers.reserve(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        if (!owns_layer(lv.layer_idx)) {
            LLAMA_LOG_ERROR("%s: layer %u is not an owned recurrent layer\n", __func__, lv.layer_idx);
            return -1;
        }
        if (!seen_layers.insert(lv.layer_idx).second) {
            LLAMA_LOG_ERROR("%s: duplicate recurrent layer %u\n", __func__, lv.layer_idx);
            return -1;
        }
        const uint32_t il = lv.layer_idx;
        if (lv.r_elems != exp_r_elems || lv.s_elems != exp_s_elems || !lv.r_f32 || !lv.s_f32) {
            LLAMA_LOG_ERROR("%s: layer %u r/s geometry mismatch (r=%u/%u, s=%u/%u)\n",
                    __func__, il, lv.r_elems, exp_r_elems, lv.s_elems, exp_s_elems);
            return -1;
        }
        const bool has_ple_layer = (p_l[il] != nullptr);
        if (has_ple_layer) {
            if (lv.p_elems != exp_p_elems || !lv.p_f32) {
                LLAMA_LOG_ERROR("%s: PLE layer %u requires p_f32 with p_elems==%u (got %u)\n",
                        __func__, il, exp_p_elems, lv.p_elems);
                return -1;
            }
        } else {
            if (lv.p_elems != 0 || lv.p_f32 != nullptr) {
                LLAMA_LOG_ERROR("%s: non-PLE layer %u must have p_elems==0 and p_f32==NULL\n", __func__, il);
                return -1;
            }
        }

        if (!enqueue_rs_conv_val(r_l[il]->type, lv.r_f32, exp_r_elems, n_taps, conv_dim, r_l[il]->ne[0], il, "r_f32")) {
            LLAMA_LOG_ERROR("%s: non-finite or out-of-range r_f32 for layer %u\n", __func__, il);
            return -1;
        }
        if (!enqueue_rs_val(s_l[il]->type, lv.s_f32, exp_s_elems, il, "s_f32")) {
            LLAMA_LOG_ERROR("%s: non-finite or out-of-range s_f32 for layer %u\n", __func__, il);
            return -1;
        }
        if (has_ple_layer && !enqueue_rs_conv_val(p_l[il]->type, lv.p_f32, exp_p_elems, n_win_p, p_ch, p_l[il]->ne[0], il, "p_f32")) {
            LLAMA_LOG_ERROR("%s: non-finite or out-of-range p_f32 for layer %u\n", __func__, il);
            return -1;
        }
    }

    size_t first_fail = 0u;
    const bool numeric_ok = llama_memory_parallel_for(
            val_tasks.size(),
            total_val_bytes,
            VAL_MIN_PARALLEL_BYTES,
            [&](size_t ti) -> bool {
                const auto & tk = val_tasks[ti];
                if (tk.conv_packed) {
                    std::vector<float> work_f32;
                    rs_pack_conv_state_f32(tk.ptr, tk.src_elems, tk.n_taps, tk.dim, tk.n_elems, rs_replay, work_f32);
                    return rs_validate_f32_for_type(tk.type, work_f32.data(), tk.n_elems);
                }
                return rs_validate_f32_for_type(tk.type, tk.ptr, tk.n_elems);
            },
            &first_fail);
    if (!numeric_ok) {
        const auto & tk = val_tasks[first_fail];
        LLAMA_LOG_ERROR("%s: non-finite or out-of-range %s for layer %u\n", __func__, tk.field_name, tk.layer_idx);
        return -1;
    }

    return 0;
}

int32_t llama_memory_recurrent::reserve_hybrid_inject_scratch(
        const llama_recurrent_layer_view * req_layers,
        uint32_t n_layers) {
    if (!req_layers) {
        return -1;
    }
    const uint32_t s_elems = hparams.n_embd_s();
    size_t max_work_elems    = 0u;
    size_t max_staging_bytes = 0u;
    for (uint32_t i = 0; i < n_layers; ++i) {
        const uint32_t il = req_layers[i].layer_idx;
        if (!owns_layer(il)) {
            return -1;
        }
        if (r_l[il] != nullptr) {
            max_work_elems    = std::max(max_work_elems, (size_t) r_l[il]->ne[0]);
            max_staging_bytes = std::max(max_staging_bytes, r_l[il]->nb[1]);
        }
        if (s_l[il] != nullptr) {
            max_staging_bytes = std::max(max_staging_bytes, ggml_row_size(s_l[il]->type, s_elems));
        }
        if (p_l[il] != nullptr) {
            max_work_elems    = std::max(max_work_elems, (size_t) p_l[il]->ne[0]);
            max_staging_bytes = std::max(max_staging_bytes, p_l[il]->nb[1]);
        }
    }
    try {
        inject_work_f32.reserve(max_work_elems);
        inject_staging.reserve(max_staging_bytes);
        inject_ubatch_pos.reserve(std::max<uint32_t>(1u, hparams.n_pos_per_embd()));
    } catch (...) {
        LLAMA_LOG_ERROR("%s: out of memory reserving recurrent injection scratch\n", __func__);
        return -1;
    }
    return 0;
}

int32_t llama_memory_recurrent::seq_inject_hybrid(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_recurrent_layer_view * req_layers,
        uint32_t n_layers,
        llama_pinned_upload_ring * ext_uploader,
        llama_inject_validation validation) {
    if (validation != llama_inject_validation::PREVALIDATED) {
        const int32_t vrc = validate_hybrid_inject(seq_id, pos_offset, n_tokens, req_layers, n_layers);
        if (vrc != 0) {
            return vrc;
        }
    }
    GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < n_seq_max && (uint32_t) seq_id < size);

    const uint32_t n_taps   = hparams.ssm_d_conv - 1;
    const uint32_t r_elems  = hparams.n_embd_r();
    const uint32_t conv_dim = r_elems / n_taps;
    const uint32_t s_elems  = hparams.n_embd_s();
    const uint32_t p_elems  = hparams.ple_conv_state();
    const uint32_t n_win_p  = p_elems > 0 ? (hparams.ple_conv_kernel - 1) * hparams.ple_ngram_size : 0;
    const uint32_t p_ch     = n_win_p > 0 ? p_elems / n_win_p : 0;

    // Ensure Phase 2 scratch & ubatch buffers are reserved BEFORE seq_rm() so ordinary OOM fails non-destructively.
    if (reserve_hybrid_inject_scratch(req_layers, n_layers) != 0) {
        return -1;
    }
    auto & work_f32 = inject_work_f32;
    auto & staging  = inject_staging;

    const uint32_t n_pos_pe = std::max<uint32_t>(1u, hparams.n_pos_per_embd());
    const llama_pos last_pos = pos_offset + (llama_pos) n_tokens - 1;
    inject_ubatch_pos.assign(n_pos_pe, last_pos);
    llama_seq_id   seq_id_local  = seq_id;
    int32_t        n_seq_id_arr  = 1;
    llama_seq_id * seq_id_ptr    = &seq_id_local;
    llama_ubatch   ubatch        = {};
    ubatch.b_equal_seqs = 1u;
    ubatch.n_tokens     = 1u;
    ubatch.n_seq_tokens = 1u;
    ubatch.n_seqs       = 1u;
    ubatch.n_seqs_unq   = 1u;
    ubatch.n_pos        = n_pos_pe;
    ubatch.pos          = inject_ubatch_pos.data();
    ubatch.n_seq_id     = &n_seq_id_arr;
    ubatch.seq_id       = &seq_id_ptr;
    ubatch.seq_id_unq   = &seq_id_local;

    seq_rm(seq_id, -1, -1);

    if (!find_slot(ubatch)) {
        LLAMA_LOG_ERROR("%s: failed to allocate recurrent cell for seq_id=%d\n", __func__, seq_id);
        return -2;
    }

    const int32_t cell_id = cells[seq_id].tail;
    if (cell_id < 0 || (uint32_t) cell_id >= size || !cells[cell_id].has_seq_id(seq_id)) {
        LLAMA_LOG_ERROR("%s: allocated recurrent tail invalid for seq_id=%d\n", __func__, seq_id);
        seq_rm(seq_id, -1, -1);
        return -1;
    }

    // Keep restored state across subsequent decodes with zero pending rollback/replay state
    cells[cell_id].pos     = last_pos;
    cells[cell_id].src     = cell_id;
    cells[cell_id].src0    = cell_id;
    cells[cell_id].rs_max  = 0;
    cells[cell_id].rs_pend = 0;
    cells[cell_id].rs_rep  = 0;
    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }

    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    if (!ext_uploader) {
        ring.reset_batch_stats();
    }

    bool committed = false;
    struct rollback_guard {
        llama_memory_recurrent   * self;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        uint32_t                   cell_id;
        bool                     & committed;
        ~rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                try {
                    self->state_clear(seq_id, cell_id, 1);
                } catch (...) {
                }
            }
        }
    } guard { this, &ring, seq_id, (uint32_t) cell_id, committed };

    auto upload_rs_f32 = [&](ggml_tensor * dst_tensor, const float * src_f32, int64_t n_el, size_t row_bytes) -> bool {
        const size_t dst_off = (size_t) cell_id * row_bytes;
        ggml_backend_t async_backend = nullptr;
        if (void * pinned = ring.try_begin_stage(dst_tensor, row_bytes, async_backend)) {
            if (!rs_convert_from_f32(dst_tensor->type, src_f32, static_cast<uint8_t *>(pinned), n_el, /*prevalidated=*/true)) {
                return false;
            }
            ring.commit_staged_1d(async_backend, dst_tensor, pinned, dst_off, row_bytes);
            return true;
        }
        staging.resize(row_bytes);
        if (!rs_convert_from_f32(dst_tensor->type, src_f32, staging.data(), n_el, /*prevalidated=*/true)) {
            return false;
        }
        ring.upload_1d(dst_tensor, staging.data(), dst_off, row_bytes);
        return true;
    };

    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        const uint32_t il = lv.layer_idx;

        // 1. Write conv state r_l[il]
        ggml_tensor * r_tensor = r_l[il];
        const int64_t r_ne0 = r_tensor->ne[0];
        rs_pack_conv_state_f32(lv.r_f32, r_elems, n_taps, conv_dim, r_ne0, rs_replay, work_f32);
        if (!upload_rs_f32(r_tensor, work_f32.data(), r_ne0, r_tensor->nb[1])) {
            return -1;
        }

        // 2. Write recurrent state s_l[il]
        ggml_tensor * s_tensor = s_l[il];
        const size_t s_row_bytes = ggml_row_size(s_tensor->type, s_elems);
        if (!upload_rs_f32(s_tensor, lv.s_f32, s_elems, s_row_bytes)) {
            return -1;
        }

        // 3. Write PLE conv state p_l[il] if present
        if (p_l[il] != nullptr) {
            ggml_tensor * p_tensor = p_l[il];
            const int64_t p_ne0 = p_tensor->ne[0];
            rs_pack_conv_state_f32(lv.p_f32, p_elems, n_win_p, p_ch, p_ne0, rs_replay, work_f32);
            if (!upload_rs_f32(p_tensor, work_f32.data(), p_ne0, p_tensor->nb[1])) {
                return -1;
            }
        }

        // 4. Zero rs_replay pending GDN input buffers for cell_id asynchronously
        if (rs_replay) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t != nullptr) {
                    const size_t size_row = t->nb[1];
                    ring.upload_zeros(t, (size_t) cell_id * size_row, size_row);
                }
            }
        }
    }

    if (!ext_uploader) {
        ring.finish();
    }

    committed = true;
    return 0;
}

static ggml_backend_buffer_type_t rs_tensor_buft(const ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf ? ggml_backend_buffer_get_type(buf) : nullptr;
}

std::unique_ptr<llama_recr_hydrated_part> llama_memory_recurrent::capture_hydrated_part(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens) const {
    if (!supports_hybrid_recurrent() || seq_id < 0 || (uint32_t) seq_id >= n_seq_max || (uint32_t) seq_id >= size ||
        pos_offset != 0 || n_tokens == 0) {
        return nullptr;
    }
    const int32_t cell_id = cells[seq_id].tail;
    if (cell_id < 0 || (uint32_t) cell_id >= size || !cells[cell_id].has_seq_id(seq_id)) {
        return nullptr;
    }
    const auto & cell = cells[cell_id];
    const llama_pos expected_last_pos = pos_offset + (llama_pos) n_tokens - 1;
    if (cell.pos != expected_last_pos || (rs_replay && cell.rs_pend != 0)) {
        return nullptr;
    }

    const uint32_t rs_plane = (n_rs_seq != 0 && !rs_replay) ? rs_idx[seq_id] : 0u;
    const uint32_t base_row = cell.src >= 0 ? (uint32_t) cell.src : (uint32_t) cell_id;
    const uint32_t data_row = rs_plane * size + base_row;
    const uint32_t s_elems  = hparams.n_embd_s();

    auto part = std::make_unique<llama_recr_hydrated_part>();
    part->n_tokens   = n_tokens;
    part->pos_offset = pos_offset;
    part->rs_replay  = rs_replay;

    std::map<ggml_backend_buffer_type_t, size_t> buft_counts;
    const uint32_t n_layer = hparams.n_layer();
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!owns_layer(il)) {
            continue;
        }
        auto * rt = r_l[il];
        auto * st = s_l[il];
        auto * pt = p_l[il];
        auto * br = rs_tensor_buft(rt);
        auto * bs = rs_tensor_buft(st);
        auto * bp = pt ? rs_tensor_buft(pt) : nullptr;
        if (!br || !bs || (pt && !bp)) {
            return nullptr;
        }
        llama_recr_hydrated_layer hl = {};
        hl.layer_idx = il;
        hl.type_r    = rt->type;
        hl.type_s    = st->type;
        hl.type_p    = pt ? pt->type : GGML_TYPE_F32;
        hl.r_ne0     = rt->ne[0];
        hl.s_elems   = s_elems;
        hl.p_ne0     = pt ? pt->ne[0] : 0;
        hl.buft_r    = br;
        hl.buft_s    = bs;
        hl.buft_p    = bp;
        part->layers.push_back(hl);
        buft_counts[br] += 1u;
        buft_counts[bs] += 1u;
        if (pt) {
            buft_counts[bp] += 1u;
        }
    }
    if (part->layers.empty()) {
        return nullptr;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (const auto & [buft, cnt] : buft_counts) {
        ggml_init_params params = {
            /*.mem_size   =*/ cnt * ggml_tensor_overhead() + 4096u,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return nullptr;
        }
        ctx_map.emplace(buft, std::move(ctx));
    }

    size_t n_copy_pairs = 0;
    for (auto & hl : part->layers) {
        hl.r_tensor = ggml_new_tensor_1d(ctx_map.at(hl.buft_r).get(), hl.type_r, hl.r_ne0);
        hl.s_tensor = ggml_new_tensor_1d(ctx_map.at(hl.buft_s).get(), hl.type_s, (int64_t) hl.s_elems);
        if (!hl.r_tensor || !hl.s_tensor) {
            return nullptr;
        }
        n_copy_pairs += 2u;
        if (hl.buft_p) {
            hl.p_tensor = ggml_new_tensor_1d(ctx_map.at(hl.buft_p).get(), hl.type_p, hl.p_ne0);
            if (!hl.p_tensor) {
                return nullptr;
            }
            n_copy_pairs += 1u;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            return nullptr;
        }
        part->nbytes += ggml_backend_buffer_get_size(buf.get());
        part->bufs.emplace_back(std::move(ctx), std::move(buf));
    }

    ggml_init_params vparams = {
        /*.mem_size   =*/ (n_copy_pairs + 4u) * ggml_tensor_overhead() + 4096u,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr view_ctx(ggml_init(vparams));
    if (!view_ctx) {
        return nullptr;
    }

    std::vector<const ggml_tensor *> srcs;
    std::vector<ggml_tensor *>       dsts;
    srcs.reserve(n_copy_pairs);
    dsts.reserve(n_copy_pairs);

    for (auto & hl : part->layers) {
        const uint32_t il = hl.layer_idx;
        ggml_tensor * rv = ggml_view_1d(view_ctx.get(), r_l[il], hl.r_ne0, (size_t) data_row * r_l[il]->nb[1]);
        ggml_tensor * sv = ggml_view_1d(view_ctx.get(), s_l[il], (int64_t) hl.s_elems,
                (size_t) data_row * ggml_row_size(s_l[il]->type, hl.s_elems));
        if (!rv || !sv || ggml_backend_view_init(rv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }
        srcs.push_back(rv);
        dsts.push_back(hl.r_tensor);
        srcs.push_back(sv);
        dsts.push_back(hl.s_tensor);

        if (hl.p_tensor) {
            ggml_tensor * pv = ggml_view_1d(view_ctx.get(), p_l[il], hl.p_ne0, (size_t) data_row * p_l[il]->nb[1]);
            if (!pv || ggml_backend_view_init(pv) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            srcs.push_back(pv);
            dsts.push_back(hl.p_tensor);
        }
    }

    if (!srcs.empty()) {
        llama_memory_copy_tensors_n(srcs.data(), dsts.data(), srcs.size());
    }
    return part;
}

int32_t llama_memory_recurrent::validate_restore_hydrated_part(
        llama_seq_id seq_id,
        const llama_recr_hydrated_part & part) const {
    if (!supports_hybrid_recurrent() || seq_id < 0 || (uint32_t) seq_id >= n_seq_max || (uint32_t) seq_id >= size) {
        return -1;
    }
    if (part.pos_offset != 0 || part.n_tokens == 0 || part.rs_replay != rs_replay || part.layers.size() != get_n_layers()) {
        return -1;
    }

    uint32_t free_cells = size - used;
    const int32_t cur_tail = cells[seq_id].tail;
    if (cur_tail >= 0 && (uint32_t) cur_tail < size &&
        cells[cur_tail].has_seq_id(seq_id) && cells[cur_tail].seq_id.size() == 1) {
        ++free_cells;
    }
    if (free_cells == 0) {
        return -2;
    }

    for (const auto & hl : part.layers) {
        const uint32_t il = hl.layer_idx;
        if (!owns_layer(il) || !hl.r_tensor || !hl.s_tensor) {
            return -1;
        }
        if (r_l[il]->type != hl.type_r || r_l[il]->ne[0] != hl.r_ne0 || rs_tensor_buft(r_l[il]) != hl.buft_r ||
            s_l[il]->type != hl.type_s || hparams.n_embd_s() != hl.s_elems || rs_tensor_buft(s_l[il]) != hl.buft_s) {
            return -1;
        }
        if ((p_l[il] != nullptr) != (hl.p_tensor != nullptr)) {
            return -1;
        }
        if (p_l[il] != nullptr && (p_l[il]->type != hl.type_p || p_l[il]->ne[0] != hl.p_ne0 || rs_tensor_buft(p_l[il]) != hl.buft_p)) {
            return -1;
        }
    }
    return 0;
}

int32_t llama_memory_recurrent::restore_hydrated_part(
        llama_seq_id seq_id,
        const llama_recr_hydrated_part & part,
        bool prevalidated,
        llama_pinned_upload_ring * ext_uploader) {
    if (!prevalidated) {
        const int32_t vrc = validate_restore_hydrated_part(seq_id, part);
        if (vrc != 0) {
            return vrc;
        }
    }

    seq_rm(seq_id, -1, -1);

    const uint32_t n_pos_pe = hparams.n_pos_per_embd();
    llama_batch_allocr balloc(n_pos_pe);
    llama_ubatch ubatch = balloc.ubatch_reserve(1, 1);
    const llama_pos last_pos = part.pos_offset + (llama_pos) part.n_tokens - 1;
    ubatch.seq_id_unq[0] = seq_id;
    for (uint32_t sec = 0; sec < n_pos_pe; ++sec) {
        ubatch.pos[sec] = last_pos;
    }
    ubatch.n_seq_id[0] = 1;
    ubatch.seq_id[0]   = &seq_id;

    if (!find_slot(ubatch)) {
        return -2;
    }

    const int32_t cell_id = cells[seq_id].tail;
    if (cell_id < 0 || (uint32_t) cell_id >= size || !cells[cell_id].has_seq_id(seq_id)) {
        seq_rm(seq_id, -1, -1);
        return -1;
    }

    cells[cell_id].pos     = last_pos;
    cells[cell_id].src     = cell_id;
    cells[cell_id].src0    = cell_id;
    cells[cell_id].rs_max  = 0;
    cells[cell_id].rs_pend = 0;
    cells[cell_id].rs_rep  = 0;
    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }

    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    if (!ext_uploader) {
        ring.reset_batch_stats();
    }

    bool committed = false;
    struct rollback_guard {
        llama_memory_recurrent   * self;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        uint32_t                   cell_id;
        bool                     & committed;
        ~rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                try {
                    self->state_clear(seq_id, cell_id, 1);
                } catch (...) {
                }
            }
        }
    } guard { this, &ring, seq_id, (uint32_t) cell_id, committed };

    size_t n_copy_pairs = 0;
    for (const auto & hl : part.layers) {
        n_copy_pairs += hl.p_tensor ? 3u : 2u;
    }

    ggml_init_params vparams = {
        /*.mem_size   =*/ (n_copy_pairs + 4u) * ggml_tensor_overhead() + 4096u,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr view_ctx(ggml_init(vparams));
    if (!view_ctx) {
        return -1;
    }

    std::vector<const ggml_tensor *> srcs;
    std::vector<ggml_tensor *>       dsts;
    srcs.reserve(n_copy_pairs);
    dsts.reserve(n_copy_pairs);

    for (const auto & hl : part.layers) {
        const uint32_t il = hl.layer_idx;
        ggml_tensor * rv = ggml_view_1d(view_ctx.get(), r_l[il], hl.r_ne0, (size_t) cell_id * r_l[il]->nb[1]);
        ggml_tensor * sv = ggml_view_1d(view_ctx.get(), s_l[il], (int64_t) hl.s_elems,
                (size_t) cell_id * ggml_row_size(s_l[il]->type, hl.s_elems));
        if (!rv || !sv || ggml_backend_view_init(rv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS) {
            return -1;
        }
        srcs.push_back(hl.r_tensor);
        dsts.push_back(rv);
        srcs.push_back(hl.s_tensor);
        dsts.push_back(sv);

        if (hl.p_tensor) {
            ggml_tensor * pv = ggml_view_1d(view_ctx.get(), p_l[il], hl.p_ne0, (size_t) cell_id * p_l[il]->nb[1]);
            if (!pv || ggml_backend_view_init(pv) != GGML_STATUS_SUCCESS) {
                return -1;
            }
            srcs.push_back(hl.p_tensor);
            dsts.push_back(pv);
        }

        if (rs_replay) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t != nullptr) {
                    const size_t size_row = t->nb[1];
                    ring.upload_zeros(t, (size_t) cell_id * size_row, size_row);
                }
            }
        }
    }

    if (!srcs.empty()) {
        llama_memory_copy_tensors_n(srcs.data(), dsts.data(), srcs.size());
    }
    if (rs_replay && !ext_uploader) {
        ring.finish();
    }

    committed = true;
    return 0;
}

llama_memory_recurrent::~llama_memory_recurrent() noexcept {
    uploader.abort_and_sync();
    downloader.abort_and_sync();
    if (uploader.has_unconfirmed_dma() || downloader.has_unconfirmed_dma()) {
        release_device_buffers_for_unconfirmed_dma();
    }
}

void llama_memory_recurrent::release_device_buffers_for_unconfirmed_dma() noexcept {
    ctxs_bufs.release_all_buffers();
}

int32_t llama_memory_recurrent::validate_hybrid_extract(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_recurrent_layer_mut_view * req_layers,
        uint32_t n_layers,
        uint32_t * out_data_row,
        std::vector<llama_memory_byte_range> * out_dst_ranges) const {
    if (!supports_hybrid_recurrent()) {
        LLAMA_LOG_ERROR("%s: recurrent memory does not support hybrid state extraction\n", __func__);
        return -1;
    }
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max || (uint32_t) seq_id >= size) {
        return -1;
    }
    if (pos_start != 0 || n_tokens == 0 || !req_layers || n_layers == 0) {
        LLAMA_LOG_ERROR("%s: hybrid recurrent extraction requires pos_start==0, n_tokens>0, non-empty layers\n", __func__);
        return -1;
    }
    if ((int64_t) pos_start + (int64_t) n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        return -1;
    }

    const int32_t cell_id = cells[seq_id].tail;
    if (cell_id < 0 || (uint32_t) cell_id >= size || !cells[cell_id].has_seq_id(seq_id)) {
        LLAMA_LOG_ERROR("%s: no active recurrent state for seq_id=%d\n", __func__, seq_id);
        return -1;
    }
    const auto & cell = cells[cell_id];
    const llama_pos expected_last_pos = pos_start + (llama_pos) n_tokens - 1;
    if (cell.pos != expected_last_pos) {
        LLAMA_LOG_ERROR("%s: recurrent state position mismatch for seq_id=%d (have %d, need %d)\n",
                __func__, seq_id, cell.pos, expected_last_pos);
        return -1;
    }
    if (rs_replay && cell.rs_pend != 0) {
        LLAMA_LOG_ERROR("%s: cannot extract recurrent state for seq_id=%d while %u rs_replay tokens are uncommitted\n",
                __func__, seq_id, cell.rs_pend);
        return -1;
    }

    const uint32_t rs_plane = (n_rs_seq != 0 && !rs_replay) ? rs_idx[seq_id] : 0u;
    const uint32_t base_row = cell.src >= 0 ? (uint32_t) cell.src : (uint32_t) cell_id;
    const uint32_t data_row = rs_plane * size + base_row;

    const uint32_t exp_r_elems = hparams.n_embd_r();
    const uint32_t exp_s_elems = hparams.n_embd_s();
    const uint32_t exp_p_elems = hparams.ple_conv_state();
    if ((size_t) exp_r_elems > std::numeric_limits<size_t>::max() / sizeof(float) ||
        (size_t) exp_s_elems > std::numeric_limits<size_t>::max() / sizeof(float) ||
        (size_t) exp_p_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return -1;
    }
    const size_t exp_r_bytes = (size_t) exp_r_elems * sizeof(float);
    const size_t exp_s_bytes = (size_t) exp_s_elems * sizeof(float);
    const size_t exp_p_bytes = (size_t) exp_p_elems * sizeof(float);

    std::vector<llama_memory_byte_range> local_ranges;
    auto & dst_ranges = out_dst_ranges ? *out_dst_ranges : local_ranges;
    if (!out_dst_ranges) {
        dst_ranges.reserve(std::min<size_t>(n_layers, 256u) * 3u);
    }

    std::unordered_set<uint32_t> seen_layers;
    seen_layers.reserve(std::min<size_t>(n_layers, 256u));
    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        if (!owns_layer(lv.layer_idx)) {
            return -1;
        }
        if (!seen_layers.insert(lv.layer_idx).second) {
            return -1;
        }
        const uint32_t il = lv.layer_idx;
        if (lv.r_elems != exp_r_elems || lv.s_elems != exp_s_elems || !lv.r_f32 || !lv.s_f32) {
            return -1;
        }
        if ((int64_t) data_row >= r_l[il]->ne[1] || (int64_t) data_row >= s_l[il]->ne[1]) {
            return -1;
        }
        if (!llama_memory_append_writable_range(dst_ranges, lv.r_f32, exp_r_bytes) ||
            !llama_memory_append_writable_range(dst_ranges, lv.s_f32, exp_s_bytes)) {
            return -1;
        }
        const bool has_ple_layer = (p_l[il] != nullptr);
        if (has_ple_layer) {
            if (lv.p_elems != exp_p_elems || !lv.p_f32 || (int64_t) data_row >= p_l[il]->ne[1]) {
                return -1;
            }
            if (!llama_memory_append_writable_range(dst_ranges, lv.p_f32, exp_p_bytes)) {
                return -1;
            }
        } else {
            if (lv.p_elems != 0 || lv.p_f32 != nullptr) {
                return -1;
            }
        }
    }
    if (!out_dst_ranges && !llama_memory_ranges_pairwise_disjoint(dst_ranges)) {
        LLAMA_LOG_ERROR("%s: overlapping caller recurrent output buffers are unsupported\n", __func__);
        return -1;
    }

    if (out_data_row) {
        *out_data_row = data_row;
    }
    return 0;
}

int32_t llama_memory_recurrent::seq_extract_hybrid(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_recurrent_layer_mut_view * req_layers,
        uint32_t n_layers,
        llama_pinned_download_ring * ext_downloader) const {
    uint32_t data_row = 0;
    const int32_t vrc = validate_hybrid_extract(seq_id, pos_start, n_tokens, req_layers, n_layers, &data_row);
    if (vrc != 0) {
        return vrc;
    }

    const uint32_t n_taps   = hparams.ssm_d_conv - 1;
    const uint32_t r_elems  = hparams.n_embd_r();
    const uint32_t conv_dim = r_elems / n_taps;
    const uint32_t s_elems  = hparams.n_embd_s();
    const uint32_t p_elems  = hparams.ple_conv_state();
    const uint32_t n_win_p  = p_elems > 0 ? (hparams.ple_conv_kernel - 1) * hparams.ple_ngram_size : 0;
    const uint32_t p_ch     = n_win_p > 0 ? p_elems / n_win_p : 0;
    const bool     replay   = rs_replay;

    llama_pinned_download_ring & dl = ext_downloader ? *ext_downloader : downloader;
    if (!ext_downloader) {
        dl.reset_batch_stats();
    }

    bool committed = false;
    struct dl_guard {
        llama_pinned_download_ring * dl;
        bool own;
        bool & committed;
        ~dl_guard() noexcept {
            if (own && !committed) {
                dl->abort_and_sync();
            }
        }
    } guard { &dl, !ext_downloader, committed };

    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        const uint32_t il = lv.layer_idx;

        // 1. Read conv state r_l[il]
        ggml_tensor * r_tensor = r_l[il];
        const int64_t r_ne0 = r_tensor->ne[0];
        const size_t  r_row_bytes = r_tensor->nb[1];
        const ggml_type rt = r_tensor->type;
        float * r_dst = lv.r_f32;
        if (!dl.download_1d_tiled(
                r_tensor,
                (size_t) data_row * r_row_bytes,
                r_row_bytes,
                1u,
                [rt, r_ne0, r_elems, n_taps, conv_dim, replay, r_dst](const uint8_t * src, size_t, size_t) -> bool {
                    std::vector<float> work_f32((size_t) r_ne0);
                    if (!rs_convert_to_f32(rt, src, work_f32.data(), r_ne0)) {
                        return false;
                    }
                    if (!replay) {
                        // ggml [conv_dim, n_taps] -> canonical [n_taps, conv_dim]
                        for (uint32_t tap = 0; tap < n_taps; ++tap) {
                            for (uint32_t ch = 0; ch < conv_dim; ++ch) {
                                r_dst[(size_t) tap * conv_dim + ch] = work_f32[(size_t) ch * n_taps + tap];
                            }
                        }
                    } else {
                        // rs_replay stores [n_taps + n_pend, conv_dim] (channel fastest); first n_taps rows are committed window
                        std::memcpy(r_dst, work_f32.data(), (size_t) r_elems * sizeof(float));
                    }
                    return true;
                })) {
            return -1;
        }

        // 2. Read recurrent state s_l[il] (range-splittable in block-aligned units)
        ggml_tensor * s_tensor = s_l[il];
        const size_t s_row_bytes = ggml_row_size(s_tensor->type, s_elems);
        const ggml_type st = s_tensor->type;
        const size_t s_blck = (size_t) ggml_blck_size(st);
        const size_t s_unit_bytes = ggml_type_size(st);
        if (s_blck == 0u || s_unit_bytes == 0u || (s_elems % s_blck) != 0u) {
            return -1;
        }
        const size_t s_n_units = (size_t) s_elems / s_blck;
        if (s_n_units * s_unit_bytes != s_row_bytes) {
            return -1;
        }
        float * s_dst = lv.s_f32;
        if (!dl.download_1d_tiled(
                s_tensor,
                (size_t) data_row * s_row_bytes,
                s_unit_bytes,
                s_n_units,
                [st, s_blck, s_dst](const uint8_t * tile_src, size_t u_start, size_t u_count) -> bool {
                    return rs_convert_to_f32(st, tile_src, s_dst + u_start * s_blck, (int64_t) (u_count * s_blck));
                })) {
            return -1;
        }

        // 3. Read PLE conv state p_l[il] if present
        if (p_l[il] != nullptr) {
            ggml_tensor * p_tensor = p_l[il];
            const int64_t p_ne0 = p_tensor->ne[0];
            const size_t  p_row_bytes = p_tensor->nb[1];
            const ggml_type pt = p_tensor->type;
            float * p_dst = lv.p_f32;
            if (!dl.download_1d_tiled(
                    p_tensor,
                    (size_t) data_row * p_row_bytes,
                    p_row_bytes,
                    1u,
                    [pt, p_ne0, p_elems, n_win_p, p_ch, replay, p_dst](const uint8_t * src, size_t, size_t) -> bool {
                        std::vector<float> work_f32((size_t) p_ne0);
                        if (!rs_convert_to_f32(pt, src, work_f32.data(), p_ne0)) {
                            return false;
                        }
                        if (!replay) {
                            for (uint32_t tap = 0; tap < n_win_p; ++tap) {
                                for (uint32_t ch = 0; ch < p_ch; ++ch) {
                                    p_dst[(size_t) tap * p_ch + ch] = work_f32[(size_t) ch * n_win_p + tap];
                                }
                            }
                        } else {
                            std::memcpy(p_dst, work_f32.data(), (size_t) p_elems * sizeof(float));
                        }
                        return true;
                    })) {
                return -1;
            }
        }
    }

    if (!ext_downloader) {
        if (!dl.finish()) {
            return -1;
        }
    }

    committed = true;
    return 0;
}

void llama_memory_recurrent::clear_seq_state(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max || (uint32_t) seq_id >= size) {
        return;
    }
    const int32_t tail_id = cells[seq_id].tail;
    if (tail_id >= 0 && (uint32_t) tail_id < size &&
        cells[tail_id].has_seq_id(seq_id) && cells[tail_id].seq_id.size() == 1) {
        state_clear(seq_id, (uint32_t) tail_id, 1);
    } else {
        seq_rm(seq_id, -1, -1);
    }
}

//
// llama_memory_recurrent_context
//

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {
}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_recurrent_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is an update
    if (ubatches.empty()) {
        // recurrent cache never performs updates
        assert(status == LLAMA_MEMORY_STATUS_NO_UPDATE);

        return true;
    }

    mem->find_slot(ubatches[i_next]);

    return true;
}

llama_memory_status llama_memory_recurrent_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_recurrent_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

uint32_t llama_memory_recurrent_context::get_n_rs() const {
    return is_full ? mem->size : mem->n;
}

uint32_t llama_memory_recurrent_context::get_head() const {
    return is_full ? 0 : mem->head;
}

int32_t llama_memory_recurrent_context::get_rs_z() const {
    return is_full ? 0 : mem->rs_z;
}

bool llama_memory_recurrent_context::get_rs_in_place() const {
    // rollback snapshots, zeroed states and extra states go through the gather
    if (is_full || get_rs_snapshots() || mem->rs_z >= 0 || mem->n != get_ubatch().n_seqs) {
        return false;
    }

    for (uint32_t i = 0; i < mem->n; ++i) {
        // s_copy() would also reset the rollback idx, which set_input reads later
        if (mem->cells[mem->head + i].src0 != (int32_t) (mem->head + i)) {
            return false;
        }
    }

    return true;
}

uint32_t llama_memory_recurrent_context::get_size() const {
    return mem->size;
}

ggml_tensor * llama_memory_recurrent_context::get_r_l(int32_t il) const {
    return mem->r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_l(int32_t il) const {
    return mem->s_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_p_l(int32_t il) const {
    return mem->p_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spk_l(int32_t il) const {
    return mem->spk_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spv_l(int32_t il) const {
    return mem->spv_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spgb_l(int32_t il) const {
    return mem->spgb_l[il];
}

bool llama_memory_recurrent_context::get_rs_replay() const {
    return mem->rs_replay;
}

bool llama_memory_recurrent_context::get_rs_snapshots() const {
    // rs_replay keeps one state plane, so its states can be in place like without rollback
    return mem->n_rs_seq != 0 && !mem->rs_replay;
}

uint32_t llama_memory_recurrent_context::get_rs_rep(int i) const {
    return is_full ? 0 : mem->cells[i + mem->head].rs_rep;
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    const uint32_t cell_idx = i + mem->head;
    const int32_t  src0     = mem->cells[cell_idx].src0;

    if (mem->n_rs_seq == 0) {
        return src0;
    }

    uint32_t idx = 0;
    if (!mem->cells[cell_idx].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            idx = mem->rs_idx[seq];
            // reset rollback idx
            mem->rs_idx[seq] = 0;
        }
    }
    return (int32_t)(idx * mem->size) + src0;
}
