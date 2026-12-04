#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"
#include "llama-tape-follow-gate.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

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
    const layer_filter_cb & filter) : hparams(model.hparams), n_seq_max(n_seq_max), ctxs_bufs(no_alloc), conv_rev_bufs(no_alloc) {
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
        const int64_t n_pend   = n_rs_seq + 1;
        const int64_t n_ch     = hparams.n_embd_r() / std::max<int64_t>(1, hparams.ssm_d_conv - 1);
        const int64_t n_embd_r = this->rs_replay ? n_ch*(hparams.ssm_d_conv - 1 + n_pend) : hparams.n_embd_r();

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
            const int64_t n_v  = kda ? n_k : (int64_t) hparams.ssm_d_inner;
            const int64_t n_gb = kda ? n_k : (int64_t) hparams.ssm_dt_rank;
            ggml_tensor * spk  = ggml_new_tensor_2d(ctx, type_s, n_k*n_pend, mem_size);
            ggml_tensor * spv  = ggml_new_tensor_2d(ctx, type_s, n_v*n_pend, mem_size);
            ggml_tensor * spgb = ggml_new_tensor_2d(ctx, type_s, n_gb*2*n_pend, mem_size);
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
    std::vector<ggml_backend_buffer_type_t> bufts;
    for (auto & [buft, ctx] : ctx_map) {
        bufts.push_back(buft);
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

    // LLAMA_RS_STRIDE=<rows> (opt-in, see the header): only the qwen35 graph is validated (27B on 3 x A770, tensor split)
    {
        const char * e    = getenv("LLAMA_RS_STRIDE");
        const int    rows = e != nullptr ? atoi(e) : 0;
        if (rows > 0 && !is_empty()) {
            bool         ok  = model.arch == LLM_ARCH_QWEN35 && this->n_rs_seq >= 1 && (uint32_t) rows > this->n_rs_seq + 1;
            const char * why = ok ? "" : "needs the qwen35 architecture, n_rs_seq >= 1 and rows > n_rs_seq + 1";
            // upstream replay (LLAMA_RS_REPLAY=1) keeps one state plane and no snapshots: nothing to stride
            if (ok && this->rs_replay) {
                ok  = false;
                why = "not with LLAMA_RS_REPLAY=1 (no snapshot planes)";
            }
            for (int i = 0; ok && offload && i < n_layer; i++) {
                if (r_l[i] == nullptr) {
                    continue;
                }
                // the stride is an op parameter that only the CPU and SYCL kernels read (Meta passes it to its devices)
                const char * dn = ggml_backend_dev_name(model.dev_layer(i));
                if (strncmp(dn, "SYCL", 4) != 0 && strncmp(dn, "Meta", 4) != 0 && strncmp(dn, "CPU", 3) != 0) {
                    ok  = false;
                    why = "a recurrent layer is on a backend without strided snapshots";
                }
            }
            if (ok) {
                rs_stride_rows = (uint32_t) rows;
                LLAMA_LOG_WARN("%s: LLAMA_RS_STRIDE: strided rollback snapshots for ubatches of %u to %u tokens per sequence "
                               "(%u planes, a rollback point every %u tokens at %u tokens)\n", __func__,
                        this->n_rs_seq + 2, rs_stride_rows, this->n_rs_seq + 1, rs_stride_for(rs_stride_rows), rs_stride_rows);
            } else {
                LLAMA_LOG_WARN("%s: LLAMA_RS_STRIDE=%d ignored: %s\n", __func__, rows, why);
            }
        }
    }

    // the rollback slot order for build_conv_state_store, once per buffer type of the cache (see get_conv_slot_rev)
    if (n_rs_seq > 0) {
        const int64_t K = (int64_t) n_rs_seq + 1;
        std::vector<int32_t> rev(K);
        for (int64_t i = 0; i < K; ++i) {
            rev[i] = (int32_t) (K - 1 - i);
        }

        for (auto buft : bufts) {
            ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx { ggml_init(params) };
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for the conv slot order");
            }

            ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, K);
            ggml_set_name(t, "cache_conv_slot_rev");

            conv_rev_bufs.emplace(std::move(ctx), buft, "conv slot order");
            if (!conv_rev_bufs.no_alloc) {
                ggml_backend_tensor_set(t, rev.data(), 0, ggml_nbytes(t));
            }
            conv_slot_rev[buft] = t;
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
        cells[i].rs_stride = 1;
        cells[i].rs_n = 0;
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
                // LLAMA_RS_STRIDE: the last ubatch kept the states after its tokens 0, S, 2S, ... (see the header)
                if (!pending && cell.rs_stride > 1 && rollback >= 1 && rollback < (llama_pos) cell.rs_n) {
                    const uint32_t t_keep = cell.rs_n - 1 - (uint32_t) rollback;
                    if (t_keep % cell.rs_stride == 0 && t_keep / cell.rs_stride < n_rs_seq) {
                        set_rs_idx(seq_id, n_rs_seq - t_keep / cell.rs_stride);
                        cell.pos = p0 - 1;
                        return true;
                    }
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

llama_pos llama_memory_recurrent::seq_rm_floor(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max || (uint32_t) seq_id >= size || p0 < 0) {
        return -1;
    }

    const int32_t tail_id = cells[seq_id].tail;
    if (tail_id < 0) {
        return p0;
    }

    const auto & cell = cells[tail_id];

    // nothing of the recurrent state has to move back (as seq_rm)
    if (p0 > cell.pos || p0 == 0 || is_empty()) {
        return p0;
    }
    if (cell.seq_id.size() > 1 || rs_idx[seq_id] != 0) {
        return -1;
    }

    const llama_pos rollback = cell.pos - (p0 - 1);
    if (rollback <= (llama_pos) cell.rs_max) {
        return p0;
    }
    if (cell.rs_stride > 1 && rollback < (llama_pos) cell.rs_n) {
        const uint32_t t_keep = cell.rs_n - 1 - (uint32_t) rollback;
        if (t_keep / cell.rs_stride < n_rs_seq) {
            return p0 - (llama_pos) (t_keep % cell.rs_stride);
        }
    }

    return -1;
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
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : conv_rev_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

ggml_tensor * llama_memory_recurrent::get_conv_slot_rev(ggml_backend_buffer_type_t buft) const {
    const auto it = conv_slot_rev.find(buft);
    return it == conv_slot_rev.end() ? nullptr : it->second;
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
                ubatch = balloc.split_equal(n_ubatch, true, n_rs_seq > 0 ? n_rs_seq + 1 : 0, rs_stride_rows);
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
                empty_cell.rs_max = orig_cell.rs_max;
                empty_cell.rs_stride = orig_cell.rs_stride;
                empty_cell.rs_n = orig_cell.rs_n;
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
            std::swap(dst_cell.rs_stride, src_cell.rs_stride);
            std::swap(dst_cell.rs_n, src_cell.rs_n);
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
        if (rs_replay) {
            // upstream replay rollback (LLAMA_RS_REPLAY=1 only): the pending rows hold this ubatch's tokens only, so the
            // reach is upstream's (no LLAMA_RS_LONG_TAIL, no G8 carry of the first half's planes)
            cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;
            // replay what the last ubatch left pending, then keep this ubatch pending if it can be rolled back
            cell.rs_rep  = cell.src >= 0 ? cell.rs_pend : 0;
            cell.rs_pend = cell.rs_max > 0 ? n_seq_tokens : 0;
        } else if (ubatch.rs_carry != 0 && n_rs_seq > 0) {
            // G8 (LLAMA_LOCKSTEP_HALVE): second half of a batch cut in two. Its graph carries the first half's snapshot
            // planes forward (glm5-next build_kda_layer), so the rollback reach is the first half's plus this ubatch's
            // tokens, not just this ubatch's: cell.rs_max still holds the first half's value here.
            const uint32_t reach = std::min<uint32_t>(n_rs_seq, cell.rs_max + n_seq_tokens);
            cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? reach : 0;
            cell.rs_stride = 1;
            cell.rs_n = 0;
        } else {
            // LLAMA_RS_LONG_TAIL=1: a ubatch longer than n_rs_seq + 1 also guarantees its last n_rs_seq + 1 states. Valid
            // only where the GATED_DELTA_NET kernel writes the snapshots of the last K tokens for any length (the SYCL
            // token-recurrent kernel and the conv-state store of build_conv_state_store do; a chunked kernel that keeps
            // only the final state does not), so it is off by default and meant for the 3 x Arc Pro B70 system (SYCL) only
            static const bool long_tail = [] { const char * e = getenv("LLAMA_RS_LONG_TAIL"); return e != nullptr && atoi(e) != 0; }();
            cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : (long_tail ? n_rs_seq : 0);

            // LLAMA_RS_STRIDE: the graph of this ubatch keeps strided snapshots (the same rs_stride_for in
            // build_conv_state_store and build_recurrent_attn), not the last n_rs_seq + 1 states
            cell.rs_stride = rs_stride_for(n_seq_tokens);
            cell.rs_n      = cell.rs_stride > 1 ? n_seq_tokens : 0;
            if (cell.rs_stride > 1) {
                cell.rs_max = 0;
            }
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
            ggml_backend_tensor_memset(r_l[il], 0, cell_head * r_size_row, cell_count * r_size_row);
        }

        if (s_l[il] != nullptr) {
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            ggml_backend_tensor_memset(s_l[il], 0, cell_head * s_size_row, cell_count * s_size_row);
        }

        if (p_l[il] != nullptr) {
            const size_t p_size_row = p_l[il]->nb[1];
            ggml_backend_tensor_memset(p_l[il], 0, cell_head * p_size_row, cell_count * p_size_row);
        }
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

    // speculative tape: which rows of the armed sequences this ubatch writes (nothing when no sequence is armed)
    if (mem->tape_status > 0) {
        mem->tape_on_apply(ubatches[i_next]);
    }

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

ggml_tensor * llama_memory_recurrent_context::get_conv_slot_rev(ggml_backend_buffer_type_t buft) const {
    return mem->get_conv_slot_rev(buft);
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

//
// speculative tape (opt-in, see llama-memory-recurrent.h and llama_spec_tape_arm in llama.h)
//

int32_t llama_memory_recurrent::tape_alloc(uint32_t n_rows) {
    if (tape_status != 0) {
        return tape_status > 0 ? TAPE_OK : tape_status;
    }

    // replay (LLAMA_RS_REPLAY=1) keeps one state plane and pending inputs, not the n_rs_seq snapshots the rebuild
    // graph reads, so a tape rebuild would produce a wrong state. Refused once (tape_status keeps the answer).
    if (rs_replay) {
        LLAMA_LOG_WARN("%s: LLAMA_RS_REPLAY=1: the speculative tape is not supported with replay rollback, refused\n", __func__);
        tape_status = TAPE_E_UNSUPPORTED;
        return tape_status;
    }

    // what the rebuild graph supports: F32 rows, rollback snapshots on (the GDN op with K = n_rs_seq + 1)
    const uint32_t d_conv = hparams.ssm_d_conv;
    const uint32_t H_v    = hparams.ssm_dt_rank;
    if (n_rs_seq == 0 || d_conv < 2 || H_v == 0 || n_rows == 0) {
        tape_status = TAPE_E_UNSUPPORTED;
        return tape_status;
    }

    const uint32_t n_layer = (uint32_t) s_l.size();

    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    std::vector<tape_layer> layers(n_layer);

    for (uint32_t il = 0; il < n_layer; ++il) {
        ggml_tensor * s = s_l[il];
        ggml_tensor * r = r_l[il];
        if (s == nullptr) {
            continue;
        }
        if (r == nullptr || s->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || r->buffer == nullptr ||
            (p_l[il] != nullptr && p_l[il]->type != GGML_TYPE_F32)) {
            tape_status = TAPE_E_UNSUPPORTED;
            return tape_status;
        }
        if (r->ne[0] % (d_conv - 1) != 0) {
            tape_status = TAPE_E_UNSUPPORTED;
            return tape_status;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(r->buffer);

        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = { 4u*n_layer*ggml_tensor_overhead(), nullptr, true };
            ggml_context * c = ggml_init(params);
            if (!c) {
                tape_status = TAPE_E_ALLOC;
                return tape_status;
            }
            it = ctx_map.emplace(buft, ggml_context_ptr(c)).first;
        }
        ggml_context * ctx = it->second.get();

        // conv channels: the delta-net conv row is (d_conv - 1) columns of all channels
        const int64_t C = r->ne[0] / (d_conv - 1);

        auto & t = layers[il];
        t.x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_rows, C,      n_seq_max);
        t.g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H_v,    n_rows, n_seq_max);
        t.b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H_v,    n_rows, n_seq_max);
        ggml_format_name(t.x, "spec_tape_x_l%u", il);
        ggml_format_name(t.g, "spec_tape_g_l%u", il);
        ggml_format_name(t.b, "spec_tape_b_l%u", il);

        if (p_l[il] != nullptr) {
            const int64_t hc_dim = (int64_t) hparams.dsv4_hc_mult * hparams.n_embd;
            if (hc_dim <= 0 || p_l[il]->ne[0] % hc_dim != 0) {
                tape_status = TAPE_E_UNSUPPORTED;
                return tape_status;
            }
            t.p = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_rows, hc_dim, n_seq_max);
            ggml_format_name(t.p, "spec_tape_p_l%u", il);
        }
    }

    if (ctx_map.empty()) {
        tape_status = TAPE_E_UNSUPPORTED;
        return tape_status;
    }

    try {
        for (auto & [buft, ctx] : ctx_map) {
            ggml_backend_buffer_t buf = tape_bufs.emplace(std::move(ctx), buft, "speculative tape");
            LLAMA_LOG_INFO("%s: %10s speculative tape = %8.2f MiB (%u rows x %u seqs: %.2f MiB per seq)\n", __func__,
                    ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0, n_rows, n_seq_max,
                    ggml_backend_buffer_get_size(buf)/1024.0/1024.0/n_seq_max);
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: speculative tape not allocated (%s): checkpoint restore + replay stay in use\n", __func__, e.what());
        tape_bufs.bufs.clear();
        tape_status = TAPE_E_ALLOC;
        return tape_status;
    }

    tape        = std::move(layers);
    tape_rows   = n_rows;
    tape_status = 1;
    tape_arms.assign(n_seq_max, tape_arm_state());
    tape_plan_row0.clear();

    return TAPE_OK;
}

size_t llama_memory_recurrent::tape_bytes_per_seq(std::map<ggml_backend_buffer_type_t, size_t> * per_buft) const {
    size_t total = 0;
    for (const auto & t : tape) {
        for (ggml_tensor * x : { t.x, t.g, t.b, t.p }) {
            if (x == nullptr) {
                continue;
            }
            const size_t nb = ggml_nbytes(x) / n_seq_max;
            total += nb;
            if (per_buft && x->buffer) {
                (*per_buft)[ggml_backend_buffer_get_type(x->buffer)] += nb;
            }
        }
    }
    return total;
}

int32_t llama_memory_recurrent::tape_arm(llama_seq_id seq_id, llama_pos pos0, uint32_t n_rows, uint32_t rows_max) {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return TAPE_E_UNSUPPORTED;
    }
    if (n_rows > rows_max) {
        return TAPE_E_TOO_LONG;
    }
    const int32_t rc = tape_alloc(rows_max);
    if (rc != TAPE_OK) {
        return rc;
    }
    if (n_rows > tape_rows) {
        return TAPE_E_TOO_LONG;
    }

    auto & a = tape_arms[seq_id];
    a = tape_arm_state();
    a.on     = true;
    a.pos0   = pos0;
    a.n_rows = n_rows;

    return TAPE_OK;
}

void llama_memory_recurrent::tape_disarm(llama_seq_id seq_id) {
    if (seq_id >= 0 && (size_t) seq_id < tape_arms.size()) {
        tape_arms[seq_id] = tape_arm_state();
    }

    bool any = false;
    for (const auto & a : tape_arms) {
        any = any || a.on;
    }
    if (!any) {
        tape_plan_pos      = nullptr;
        tape_plan_n_tokens = 0;
        tape_plan_any      = false;
        tape_plan_row0.clear();
    }
}

void llama_memory_recurrent::tape_on_apply(const llama_ubatch & ubatch) {
    tape_plan_pos      = nullptr;
    tape_plan_n_tokens = 0;
    tape_plan_any      = false;
    tape_plan_row0.clear();

    if (tape_status <= 0 || ubatch.n_seqs == 0 || ubatch.pos == nullptr) {
        return;
    }

    bool any_armed = false;
    for (const auto & a : tape_arms) {
        any_armed = any_armed || a.on;
    }
    if (!any_armed) {
        return;
    }

    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    tape_plan_row0.assign(ubatch.n_seqs, -1);

    for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        if (ubatch.n_seq_id[i] != 1) {
            continue;
        }
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        if (seq_id < 0 || (size_t) seq_id >= tape_arms.size() || !tape_arms[seq_id].on) {
            continue;
        }

        auto & a = tape_arms[seq_id];
        if (a.bad) {
            continue;
        }

        const int64_t row0 = (int64_t) ubatch.pos[i] - a.pos0;

        // rows must come in order, without gaps, inside the tape (the rebuild runs over a prefix of them)
        if (row0 != (int64_t) a.n_seen || row0 + n_seq_tokens > tape_rows) {
            a.bad = true;
            continue;
        }

        tape_plan_row0[s] = row0;
        tape_plan_any     = true;

        a.segs.push_back({ (uint32_t) row0, n_seq_tokens });
        a.n_seen += n_seq_tokens;
    }

    if (tape_plan_any) {
        tape_plan_pos      = ubatch.pos;
        tape_plan_n_tokens = ubatch.n_tokens;
    }
}

bool llama_memory_recurrent::tape_plan_active(const llama_ubatch & ubatch) const {
    return tape_plan_any && ubatch.pos == tape_plan_pos && ubatch.n_tokens == tape_plan_n_tokens;
}

int64_t llama_memory_recurrent::tape_row0(const llama_ubatch & ubatch, uint32_t s) const {
    if (!tape_plan_active(ubatch) || s >= tape_plan_row0.size()) {
        return -1;
    }
    return tape_plan_row0[s];
}

int32_t llama_memory_recurrent::tape_check(llama_seq_id seq_id, uint32_t n_keep, uint32_t & cell) const {
    if (tape_status <= 0) {
        return tape_status < 0 ? tape_status : (int32_t) TAPE_E_NOT_ARMED;
    }
    if (seq_id < 0 || (size_t) seq_id >= tape_arms.size() || !tape_arms[seq_id].on) {
        return TAPE_E_NOT_ARMED;
    }
    const auto & a = tape_arms[seq_id];
    if (a.bad || n_keep == 0 || n_keep > a.n_seen || n_keep > a.n_rows) {
        return TAPE_E_INCOMPLETE;
    }

    // the state of the sequence must sit alone in its tail cell, read and written there (no pending copy, no rollback)
    if ((uint32_t) seq_id >= size) {
        return TAPE_E_CELL;
    }
    const int32_t tail = cells[seq_id].tail;
    if (tail < 0 || (uint32_t) tail >= size) {
        return TAPE_E_CELL;
    }
    const auto & c = cells[tail];
    if (c.seq_id.size() != 1 || !c.has_seq_id(seq_id) || (c.src >= 0 && c.src != tail) || rs_idx[seq_id] != 0) {
        return TAPE_E_CELL;
    }
    // the restored checkpoint must hold the state right before tape row 0
    if (c.pos != a.pos0 - 1) {
        return TAPE_E_CELL;
    }

    cell = (uint32_t) tail;
    return TAPE_OK;
}

void llama_memory_recurrent::tape_commit(llama_seq_id seq_id, uint32_t cell, uint32_t n_keep, bool keep_armed) {
    auto & c = cells[cell];
    c.pos    = tape_arms[seq_id].pos0 + (llama_pos) n_keep - 1;
    c.rs_max = 0; // only plane 0 is rebuilt: no rollback into the older planes
    c.rs_stride = 1;
    c.rs_n = 0;
    rs_idx[seq_id] = 0;

    if (!keep_armed) {
        tape_disarm(seq_id);
    }
}

size_t llama_memory_recurrent::tape_read_state(llama_seq_id seq_id, uint32_t plane, uint8_t * dst, size_t dst_size) const {
    if (seq_id < 0 || (uint32_t) seq_id >= size || plane > n_rs_seq) {
        return 0;
    }
    const int32_t tail = cells[seq_id].tail;
    if (tail < 0) {
        return 0;
    }
    const size_t row = (size_t) plane*size + (size_t) tail;

    size_t off = 0;
    for (size_t il = 0; il < s_l.size(); ++il) {
        for (ggml_tensor * t : { s_l[il], r_l[il], p_l[il] }) {
            if (t == nullptr) {
                continue;
            }
            const size_t nb = t->nb[1];
            if (dst != nullptr) {
                if (off + nb > dst_size) {
                    return 0;
                }
                ggml_backend_tensor_get(t, dst + off, row*nb, nb);
            }
            off += nb;
        }
    }
    return off;
}

//
// device checkpoint for the speculative tape (opt-in, LLAMA_SRV_SPEC_TAPE_DEVCKPT)
//

int32_t llama_memory_recurrent::tape_save_alloc() {
    if (tape_save_status != 0) {
        return tape_save_status > 0 ? TAPE_OK : tape_save_status;
    }
    // replay (LLAMA_RS_REPLAY=1): no snapshots to checkpoint, see tape_alloc. Refused once (tape_save_status keeps it).
    if (rs_replay) {
        LLAMA_LOG_WARN("%s: LLAMA_RS_REPLAY=1: the speculative tape device checkpoint is not supported with replay rollback, refused\n", __func__);
        tape_save_status = TAPE_E_UNSUPPORTED;
        return tape_save_status;
    }
    if (tape_status <= 0) {
        return tape_status < 0 ? tape_status : (int32_t) TAPE_E_NOT_ARMED;
    }

    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    struct row3 { ggml_tensor * s = nullptr; ggml_tensor * r = nullptr; ggml_tensor * p = nullptr; };
    std::vector<row3> rows(tape.size());

    for (size_t il = 0; il < tape.size(); ++il) {
        if (tape[il].x == nullptr) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(r_l[il]->buffer);

        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = { 3u*tape.size()*ggml_tensor_overhead(), nullptr, true };
            ggml_context * c = ggml_init(params);
            if (!c) {
                tape_save_status = TAPE_E_ALLOC;
                return tape_save_status;
            }
            it = ctx_map.emplace(buft, ggml_context_ptr(c)).first;
        }
        ggml_context * ctx = it->second.get();

        rows[il].s = ggml_new_tensor_2d(ctx, s_l[il]->type, s_l[il]->ne[0], n_seq_max);
        rows[il].r = ggml_new_tensor_2d(ctx, r_l[il]->type, r_l[il]->ne[0], n_seq_max);
        ggml_format_name(rows[il].s, "spec_save_s_l%zu", il);
        ggml_format_name(rows[il].r, "spec_save_r_l%zu", il);
        if (p_l[il] != nullptr) {
            rows[il].p = ggml_new_tensor_2d(ctx, p_l[il]->type, p_l[il]->ne[0], n_seq_max);
            ggml_format_name(rows[il].p, "spec_save_p_l%zu", il);
        }
    }

    const size_t n_bufs_before = tape_bufs.bufs.size();
    try {
        for (auto & [buft, ctx] : ctx_map) {
            tape_bufs.emplace(std::move(ctx), buft, "speculative device checkpoint");
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: device checkpoint not allocated (%s): the host checkpoint stays in use\n", __func__, e.what());
        tape_bufs.bufs.resize(n_bufs_before); // free what this call allocated
        tape_save_status = TAPE_E_ALLOC;
        return tape_save_status;
    }

    for (size_t il = 0; il < tape.size(); ++il) {
        tape[il].save_s = rows[il].s;
        tape[il].save_r = rows[il].r;
        tape[il].save_p = rows[il].p;
    }
    tape_save_status = 1;

    return TAPE_OK;
}

int32_t llama_memory_recurrent::tape_save_src(llama_seq_id seq_id, uint32_t & src_row, uint32_t & cell, llama_pos & pos) const {
    if (seq_id < 0 || (size_t) seq_id >= tape_arms.size() || !tape_arms[seq_id].on) {
        return TAPE_E_NOT_ARMED;
    }
    if ((uint32_t) seq_id >= size) {
        return TAPE_E_CELL;
    }
    const int32_t tail = cells[seq_id].tail;
    if (tail < 0 || (uint32_t) tail >= size) {
        return TAPE_E_CELL;
    }
    const auto & c = cells[tail];
    if (c.seq_id.size() != 1 || !c.has_seq_id(seq_id) || c.pos != tape_arms[seq_id].pos0 - 1) {
        return TAPE_E_CELL;
    }

    // the row state_write would save: the pending rollback plane, of the cell's source
    const uint32_t plane = n_rs_seq != 0 ? rs_idx[seq_id] : 0;
    const uint32_t src   = c.src >= 0 ? (uint32_t) c.src : (uint32_t) tail;

    src_row = plane*size + src;
    cell    = (uint32_t) tail;
    pos     = c.pos;

    return TAPE_OK;
}

void llama_memory_recurrent::tape_save_done(llama_seq_id seq_id, uint32_t cell, llama_pos pos) {
    auto & a = tape_arms[seq_id];
    a.dev_saved = true;
    a.save_cell = cell;
    a.save_pos  = pos;
}

int32_t llama_memory_recurrent::tape_check_saved(llama_seq_id seq_id, uint32_t & cell) const {
    if (seq_id < 0 || (size_t) seq_id >= tape_arms.size() || !tape_arms[seq_id].on) {
        return TAPE_E_NOT_ARMED;
    }
    const auto & a = tape_arms[seq_id];
    if (!a.dev_saved) {
        return TAPE_E_NOT_ARMED;
    }
    const int32_t tail = cells[seq_id].tail;
    if (tail < 0 || (uint32_t) tail != a.save_cell) {
        return TAPE_E_CELL;
    }
    const auto & c = cells[tail];
    if (c.seq_id.size() != 1 || !c.has_seq_id(seq_id) || (c.src >= 0 && c.src != tail) || rs_idx[seq_id] != 0) {
        return TAPE_E_CELL;
    }
    cell = (uint32_t) tail;
    return TAPE_OK;
}

int32_t llama_memory_recurrent::tape_follow_tail(llama_seq_id seq_id) {
    if (seq_id < 0 || (size_t) seq_id >= tape_arms.size() || !tape_arms[seq_id].on || !tape_arms[seq_id].dev_saved) {
        return TAPE_E_NOT_ARMED;
    }
    auto & a = tape_arms[seq_id];
    if ((uint32_t) seq_id >= size) {
        return TAPE_E_CELL;
    }
    const int32_t tail = cells[seq_id].tail;
    if (tail >= 0 && (uint32_t) tail == a.save_cell) {
        return TAPE_OK;
    }
    static const bool follow = [] { const char * e = getenv("LLAMA_SPEC_TAPE_FOLLOW_CELL"); return e == nullptr || atoi(e) != 0; }();
    static int n_logged = 0;
    llama_tape_follow_gate_in g;
    g.follow = follow;
    g.tail   = tail;
    g.size   = size;
    if (tail >= 0 && (uint32_t) tail < size) {
        g.tail_n_seq   = cells[tail].seq_id.size();
        g.tail_has_seq = cells[tail].has_seq_id(seq_id);
        g.tail_src     = cells[tail].src;
        g.rs_idx       = (size_t) seq_id < rs_idx.size() ? (uint32_t) rs_idx[seq_id] : 0u;
    }
    const bool ok = llama_tape_follow_ok(g);
    if (n_logged < 20) {
        n_logged++;
        const auto & old = cells[a.save_cell];
        LLAMA_LOG_WARN("%s: seq %d: device checkpoint taken from cell %u, the sequence's tail is now cell %d "
                "(cell %u now holds %zu seq id(s)%s, pos %d; tail cell: %zu seq id(s), src %d, pos %d, rs_idx %u, "
                "saved pos %d): %s\n", __func__, seq_id, a.save_cell, tail, a.save_cell, old.seq_id.size(),
                old.seq_id.empty() ? "" : (old.has_seq_id(seq_id) ? " incl. this one" : ", another sequence"), old.pos,
                tail >= 0 && (uint32_t) tail < size ? cells[tail].seq_id.size() : (size_t) 0,
                tail >= 0 && (uint32_t) tail < size ? cells[tail].src : -1,
                tail >= 0 && (uint32_t) tail < size ? cells[tail].pos : -1,
                (uint32_t) seq_id < rs_idx.size() ? (uint32_t) rs_idx[seq_id] : 0u, a.save_pos,
                ok ? "following the move (state rows are per sequence)" : (follow ? "refused" : "refused (LLAMA_SPEC_TAPE_FOLLOW_CELL=0)"));
    }
    if (!ok) {
        return TAPE_E_CELL;
    }
    a.save_cell = (uint32_t) tail;
    tape_n_follow++;
    return 1;
}

void llama_memory_recurrent::tape_restore_done(llama_seq_id seq_id) {
    const auto & a = tape_arms[seq_id];
    auto & c = cells[a.save_cell];
    c.pos    = a.save_pos;
    c.rs_max = 0;
    c.rs_stride = 1;
    c.rs_n = 0;
    rs_idx[seq_id] = 0;
}

std::string llama_memory_recurrent::tape_describe() const {
    std::map<std::string, std::pair<size_t, size_t>> per; // buffer name -> (tape, device checkpoint) bytes per seq
    for (const auto & t : tape) {
        for (ggml_tensor * x : { t.x, t.g, t.b, t.p, t.save_s, t.save_r, t.save_p }) {
            if (x == nullptr || x->buffer == nullptr) {
                continue;
            }
            const bool is_save = x == t.save_s || x == t.save_r || x == t.save_p;
            auto & e = per[ggml_backend_buffer_name(x->buffer)];
            (is_save ? e.second : e.first) += ggml_nbytes(x) / n_seq_max;
        }
    }
    std::string res;
    for (const auto & [name, b] : per) {
        char buf[160];
        snprintf(buf, sizeof(buf), "%s%s: tape %.1f MiB + device checkpoint %.1f MiB per slot",
                res.empty() ? "" : "; ", name.c_str(), b.first/1024.0/1024.0, b.second/1024.0/1024.0);
        res += buf;
    }
    return res;
}
