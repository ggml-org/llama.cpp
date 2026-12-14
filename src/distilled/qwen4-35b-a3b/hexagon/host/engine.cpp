#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__linux__)
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#else
#define DMA_BUF_SYNC_READ  (1u << 0)
#define DMA_BUF_SYNC_WRITE (2u << 0)
#define DMA_BUF_SYNC_START (0u << 2)
#define DMA_BUF_SYNC_END   (1u << 2)
#endif

namespace q4_hex {
namespace {

constexpr uint32_t Q4_STATE_BLOB_MAGIC = 0x51343336u;

struct seq_blob_hdr {
    uint32_t magic;
    uint32_t n_pos;
    uint32_t n_tok_hist;
    uint32_t has_recr;
    int32_t  mtp_kv_len;
    uint32_t kv_slot_bytes;
    uint32_t kvd_slot_bytes;
    uint32_t pad0;
    uint64_t payload_bytes;
};

static void sync_dmabuf_cpu(int fd, uint64_t flags) {
#if defined(__linux__)
    if (fd >= 0) {
        struct dma_buf_sync sync = { flags };
        ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
    }
#else
    (void) fd;
    (void) flags;
#endif
}

static void fill_state_layout(
        uint32_t          n_layer,
        bool              has_mtp,
        uint32_t          n_seq_max,
        uint32_t          seq_kv_cap,
        bool              kv_is_q8,
        q4_state_layout & L,
        uint64_t &        out_total) {
    L = {};
    L.n_seq_max  = n_seq_max;
    L.seq_kv_cap = seq_kv_cap;

    uint32_t n_gdn  = 0u;
    uint32_t n_attn = 0u;
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (q4_is_gdn_layer(il)) {
            ++n_gdn;
        } else {
            ++n_attn;
        }
    }
    if (has_mtp) {
        ++n_attn;
    }
    L.n_gdn_layers  = n_gdn;
    L.n_attn_layers = n_attn;

    L.conv_worker_bytes = q4_align_up64((uint64_t) Q4_GDN_CONV_HIST * (Q4_GDN_CONV_CH / Q4_N_WORKERS) * sizeof(uint16_t), 128u);
    L.conv_seq_bytes    = (uint64_t) Q4_N_WORKERS * L.conv_worker_bytes;
    L.conv_layer_bytes  = (uint64_t) n_seq_max * L.conv_seq_bytes;

    L.ssm_seq_bytes     = q4_align_up64((uint64_t) Q4_GDN_V_HEADS * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * sizeof(uint16_t), 128u);
    L.ssm_layer_bytes   = (uint64_t) n_seq_max * L.ssm_seq_bytes;

    L.ple_conv_seq_bytes = q4_align_up64((uint64_t) Q4_PLE_CONV_HIST * Q4_HC_DIM * sizeof(uint16_t), 128u);

    L.snap_slot_bytes   = has_mtp ? q4_align_up64((uint64_t) n_gdn * (L.conv_seq_bytes + L.ssm_seq_bytes) + L.ple_conv_seq_bytes, 4096u) : 0u;
    L.snap_seq_bytes    = has_mtp ? ((uint64_t) Q4_GDN_SNAP_SLOTS * L.snap_slot_bytes) : 0u;

    // KV cache: planar Q8_0 (int8 data + fp16 per-32 scales) or native FP16 (kvd_slot_bytes == 0)
    if (kv_is_q8) {
        L.kv_slot_bytes   = (uint64_t) Q4_ATTN_HEAD_DIM;
        L.kvd_slot_bytes  = (uint64_t) (Q4_ATTN_HEAD_DIM / 32u) * sizeof(uint16_t);
        L.kvd_head_bytes  = (uint64_t) seq_kv_cap * L.kvd_slot_bytes;
        L.kvd_seq_bytes   = (uint64_t) Q4_ATTN_N_HEAD_KV * L.kvd_head_bytes;
        L.kvd_layer_bytes = (uint64_t) n_seq_max * L.kvd_seq_bytes;
    } else {
        L.kv_slot_bytes   = (uint64_t) Q4_ATTN_HEAD_DIM * sizeof(uint16_t);
        L.kvd_slot_bytes  = 0u;
        L.kvd_head_bytes  = 0u;
        L.kvd_seq_bytes   = 0u;
        L.kvd_layer_bytes = 0u;
    }
    L.kv_head_bytes  = (uint64_t) seq_kv_cap * L.kv_slot_bytes;
    L.kv_seq_bytes   = (uint64_t) Q4_ATTN_N_HEAD_KV * L.kv_head_bytes;
    L.kv_layer_bytes = (uint64_t) n_seq_max * L.kv_seq_bytes;

    // Sparse indexer K cache (FP16 raw + 4-pooled)
    L.idx_raw_seq_bytes  = q4_align_up64((uint64_t) seq_kv_cap * Q4_IDX_HEAD_DIM * sizeof(uint16_t), 128u);
    L.idx_pool_seq_bytes = q4_align_up64((uint64_t) (seq_kv_cap / Q4_IDX_KPOOL) * Q4_IDX_HEAD_DIM * sizeof(uint16_t), 128u);

    L.h_nextn_seq_bytes  = has_mtp ? q4_align_up64((uint64_t) Q4_GDN_SNAP_SLOTS * Q4_HC_DIM * sizeof(uint16_t), 128u) : 0u;

    uint64_t off = 0u;
    L.conv_base_off     = off; off = q4_align_up64(off + (uint64_t) n_gdn  * L.conv_layer_bytes, 4096u);
    L.ssm_base_off      = off; off = q4_align_up64(off + (uint64_t) n_gdn  * L.ssm_layer_bytes,  4096u);
    L.snap_base_off     = off; off = q4_align_up64(off + (uint64_t) n_seq_max * L.snap_seq_bytes, 4096u);
    L.ple_conv_base_off = off; off = q4_align_up64(off + (uint64_t) n_seq_max * L.ple_conv_seq_bytes, 4096u);
    L.k_base_off        = off; off = q4_align_up64(off + (uint64_t) n_attn * L.kv_layer_bytes,   4096u);
    L.v_base_off        = off; off = q4_align_up64(off + (uint64_t) n_attn * L.kv_layer_bytes,   4096u);
    L.kd_base_off       = off; off = q4_align_up64(off + (uint64_t) n_attn * L.kvd_layer_bytes,  4096u);
    L.vd_base_off       = off; off = q4_align_up64(off + (uint64_t) n_attn * L.kvd_layer_bytes,  4096u);
    L.idx_raw_base_off  = off; off = q4_align_up64(off + (uint64_t) n_attn * n_seq_max * L.idx_raw_seq_bytes,  4096u);
    L.idx_pool_base_off = off; off = q4_align_up64(off + (uint64_t) n_attn * n_seq_max * L.idx_pool_seq_bytes, 4096u);
    L.h_nextn_base_off  = off; off = q4_align_up64(off + (uint64_t) n_seq_max * L.h_nextn_seq_bytes, 4096u);
    out_total = off;
}

static void fill_io_layout(
        uint32_t       seq_kv_cap,
        uint32_t       max_ubatch,
        uint32_t       max_trace_events,
        q4_io_layout & io,
        uint64_t &     out_io_total,
        uint64_t &     out_scratch_total) {
    io = {};
    const uint32_t max_logits_rows = std::min(max_ubatch, Q4_MAX_OUTPUTS_PER_STEP);
    const uint64_t max_q_padded    = q4_align_up64(max_ubatch, Q4_KQ_MASK_PAD);

    uint64_t off = 0u;
    io.doorbell_off     = (uint32_t) off; off = q4_align_up64(off + sizeof(q4_exp_doorbell), 128u);
    io.tokens_off       = (uint32_t) off; off = q4_align_up64(off + (uint64_t) max_ubatch * sizeof(int32_t), 128u);
    io.pos_off          = (uint32_t) off; off = q4_align_up64(off + (uint64_t) max_ubatch * sizeof(int32_t), 128u);
    io.out_rows_off     = (uint32_t) off; off = q4_align_up64(off + (uint64_t) max_logits_rows * sizeof(int32_t), 128u);
    io.kv_pos_off       = (uint32_t) off; off = q4_align_up64(off + (uint64_t) seq_kv_cap * sizeof(int32_t), 128u);
    io.tok_embd_in_off  = (uint32_t) off; off = q4_align_up64(off + (uint64_t) max_ubatch * Q4_N_EMBD * sizeof(uint16_t), 128u);
    io.ple_in_off       = (uint32_t) off; off = q4_align_up64(off + (uint64_t) max_ubatch * Q4_PLE_EMB_DIM * sizeof(uint16_t), 128u);
    io.mtp_out_off      = (uint32_t) off; off = q4_align_up64(off + sizeof(q4_mtp_out_buf), 128u);
    io.logits_off       = (uint32_t) off; off = q4_align_up64(off + (uint64_t) max_logits_rows * Q4_N_VOCAB * sizeof(float), 128u);
    io.stage_prof_off   = (uint32_t) off;
    const uint64_t stage_prof_stride = q4_align_up64((uint64_t) Q4_MAX_STAGES_PER_STEP * sizeof(q4_stage_prof), 128u);
    off                 = q4_align_up64(off + (uint64_t) Q4_MAX_NPU * stage_prof_stride, 128u);
    io.max_trace_events = max_trace_events;
    io.trace_evt_off    = (uint32_t) off;
    if (max_trace_events > 0u) {
        off = q4_align_up64(off + (uint64_t) Q4_TRACE_MAX_THREADS * max_trace_events * sizeof(struct htp_trace_desc), 128u);
    }
    io.prefill_hist_off = (uint32_t) off;
    off                 = q4_align_up64(off + (uint64_t) Q4_MAX_LAYER * Q4_N_EXPERT * sizeof(uint32_t), 128u);
    out_io_total        = q4_align_up64(off, 4096u);

    uint64_t soff = 0u;
    io.buf_res_hc_off = (uint32_t) soff; soff = q4_align_up64(soff + (uint64_t) max_ubatch * Q4_HC_DIM * sizeof(uint16_t), 128u);
    io.buf_x_in_off   = (uint32_t) soff; soff = q4_align_up64(soff + (uint64_t) max_ubatch * Q4_N_EMBD * sizeof(uint16_t), 128u);
    io.buf_a_off      = (uint32_t) soff; soff = q4_align_up64(soff + (uint64_t) max_ubatch * Q4_GDN_QKVZ_DIM * sizeof(uint16_t), 128u);
    io.buf_b_off      = (uint32_t) soff; soff = q4_align_up64(soff + (uint64_t) max_ubatch * Q4_GDN_D_INNER * sizeof(uint16_t), 128u);
    io.buf_c_off      = (uint32_t) soff; soff = q4_align_up64(soff + (uint64_t) max_ubatch * Q4_HC_DIM * sizeof(uint16_t), 128u);
    const uint64_t moe_scratch_b = std::max<uint64_t>(
        4ull * 1024ull * 1024ull, (uint64_t) max_ubatch * Q4_N_EXPERT_USED * Q4_N_FF_EXP * sizeof(uint16_t));
    io.buf_moe_off    = (uint32_t) soff; soff = q4_align_up64(soff + moe_scratch_b, 128u);
    io.buf_s0_off     = (uint32_t) soff; soff = q4_align_up64(soff + (uint64_t) max_ubatch * (Q4_GDN_BA_DIM + Q4_HC_MULT) * sizeof(float), 128u);
    io.kq_mask_off    = (uint32_t) soff; soff = q4_align_up64(soff + max_q_padded * (uint64_t) seq_kv_cap * sizeof(uint16_t), 128u);
    out_scratch_total = q4_align_up64(soff, 4096u);
}

static uint64_t compact_state_payload_bytes(const q4_state_layout & L, uint32_t n_pos) {
    const uint32_t n_pools = std::min<uint32_t>(
        L.seq_kv_cap / Q4_IDX_KPOOL, (n_pos + Q4_IDX_KPOOL - 1u) / Q4_IDX_KPOOL);
    const uint64_t kv_live_b   = (uint64_t) Q4_ATTN_N_HEAD_KV * (uint64_t) n_pos * L.kv_slot_bytes;
    const uint64_t kvd_live_b  = (uint64_t) Q4_ATTN_N_HEAD_KV * (uint64_t) n_pos * L.kvd_slot_bytes;
    const uint64_t raw_live_b  = (uint64_t) n_pos   * Q4_IDX_HEAD_DIM * sizeof(uint16_t);
    const uint64_t pool_live_b = (uint64_t) n_pools * Q4_IDX_HEAD_DIM * sizeof(uint16_t);
    return (uint64_t) L.n_gdn_layers * (L.conv_seq_bytes + L.ssm_seq_bytes) +
           L.ple_conv_seq_bytes +
           L.h_nextn_seq_bytes +
           (uint64_t) L.n_attn_layers * (2u * (kv_live_b + kvd_live_b) + raw_live_b + pool_live_b);
}

static void zero_recurrent_state_host(uint8_t * base, const q4_state_layout & L) {
    if (!base) {
        return;
    }
    std::memset(base + L.conv_base_off,     0, (size_t) L.n_gdn_layers * (size_t) L.conv_layer_bytes);
    std::memset(base + L.ssm_base_off,      0, (size_t) L.n_gdn_layers * (size_t) L.ssm_layer_bytes);
    std::memset(base + L.ple_conv_base_off, 0, (size_t) L.n_seq_max    * (size_t) L.ple_conv_seq_bytes);
    std::memset(base + L.h_nextn_base_off,  0, (size_t) L.n_seq_max    * (size_t) L.h_nextn_seq_bytes);
}

} // namespace

uint64_t distilled_context::estimate_state_bytes(
        uint32_t n_layer, bool has_mtp, uint32_t n_seq_max, uint32_t seq_kv_cap, bool kv_is_q8) {
    q4_state_layout L = {};
    uint64_t total    = 0u;
    fill_state_layout(n_layer, has_mtp, n_seq_max, seq_kv_cap, kv_is_q8, L, total);
    return total;
}

uint64_t distilled_context::estimate_io_bytes(uint32_t seq_kv_cap, uint32_t max_ubatch) {
    q4_io_layout io            = {};
    uint64_t     total_io      = 0u;
    uint64_t     total_scratch = 0u;
    fill_io_layout(seq_kv_cap, max_ubatch, 0u, io, total_io, total_scratch);
    return total_io;
}

distilled_context::~distilled_context() {
    // Stop DSP sessions before unmapping or freeing shared arenas
    drv_.stop();
    const uint32_t n_npu = drv_.n_npu();
    uint64_t handles[Q4_MAX_NPU] = {};
    for (uint32_t r = 0; r < n_npu; ++r) {
        handles[r] = drv_.rank(r).handle();
    }
    exp_cache_.release_all(handles, n_npu);
    comm_arena_.release_all(handles, n_npu);
    io_arena_.release_all(handles, n_npu);
    for (uint32_t r = 0; r < n_npu; ++r) {
        scratch_arena_[r].release(handles[r]);
        state_arena_[r].release(handles[r]);
    }
    for (uint32_t r = n_npu; r < Q4_MAX_NPU; ++r) {
        scratch_arena_[r].release(0u);
        state_arena_[r].release(0u);
    }
    if (model_) {
        for (uint32_t s = 0; s < model_->weights.n_slabs; ++s) {
            for (uint32_t r = 0; r < n_npu; ++r) {
                model_->weights.slabs[s].unmap_from_domain(drv_.rank(r).domain_id(), handles[r]);
            }
        }
    }
    drv_.close();
}

bool distilled_context::init(
        distilled_model *                model,
        const llama_distilled_exec_sig * esig,
        const llama_context_params *     cparams,
        std::string &                    err) {
    if (!model || !esig) {
        err = "distilled model or exec sig is null";
        return false;
    }
    model_ = model;

    n_seq_max_  = std::max(1u, std::min(Q4_MAX_SEQS, esig->n_seq_max));
    seq_kv_cap_ = std::max(Q4_KQ_MASK_PAD, (esig->n_ctx + Q4_KQ_MASK_PAD - 1u) & ~(Q4_KQ_MASK_PAD - 1u));
    const uint32_t req_ub = (cparams && cparams->n_ubatch > 0u) ? cparams->n_ubatch : Q4_MAX_UBATCH;
    max_ubatch_  = std::max<uint32_t>(32u, std::min<uint32_t>(Q4_MAX_UBATCH, req_ub));
    n_batch_ctx_ = (cparams && cparams->n_batch > 0u) ? cparams->n_batch : max_ubatch_;

    const bool kv_is_q8 = (esig->type_k == GGML_TYPE_Q8_0);
    uint64_t total_state_bytes = 0u;
    fill_state_layout(model_->weights.dir.n_layer, model_->weights.dir.has_mtp != 0u,
                      n_seq_max_, seq_kv_cap_, kv_is_q8, state_layout_, total_state_bytes);

    uint64_t total_io      = 0u;
    uint64_t total_scratch = 0u;
    fill_io_layout(seq_kv_cap_, max_ubatch_, 0u, io_layout_, total_io, total_scratch);

    // Only io_arena + comm_arena use 32-bit DSP VA (state_arena + scratch_arena use 40-bit extended VA)
    if (total_io > 1850ull * 1024ull * 1024ull) {
        err = "io_arena exceeds 32-bit DSP VA budget";
        return false;
    }

    if (model->no_alloc) {
        const uint64_t reserved_other = model_->weights.arena_bytes + total_state_bytes + total_io + total_scratch;
        state_arena_[0].size   = (size_t) total_state_bytes;
        io_arena_.size         = (size_t) total_io;
        scratch_arena_[0].size = (size_t) total_scratch;
        return exp_cache_.init(&model_->weights, reserved_other, /*no_alloc=*/true, err);
    }

    if (model->weights.n_slabs == 0 || !model->weights.slabs[0].base) {
        err = "distilled model weights are not allocated";
        return false;
    }

    if (!drv_.open(err)) {
        return false;
    }
    uint32_t n_npu = drv_.n_npu();
    const uint32_t max_tr_evts = (drv_.rank(0).prof_mode() == Q4_PROF_TRACE) ? drv_.rank(0).max_trace_events() : 0u;
    if (max_tr_evts > 0u) {
        fill_io_layout(seq_kv_cap_, max_ubatch_, max_tr_evts, io_layout_, total_io, total_scratch);
    }

    const uint64_t comm_slot_bytes = q4_align_up64(
        (uint64_t) max_ubatch_ * Q4_MAX_NPU * Q4_N_EMBD * sizeof(float), 4096u);
    const uint64_t comm_bytes = (n_npu > 1u)
        ? q4_align_up64(Q4_COMM_DATA_OFF + 2u * comm_slot_bytes, Q4_ARENA_ALIGN_2MB)
        : 0u;
    const uint64_t reserved_unallocated =
        (uint64_t) n_npu * (total_state_bytes + total_scratch) + comm_bytes;

    if (!io_arena_.alloc((size_t) total_io, /*pin_va=*/false, /*align_2mb=*/false, err)) {
        return false;
    }
    std::memset(io_arena_.base, 0, io_arena_.size);

    if (!exp_cache_.init(&model_->weights, reserved_unallocated, /*no_alloc=*/false, err)) {
        return false;
    }
    if (n_npu > 1u && !exp_cache_.is_resident()) {
        if (const char * v = std::getenv("GGML_HEXAGON_VERBOSE"); v && std::atoi(v) > 0) {
            std::fprintf(stderr, "qwen4-hexagon: multi-NPU requires resident experts; falling back to 1 NPU\n");
        }
        exp_cache_.release(0);
        drv_.shrink_to_single();
        n_npu = 1u;
        const uint64_t reserved_single = total_state_bytes + total_scratch;
        if (!exp_cache_.init(&model_->weights, reserved_single, /*no_alloc=*/false, err)) {
            return false;
        }
    }

    for (uint32_t r = 0; r < n_npu; ++r) {
        if (!state_arena_[r].alloc((size_t) total_state_bytes, /*pin_va=*/false, /*align_2mb=*/true, err)) {
            return false;
        }
        zero_recurrent_state_host(state_arena_[r].base, state_layout_);
        if (!scratch_arena_[r].alloc((size_t) total_scratch, /*pin_va=*/false, /*align_2mb=*/true, err)) {
            return false;
        }
    }

    if (n_npu > 1u) {
        if (!comm_arena_.alloc((size_t) comm_bytes, /*pin_va=*/false, /*align_2mb=*/false, err)) {
            return false;
        }
        sync_dmabuf_cpu(comm_arena_.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        std::memset(comm_arena_.base, 0, comm_arena_.size);
        sync_dmabuf_cpu(comm_arena_.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    }

    int      domains[Q4_MAX_NPU] = {};
    uint64_t handles[Q4_MAX_NPU] = {};
    for (uint32_t r = 0; r < n_npu; ++r) {
        domains[r] = drv_.rank(r).domain_id();
        handles[r] = drv_.rank(r).handle();
    }

    for (uint32_t s = 0; s < model_->weights.n_slabs; ++s) {
        for (uint32_t r = 0; r < n_npu; ++r) {
            if (!model_->weights.slabs[s].map_to_domain(domains[r], handles[r], err)) {
                return false;
            }
        }
    }
    if (!exp_cache_.map_to_domains(domains, handles, n_npu, err)) {
        return false;
    }
    for (uint32_t r = 0; r < n_npu; ++r) {
        if (!io_arena_.map_to_domain(domains[r], handles[r], err)) {
            return false;
        }
        if (n_npu > 1u && !comm_arena_.map_to_domain(domains[r], handles[r], err)) {
            return false;
        }
        if (!state_arena_[r].map_to_domain(domains[r], handles[r], err)) {
            return false;
        }
        if (!scratch_arena_[r].map_to_domain(domains[r], handles[r], err)) {
            return false;
        }
    }

    q4_session_cfg cfgs[Q4_MAX_NPU] = {};
    for (uint32_t r = 0; r < n_npu; ++r) {
        q4_session_cfg & cfg = cfgs[r];
        cfg.flags          = drv_.rank(r).step_flags();
        cfg.n_weight_slabs = model_->weights.n_slabs;
        cfg.weights_is_ext = (model_->weights.n_slabs > 0u && model_->weights.slabs[0].extended) ? 1u : 0u;
        for (uint32_t s = 0; s < Q4_MAX_WEIGHT_SLABS; ++s) {
            cfg.weights_fd[s]   = (s < model_->weights.n_slabs) ? model_->weights.slabs[s].fd : -1;
            cfg.weights_size[s] = (s < model_->weights.n_slabs) ? model_->weights.slabs[s].size : 0u;
        }
        cfg.exp_n_slabs        = exp_cache_.n_slabs();
        cfg.exp_units_per_slab = exp_cache_.units_per_slab();
        cfg.exp_slot_stride    = exp_cache_.slot_stride();
        cfg.exp_resident       = exp_cache_.is_resident() ? 1u : 0u;
        for (uint32_t s = 0; s < Q4_MAX_EXP_SLABS; ++s) {
            if (s < exp_cache_.n_slabs()) {
                const auto & sl         = exp_cache_.slab(s);
                cfg.exp_slab_fd[s]      = sl.fd;
                cfg.exp_slab_is_ext[s]  = sl.extended ? 1u : 0u;
                cfg.exp_slab_size[s]    = sl.size;
            } else {
                cfg.exp_slab_fd[s]      = -1;
                cfg.exp_slab_is_ext[s]  = 0u;
                cfg.exp_slab_size[s]    = 0u;
            }
        }
        cfg.exp_ring_slab[0] = exp_cache_.has_ring() ? exp_cache_.ring_slab(0u) : -1;
        cfg.exp_ring_slab[1] = exp_cache_.has_ring() ? exp_cache_.ring_slab(1u) : -1;
        cfg.exp_ring_off[0]  = exp_cache_.has_ring() ? exp_cache_.ring_off(0u)  : 0u;
        cfg.exp_ring_off[1]  = exp_cache_.has_ring() ? exp_cache_.ring_off(1u)  : 0u;
        for (uint32_t il = 0; il < Q4_MAX_EXP_LAYER; ++il) {
            cfg.exp_layer_unit_base[il] = exp_cache_.layer_unit_base(il);
            cfg.exp_layer_unit_step[il] = exp_cache_.layer_unit_step(il);
        }
        cfg.state_fd        = state_arena_[r].fd;
        cfg.state_is_ext    = state_arena_[r].extended ? 1u : 0u;
        cfg.state_size      = state_arena_[r].size;
        cfg.scratch_fd      = scratch_arena_[r].fd;
        cfg.scratch_is_ext  = scratch_arena_[r].extended ? 1u : 0u;
        cfg.scratch_size    = scratch_arena_[r].size;
        cfg.io_fd           = io_arena_.fd;
        cfg.io_is_ext       = io_arena_.extended ? 1u : 0u;
        cfg.io_size         = io_arena_.size;
        cfg.n_npu           = n_npu;
        cfg.rank            = r;
        cfg.comm_fd         = (n_npu > 1u) ? comm_arena_.fd : -1;
        cfg.comm_is_ext     = (n_npu > 1u && comm_arena_.extended) ? 1u : 0u;
        cfg.comm_size       = (n_npu > 1u) ? comm_arena_.size : 0u;
        cfg.comm_slot_bytes = (n_npu > 1u) ? comm_slot_bytes : 0u;
        cfg.state_layout      = state_layout_;
        cfg.io                = io_layout_;
        const uint32_t stage_prof_stride = (uint32_t) q4_align_up64((uint64_t) Q4_MAX_STAGES_PER_STEP * sizeof(q4_stage_prof), 128u);
        cfg.io.stage_prof_off = io_layout_.stage_prof_off + r * stage_prof_stride;
    }

    if (!drv_.start(cfgs, err)) {
        return false;
    }

    seq_max_slot_.assign(n_seq_max_, 0u);
    seq_kv_pos_.assign(n_seq_max_, std::vector<int32_t>(seq_kv_cap_, -1));
    seq_kv_seq_.assign(n_seq_max_, true);
    seq_mtp_kv_pos_.assign(n_seq_max_, std::vector<int32_t>(seq_kv_cap_, -1));
    seq_mtp_kv_len_.assign(n_seq_max_, 0);
    seq_tok_hist_.assign(n_seq_max_, std::vector<int32_t>(seq_kv_cap_, -1));
    seq_snap_pos_.assign(n_seq_max_, std::array<int32_t, Q4_GDN_SNAP_SLOTS> {});
    for (auto & arr : seq_snap_pos_) {
        arr.fill(-1);
    }
    seq_snap_cursor_.assign(n_seq_max_, 0u);
    seq_has_recr_.assign(n_seq_max_, false);
    return true;
}

int32_t distilled_context::alloc_kv_slot(uint32_t seq, llama_pos pos) {
    auto & vec = seq_kv_pos_[seq];
    const uint32_t cur_max = seq_max_slot_[seq];
    if (seq_kv_seq_[seq]) {
        if (pos >= 0 && (uint32_t) pos < cur_max) {
            return (int32_t) pos;
        }
        if (pos == (llama_pos) cur_max && cur_max < seq_kv_cap_) {
            vec[cur_max]       = (int32_t) pos;
            seq_max_slot_[seq] = cur_max + 1u;
            return (int32_t) cur_max;
        }
        seq_kv_seq_[seq] = false;
    }
    for (uint32_t i = 0; i < cur_max; ++i) {
        if (vec[i] == (int32_t) pos) {
            return (int32_t) i;
        }
    }
    for (uint32_t i = 0; i < seq_kv_cap_; ++i) {
        if (vec[i] < 0) {
            vec[i] = (int32_t) pos;
            if (i + 1u > seq_max_slot_[seq]) {
                seq_max_slot_[seq] = i + 1u;
            }
            return (int32_t) i;
        }
    }
    return -1;
}

void distilled_context::recompute_seq_max_slot(uint32_t seq) {
    const auto & vec = seq_kv_pos_[seq];
    uint32_t m = 0u;
    for (uint32_t i = 0; i < seq_kv_cap_; ++i) {
        if (vec[i] >= 0) {
            m = i + 1u;
        }
    }
    seq_max_slot_[seq] = m;
    bool is_seq = true;
    for (uint32_t i = 0; i < m; ++i) {
        if (vec[i] != (int32_t) i) {
            is_seq = false;
            break;
        }
    }
    seq_kv_seq_[seq] = is_seq;
}

void distilled_context::init_step_req(q4_step_req & req, uint32_t opcode) const {
    req        = {};
    req.opcode = opcode;
}

bool distilled_context::exec_npu_mem_op(
        uint32_t mem_op,
        int32_t  seq_src,
        int32_t  seq_dst,
        int32_t  p0,
        int32_t  p1,
        uint32_t snap_ring_idx) {
    q4_step_req req;
    init_step_req(req, Q4_CMD_MEM_OP);
    req.mem_op        = mem_op;
    req.seq_src       = seq_src;
    req.seq_dst       = seq_dst;
    req.p0            = p0;
    req.p1            = p1;
    req.snap_ring_idx = snap_ring_idx;

    q4_step_rsp rsps[Q4_MAX_NPU] = {};
    std::string err;
    if (!drv_.submit_and_wait_all(req, io_arena_.base, rsps, err)) {
        std::fprintf(stderr, "qwen4-hexagon: mem_op %u failed: %s\n", mem_op, err.c_str());
        return false;
    }
    return true;
}

void distilled_context::compute_ple_rows(
        uint32_t        seq_id,
        const int32_t * toks,
        const int32_t * poss,
        uint32_t        n_tokens) {
    const auto & ple = model_->weights.ple;
    if (!ple.enabled || n_tokens == 0u) {
        return;
    }

    const uint32_t n_gram   = ple.ngram_size;
    const uint32_t n_heads  = ple.n_heads;
    const uint32_t per_gram = ple.heads_per_ngram;
    const int64_t  eos      = (int64_t) ple.eos_token_id;
    const auto &   hist     = seq_tok_hist_[seq_id];

    ple_row_scratch_.resize((size_t) n_tokens * n_heads);
    int64_t ctx[8];

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const int32_t p = poss[i];
        ctx[0] = (int64_t) toks[i];
        bool cut = false;
        for (uint32_t s = 1; s < n_gram; ++s) {
            int32_t prev_t = -1;
            if (!cut && p >= (int32_t) s && (uint32_t) (p - (int32_t) s) < seq_kv_cap_) {
                prev_t = hist[(size_t) (p - (int32_t) s)];
            }
            cut = cut || prev_t < 0 || (int64_t) prev_t == eos;
            ctx[s] = cut ? eos : (int64_t) prev_t;
        }

        for (uint32_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * ple.layer_multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * ple.layer_multipliers[j];
            }
            const uint32_t base = (n - 2u) * per_gram;
            for (uint32_t g = 0; g < per_gram; ++g) {
                const uint32_t h_i = base + g;
                ple_row_scratch_[(size_t) i * n_heads + h_i] =
                    (uint32_t) (mixed % ple.head_vocab_sizes[h_i] + ple.head_offsets[h_i]);
            }
        }
    }
}

bool distilled_context::prepare_ple_input(
        uint32_t        seq_id,
        const int32_t * toks,
        const int32_t * poss,
        uint32_t        n_tokens,
        uint16_t *      dst_f16) {
    if (!model_->weights.ple.enabled || n_tokens == 0u) {
        return true;
    }
    compute_ple_rows(seq_id, toks, poss, n_tokens);
    return gather_ple_f16(model_->weights, ple_row_scratch_.data(), n_tokens, dst_f16);
}

int32_t distilled_context::decode_slice(
        const llama_distilled_batch_view * batch,
        int32_t                            tok_begin,
        int32_t                            tok_count,
        uint32_t                           seq_id,
        float *                            logits_dst,
        int32_t &                          out_written,
        bool                               has_more_in_batch) {
    const uint32_t prev_max_slot = seq_max_slot_[seq_id];
    uint8_t *      io            = io_arena_.base;
    auto *         io_db         = (q4_exp_doorbell *) (io + io_layout_.doorbell_off);
    auto *         io_tokens     = (int32_t *)         (io + io_layout_.tokens_off);
    auto *         io_pos        = (int32_t *)         (io + io_layout_.pos_off);
    auto *         io_out_rows   = (int32_t *)         (io + io_layout_.out_rows_off);
    auto *         io_kv_pos     = (int32_t *)         (io + io_layout_.kv_pos_off);
    auto *         io_tok_embd   = (uint16_t *)        (io + io_layout_.tok_embd_in_off);
    auto *         io_ple_in     = (uint16_t *)        (io + io_layout_.ple_in_off);

    const std::vector<int32_t> saved_kv_pos = seq_kv_pos_[seq_id];
    const std::vector<int32_t> saved_hist   = seq_tok_hist_[seq_id];
    const auto                 saved_snap   = seq_snap_pos_[seq_id];
    const uint32_t             saved_scur   = seq_snap_cursor_[seq_id];
    const uint32_t             saved_max    = seq_max_slot_[seq_id];
    const bool                 saved_kv_seq = seq_kv_seq_[seq_id];
    const bool                 saved_recr   = seq_has_recr_[seq_id];

    auto rollback_seq = [&]() {
        seq_kv_pos_[seq_id]      = saved_kv_pos;
        seq_tok_hist_[seq_id]    = saved_hist;
        seq_snap_pos_[seq_id]    = saved_snap;
        seq_snap_cursor_[seq_id] = saved_scur;
        seq_max_slot_[seq_id]    = saved_max;
        seq_kv_seq_[seq_id]      = saved_kv_seq;
        seq_has_recr_[seq_id]    = saved_recr;
    };

    struct extra_seq_copy {
        int32_t src_seq;
        int32_t dst_seq;
        int32_t pos;
    };
    std::vector<extra_seq_copy> shared_copies;

    int32_t kv_slot_base = -1;
    int32_t n_out        = 0;
    for (int32_t i = 0; i < tok_count; ++i) {
        const int32_t bi  = tok_begin + i;
        const int32_t tok = batch->tokens ? (int32_t) batch->tokens[bi] : -1;
        if (tok < 0 || (uint32_t) tok >= Q4_N_VOCAB) {
            rollback_seq();
            std::fprintf(stderr, "qwen4-hexagon: token id %d out of range\n", tok);
            return -1;
        }
        const int32_t p = batch->pos ? (int32_t) batch->pos[bi] : 0;
        if (p < 0) {
            rollback_seq();
            std::fprintf(stderr, "qwen4-hexagon: negative token pos %d\n", p);
            return -1;
        }
        const int32_t slot = alloc_kv_slot(seq_id, p);
        if (slot < 0) {
            rollback_seq();
            std::fprintf(stderr, "qwen4-hexagon: KV cache full for seq %u (cap=%u)\n", seq_id, seq_kv_cap_);
            return 1;
        }
        // NPU attention and sparse indexer require append-only contiguous KV slots [prev_max_slot .. prev_max_slot + T)
        if (slot != (int32_t) prev_max_slot + i) {
            rollback_seq();
            std::fprintf(stderr, "qwen4-hexagon: non-contiguous KV slot %d (expected %d)\n",
                         slot, (int32_t) prev_max_slot + i);
            return -1;
        }
        if (i == 0) {
            kv_slot_base = slot;
        }

        io_tokens[i] = tok;
        io_pos[i]    = p;
        if (p >= 0 && (uint32_t) p < seq_kv_cap_) {
            seq_tok_hist_[seq_id][(size_t) p] = tok;
        }
        seq_has_recr_[seq_id] = true;

        const bool wants_out = batch->output ? (batch->output[bi] != 0) : (bi == batch->n_tokens - 1);
        if (wants_out) {
            io_out_rows[n_out++] = i;
        }

        const int32_t n_sid = (batch->n_seq_id && batch->seq_id && batch->seq_id[bi]) ? batch->n_seq_id[bi] : 1;
        for (int32_t k = 1; k < n_sid; ++k) {
            const int32_t sk = (int32_t) batch->seq_id[bi][k];
            if (sk >= 0 && (uint32_t) sk < n_seq_max_ && (uint32_t) sk != seq_id) {
                shared_copies.push_back({ (int32_t) seq_id, sk, p });
            }
        }
    }

    // On-demand O_DIRECT gather of token_embd and blk.1 PLE n-gram rows into io_arena.
    // Overlap PLE with blk.0 when experts are resident or on arch <= v81 (avoids UFS 5.0 random/seq contention on v85).
    bool async_ple = false;
    if (tok_count <= 4 && model_->weights.ple.enabled) {
        compute_ple_rows(seq_id, io_tokens, io_pos, (uint32_t) tok_count);
        if (!gather_tok_and_ple_f16(model_->weights, io_tokens, ple_row_scratch_.data(),
                                    (uint32_t) tok_count, io_tok_embd, io_ple_in)) {
            rollback_seq();
            std::fprintf(stderr, "qwen4-hexagon: O_DIRECT token_embd/PLE gather failed\n");
            return -1;
        }
    } else {
        if (!gather_tok_embd_f16(model_->weights, io_tokens, (uint32_t) tok_count, io_tok_embd)) {
            rollback_seq();
            std::fprintf(stderr, "qwen4-hexagon: O_DIRECT token_embd gather failed\n");
            return -1;
        }
        if (model_->weights.ple.enabled && tok_count > 0) {
            const bool want_async = exp_cache_.is_resident() || drv_.rank(0).arch() <= 81;
            if (want_async) {
                compute_ple_rows(seq_id, io_tokens, io_pos, (uint32_t) tok_count);
                async_ple = true;
            } else {
                if (!prepare_ple_input(seq_id, io_tokens, io_pos, (uint32_t) tok_count, io_ple_in)) {
                    rollback_seq();
                    std::fprintf(stderr, "qwen4-hexagon: O_DIRECT PLE gather failed\n");
                    return -1;
                }
            }
        }
    }

    const uint32_t max_slot    = seq_max_slot_[seq_id];
    const uint32_t n_kv_padded = std::min<uint32_t>(
        seq_kv_cap_, (uint32_t) q4_align_up(std::max<size_t>(1u, max_slot), Q4_KQ_MASK_PAD));
    const uint32_t n_q_padded  = (uint32_t) q4_align_up((size_t) tok_count, Q4_KQ_MASK_PAD);

    if (max_slot > 0u) {
        std::memcpy(io_kv_pos, seq_kv_pos_[seq_id].data(), (size_t) max_slot * sizeof(int32_t));
    }
    for (uint32_t i = max_slot; i < n_kv_padded; ++i) {
        io_kv_pos[i] = -1;
    }

    const uint32_t exp_mode   = exp_cache_.is_resident()
                                    ? Q4_EXP_MODE_RESIDENT
                                    : (((uint32_t) tok_count <= 32u || !exp_cache_.has_ring()) ? Q4_EXP_MODE_CACHE : Q4_EXP_MODE_RING);
    const bool     do_snap    = (model_->weights.dir.has_mtp != 0u) && ((uint32_t) tok_count <= Q4_GDN_SNAP_SLOTS);
    const uint32_t snap_start = seq_snap_cursor_[seq_id];
    int32_t        mtp_prev_h = -1;
    if (!do_snap && seq_kv_seq_[seq_id] && model_->weights.dir.has_mtp != 0u && tok_count > 1 &&
        kv_slot_base > 0 && seq_mtp_kv_len_[seq_id] == (int32_t) (kv_slot_base - 1)) {
        const int32_t prev_pos = io_pos[0] - 1;
        for (uint32_t k = 0u; k < Q4_GDN_SNAP_SLOTS; ++k) {
            if (seq_snap_pos_[seq_id][k] == prev_pos) {
                mtp_prev_h = (int32_t) k;
                break;
            }
        }
    }
    if (do_snap) {
        for (int32_t i = 0; i < tok_count; ++i) {
            seq_snap_pos_[seq_id][(snap_start + (uint32_t) i) % Q4_GDN_SNAP_SLOTS] = io_pos[i];
        }
        seq_snap_cursor_[seq_id] = (snap_start + (uint32_t) tok_count) % Q4_GDN_SNAP_SLOTS;
    } else if (model_->weights.dir.has_mtp != 0u && tok_count > 0) {
        // Prefill saves res_hc[T - 1] into h_nextn[snap_start]
        seq_snap_pos_[seq_id][snap_start] = io_pos[tok_count - 1];
        seq_snap_cursor_[seq_id]          = (snap_start + 1u) % Q4_GDN_SNAP_SLOTS;
    }

    const bool fused_mtp = mtp_enabled_ && do_snap && seq_kv_seq_[seq_id] && model_->weights.dir.has_mtp != 0u &&
                           n_out == tok_count && tok_count >= 1 && tok_count <= (int32_t) Q4_GDN_SNAP_SLOTS &&
                           mtp_last_n_draft_ > 0u && seq_mtp_kv_len_[seq_id] == io_pos[0];
    mtp_cache_.valid = false;

    // Reset doorbell and start responder only when needed (cache/ring mode or fused MTP tok_embd)
    const bool use_db              = !exp_cache_.is_resident() || fused_mtp;
    // Final ring chunk: explicit logits or llama-server's final checkpoint span (n_batch - 4)
    const bool is_final_ring_chunk = (exp_mode == Q4_EXP_MODE_RING) && !has_more_in_batch &&
                                     ((n_out > 0) || (n_batch_ctx_ > 4u && (uint32_t) tok_count == n_batch_ctx_ - 4u));
    if (use_db) {
        std::memset(io_db, 0, sizeof(q4_exp_doorbell));
        if (!async_ple) {
            io_db->ple_ready_seq = 1u;
        }
        uint32_t * io_hist = nullptr;
        if (exp_mode == Q4_EXP_MODE_RING) {
            if (is_final_ring_chunk) {
                io_hist = (uint32_t *) (io + io_layout_.prefill_hist_off);
                std::memset(io_hist, 0, (size_t) Q4_MAX_LAYER * Q4_N_EXPERT * sizeof(uint32_t));
            }
            exp_cache_.prepare_ring_cache(io_db);
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
        uint16_t * db_tok_dst = fused_mtp ? (io_tok_embd + (size_t) Q4_GDN_SNAP_SLOTS * Q4_N_EMBD) : nullptr;
        exp_cache_.start_doorbell(io_db, exp_cache_.is_resident() ? Q4_EXP_MODE_CACHE : exp_mode,
                                  db_tok_dst, is_final_ring_chunk, io_hist);
    } else if (async_ple) {
        __atomic_store_n(&io_db->ple_ready_seq, 0u, __ATOMIC_RELEASE);
    }

    q4_step_req req;
    init_step_req(req, Q4_CMD_STEP);
    if (async_ple) {
        req.step_flags |= Q4_FLAG_ASYNC_PLE;
    }
    req.exp_mode      = exp_mode;
    req.n_tokens      = (uint32_t) tok_count;
    req.seq_id        = seq_id;
    req.kv_slot_base  = (uint32_t) kv_slot_base;
    req.n_kv_padded   = n_kv_padded;
    req.n_q_padded    = n_q_padded;
    req.prev_max_slot = prev_max_slot;
    req.n_outputs     = (uint32_t) n_out;
    req.snap_enable   = do_snap ? 1u : 0u;
    req.snap_ring_idx = snap_start;
    req.mtp_pos0      = fused_mtp ? seq_mtp_kv_len_[seq_id] : mtp_prev_h;
    if (fused_mtp) {
        req.mtp_n_draft_max = mtp_last_n_draft_;
        req.mtp_top_k       = mtp_last_top_k_;
        req.mtp_sample_mode = mtp_last_sample_mode_;
        req.mtp_p_min       = mtp_last_p_min_;
        req.mtp_rng_seed    = mtp_last_rng_seed_;
    }

    std::thread ple_thread;
    bool        ple_ok = true;
    if (async_ple) {
        ple_thread = std::thread([&]() {
            ple_ok = gather_ple_f16(model_->weights, ple_row_scratch_.data(), (uint32_t) tok_count, io_ple_in);
            __atomic_store_n(&io_db->ple_ready_seq, ple_ok ? 1u : 2u, __ATOMIC_RELEASE);
        });
    }

    q4_step_rsp rsps[Q4_MAX_NPU] = {};
    std::string err;
    const bool ok = drv_.submit_and_wait_all(req, io_arena_.base, rsps, err);
    if (ple_thread.joinable()) {
        ple_thread.join();
    }
    if (use_db) {
        if (ok && is_final_ring_chunk && !exp_cache_.had_io_error()) {
            exp_cache_.finish_ring_prefill();
        } else {
            exp_cache_.stop_doorbell();
        }
    }

    if (!ok || !ple_ok || (use_db && exp_cache_.had_io_error())) {
        rollback_seq();
        std::fprintf(stderr, "qwen4-hexagon: decode step failed: %s\n",
                     !ple_ok ? "O_DIRECT PLE gather failed"
                             : (ok ? "expert cache I/O error" : err.c_str()));
        return -1;
    }

    if (fused_mtp) {
        const auto * mout = (const q4_mtp_draft_out *) (io + io_layout_.mtp_out_off);
        if (mout->valid != 0 && mout->n_drafted > 0u) {
            mtp_cache_.valid       = true;
            mtp_cache_.seq_id      = seq_id;
            mtp_cache_.n_draft_max = mtp_last_n_draft_;
            mtp_cache_.top_k       = mtp_last_top_k_;
            mtp_cache_.sample_mode = mtp_last_sample_mode_;
            mtp_cache_.p_min       = mtp_last_p_min_;
            mtp_cache_.rng_seed    = mtp_last_rng_seed_;
            mtp_cache_.out         = *mout;
        }
    }

    if (!do_snap && seq_kv_seq_[seq_id] && model_->weights.dir.has_mtp != 0u && tok_count > 1) {
        if (mtp_prev_h >= 0 && kv_slot_base > 0) {
            seq_mtp_kv_pos_[seq_id][(size_t) (kv_slot_base - 1)] = io_pos[0] - 1;
        }
        for (int32_t i = 0; i + 1 < tok_count; ++i) {
            seq_mtp_kv_pos_[seq_id][(size_t) (kv_slot_base + i)] = io_pos[i];
        }
        seq_mtp_kv_len_[seq_id] = io_pos[tok_count - 1];
    }

    if (n_out > 0 && logits_dst) {
        const float * src_logits = (const float *) (io + io_layout_.logits_off);
        std::memcpy(logits_dst, src_logits, (size_t) n_out * Q4_N_VOCAB * sizeof(float));
    }

    if (!shared_copies.empty()) {
        std::sort(shared_copies.begin(), shared_copies.end(),
                  [](const extra_seq_copy & a, const extra_seq_copy & b) {
                      if (a.src_seq != b.src_seq) return a.src_seq < b.src_seq;
                      if (a.dst_seq != b.dst_seq) return a.dst_seq < b.dst_seq;
                      return a.pos < b.pos;
                  });
        size_t idx = 0;
        while (idx < shared_copies.size()) {
            const int32_t src_s = shared_copies[idx].src_seq;
            const int32_t dst_s = shared_copies[idx].dst_seq;
            const int32_t p0    = shared_copies[idx].pos;
            int32_t       p1    = p0 + 1;
            ++idx;
            while (idx < shared_copies.size() &&
                   shared_copies[idx].src_seq == src_s &&
                   shared_copies[idx].dst_seq == dst_s &&
                   shared_copies[idx].pos <= p1) {
                if (shared_copies[idx].pos + 1 > p1) {
                    p1 = shared_copies[idx].pos + 1;
                }
                ++idx;
            }
            mem_seq_cp(src_s, dst_s, p0, p1);
        }
    }

    out_written = n_out;
    return 0;
}

int32_t distilled_context::decode(const llama_distilled_batch_view * batch, float * logits_out) {
    if (!batch || batch->n_tokens <= 0) {
        return 0;
    }

    auto token_seq = [&](int32_t bi) -> int32_t {
        const int32_t n_sid = (batch->n_seq_id && batch->seq_id) ? batch->n_seq_id[bi] : 1;
        return (n_sid > 0 && batch->seq_id && batch->seq_id[bi]) ? (int32_t) batch->seq_id[bi][0] : 0;
    };

    int32_t cursor     = 0;
    int32_t out_offset = 0;
    while (cursor < batch->n_tokens) {
        const int32_t s0 = token_seq(cursor);
        if (s0 < 0 || (uint32_t) s0 >= n_seq_max_) {
            std::fprintf(stderr, "qwen4-hexagon: seq_id %d exceeds n_seq_max %u\n", s0, n_seq_max_);
            return -1;
        }

        int32_t       slice_len = 0;
        int32_t       slice_out = 0;
        const uint32_t max_slice = (exp_cache_.is_resident() || exp_cache_.has_ring()) ? max_ubatch_ : std::min<uint32_t>(max_ubatch_, 32u);
        const int32_t  max_len   = std::min<int32_t>((int32_t) max_slice, batch->n_tokens - cursor);
        while (slice_len < max_len) {
            if (token_seq(cursor + slice_len) != s0) {
                break;
            }
            const int32_t bi        = cursor + slice_len;
            const bool    wants_out = batch->output ? (batch->output[bi] != 0) : (bi == batch->n_tokens - 1);
            if (wants_out && (uint32_t) slice_out >= Q4_MAX_OUTPUTS_PER_STEP) {
                break;
            }
            if (wants_out) {
                ++slice_out;
            }
            ++slice_len;
        }

        float * dst = (logits_out && slice_out > 0)
            ? (logits_out + (size_t) out_offset * Q4_N_VOCAB)
            : nullptr;
        int32_t       written  = 0;
        const bool    has_more = (cursor + slice_len < batch->n_tokens);
        const int32_t rc       = decode_slice(batch, cursor, slice_len, (uint32_t) s0, dst, written, has_more);
        if (rc != 0) {
            return rc;
        }
        out_offset += written;
        cursor     += slice_len;
    }
    return 0;
}

void distilled_context::mem_clear(bool data) {
    (void) data;
    mtp_cache_.valid = false;
    bool any_used = false;
    for (uint32_t s = 0; s < n_seq_max_; ++s) {
        if (seq_has_recr_[s] || seq_max_slot_[s] > 0u) {
            any_used = true;
        }
        seq_max_slot_[s] = 0u;
        std::fill(seq_kv_pos_[s].begin(), seq_kv_pos_[s].end(), -1);
        std::fill(seq_mtp_kv_pos_[s].begin(), seq_mtp_kv_pos_[s].end(), -1);
        seq_mtp_kv_len_[s] = 0;
        std::fill(seq_tok_hist_[s].begin(), seq_tok_hist_[s].end(), -1);
        seq_snap_pos_[s].fill(-1);
        seq_snap_cursor_[s] = 0u;
        seq_kv_seq_[s]      = true;
        seq_has_recr_[s]    = false;
    }
    if (any_used && state_arena_[0].base) {
        exec_npu_mem_op(Q4_MEM_CLEAR, -1, -1, 0, -1, 0u);
    }
}

bool distilled_context::mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (seq_id < 0) {
        if (p0 <= 0 && p1 < 0) {
            mem_clear(true);
            return true;
        }
        bool ok = true;
        for (uint32_t s = 0; s < n_seq_max_; ++s) {
            ok = mem_seq_rm((llama_seq_id) s, p0, p1) && ok;
        }
        return ok;
    }
    if ((uint32_t) seq_id >= n_seq_max_) {
        return false;
    }

    const uint32_t  s  = (uint32_t) seq_id;
    const llama_pos mx = mem_seq_pos_max(seq_id);
    if (mx < 0 && !seq_has_recr_[s]) {
        return true;
    }
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 >= 0 && p1 <= p0) {
        return true;
    }
    if (mx >= 0 && p0 > mx) {
        return true;
    }

    if (p0 == 0 && (p1 < 0 || p1 > mx)) {
        if (mtp_cache_.valid && mtp_cache_.seq_id == s) {
            mtp_cache_.valid = false;
        }
        seq_max_slot_[s] = 0u;
        std::fill(seq_kv_pos_[s].begin(), seq_kv_pos_[s].end(), -1);
        std::fill(seq_mtp_kv_pos_[s].begin(), seq_mtp_kv_pos_[s].end(), -1);
        seq_mtp_kv_len_[s] = 0;
        std::fill(seq_tok_hist_[s].begin(), seq_tok_hist_[s].end(), -1);
        seq_snap_pos_[s].fill(-1);
        seq_snap_cursor_[s] = 0u;
        seq_kv_seq_[s]      = true;
        seq_has_recr_[s]    = false;
        return exec_npu_mem_op(Q4_MEM_SEQ_RM, (int32_t) s, -1, 0, -1, 0u);
    }

    // O(1) partial-tail rollback via GDN/PLE snapshot ring
    if (p0 > 0 && (p1 < 0 || p1 > mx)) {
        const int32_t target_pos = (int32_t) (p0 - 1);
        int32_t found_slot = -1;
        for (uint32_t k = 0; k < Q4_GDN_SNAP_SLOTS; ++k) {
            if (seq_snap_pos_[s][k] == target_pos) {
                found_slot = (int32_t) k;
                break;
            }
        }
        if (found_slot >= 0) {
            for (uint32_t i = 0; i < seq_max_slot_[s]; ++i) {
                if (seq_kv_pos_[s][i] >= (int32_t) p0) {
                    seq_kv_pos_[s][i] = -1;
                }
            }
            for (uint32_t pos = (uint32_t) (p0 - 1); pos < seq_kv_cap_; ++pos) {
                if (seq_mtp_kv_pos_[s][pos] >= (int32_t) (p0 - 1)) {
                    seq_mtp_kv_pos_[s][pos] = -1;
                }
            }
            if (seq_mtp_kv_len_[s] > (int32_t) (p0 - 1)) {
                seq_mtp_kv_len_[s] = (int32_t) (p0 - 1);
            }
            for (uint32_t pos = (uint32_t) p0; pos <= (uint32_t) mx && pos < seq_kv_cap_; ++pos) {
                seq_tok_hist_[s][pos] = -1;
            }
            for (uint32_t k = 0; k < Q4_GDN_SNAP_SLOTS; ++k) {
                if (seq_snap_pos_[s][k] >= (int32_t) p0) {
                    seq_snap_pos_[s][k] = -1;
                }
            }
            if (mtp_cache_.valid && mtp_cache_.seq_id == s && (int32_t) p0 < mtp_cache_.out.expected_pos0) {
                mtp_cache_.valid = false;
            }
            seq_snap_cursor_[s] = ((uint32_t) found_slot + 1u) % Q4_GDN_SNAP_SLOTS;
            recompute_seq_max_slot(s);
            return exec_npu_mem_op(Q4_MEM_SEQ_RM, (int32_t) s, -1, (int32_t) p0, -1, (uint32_t) found_slot);
        }
    }

    return false;
}

void distilled_context::mem_seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    if (src == dst || src < 0 || dst < 0 ||
        (uint32_t) src >= n_seq_max_ || (uint32_t) dst >= n_seq_max_) {
        return;
    }
    const uint32_t usrc = (uint32_t) src;
    const uint32_t udst = (uint32_t) dst;

    if (mtp_cache_.valid && mtp_cache_.seq_id == udst) {
        mtp_cache_.valid = false;
    }
    seq_kv_pos_[udst]      = seq_kv_pos_[usrc];
    seq_mtp_kv_pos_[udst]  = seq_mtp_kv_pos_[usrc];
    seq_mtp_kv_len_[udst]  = seq_mtp_kv_len_[usrc];
    seq_tok_hist_[udst]    = seq_tok_hist_[usrc];
    seq_snap_pos_[udst]    = seq_snap_pos_[usrc];
    seq_snap_cursor_[udst] = seq_snap_cursor_[usrc];
    seq_max_slot_[udst]    = seq_max_slot_[usrc];
    seq_kv_seq_[udst]      = seq_kv_seq_[usrc];
    seq_has_recr_[udst]    = seq_has_recr_[usrc];
    exec_npu_mem_op(Q4_MEM_SEQ_CP, (int32_t) usrc, (int32_t) udst, (int32_t) p0, (int32_t) p1, 0u);
}

void distilled_context::mem_seq_keep(llama_seq_id seq_id) {
    for (uint32_t s = 0; s < n_seq_max_; ++s) {
        if ((llama_seq_id) s != seq_id) {
            mem_seq_rm((llama_seq_id) s, 0, -1);
        }
    }
}

llama_pos distilled_context::mem_seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max_) {
        return -1;
    }
    const uint32_t s  = (uint32_t) seq_id;
    if (seq_kv_seq_[s]) {
        return seq_max_slot_[s] > 0u ? 0 : -1;
    }
    llama_pos      mn = -1;
    for (uint32_t i = 0; i < seq_max_slot_[s]; ++i) {
        const int32_t p = seq_kv_pos_[s][i];
        if (p >= 0 && (mn < 0 || p < mn)) {
            mn = p;
        }
    }
    return mn;
}

llama_pos distilled_context::mem_seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max_) {
        return -1;
    }
    const uint32_t s  = (uint32_t) seq_id;
    if (seq_kv_seq_[s]) {
        return seq_max_slot_[s] > 0u ? (llama_pos) (seq_max_slot_[s] - 1u) : -1;
    }
    llama_pos      mx = -1;
    for (uint32_t i = 0; i < seq_max_slot_[s]; ++i) {
        const int32_t p = seq_kv_pos_[s][i];
        if (p > mx) {
            mx = p;
        }
    }
    return mx;
}

size_t distilled_context::state_seq_get_size(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max_) {
        return 0;
    }
    const uint32_t s          = (uint32_t) seq_id;
    const uint32_t n_pos      = std::min<uint32_t>(seq_max_slot_[s], seq_kv_cap_);
    const llama_pos mx        = mem_seq_pos_max(seq_id);
    const uint32_t n_tok_hist = std::min<uint32_t>(
        seq_kv_cap_, std::max<uint32_t>(n_pos, (mx >= 0) ? (uint32_t) (mx + 1) : 0u));
    return sizeof(seq_blob_hdr) +
           (2u * (size_t) n_pos + (size_t) n_tok_hist) * sizeof(int32_t) +
           (size_t) compact_state_payload_bytes(state_layout_, n_pos);
}

size_t distilled_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size) {
    const size_t need = state_seq_get_size(seq_id);
    if (need == 0 || !dst || size < need || !state_arena_[0].base) {
        return 0;
    }
    const uint32_t  s          = (uint32_t) seq_id;
    const uint32_t  n_pos      = std::min<uint32_t>(seq_max_slot_[s], seq_kv_cap_);
    const llama_pos mx         = mem_seq_pos_max(seq_id);
    const uint32_t  n_tok_hist = std::min<uint32_t>(
        seq_kv_cap_, std::max<uint32_t>(n_pos, (mx >= 0) ? (uint32_t) (mx + 1) : 0u));
    const auto &    L          = state_layout_;
    const uint32_t  n_pools    = std::min<uint32_t>(
        L.seq_kv_cap / Q4_IDX_KPOOL, (n_pos + Q4_IDX_KPOOL - 1u) / Q4_IDX_KPOOL);

#if defined(__linux__)
    sync_dmabuf_cpu(state_arena_[0].fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
#endif

    seq_blob_hdr hdr = {};
    hdr.magic          = Q4_STATE_BLOB_MAGIC;
    hdr.n_pos          = n_pos;
    hdr.n_tok_hist     = n_tok_hist;
    hdr.has_recr       = seq_has_recr_[s] ? 1u : 0u;
    hdr.mtp_kv_len     = seq_mtp_kv_len_[s];
    hdr.kv_slot_bytes  = (uint32_t) L.kv_slot_bytes;
    hdr.kvd_slot_bytes = (uint32_t) L.kvd_slot_bytes;
    hdr.payload_bytes  = compact_state_payload_bytes(L, n_pos);

    size_t cur = 0;
    auto put = [&](const void * src_p, size_t nb) {
        if (nb > 0u) {
            std::memcpy(dst + cur, src_p, nb);
            cur += nb;
        }
    };

    put(&hdr, sizeof(hdr));
    put(seq_kv_pos_[s].data(),     (size_t) n_pos      * sizeof(int32_t));
    put(seq_mtp_kv_pos_[s].data(), (size_t) n_pos      * sizeof(int32_t));
    put(seq_tok_hist_[s].data(),   (size_t) n_tok_hist * sizeof(int32_t));

    const uint8_t * base = state_arena_[0].base;
    for (uint32_t g = 0; g < L.n_gdn_layers; ++g) {
        put(base + L.conv_base_off + (size_t) g * L.conv_layer_bytes + (size_t) s * L.conv_seq_bytes, (size_t) L.conv_seq_bytes);
    }
    for (uint32_t g = 0; g < L.n_gdn_layers; ++g) {
        put(base + L.ssm_base_off + (size_t) g * L.ssm_layer_bytes + (size_t) s * L.ssm_seq_bytes, (size_t) L.ssm_seq_bytes);
    }
    put(base + L.ple_conv_base_off + (size_t) s * L.ple_conv_seq_bytes, (size_t) L.ple_conv_seq_bytes);
    put(base + L.h_nextn_base_off  + (size_t) s * L.h_nextn_seq_bytes,  (size_t) L.h_nextn_seq_bytes);

    if (n_pos > 0u) {
        const size_t kv_row_b   = (size_t) n_pos   * (size_t) L.kv_slot_bytes;
        const size_t kvd_row_b  = (size_t) n_pos   * (size_t) L.kvd_slot_bytes;
        const size_t raw_row_b  = (size_t) n_pos   * Q4_IDX_HEAD_DIM * sizeof(uint16_t);
        const size_t pool_row_b = (size_t) n_pools * Q4_IDX_HEAD_DIM * sizeof(uint16_t);
        for (uint32_t a = 0; a < L.n_attn_layers; ++a) {
            const size_t kv_off = (size_t) a * L.kv_layer_bytes + (size_t) s * L.kv_seq_bytes;
            for (uint32_t h = 0; h < Q4_ATTN_N_HEAD_KV; ++h) {
                put(base + L.k_base_off + kv_off + (size_t) h * L.kv_head_bytes, kv_row_b);
            }
            for (uint32_t h = 0; h < Q4_ATTN_N_HEAD_KV; ++h) {
                put(base + L.v_base_off + kv_off + (size_t) h * L.kv_head_bytes, kv_row_b);
            }
            if (kvd_row_b > 0u) {
                const size_t kvd_off = (size_t) a * L.kvd_layer_bytes + (size_t) s * L.kvd_seq_bytes;
                for (uint32_t h = 0; h < Q4_ATTN_N_HEAD_KV; ++h) {
                    put(base + L.kd_base_off + kvd_off + (size_t) h * L.kvd_head_bytes, kvd_row_b);
                }
                for (uint32_t h = 0; h < Q4_ATTN_N_HEAD_KV; ++h) {
                    put(base + L.vd_base_off + kvd_off + (size_t) h * L.kvd_head_bytes, kvd_row_b);
                }
            }
            const size_t raw_off  = (size_t) L.idx_raw_base_off  + ((size_t) a * L.n_seq_max + s) * (size_t) L.idx_raw_seq_bytes;
            const size_t pool_off = (size_t) L.idx_pool_base_off + ((size_t) a * L.n_seq_max + s) * (size_t) L.idx_pool_seq_bytes;
            put(base + raw_off,  raw_row_b);
            put(base + pool_off, pool_row_b);
        }
    }

#if defined(__linux__)
    sync_dmabuf_cpu(state_arena_[0].fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
#endif

    return cur;
}

size_t distilled_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size) {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max_ || !src || size < sizeof(seq_blob_hdr) || !state_arena_[0].base) {
        return 0;
    }
    const auto & L = state_layout_;
    seq_blob_hdr hdr = {};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q4_STATE_BLOB_MAGIC ||
        hdr.n_pos > seq_kv_cap_ ||
        hdr.n_tok_hist > seq_kv_cap_ ||
        hdr.kv_slot_bytes != (uint32_t) L.kv_slot_bytes ||
        hdr.kvd_slot_bytes != (uint32_t) L.kvd_slot_bytes ||
        hdr.payload_bytes != compact_state_payload_bytes(L, hdr.n_pos)) {
        return 0;
    }
    const size_t need = sizeof(seq_blob_hdr) +
                        (2u * (size_t) hdr.n_pos + (size_t) hdr.n_tok_hist) * sizeof(int32_t) +
                        (size_t) hdr.payload_bytes;
    if (size < need) {
        return 0;
    }

    const uint32_t s       = (uint32_t) seq_id;
    const uint32_t n_pos   = hdr.n_pos;
    const uint32_t n_pools = std::min<uint32_t>(
        L.seq_kv_cap / Q4_IDX_KPOOL, (n_pos + Q4_IDX_KPOOL - 1u) / Q4_IDX_KPOOL);

    size_t cur = sizeof(seq_blob_hdr);
    auto get = [&](void * dst_p, size_t nb) {
        if (nb > 0u) {
            std::memcpy(dst_p, src + cur, nb);
            cur += nb;
        }
    };

    std::fill(seq_kv_pos_[s].begin(),     seq_kv_pos_[s].end(),     -1);
    std::fill(seq_mtp_kv_pos_[s].begin(), seq_mtp_kv_pos_[s].end(), -1);
    std::fill(seq_tok_hist_[s].begin(),   seq_tok_hist_[s].end(),   -1);
    get(seq_kv_pos_[s].data(),     (size_t) n_pos          * sizeof(int32_t));
    get(seq_mtp_kv_pos_[s].data(), (size_t) n_pos          * sizeof(int32_t));
    get(seq_tok_hist_[s].data(),   (size_t) hdr.n_tok_hist * sizeof(int32_t));
    recompute_seq_max_slot(s);
    seq_mtp_kv_len_[s]  = hdr.mtp_kv_len;
    seq_snap_pos_[s].fill(-1);
    seq_snap_cursor_[s] = 0u;
    seq_has_recr_[s]    = hdr.has_recr != 0u;
    if (mtp_cache_.valid && mtp_cache_.seq_id == s) {
        mtp_cache_.valid = false;
    }

    const size_t   payload_start = cur;
    const uint32_t n_ranks       = std::max(1u, drv_.n_npu());
    for (uint32_t r = 0; r < n_ranks; ++r) {
        if (!state_arena_[r].base) {
            continue;
        }
        cur = payload_start;
#if defined(__linux__)
        sync_dmabuf_cpu(state_arena_[r].fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
#endif

        uint8_t * base = state_arena_[r].base;
        for (uint32_t g = 0; g < L.n_gdn_layers; ++g) {
            get(base + L.conv_base_off + (size_t) g * L.conv_layer_bytes + (size_t) s * L.conv_seq_bytes, (size_t) L.conv_seq_bytes);
        }
        for (uint32_t g = 0; g < L.n_gdn_layers; ++g) {
            get(base + L.ssm_base_off + (size_t) g * L.ssm_layer_bytes + (size_t) s * L.ssm_seq_bytes, (size_t) L.ssm_seq_bytes);
        }
        get(base + L.ple_conv_base_off + (size_t) s * L.ple_conv_seq_bytes, (size_t) L.ple_conv_seq_bytes);
        get(base + L.h_nextn_base_off  + (size_t) s * L.h_nextn_seq_bytes,  (size_t) L.h_nextn_seq_bytes);

        if (n_pos > 0u) {
            const size_t kv_row_b   = (size_t) n_pos   * (size_t) L.kv_slot_bytes;
            const size_t kvd_row_b  = (size_t) n_pos   * (size_t) L.kvd_slot_bytes;
            const size_t raw_row_b  = (size_t) n_pos   * Q4_IDX_HEAD_DIM * sizeof(uint16_t);
            const size_t pool_row_b = (size_t) n_pools * Q4_IDX_HEAD_DIM * sizeof(uint16_t);
            for (uint32_t a = 0; a < L.n_attn_layers; ++a) {
                const size_t kv_off = (size_t) a * L.kv_layer_bytes + (size_t) s * L.kv_seq_bytes;
                for (uint32_t h = 0; h < Q4_ATTN_N_HEAD_KV; ++h) {
                    get(base + L.k_base_off + kv_off + (size_t) h * L.kv_head_bytes, kv_row_b);
                }
                for (uint32_t h = 0; h < Q4_ATTN_N_HEAD_KV; ++h) {
                    get(base + L.v_base_off + kv_off + (size_t) h * L.kv_head_bytes, kv_row_b);
                }
                if (kvd_row_b > 0u) {
                    const size_t kvd_off = (size_t) a * L.kvd_layer_bytes + (size_t) s * L.kvd_seq_bytes;
                    for (uint32_t h = 0; h < Q4_ATTN_N_HEAD_KV; ++h) {
                        get(base + L.kd_base_off + kvd_off + (size_t) h * L.kvd_head_bytes, kvd_row_b);
                    }
                    for (uint32_t h = 0; h < Q4_ATTN_N_HEAD_KV; ++h) {
                        get(base + L.vd_base_off + kvd_off + (size_t) h * L.kvd_head_bytes, kvd_row_b);
                    }
                }
                const size_t raw_off  = (size_t) L.idx_raw_base_off  + ((size_t) a * L.n_seq_max + s) * (size_t) L.idx_raw_seq_bytes;
                const size_t pool_off = (size_t) L.idx_pool_base_off + ((size_t) a * L.n_seq_max + s) * (size_t) L.idx_pool_seq_bytes;
                get(base + raw_off,  raw_row_b);
                get(base + pool_off, pool_row_b);
            }
        }

#if defined(__linux__)
        sync_dmabuf_cpu(state_arena_[r].fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
#endif
    }

    return cur;
}

int32_t distilled_context::mtp_draft(
        const llama_distilled_mtp_draft_req * req,
        llama_distilled_mtp_draft_out *       out) {
    if (!req || !out || !model_ || model_->weights.dir.has_mtp == 0u) {
        return -1;
    }
    if (req->seq_id < 0 || (uint32_t) req->seq_id >= n_seq_max_) {
        return -1;
    }
    const uint32_t n_draft = std::min<uint32_t>(req->n_draft_max, Q4_MAX_MTP_DRAFT);
    if (n_draft == 0u || req->pos0 <= 0) {
        out->n_drafted = 0u;
        return 0;
    }

    const uint32_t s     = (uint32_t) req->seq_id;
    const int32_t  p_acc = (int32_t) (req->pos0 - 1);
    if (!seq_kv_seq_[s] || p_acc < 0 || (uint32_t) (p_acc + (int32_t) n_draft) >= seq_kv_cap_) {
        out->n_drafted = 0u;
        return 0;
    }

    int32_t h_slot = -1;
    for (uint32_t k = 0u; k < Q4_GDN_SNAP_SLOTS; ++k) {
        if (seq_snap_pos_[s][k] == p_acc) {
            h_slot = (int32_t) k;
            break;
        }
    }
    if (h_slot < 0) {
        out->n_drafted = 0u;
        return 0;
    }

    const uint32_t top_k = std::max<uint32_t>(1u, std::min<uint32_t>(req->top_k ? req->top_k : 10u, 16u));

    mtp_enabled_          = true;
    mtp_last_n_draft_     = n_draft;
    mtp_last_top_k_       = top_k;
    mtp_last_sample_mode_ = req->sample_mode;
    mtp_last_p_min_       = req->p_min;
    mtp_last_rng_seed_    = req->rng_seed;

    // Fast path: return NPU-fused pre-draft directly with zero dspqueue round-trips
    if (mtp_cache_.valid &&
        mtp_cache_.seq_id == s &&
        mtp_cache_.out.expected_pos0 == (int32_t) req->pos0 &&
        mtp_cache_.out.expected_last_token == (int32_t) req->last_token &&
        mtp_cache_.n_draft_max == n_draft &&
        mtp_cache_.top_k == top_k &&
        mtp_cache_.sample_mode == req->sample_mode &&
        mtp_cache_.p_min == req->p_min &&
        (req->sample_mode != 1u || mtp_cache_.rng_seed == req->rng_seed)) {
        const auto & c = mtp_cache_.out;
        for (uint32_t d = 0u; d < c.n_drafted; ++d) {
            out->tokens[d] = c.tokens[d];
            if (out->probs) {
                out->probs[d] = c.probs[d];
            }
            if (out->topk_stride > 0 && out->topk_tokens && out->topk_probs) {
                const uint32_t n_copy = std::min<uint32_t>(out->topk_stride, 16u);
                for (uint32_t k = 0u; k < n_copy; ++k) {
                    out->topk_tokens[(size_t) d * out->topk_stride + k] = c.topk_tokens[d * 16u + k];
                    out->topk_probs [(size_t) d * out->topk_stride + k] = c.topk_probs [d * 16u + k];
                }
                for (uint32_t k = n_copy; k < out->topk_stride; ++k) {
                    out->topk_tokens[(size_t) d * out->topk_stride + k] = -1;
                    out->topk_probs [(size_t) d * out->topk_stride + k] = 0.0f;
                }
            }
        }
        for (int32_t pos = seq_mtp_kv_len_[s]; pos <= p_acc; ++pos) {
            seq_mtp_kv_pos_[s][(size_t) pos] = pos;
        }
        seq_mtp_kv_len_[s] = (int32_t) req->pos0;
        out->n_drafted     = c.n_drafted;
        mtp_cache_.valid   = false;
        return 0;
    }
    mtp_cache_.valid = false;

    uint8_t * io          = io_arena_.base;
    auto *    io_pos      = (int32_t *)  (io + io_layout_.pos_off);
    auto *    io_out_rows = (int32_t *)  (io + io_layout_.out_rows_off);
    auto *    io_tok_embd = (uint16_t *) (io + io_layout_.tok_embd_in_off);
    auto *    io_kv_pos   = (int32_t *)  (io + io_layout_.kv_pos_off);

    // Catch up blk.40 KV cache on accepted positions [seq_mtp_kv_len_[s] .. p_acc - 1]
    {
        int32_t cu_toks[Q4_GDN_SNAP_SLOTS];
        uint32_t n_cu = 0u;
        const int32_t cu_start = seq_mtp_kv_len_[s];
        for (int32_t pos = cu_start; pos < p_acc && n_cu < Q4_GDN_SNAP_SLOTS; ++pos) {
            int32_t slot = -1;
            for (uint32_t k = 0u; k < Q4_GDN_SNAP_SLOTS; ++k) {
                if (seq_snap_pos_[s][k] == pos) {
                    slot = (int32_t) k;
                    break;
                }
            }
            if (slot < 0 || (uint32_t) (pos + 1) >= seq_kv_cap_ || seq_tok_hist_[s][(size_t) (pos + 1)] < 0) {
                break;
            }
            io_pos[n_cu]      = pos;
            io_out_rows[n_cu] = slot;
            cu_toks[n_cu]     = seq_tok_hist_[s][(size_t) (pos + 1)];
            ++n_cu;
        }
        if (n_cu > 0u) {
            if (!gather_tok_embd_f16(model_->weights, cu_toks, n_cu, io_tok_embd)) {
                return -1;
            }
            q4_step_req creq;
            init_step_req(creq, Q4_CMD_MTP_DRAFT);
            creq.seq_id          = s;
            creq.n_tokens        = n_cu;
            creq.kv_slot_base    = (uint32_t) cu_start;
            creq.mtp_n_draft_max = 0u; // KV-only catch-up mode
            q4_step_rsp crsp = {};
            std::string cerr;
            if (!drv_.rank(0).submit_and_wait(creq, io_arena_.base, crsp, cerr)) {
                std::fprintf(stderr, "qwen4-hexagon: mtp catchup failed: %s\n", cerr.c_str());
                return -1;
            }
            for (uint32_t i = 0u; i < n_cu; ++i) {
                const int32_t p = cu_start + (int32_t) i;
                seq_mtp_kv_pos_[s][(size_t) p] = p;
            }
            seq_mtp_kv_len_[s] = cu_start + (int32_t) n_cu;
        }
    }

    // Clear stale MTP KV positions >= p_acc from any prior rejected draft
    for (uint32_t pos = (uint32_t) p_acc; pos < seq_kv_cap_; ++pos) {
        if (seq_mtp_kv_pos_[s][pos] >= p_acc) {
            seq_mtp_kv_pos_[s][pos] = -1;
        }
    }
    const uint32_t mtp_kv_end    = (uint32_t) (p_acc + (int32_t) n_draft);
    const uint32_t mtp_kv_padded = std::min<uint32_t>(
        seq_kv_cap_, (uint32_t) q4_align_up((size_t) mtp_kv_end, Q4_KQ_MASK_PAD));
    if (mtp_kv_end > 0u) {
        std::memcpy(io_kv_pos, seq_mtp_kv_pos_[s].data(), (size_t) mtp_kv_end * sizeof(int32_t));
    }
    for (uint32_t i = mtp_kv_end; i < mtp_kv_padded; ++i) {
        io_kv_pos[i] = -1;
    }

    int32_t  cur_tok = (int32_t) req->last_token;
    uint32_t drafted = 0u;

    for (uint32_t step = 0u; step < n_draft; ++step) {
        if (!gather_tok_embd_f16(model_->weights, &cur_tok, 1u, io_tok_embd)) {
            return -1;
        }

        const int32_t  pos_step    = p_acc + (int32_t) step;
        const uint32_t kv_slot     = (uint32_t) pos_step;
        const uint32_t n_kv_padded = std::min<uint32_t>(
            seq_kv_cap_, (uint32_t) q4_align_up((size_t) kv_slot + 1u, Q4_KQ_MASK_PAD));

        io_kv_pos[kv_slot]           = pos_step;
        seq_mtp_kv_pos_[s][kv_slot]  = pos_step;

        const bool use_db = (model_->weights.dir.mtp.exps_pinned.size == 0u) && !exp_cache_.is_resident();
        q4_exp_doorbell * io_db = (q4_exp_doorbell *) (io + io_layout_.doorbell_off);
        if (use_db) {
            std::memset(io_db, 0, sizeof(q4_exp_doorbell));
            __atomic_thread_fence(__ATOMIC_RELEASE);
            exp_cache_.start_doorbell(io_db, Q4_EXP_MODE_CACHE);
        }

        q4_step_req sreq;
        init_step_req(sreq, Q4_CMD_MTP_DRAFT);
        sreq.exp_mode        = exp_cache_.is_resident() ? Q4_EXP_MODE_RESIDENT : Q4_EXP_MODE_CACHE;
        sreq.seq_id          = s;
        sreq.n_tokens        = step; // 0 = load h_nextn[h_slot], >0 = continue from h_cur_addr
        sreq.kv_slot_base    = kv_slot;
        sreq.n_kv_padded     = n_kv_padded;
        sreq.snap_ring_idx   = (uint32_t) h_slot;
        sreq.mtp_last_token  = cur_tok;
        sreq.mtp_pos0        = pos_step;
        sreq.mtp_n_draft_max = n_draft;
        sreq.mtp_top_k       = top_k;
        sreq.mtp_sample_mode = req->sample_mode;
        sreq.mtp_p_min       = req->p_min;
        sreq.mtp_rng_seed    = req->rng_seed;

        q4_step_rsp rsp = {};
        std::string err;
        const bool ok = drv_.rank(0).submit_and_wait(sreq, io_arena_.base, rsp, err);
        if (use_db) {
            exp_cache_.stop_doorbell();
        }
        if (!ok || (use_db && exp_cache_.had_io_error())) {
            std::fprintf(stderr, "qwen4-hexagon: mtp_draft step %u failed: %s\n",
                         step, ok ? "expert cache I/O error" : err.c_str());
            return -1;
        }
        if (rsp.n_drafted == 0u) {
            break;
        }

        const auto *  mout = (const q4_mtp_out_buf *) (io + io_layout_.mtp_out_off);
        const int32_t dtok = mout->tokens[0];
        const float   dprb = mout->probs[0];

        if (step > 0u && req->p_min > 0.0f && dprb < req->p_min) {
            break;
        }

        out->tokens[drafted] = dtok;
        if (out->probs) {
            out->probs[drafted] = dprb;
        }
        if (out->topk_stride > 0 && out->topk_tokens && out->topk_probs) {
            const uint32_t n_copy = std::min<uint32_t>(out->topk_stride, 16u);
            for (uint32_t k = 0u; k < n_copy; ++k) {
                out->topk_tokens[(size_t) drafted * out->topk_stride + k] = mout->topk_tokens[k];
                out->topk_probs [(size_t) drafted * out->topk_stride + k] = mout->topk_probs[k];
            }
            for (uint32_t k = n_copy; k < out->topk_stride; ++k) {
                out->topk_tokens[(size_t) drafted * out->topk_stride + k] = -1;
                out->topk_probs [(size_t) drafted * out->topk_stride + k] = 0.0f;
            }
        }
        ++drafted;
        if (step == 0u) {
            seq_mtp_kv_len_[s] = (int32_t) req->pos0;
        }
        cur_tok = dtok;
    }

    out->n_drafted = drafted;
    return 0;
}

void distilled_context::mtp_accept(llama_seq_id /*seq_id*/, uint32_t /*n_accepted*/) {
    // mem_seq_rm already rolls back seq_snap_pos_, seq_snap_cursor_, and seq_mtp_kv_pos_
}

} // namespace q4_hex
