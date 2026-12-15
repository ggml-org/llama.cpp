#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#else
#define DMA_BUF_SYNC_READ  (1u << 0)
#define DMA_BUF_SYNC_WRITE (2u << 0)
#define DMA_BUF_SYNC_START (0u << 2)
#define DMA_BUF_SYNC_END   (1u << 2)
#endif

namespace q35_hex {
namespace {

constexpr uint32_t Q35_STATE_BLOB_MAGIC = 0x51333535u;

struct seq_blob_hdr {
    uint32_t magic;
    uint32_t n_pos;
    uint32_t has_recr;
    uint32_t kv_type;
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

static void fill_state_layout(uint32_t n_seq_max, uint32_t seq_kv_cap, uint32_t kv_type, q35_state_layout & L, uint64_t & out_total) {
    L = {};
    L.n_seq_max         = n_seq_max;
    L.seq_kv_cap        = seq_kv_cap;
    L.kv_type           = kv_type;
    L.conv_worker_bytes = q35_align_up64((uint64_t) Q35_GDN_CONV_HIST * (Q35_GDN_CONV_CH / Q35_N_WORKERS) * sizeof(uint16_t), 128u);
    L.conv_seq_bytes    = (uint64_t) Q35_N_WORKERS * L.conv_worker_bytes;
    L.conv_layer_bytes  = (uint64_t) n_seq_max * L.conv_seq_bytes;
    L.ssm_seq_bytes     = q35_align_up64((uint64_t) Q35_GDN_V_HEADS * Q35_GDN_HEAD_DIM * Q35_GDN_HEAD_DIM * sizeof(uint16_t), 128u);
    L.ssm_layer_bytes   = (uint64_t) n_seq_max * L.ssm_seq_bytes;

    const bool is_q8    = (kv_type == HTP_TYPE_Q8_0);
    L.kv_slot_bytes     = is_q8 ? (uint64_t) Q35_ATTN_HEAD_DIM : ((uint64_t) Q35_ATTN_HEAD_DIM * sizeof(uint16_t));
    L.kv_head_bytes     = (uint64_t) seq_kv_cap * L.kv_slot_bytes;
    L.kv_seq_bytes      = (uint64_t) Q35_ATTN_N_HEAD_KV * L.kv_head_bytes;
    L.kv_layer_bytes    = (uint64_t) n_seq_max * L.kv_seq_bytes;

    L.kvd_slot_bytes    = is_q8 ? (uint64_t) (Q35_ATTN_HEAD_DIM / 32u) * sizeof(uint16_t) : 0u;
    L.kvd_head_bytes    = (uint64_t) seq_kv_cap * L.kvd_slot_bytes;
    L.kvd_seq_bytes     = (uint64_t) Q35_ATTN_N_HEAD_KV * L.kvd_head_bytes;
    L.kvd_layer_bytes   = (uint64_t) n_seq_max * L.kvd_seq_bytes;

    L.conv_base_off = 0u;
    L.ssm_base_off  = q35_align_up64(L.conv_base_off + (uint64_t) Q35_N_GDN_LAYERS * L.conv_layer_bytes, 4096u);
    L.k_base_off    = q35_align_up64(L.ssm_base_off  + (uint64_t) Q35_N_GDN_LAYERS * L.ssm_layer_bytes,  4096u);
    L.v_base_off    = q35_align_up64(L.k_base_off    + (uint64_t) Q35_N_ATTN_LAYERS * L.kv_layer_bytes,  4096u);
    uint64_t end    = q35_align_up64(L.v_base_off    + (uint64_t) Q35_N_ATTN_LAYERS * L.kv_layer_bytes,  4096u);
    if (is_q8) {
        L.kd_base_off = end;
        L.vd_base_off = q35_align_up64(L.kd_base_off + (uint64_t) Q35_N_ATTN_LAYERS * L.kvd_layer_bytes, 4096u);
        end           = q35_align_up64(L.vd_base_off + (uint64_t) Q35_N_ATTN_LAYERS * L.kvd_layer_bytes, 4096u);
    }
    out_total = end;
}

static void fill_io_layout(
        uint32_t       n_seq_max,
        uint32_t       seq_kv_cap,
        uint32_t       max_ubatch,
        uint32_t       max_tr_evts,
        q35_io_layout & io,
        uint64_t &      out_io_total,
        uint64_t &      out_scratch_total) {
    io = {};
    const uint32_t max_logits_rows = std::min(max_ubatch, Q35_MAX_LOGITS_PER_STEP);
    const uint64_t max_q_padded    = q35_align_up64(max_ubatch, Q35_KQ_MASK_PAD);

    uint64_t off = 0u;
    io.tokens_off       = (uint32_t) off; off = q35_align_up64(off + (uint64_t) Q35_MAX_BATCH_TOKENS * sizeof(int32_t), 128u);
    io.pos_off          = (uint32_t) off; off = q35_align_up64(off + (uint64_t) Q35_MAX_BATCH_TOKENS * sizeof(int32_t), 128u);
    io.pos_out_off      = (uint32_t) off; off = q35_align_up64(off + (uint64_t) max_logits_rows * sizeof(int32_t), 128u);
    io.out_rows_off     = (uint32_t) off; off = q35_align_up64(off + (uint64_t) max_logits_rows * sizeof(int32_t), 128u);
    io.out_slice_off    = (uint32_t) off; off = q35_align_up64(off + (uint64_t) max_logits_rows * sizeof(int32_t), 128u);
    io.kv_pos_off       = (uint32_t) off; off = q35_align_up64(off + (uint64_t) seq_kv_cap * sizeof(int32_t), 128u);
    io.seq_max_slot_off = (uint32_t) off; off = q35_align_up64(off + (uint64_t) Q35_MAX_SEQS * sizeof(uint32_t), 128u);
    io.seq_kv_pos_off   = (uint32_t) off; off = q35_align_up64(off + (uint64_t) n_seq_max * seq_kv_cap * sizeof(int32_t), 128u);

    const uint64_t stage_prof_stride = q35_align_up64((uint64_t) Q35_MAX_STAGES_PER_STEP * sizeof(q35_stage_prof), 128u);
    io.stage_prof_off   = (uint32_t) off; off += (uint64_t) Q35_MAX_NPU * stage_prof_stride;
    io.trace_evt_off    = (uint32_t) off;
    io.max_trace_events = max_tr_evts;
    if (max_tr_evts > 0u) {
        off = q35_align_up64(off + (uint64_t) Q35_TRACE_MAX_THREADS * max_tr_evts * sizeof(struct htp_trace_desc), 128u);
    }
    io.logits_off       = (uint32_t) off; off = q35_align_up64(off + (uint64_t) max_logits_rows * Q35_N_VOCAB * sizeof(float), 128u);
    out_io_total        = q35_align_up64(off, 4096u);

    // Working scratch arena (101.0 MiB + kq_mask at max_ubatch=2048):
    // - GDN uses buf_a (48 MiB: wqkv 32 MiB + disjoint v_out 16 MiB; gdn_out reuses wqkv), buf_b (z 16 MiB), buf_c (q_norm+k_norm 16 MiB), buf_s0/s1 (1 MiB)
    // - Attn uses buf_a (Q 16 MiB), buf_b (G 16 MiB), buf_c (fa_out 16 MiB), kq_mask (on-NPU causal FP16 mask)
    // - FFN runs disjointly after GDN/Attn and uses 36 MiB inside buf_a
    uint64_t soff = 0u;
    io.buf_h0_off     = (uint32_t) soff; soff = q35_align_up64(soff + (uint64_t) max_ubatch * Q35_N_EMBD * sizeof(uint16_t), 128u);
    io.buf_h1_off     = (uint32_t) soff; soff = q35_align_up64(soff + (uint64_t) max_ubatch * Q35_N_EMBD * sizeof(uint16_t), 128u);
    io.buf_a_off      = (uint32_t) soff; soff = q35_align_up64(soff + (uint64_t) max_ubatch * (Q35_GDN_CONV_CHANNELS + Q35_GDN_D_INNER) * sizeof(uint16_t), 128u);
    io.buf_b_off      = (uint32_t) soff; soff = q35_align_up64(soff + (uint64_t) max_ubatch * Q35_GDN_D_INNER * sizeof(uint16_t), 128u);
    io.buf_c_off      = (uint32_t) soff; soff = q35_align_up64(soff + (uint64_t) max_ubatch * Q35_GDN_D_INNER * sizeof(uint16_t), 128u);
    io.buf_s0_off     = (uint32_t) soff; soff = q35_align_up64(soff + (uint64_t) max_ubatch * 64u * sizeof(float), 128u);
    io.buf_s1_off     = (uint32_t) soff; soff = q35_align_up64(soff + (uint64_t) max_ubatch * 64u * sizeof(float), 128u);
    io.kq_mask_off    = (uint32_t) soff; soff = q35_align_up64(soff + max_q_padded * (uint64_t) seq_kv_cap * sizeof(uint16_t), 128u);
    out_scratch_total = q35_align_up64(soff, 4096u);
}

static uint64_t compact_state_payload_bytes(const q35_state_layout & L, uint32_t n_pos) {
    const uint64_t kv_live_b  = (uint64_t) Q35_ATTN_N_HEAD_KV * (uint64_t) n_pos * L.kv_slot_bytes;
    const uint64_t kvd_live_b = (uint64_t) Q35_ATTN_N_HEAD_KV * (uint64_t) n_pos * L.kvd_slot_bytes;
    return (uint64_t) Q35_N_GDN_LAYERS * (L.conv_seq_bytes + L.ssm_seq_bytes) +
           (uint64_t) Q35_N_ATTN_LAYERS * 2u * (kv_live_b + kvd_live_b);
}

static void zero_recurrent_state_host(uint8_t * base, const q35_state_layout & L) {
    if (!base) {
        return;
    }
    std::memset(base + L.conv_base_off, 0, (size_t) Q35_N_GDN_LAYERS * (size_t) L.conv_layer_bytes);
    std::memset(base + L.ssm_base_off,  0, (size_t) Q35_N_GDN_LAYERS * (size_t) L.ssm_layer_bytes);
}

} // namespace

uint64_t distilled_context::estimate_state_bytes(uint32_t n_seq_max, uint32_t seq_kv_cap, uint32_t kv_type) {
    q35_state_layout L = {};
    uint64_t total = 0u;
    fill_state_layout(n_seq_max, seq_kv_cap, kv_type, L, total);
    return total;
}

uint64_t distilled_context::estimate_io_bytes(uint32_t n_seq_max, uint32_t seq_kv_cap, uint32_t max_ubatch) {
    q35_io_layout io = {};
    uint64_t total_io      = 0u;
    uint64_t total_scratch = 0u;
    fill_io_layout(n_seq_max, seq_kv_cap, max_ubatch, 0u, io, total_io, total_scratch);
    return total_io;
}

distilled_context::~distilled_context() {
    // Stop DSP sessions before unmapping or freeing shared arenas
    drv_.stop();
    comm_arena_.release_all(nullptr, 0u);
    io_arena_.release_all(nullptr, 0u);
    scratch_arena_.release_all(nullptr, 0u);
    state_arena_.release_all(nullptr, 0u);
    if (model_) {
        for (const auto & entry : mapped_weight_domains_) {
            model_->weights.slabs[entry.first].unmap_from_domain(entry.second, 0u);
        }
    }
    mapped_weight_domains_.clear();
    drv_.close();
}

bool distilled_context::init(
        distilled_model *                model,
        const llama_distilled_exec_sig * esig,
        const llama_context_params *     /*cparams*/,
        std::string &                    err) {
    if (!model || !esig) {
        err = "distilled model or exec sig is null";
        return false;
    }
    model_ = model;

    uint32_t kv_type = HTP_TYPE_F16;
    if (esig->type_k == GGML_TYPE_F16 && esig->type_v == GGML_TYPE_F16) {
        kv_type = HTP_TYPE_F16;
    } else if (esig->type_k == GGML_TYPE_Q8_0 && esig->type_v == GGML_TYPE_Q8_0) {
        kv_type = HTP_TYPE_Q8_0;
    } else {
        err = "unsupported KV cache type combination";
        return false;
    }

    n_seq_max_  = std::max(1u, std::min(Q35_MAX_SEQS, esig->n_seq_max));
    seq_kv_cap_ = std::max(Q35_KQ_MASK_PAD, (esig->n_ctx + Q35_KQ_MASK_PAD - 1u) & ~(Q35_KQ_MASK_PAD - 1u));
    max_ubatch_ = Q35_MAX_UBATCH;

    uint64_t total_state_bytes = 0u;
    fill_state_layout(n_seq_max_, seq_kv_cap_, kv_type, state_layout_, total_state_bytes);

    // Only io_arena + comm_arena use 32-bit DSP VA (state_arena + scratch_arena use 40-bit extended VA)
    const uint64_t est_io_bytes = estimate_io_bytes(n_seq_max_, seq_kv_cap_, max_ubatch_);
    if (est_io_bytes + Q35_COMM_ARENA_BYTES > 1850ull * 1024ull * 1024ull) {
        err = "io + comm arenas exceed 32-bit DSP VA budget";
        return false;
    }

    if (model->no_alloc) {
        uint64_t total_io      = 0u;
        uint64_t total_scratch = 0u;
        fill_io_layout(n_seq_max_, seq_kv_cap_, max_ubatch_, 0u, io_layout_, total_io, total_scratch);
        state_arena_.size   = (size_t) total_state_bytes;
        io_arena_.size      = (size_t) total_io;
        scratch_arena_.size = (size_t) total_scratch;
        return true;
    }

    if (model->weights.n_slabs == 0 || !model->weights.slabs[0].base) {
        err = "distilled model weights are not allocated";
        return false;
    }

    if (!drv_.open(err)) {
        return false;
    }
    const uint32_t n_npu = drv_.n_npu();

    for (uint32_t s = 0; s < model_->weights.n_slabs; ++s) {
        for (uint32_t r = 0; r < n_npu; ++r) {
            const int dom_id = drv_.rank(r).domain_id();
            if (!model_->weights.slabs[s].map_to_domain(dom_id, drv_.rank(r).handle(), err)) {
                return false;
            }
            mapped_weight_domains_.emplace_back(s, dom_id);
        }
    }

    if (!state_arena_.alloc((size_t) total_state_bytes, /*pin_va=*/false, /*align_2mb=*/true, err)) {
        return false;
    }
    zero_recurrent_state_host(state_arena_.base, state_layout_);
    for (uint32_t r = 0; r < n_npu; ++r) {
        if (!state_arena_.map_to_domain(drv_.rank(r).domain_id(), drv_.rank(r).handle(), err)) {
            return false;
        }
    }

    const uint32_t max_tr_evts   = (drv_.rank(0).prof_mode() == Q35_PROF_TRACE) ? drv_.rank(0).max_trace_events() : 0u;
    uint64_t       total_io      = 0u;
    uint64_t       total_scratch = 0u;
    fill_io_layout(n_seq_max_, seq_kv_cap_, max_ubatch_, max_tr_evts, io_layout_, total_io, total_scratch);

    if (!scratch_arena_.alloc((size_t) total_scratch, /*pin_va=*/false, /*align_2mb=*/true, err)) {
        return false;
    }
    for (uint32_t r = 0; r < n_npu; ++r) {
        if (!scratch_arena_.map_to_domain(drv_.rank(r).domain_id(), drv_.rank(r).handle(), err)) {
            return false;
        }
    }

    if (!io_arena_.alloc((size_t) total_io, /*pin_va=*/false, /*align_2mb=*/false, err)) {
        return false;
    }
    std::memset(io_arena_.base, 0, io_arena_.size);
    for (uint32_t r = 0; r < n_npu; ++r) {
        if (!io_arena_.map_to_domain(drv_.rank(r).domain_id(), drv_.rank(r).handle(), err)) {
            return false;
        }
    }

    if (!comm_arena_.alloc(Q35_COMM_ARENA_BYTES, /*pin_va=*/false, /*align_2mb=*/false, err)) {
        return false;
    }
    std::memset(comm_arena_.base, 0, comm_arena_.size);
    for (uint32_t r = 0; r < n_npu; ++r) {
        if (!comm_arena_.map_to_domain(drv_.rank(r).domain_id(), drv_.rank(r).handle(), err)) {
            return false;
        }
    }

    q35_session_cfg cfgs[Q35_MAX_NPU] = {};
    const uint32_t stage_prof_stride = (uint32_t) q35_align_up64((uint64_t) Q35_MAX_STAGES_PER_STEP * sizeof(q35_stage_prof), 128u);
    for (uint32_t r = 0; r < n_npu; ++r) {
        q35_session_cfg & cfg = cfgs[r];
        cfg.flags          = drv_.rank(r).step_flags();
        cfg.n_weight_slabs = model_->weights.n_slabs;
        cfg.weights_is_ext = model_->weights.slabs[0].extended ? 1u : 0u;
        for (uint32_t s = 0; s < Q35_MAX_WEIGHT_SLABS; ++s) {
            cfg.weights_fd[s] = -1;
        }
        for (uint32_t s = 0; s < model_->weights.n_slabs; ++s) {
            cfg.weights_fd[s]   = model_->weights.slabs[s].fd;
            cfg.weights_size[s] = model_->weights.slabs[s].size;
        }
        cfg.state_fd          = state_arena_.fd;
        cfg.state_is_ext      = state_arena_.extended ? 1u : 0u;
        cfg.state_size        = state_arena_.size;
        cfg.scratch_fd        = scratch_arena_.fd;
        cfg.scratch_is_ext    = scratch_arena_.extended ? 1u : 0u;
        cfg.scratch_size      = scratch_arena_.size;
        cfg.io_fd             = io_arena_.fd;
        cfg.io_is_ext         = io_arena_.extended ? 1u : 0u;
        cfg.io_size           = io_arena_.size;
        cfg.n_npu             = n_npu;
        cfg.rank              = r;
        cfg.comm_fd           = comm_arena_.fd;
        cfg.comm_is_ext       = comm_arena_.extended ? 1u : 0u;
        cfg.comm_size         = comm_arena_.size;
        cfg.state_layout      = state_layout_;
        cfg.io                = io_layout_;
        cfg.io.stage_prof_off = io_layout_.stage_prof_off + r * stage_prof_stride;
    }

    if (!drv_.start(cfgs, err)) {
        return false;
    }

    seq_max_slot_.assign(n_seq_max_, 0u);
    seq_kv_pos_.assign(n_seq_max_, std::vector<int32_t>(seq_kv_cap_, -1));
    seq_kv_seq_.assign(n_seq_max_, true);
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

void distilled_context::init_step_req(q35_step_req & req, uint32_t opcode) const {
    req        = {};
    req.opcode = opcode;
}

bool distilled_context::submit_step_all(const q35_step_req & req, std::string & err) {
    q35_step_rsp rsps[Q35_MAX_NPU] = {};
    return drv_.submit_and_wait_all(req, io_arena_.base, rsps, err);
}

bool distilled_context::exec_npu_mem_op(
        uint32_t mem_op,
        int32_t  seq_src,
        int32_t  seq_dst,
        int32_t  p0,
        int32_t  p1) {
    q35_step_req req;
    init_step_req(req, Q35_CMD_MEM_OP);
    req.mem_op  = mem_op;
    req.seq_src = seq_src;
    req.seq_dst = seq_dst;
    req.p0      = p0;
    req.p1      = p1;

    std::string err;
    if (!submit_step_all(req, err)) {
        std::fprintf(stderr, "qwen35-hexagon: mem_op %u failed: %s\n", mem_op, err.c_str());
        return false;
    }
    return true;
}

int32_t distilled_context::decode_slice(
        const llama_distilled_batch_view * batch,
        int32_t                            tok_begin,
        int32_t                            tok_count,
        uint32_t                           seq_id,
        float *                            logits_dst,
        int32_t &                          out_written) {
    const uint32_t prev_max_slot = seq_max_slot_[seq_id];

    uint8_t * io           = io_arena_.base;
    auto *    io_tokens    = (int32_t *) (io + io_layout_.tokens_off);
    auto *    io_pos       = (int32_t *) (io + io_layout_.pos_off);
    auto *    io_pos_out   = (int32_t *) (io + io_layout_.pos_out_off);
    auto *    io_out_rows  = (int32_t *) (io + io_layout_.out_rows_off);
    auto *    io_out_slice = (int32_t *) (io + io_layout_.out_slice_off);
    auto *    io_kv_pos    = (int32_t *) (io + io_layout_.kv_pos_off);

    struct extra_seq_copy {
        int32_t src_seq;
        int32_t dst_seq;
        int32_t pos;
    };
    std::vector<extra_seq_copy> shared_copies;

    const std::vector<int32_t> saved_kv_pos  = seq_kv_pos_[seq_id];
    const uint32_t             saved_max     = seq_max_slot_[seq_id];
    const bool                 saved_kv_seq  = seq_kv_seq_[seq_id];
    const bool                 saved_recr    = seq_has_recr_[seq_id];
    auto rollback_kv = [&]() {
        seq_kv_pos_[seq_id]   = saved_kv_pos;
        seq_max_slot_[seq_id] = saved_max;
        seq_kv_seq_[seq_id]   = saved_kv_seq;
        seq_has_recr_[seq_id] = saved_recr;
    };

    int32_t kv_slot_base = -1;
    int32_t n_out        = 0;
    for (int32_t i = 0; i < tok_count; ++i) {
        const int32_t bi  = tok_begin + i;
        const int32_t tok = batch->tokens ? (int32_t) batch->tokens[bi] : -1;
        if (tok < 0 || (uint32_t) tok >= Q35_N_VOCAB) {
            rollback_kv();
            std::fprintf(stderr, "qwen35-hexagon: token id %d out of range\n", tok);
            return -1;
        }
        const int32_t p    = batch->pos ? (int32_t) batch->pos[bi] : 0;
        const int32_t slot = alloc_kv_slot(seq_id, p);
        if (slot < 0) {
            rollback_kv();
            std::fprintf(stderr, "qwen35-hexagon: KV cache full for seq %u (cap=%u)\n", seq_id, seq_kv_cap_);
            return 1;
        }
        if (i == 0) {
            kv_slot_base = slot;
        } else if (slot != kv_slot_base + i) {
            rollback_kv();
            std::fprintf(stderr, "qwen35-hexagon: non-contiguous KV slot %d (expected %d)\n", slot, kv_slot_base + i);
            return -1;
        }

        io_tokens[i]          = tok;
        io_pos[i]             = p;
        seq_has_recr_[seq_id] = true;

        const bool wants_out = batch->output ? (batch->output[bi] != 0) : (bi == batch->n_tokens - 1);
        if (wants_out) {
            io_pos_out[n_out]   = p;
            io_out_rows[n_out]  = (int32_t) ((uint32_t) i & (Q35_MAX_UBATCH - 1u));
            io_out_slice[n_out] = (int32_t) ((uint32_t) i / Q35_MAX_UBATCH);
            ++n_out;
        }

        const int32_t n_sid = (batch->n_seq_id && batch->seq_id && batch->seq_id[bi]) ? batch->n_seq_id[bi] : 1;
        for (int32_t k = 1; k < n_sid; ++k) {
            const int32_t sk = (int32_t) batch->seq_id[bi][k];
            if (sk >= 0 && (uint32_t) sk < n_seq_max_ && (uint32_t) sk != seq_id) {
                shared_copies.push_back({ (int32_t) seq_id, sk, p });
            }
        }
    }

    const uint32_t max_slot    = seq_max_slot_[seq_id];
    const uint32_t n_kv_padded = std::min<uint32_t>(
        seq_kv_cap_, (uint32_t) q35_align_up(std::max<size_t>(1u, max_slot), Q35_KQ_MASK_PAD));
    const uint32_t n_q_padded  = (uint32_t) q35_align_up((size_t) std::min<uint32_t>((uint32_t) tok_count, max_ubatch_), Q35_KQ_MASK_PAD);

    if (max_slot > 0u) {
        std::memcpy(io_kv_pos, seq_kv_pos_[seq_id].data(), (size_t) max_slot * sizeof(int32_t));
    }

    q35_step_req req;
    init_step_req(req, Q35_CMD_STEP);
    req.n_tokens      = (uint32_t) tok_count;
    req.seq_id        = seq_id;
    req.kv_slot_base  = (uint32_t) kv_slot_base;
    req.n_kv_padded   = n_kv_padded;
    req.n_q_padded    = n_q_padded;
    req.prev_max_slot = prev_max_slot;
    req.n_outputs     = (uint32_t) n_out;

    std::string err;
    if (!submit_step_all(req, err)) {
        rollback_kv();
        std::fprintf(stderr, "qwen35-hexagon: decode step failed: %s\n", err.c_str());
        return -1;
    }

    if (n_out > 0 && logits_dst) {
        const float * src_logits = (const float *) (io + io_layout_.logits_off);
        std::memcpy(logits_dst, src_logits, (size_t) n_out * Q35_N_VOCAB * sizeof(float));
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
            std::fprintf(stderr, "qwen35-hexagon: seq_id %d exceeds n_seq_max %u\n", s0, n_seq_max_);
            return -1;
        }

        int32_t       slice_len = 0;
        int32_t       slice_out = 0;
        const int32_t max_len   = std::min<int32_t>((int32_t) Q35_MAX_BATCH_TOKENS, batch->n_tokens - cursor);
        while (slice_len < max_len) {
            if (token_seq(cursor + slice_len) != s0) {
                break;
            }
            const int32_t bi        = cursor + slice_len;
            const bool    wants_out = batch->output ? (batch->output[bi] != 0) : (bi == batch->n_tokens - 1);
            if (wants_out && (uint32_t) slice_out >= Q35_MAX_LOGITS_PER_STEP) {
                break;
            }
            if (wants_out) {
                ++slice_out;
            }
            ++slice_len;
        }

        // T=2..4 runs sequentially on NPU; split on non-increasing pos so earlier tokens never see unwritten slots
        if (slice_len >= 2 && slice_len <= 4) {
            for (int32_t i = 1; i < slice_len; ++i) {
                const int32_t p_prev = batch->pos ? (int32_t) batch->pos[cursor + i - 1] : 0;
                const int32_t p_cur  = batch->pos ? (int32_t) batch->pos[cursor + i]     : 0;
                if (p_cur <= p_prev) {
                    slice_len = i;
                    slice_out = 0;
                    for (int32_t j = 0; j < slice_len; ++j) {
                        const int32_t bj = cursor + j;
                        if (batch->output ? (batch->output[bj] != 0) : (bj == batch->n_tokens - 1)) {
                            ++slice_out;
                        }
                    }
                    break;
                }
            }
        }

        float * dst = (logits_out && slice_out > 0)
            ? (logits_out + (size_t) out_offset * Q35_N_VOCAB)
            : nullptr;
        int32_t       written = 0;
        const int32_t rc      = decode_slice(batch, cursor, slice_len, (uint32_t) s0, dst, written);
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
    bool any_used = false;
    for (uint32_t s = 0; s < n_seq_max_; ++s) {
        if (seq_has_recr_[s] || seq_max_slot_[s] > 0u) {
            any_used = true;
        }
        seq_max_slot_[s] = 0u;
        std::fill(seq_kv_pos_[s].begin(), seq_kv_pos_[s].end(), -1);
        seq_kv_seq_[s]   = true;
        seq_has_recr_[s] = false;
    }
    if (any_used && state_arena_.base) {
        exec_npu_mem_op(Q35_MEM_CLEAR, -1, -1, 0, -1);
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
        seq_max_slot_[s] = 0u;
        std::fill(seq_kv_pos_[s].begin(), seq_kv_pos_[s].end(), -1);
        seq_kv_seq_[s]   = true;
        seq_has_recr_[s] = false;
        return exec_npu_mem_op(Q35_MEM_SEQ_RM, (int32_t) s, -1, 0, -1);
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

    if (p0 < 0) {
        p0 = 0;
    }
    const bool full_copy = (p0 == 0 && p1 < 0);
    if (full_copy) {
        seq_kv_pos_[udst]   = seq_kv_pos_[usrc];
        seq_max_slot_[udst] = seq_max_slot_[usrc];
        seq_kv_seq_[udst]   = seq_kv_seq_[usrc];
        seq_has_recr_[udst] = seq_has_recr_[usrc];
        exec_npu_mem_op(Q35_MEM_SEQ_CP, (int32_t) usrc, (int32_t) udst, 0, -1);
        return;
    }

    uint8_t * io          = io_arena_.base;
    auto *    io_max_slot = (uint32_t *) (io + io_layout_.seq_max_slot_off);
    auto *    io_kv_pos   = (int32_t *)  (io + io_layout_.seq_kv_pos_off);

    for (uint32_t i = 0; i < seq_max_slot_[usrc]; ++i) {
        const int32_t pos = seq_kv_pos_[usrc][i];
        if (pos >= p0 && (p1 < 0 || pos < p1)) {
            if (i >= seq_max_slot_[udst]) {
                seq_max_slot_[udst] = i + 1u;
            }
            seq_kv_pos_[udst][i] = pos;
        }
    }
    seq_kv_seq_[udst]   = false;
    seq_has_recr_[udst] = seq_has_recr_[udst] || seq_has_recr_[usrc];

    io_max_slot[usrc] = seq_max_slot_[usrc];
    std::memcpy(io_kv_pos + (size_t) usrc * seq_kv_cap_, seq_kv_pos_[usrc].data(), (size_t) seq_kv_cap_ * sizeof(int32_t));
    exec_npu_mem_op(Q35_MEM_SEQ_CP, (int32_t) usrc, (int32_t) udst, (int32_t) p0, (int32_t) p1);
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
    const uint32_t s = (uint32_t) seq_id;
    if (seq_kv_seq_[s]) {
        return seq_max_slot_[s] > 0u ? 0 : -1;
    }
    llama_pos mn = -1;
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
    const uint32_t s = (uint32_t) seq_id;
    if (seq_kv_seq_[s]) {
        return seq_max_slot_[s] > 0u ? (llama_pos) (seq_max_slot_[s] - 1u) : -1;
    }
    llama_pos mx = -1;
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
    const uint32_t s     = (uint32_t) seq_id;
    const uint32_t n_pos = std::min<uint32_t>(seq_max_slot_[s], seq_kv_cap_);
    return sizeof(seq_blob_hdr) +
           (size_t) n_pos * sizeof(int32_t) +
           (size_t) compact_state_payload_bytes(state_layout_, n_pos);
}

size_t distilled_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size) {
    const size_t need = state_seq_get_size(seq_id);
    if (need == 0 || !dst || size < need || !state_arena_.base) {
        return 0;
    }
    const uint32_t s     = (uint32_t) seq_id;
    const uint32_t n_pos = std::min<uint32_t>(seq_max_slot_[s], seq_kv_cap_);
    const auto &   L     = state_layout_;

#if defined(__linux__)
    sync_dmabuf_cpu(state_arena_.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
#endif

    seq_blob_hdr hdr = {};
    hdr.magic         = Q35_STATE_BLOB_MAGIC;
    hdr.n_pos         = n_pos;
    hdr.has_recr      = seq_has_recr_[s] ? 1u : 0u;
    hdr.kv_type       = L.kv_type;
    hdr.payload_bytes = compact_state_payload_bytes(L, n_pos);

    size_t cur = 0;
    auto put = [&](const void * src_p, size_t nb) {
        if (nb > 0u) {
            std::memcpy(dst + cur, src_p, nb);
            cur += nb;
        }
    };

    put(&hdr, sizeof(hdr));
    put(seq_kv_pos_[s].data(), (size_t) n_pos * sizeof(int32_t));

    const uint8_t * base = state_arena_.base;
    for (uint32_t g = 0; g < Q35_N_GDN_LAYERS; ++g) {
        put(base + L.conv_base_off + (size_t) g * L.conv_layer_bytes + (size_t) s * L.conv_seq_bytes, (size_t) L.conv_seq_bytes);
    }
    for (uint32_t g = 0; g < Q35_N_GDN_LAYERS; ++g) {
        put(base + L.ssm_base_off + (size_t) g * L.ssm_layer_bytes + (size_t) s * L.ssm_seq_bytes, (size_t) L.ssm_seq_bytes);
    }
    if (n_pos > 0u) {
        const size_t kv_row_b  = (size_t) n_pos * (size_t) L.kv_slot_bytes;
        const size_t kvd_row_b = (size_t) n_pos * (size_t) L.kvd_slot_bytes;
        for (uint32_t a = 0; a < Q35_N_ATTN_LAYERS; ++a) {
            const size_t kv_off = (size_t) a * L.kv_layer_bytes + (size_t) s * L.kv_seq_bytes;
            for (uint32_t h = 0; h < Q35_ATTN_N_HEAD_KV; ++h) {
                put(base + L.k_base_off + kv_off + (size_t) h * L.kv_head_bytes, kv_row_b);
            }
            for (uint32_t h = 0; h < Q35_ATTN_N_HEAD_KV; ++h) {
                put(base + L.v_base_off + kv_off + (size_t) h * L.kv_head_bytes, kv_row_b);
            }
            if (kvd_row_b > 0u) {
                const size_t kvd_off = (size_t) a * L.kvd_layer_bytes + (size_t) s * L.kvd_seq_bytes;
                for (uint32_t h = 0; h < Q35_ATTN_N_HEAD_KV; ++h) {
                    put(base + L.kd_base_off + kvd_off + (size_t) h * L.kvd_head_bytes, kvd_row_b);
                }
                for (uint32_t h = 0; h < Q35_ATTN_N_HEAD_KV; ++h) {
                    put(base + L.vd_base_off + kvd_off + (size_t) h * L.kvd_head_bytes, kvd_row_b);
                }
            }
        }
    }
#if defined(__linux__)
    sync_dmabuf_cpu(state_arena_.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
#endif
    return cur;
}

size_t distilled_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size) {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max_ || !src || size < sizeof(seq_blob_hdr) || !state_arena_.base) {
        return 0;
    }
    const auto & L = state_layout_;
    seq_blob_hdr hdr = {};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q35_STATE_BLOB_MAGIC ||
        hdr.n_pos > seq_kv_cap_ ||
        hdr.kv_type != L.kv_type ||
        hdr.payload_bytes != compact_state_payload_bytes(L, hdr.n_pos)) {
        return 0;
    }
    const size_t pos_bytes = (size_t) hdr.n_pos * sizeof(int32_t);
    const size_t need      = sizeof(seq_blob_hdr) + pos_bytes + (size_t) hdr.payload_bytes;
    if (size < need) {
        return 0;
    }

    const uint32_t s     = (uint32_t) seq_id;
    const uint32_t n_pos = hdr.n_pos;

    size_t cur = sizeof(seq_blob_hdr);
    auto get = [&](void * dst_p, size_t nb) {
        if (nb > 0u) {
            std::memcpy(dst_p, src + cur, nb);
            cur += nb;
        }
    };

    std::fill(seq_kv_pos_[s].begin(), seq_kv_pos_[s].end(), -1);
    get(seq_kv_pos_[s].data(), pos_bytes);
    recompute_seq_max_slot(s);
    seq_has_recr_[s] = hdr.has_recr != 0u;

#if defined(__linux__)
    sync_dmabuf_cpu(state_arena_.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
#endif
    uint8_t * base = state_arena_.base;
    for (uint32_t g = 0; g < Q35_N_GDN_LAYERS; ++g) {
        get(base + L.conv_base_off + (size_t) g * L.conv_layer_bytes + (size_t) s * L.conv_seq_bytes, (size_t) L.conv_seq_bytes);
    }
    for (uint32_t g = 0; g < Q35_N_GDN_LAYERS; ++g) {
        get(base + L.ssm_base_off + (size_t) g * L.ssm_layer_bytes + (size_t) s * L.ssm_seq_bytes, (size_t) L.ssm_seq_bytes);
    }
    if (n_pos > 0u) {
        const size_t kv_row_b  = (size_t) n_pos * (size_t) L.kv_slot_bytes;
        const size_t kvd_row_b = (size_t) n_pos * (size_t) L.kvd_slot_bytes;
        for (uint32_t a = 0; a < Q35_N_ATTN_LAYERS; ++a) {
            const size_t kv_off = (size_t) a * L.kv_layer_bytes + (size_t) s * L.kv_seq_bytes;
            for (uint32_t h = 0; h < Q35_ATTN_N_HEAD_KV; ++h) {
                get(base + L.k_base_off + kv_off + (size_t) h * L.kv_head_bytes, kv_row_b);
            }
            for (uint32_t h = 0; h < Q35_ATTN_N_HEAD_KV; ++h) {
                get(base + L.v_base_off + kv_off + (size_t) h * L.kv_head_bytes, kv_row_b);
            }
            if (kvd_row_b > 0u) {
                const size_t kvd_off = (size_t) a * L.kvd_layer_bytes + (size_t) s * L.kvd_seq_bytes;
                for (uint32_t h = 0; h < Q35_ATTN_N_HEAD_KV; ++h) {
                    get(base + L.kd_base_off + kvd_off + (size_t) h * L.kvd_head_bytes, kvd_row_b);
                }
                for (uint32_t h = 0; h < Q35_ATTN_N_HEAD_KV; ++h) {
                    get(base + L.vd_base_off + kvd_off + (size_t) h * L.kvd_head_bytes, kvd_row_b);
                }
            }
        }
    }

#if defined(__linux__)
    sync_dmabuf_cpu(state_arena_.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
#endif
    return cur;
}

} // namespace q35_hex
