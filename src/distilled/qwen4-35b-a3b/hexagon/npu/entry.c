#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "qwen4-npu.h"
#include "qwen4_htp.h"
#include "htp-base.h"
#include "hvx-ops.h"

#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_dcvs.h>
#include <HAP_farf.h>
#include <HAP_mem.h>
#include <HAP_perf.h>
#include <HAP_power.h>
#include <dspqueue.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#include <qurt_thread.h>
#include <remote.h>

#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define Q4_MAX_MMAPS        48u
#define Q4_MAIN_STACK_SIZE  32768u
#define Q4_SPMD_STACK_SIZE  16384u
#define Q4_HMX_QUEUE_CAP    128u
#define Q4_HMX_QUEUE_STACK  16384u
#define Q4_POLL_COUNT       100u
#define Q4_POLL_SLEEP_US    100u

typedef struct {
    int32_t  fd;
    uint32_t is_ext;
    uint32_t writable;
    uint64_t size;
    uint64_t va;
} q4_mmap_entry;

typedef struct __attribute__((aligned(128))) {
    struct htp_context *  ctx;
    q4_weight_dir         dir_cache __attribute__((aligned(128)));
    uint64_t              weights_addrs[Q4_MAX_WEIGHT_SLABS];
    uint64_t              exp_slab_addrs[Q4_MAX_EXP_SLABS];
    uint32_t              exp_n_slabs;
    uint32_t              exp_units_per_slab;
    uint64_t              exp_ring_addrs[2];
    bool                  exp_resident;
    uint32_t              exp_layer_unit_base[Q4_MAX_EXP_LAYER];
    uint32_t              exp_layer_unit_step[Q4_MAX_EXP_LAYER];
    uint64_t              state_addr;
    uint64_t              scratch_addr;
    uint8_t *             io_base;
    q4_state_layout       state_layout;
    q4_io_layout          io_layout;
    uint32_t              exp_slot_stride;
    bool                  use_fp16_hmx;
    const q4_attn_ops *   attn_ops;
    q4_exp_plan           exp_plans[Q4_MAX_LAYER];
    q4_exp_plan           mtp_exp_plan;
    bool                  use_callbacks;
    atomic_bool           ready;
    uint32_t              n_npu;
    uint32_t              rank;
    uint64_t              comm_addr;
    uint64_t              comm_slot_bytes;
    uint32_t              comm_seq;
    q4_moe_doorbell_state db_state;
    uint32_t              prof_mode;
    q4_stage_prof         stages[Q4_MAX_STAGES_PER_STEP] __attribute__((aligned(128)));
    q4_mmap_entry         mmaps[Q4_MAX_MMAPS];
} q4_htp_session;

typedef struct {
    q4_htp_session * sess;
} q4_htp_handle;

static uint64_t q4_map_buffer(int32_t fd, uint64_t size, bool is_ext, bool writable) {
    if (fd < 0 || size == 0u) {
        return 0u;
    }

    if (is_ext) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id = HAP_MEM_MAP;
        payload.mmap.len   = size;
        payload.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ | (writable ? HAP_PROT_WRITE : 0);
        payload.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
        payload.mmap.fd    = fd;

        if (HAP_mem_request(&payload) != 0) {
            FARF(ERROR, "qwen4-hexagon: extended mmap failed fd=%d size=%llu", (int) fd, (unsigned long long) size);
            return 0u;
        }
        return payload.mmap.dsp_va;
    }

    if (size > UINT32_MAX) {
        FARF(ERROR, "qwen4-hexagon: 32-bit mmap size overflow (%llu)", (unsigned long long) size);
        return 0u;
    }

    const int prot = HAP_PROT_READ | (writable ? HAP_PROT_WRITE : 0);
    for (int retry = 0; retry < 2; ++retry) {
        void * va = HAP_mmap2(NULL, (size_t) size, prot, 0, fd, 0);
        if (va != (void *) -1 && va != NULL) {
            return (uint64_t) (uintptr_t) va;
        }
    }
    FARF(ERROR, "qwen4-hexagon: HAP_mmap2 failed fd=%d size=%llu", (int) fd, (unsigned long long) size);
    return 0u;
}

static void q4_unmap_entry(q4_mmap_entry * m) {
    if (!m->size || m->fd < 0) {
        return;
    }
    if (m->is_ext) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id    = HAP_MEM_UNMAP;
        payload.munmap.dsp_va = m->va;
        payload.munmap.len    = m->size;
        HAP_mem_request(&payload);
    } else {
        HAP_munmap2((void *) (uintptr_t) m->va, (size_t) m->size);
    }
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

static uint64_t q4_resolve_fd(q4_htp_session * sess, int32_t fd, uint64_t size, bool is_ext, bool writable) {
    if (fd < 0 || size == 0u) {
        return 0u;
    }
    const uint32_t want_ext = is_ext ? 1u : 0u;
    const uint32_t want_wr  = writable ? 1u : 0u;
    for (uint32_t i = 0u; i < Q4_MAX_MMAPS; ++i) {
        if (sess->mmaps[i].fd == fd) {
            if (sess->mmaps[i].size >= size &&
                sess->mmaps[i].is_ext == want_ext &&
                (!want_wr || sess->mmaps[i].writable != 0u)) {
                return sess->mmaps[i].va;
            }
            q4_unmap_entry(&sess->mmaps[i]);
            break;
        }
    }
    for (uint32_t i = 0u; i < Q4_MAX_MMAPS; ++i) {
        if (sess->mmaps[i].fd < 0 || sess->mmaps[i].size == 0u) {
            const uint64_t va = q4_map_buffer(fd, size, is_ext, writable);
            if (va == 0u) {
                return 0u;
            }
            sess->mmaps[i].fd       = fd;
            sess->mmaps[i].is_ext   = want_ext;
            sess->mmaps[i].writable = want_wr;
            sess->mmaps[i].size     = size;
            sess->mmaps[i].va       = va;
            return va;
        }
    }
    return 0u;
}

static int q4_vtcm_release_cb(unsigned int rctx, void * state) {
    (void) rctx;
    struct htp_context * ctx = (struct htp_context *) state;
    if (ctx) {
        atomic_store(&ctx->vtcm_needs_release, true);
    }
    return 0;
}

static void q4_vtcm_acquire(struct htp_context * ctx) {
    if (!atomic_load(&ctx->vtcm_valid)) {
        const int err = HAP_compute_res_acquire_cached(ctx->vtcm_rctx, 10000000u);
        if (err != 0) {
            FARF(ERROR, "qwen4-hexagon: failed to acquire cached VTCM: 0x%08x", (unsigned) err);
            abort();
        }
        atomic_store(&ctx->vtcm_needs_release, false);
        atomic_store(&ctx->vtcm_valid, true);
        HAP_compute_res_update_priority(ctx->vtcm_rctx, ctx->thread_prio + 10);
    }
}

static void q4_vtcm_release(struct htp_context * ctx) {
    if (atomic_load(&ctx->vtcm_valid)) {
        atomic_store(&ctx->vtcm_valid, false);
        atomic_store(&ctx->vtcm_needs_release, false);
        HAP_compute_res_release_cached(ctx->vtcm_rctx);
    }
}

static inline bool q4_wt_slab_ok(const q4_wt_desc * w, uint32_t n_slabs) {
    return (w->size == 0u) || (w->slab_idx < n_slabs);
}

static bool q4_layer_slabs_ok(const q4_layer_weights * lw, uint32_t n_slabs) {
    bool ok = q4_wt_slab_ok(&lw->hc_attn_norm, n_slabs) &&
              q4_wt_slab_ok(&lw->hc_attn_down_inj, n_slabs) &&
              q4_wt_slab_ok(&lw->hc_attn_up, n_slabs) &&
              q4_wt_slab_ok(&lw->hc_ffn_norm, n_slabs) &&
              q4_wt_slab_ok(&lw->hc_ffn_down_inj, n_slabs) &&
              q4_wt_slab_ok(&lw->hc_ffn_up, n_slabs) &&
              q4_wt_slab_ok(&lw->ffn_gate_inp, n_slabs) &&
              q4_wt_slab_ok(&lw->ffn_gate_inp_shexp, n_slabs) &&
              q4_wt_slab_ok(&lw->ffn_gate_shexp, n_slabs) &&
              q4_wt_slab_ok(&lw->ffn_up_shexp, n_slabs) &&
              q4_wt_slab_ok(&lw->ffn_down_shexp, n_slabs);
    if (!ok) {
        return false;
    }
    if (lw->is_gdn) {
        ok = q4_wt_slab_ok(&lw->attn_qkv_gate, n_slabs) &&
             q4_wt_slab_ok(&lw->ssm_conv1d, n_slabs) &&
             q4_wt_slab_ok(&lw->ssm_dt_bias, n_slabs) &&
             q4_wt_slab_ok(&lw->ssm_a, n_slabs) &&
             q4_wt_slab_ok(&lw->ssm_beta_alpha, n_slabs) &&
             q4_wt_slab_ok(&lw->ssm_norm, n_slabs) &&
             q4_wt_slab_ok(&lw->ssm_out, n_slabs);
    } else {
        ok = q4_wt_slab_ok(&lw->attn_wq, n_slabs) &&
             q4_wt_slab_ok(&lw->attn_wk, n_slabs) &&
             q4_wt_slab_ok(&lw->attn_wv, n_slabs) &&
             q4_wt_slab_ok(&lw->attn_q_norm, n_slabs) &&
             q4_wt_slab_ok(&lw->attn_k_norm, n_slabs) &&
             q4_wt_slab_ok(&lw->attn_wo, n_slabs) &&
             q4_wt_slab_ok(&lw->idx_q_proj, n_slabs) &&
             q4_wt_slab_ok(&lw->idx_k_proj, n_slabs) &&
             q4_wt_slab_ok(&lw->idx_q_norm, n_slabs) &&
             q4_wt_slab_ok(&lw->idx_k_norm, n_slabs);
    }
    if (ok && lw->has_ple) {
        ok = q4_wt_slab_ok(&lw->ple_key, n_slabs) &&
             q4_wt_slab_ok(&lw->ple_value, n_slabs) &&
             q4_wt_slab_ok(&lw->ple_conv1d, n_slabs) &&
             q4_wt_slab_ok(&lw->ple_norm_key, n_slabs) &&
             q4_wt_slab_ok(&lw->ple_norm_query, n_slabs) &&
             q4_wt_slab_ok(&lw->ple_norm_conv, n_slabs);
    }
    return ok;
}

static bool q4_load_weight_dir(q4_htp_session * sess, uint32_t n_weight_slabs, uint64_t weights_addr) {
    struct htp_context * ctx = sess->ctx;
    const size_t dir_sz = hex_align_up(sizeof(q4_weight_dir), 128);
    dma_queue_push(ctx->dma[0], dma_make_data(ctx->vtcm_base, weights_addr), dir_sz, dir_sz, dir_sz, 1);
    dma_queue_flush(ctx->dma[0]);

    const HVX_Vector * vsrc = (const HVX_Vector *) ctx->vtcm_base;
    HVX_Vector *       vdst = (HVX_Vector *) &sess->dir_cache;
    for (size_t i = 0; i < sizeof(q4_weight_dir) / 128u; ++i) {
        vdst[i] = vsrc[i];
    }

    const q4_weight_dir * d = &sess->dir_cache;
    if (d->magic != Q4_WEIGHT_DIR_MAGIC || d->version != Q4_PROTOCOL_VERSION ||
        d->n_layer == 0u || d->n_layer > Q4_MAX_LAYER) {
        FARF(ERROR, "qwen4-hexagon: bad weight directory magic=0x%x ver=%u n_layer=%u",
             (unsigned) d->magic, (unsigned) d->version, (unsigned) d->n_layer);
        sess->dir_cache.magic = 0u;
        return false;
    }

    bool ok = q4_wt_slab_ok(&d->output_norm, n_weight_slabs) &&
              q4_wt_slab_ok(&d->output_hc_down, n_weight_slabs) &&
              q4_wt_slab_ok(&d->output_hc_up, n_weight_slabs) &&
              q4_wt_slab_ok(&d->lm_head, n_weight_slabs);
    for (uint32_t il = 0u; il < d->n_layer && ok; ++il) {
        ok = q4_layer_slabs_ok(&d->layers[il], n_weight_slabs);
    }
    if (ok && d->has_mtp && d->mtp.present) {
        ok = q4_wt_slab_ok(&d->mtp.exps_pinned, n_weight_slabs) &&
             q4_wt_slab_ok(&d->mtp.enorm, n_weight_slabs) &&
             q4_wt_slab_ok(&d->mtp.hnorm, n_weight_slabs) &&
             q4_wt_slab_ok(&d->mtp.eh_proj, n_weight_slabs) &&
             q4_wt_slab_ok(&d->mtp.hc_head_norm, n_weight_slabs) &&
             q4_wt_slab_ok(&d->mtp.hc_head_down, n_weight_slabs) &&
             q4_wt_slab_ok(&d->mtp.hc_head_up, n_weight_slabs) &&
             q4_layer_slabs_ok(&d->mtp.blk, n_weight_slabs);
    }
    if (!ok) {
        FARF(ERROR, "qwen4-hexagon: weight descriptor slab_idx out of bounds (n_slabs=%u)", (unsigned) n_weight_slabs);
        sess->dir_cache.magic = 0u;
        return false;
    }

    return true;
}

static void q4_process_one_req(q4_htp_session * sess, const q4_step_req * req) {
    struct htp_context * ctx        = sess->ctx;
    const uint64_t       t_start_us = HAP_perf_get_time_us();
    const uint64_t       c_start    = q4_hex_cycles();

    q4_step_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.seq_no       = req->seq_no;
    rsp.cycles_start = c_start;

    uint8_t * io_base = sess->io_base;

    memset(ctx->trace, 0, sizeof(ctx->trace));
#if DISTILLED_TRACE
    if (sess->rank == 0u && sess->prof_mode == Q4_PROF_TRACE && sess->io_layout.max_trace_events > 0u) {
        struct htp_trace_desc * ev_base = (struct htp_trace_desc *) (io_base + sess->io_layout.trace_evt_off);
        for (uint32_t t = 0u; t < ctx->n_threads && t < Q4_TRACE_MAX_THREADS; ++t) {
            ctx->trace[t].events     = ev_base + (size_t) t * sess->io_layout.max_trace_events;
            ctx->trace[t].max_events = sess->io_layout.max_trace_events;
        }
    }
#endif

    const bool needs_hmx = (req->opcode == Q4_CMD_STEP || req->opcode == Q4_CMD_MTP_DRAFT);

    if (req->opcode != Q4_CMD_STEP && req->opcode != Q4_CMD_MEM_OP && req->opcode != Q4_CMD_MTP_DRAFT) {
        rsp.status = Q4_STATUS_BAD_PARAM;
    } else {
        if (needs_hmx && ctx->hmx_queue) {
            hmx_queue_wakeup(ctx->hmx_queue);
        }

        q4_step_env env;
        memset(&env, 0, sizeof(env));
        env.ctx             = ctx;
        env.dir             = &sess->dir_cache;
        env.weights_addrs      = sess->weights_addrs;
        env.exp_slab_addrs      = sess->exp_slab_addrs;
        env.exp_n_slabs         = sess->exp_n_slabs;
        env.exp_units_per_slab  = sess->exp_units_per_slab;
        env.exp_ring_addrs      = sess->exp_ring_addrs;
        env.exp_resident        = sess->exp_resident;
        env.exp_layer_unit_base = sess->exp_layer_unit_base;
        env.exp_layer_unit_step = sess->exp_layer_unit_step;
        env.state_addr          = sess->state_addr;
        env.scratch_addr    = sess->scratch_addr;
        env.io_base         = io_base;
        env.state_layout    = &sess->state_layout;
        env.io              = &sess->io_layout;
        env.exp_slot_stride = sess->exp_slot_stride;
        env.use_fp16_hmx    = sess->use_fp16_hmx;
        env.attn_ops        = sess->attn_ops;
        env.exp_plans       = sess->exp_plans;
        env.mtp_exp_plan    = &sess->mtp_exp_plan;
        env.req             = req;
        env.db_state        = &sess->db_state;
        env.n_npu           = sess->n_npu;
        env.rank            = sess->rank;
        env.comm_addr       = sess->comm_addr;
        env.comm_slot_bytes = sess->comm_slot_bytes;
        env.comm_seq        = &sess->comm_seq;
        const bool allow_prof = (sess->rank == 0u) || (sess->prof_mode == Q4_PROF_BASIC) || (sess->prof_mode == Q4_PROF_PMU);
        env.prof_mode       = allow_prof ? sess->prof_mode : Q4_PROF_NONE;
        env.stages          = (env.prof_mode != Q4_PROF_NONE) ? sess->stages : NULL;
        env.n_stages        = 0u;

        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);

        if (req->opcode == Q4_CMD_STEP) {
            rsp.status = q4_execute_step(&env);
        } else if (req->opcode == Q4_CMD_MEM_OP) {
            rsp.status = q4_execute_mem_op(&env);
        } else {
            rsp.status    = q4_execute_mtp_draft(&env);
            rsp.n_drafted = env.n_drafted;
        }

        if (env.prof_mode != Q4_PROF_NONE && env.n_stages > 0u) {
            const size_t       prof_sz = hex_align_up((size_t) env.n_stages * sizeof(q4_stage_prof), 128);
            const HVX_Vector * vsrc    = (const HVX_Vector *) sess->stages;
            HVX_Vector *       vdst    = (HVX_Vector *) ctx->vtcm_base;
            for (size_t i = 0u; i < prof_sz / 128u; ++i) {
                vdst[i] = vsrc[i];
            }
            dma_sync_write(ctx->dma[0], (dma_addr_t) (uintptr_t) (io_base + sess->io_layout.stage_prof_off),
                           ctx->vtcm_base, (size_t) env.n_stages * sizeof(q4_stage_prof));
        }
        rsp.n_stages = env.n_stages;

        if (needs_hmx && ctx->hmx_queue) {
            hmx_queue_suspend(ctx->hmx_queue);
            hmx_queue_flush(ctx->hmx_queue);
        }

        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    }

    rsp.cycles_stop = q4_hex_cycles();
    rsp.usecs       = HAP_perf_get_time_us() - t_start_us;

#if DISTILLED_TRACE
    if (sess->rank == 0u && sess->prof_mode == Q4_PROF_TRACE) {
        for (uint32_t t = 0u; t < ctx->n_threads && t < Q4_TRACE_MAX_THREADS; ++t) {
            rsp.n_traces[t] = ctx->trace[t].count;
        }
    }
#endif

    const int err = dspqueue_write(ctx->dsp_queue, 0, 0, NULL, sizeof(rsp), (const uint8_t *) &rsp, DSPQUEUE_TIMEOUT_NONE);
    if (err != 0) {
        FARF(ERROR, "qwen4-hexagon: dspqueue_write failed: 0x%08x", (unsigned) err);
    }
}

static void q4_drain_queue(q4_htp_session * sess) {
    struct htp_context * ctx = sess->ctx;
    uint32_t poll_count = Q4_POLL_COUNT;

    q4_vtcm_acquire(ctx);

    while (!atomic_load(&ctx->vtcm_needs_release) && !atomic_load(&ctx->killed)) {
        q4_step_req req;
        uint32_t    r_size  = sizeof(req);
        uint32_t    n_dbufs = 0u;
        uint32_t    flags   = 0u;

        const int err = dspqueue_read_noblock(ctx->dsp_queue, &flags, 0u, &n_dbufs, NULL, r_size, &r_size, (uint8_t *) &req);
        if (err == AEE_EWOULDBLOCK) {
            if (--poll_count) {
                qurt_sleep(Q4_POLL_SLEEP_US);
                continue;
            }
            break;
        }
        if (err != 0) {
            FARF(ERROR, "qwen4-hexagon: dspqueue_read_noblock failed: 0x%08x", (unsigned) err);
            break;
        }
        if (r_size < sizeof(req)) {
            FARF(ERROR, "qwen4-hexagon: invalid packet size=%u", (unsigned) r_size);
            continue;
        }

        poll_count = Q4_POLL_COUNT;
        q4_process_one_req(sess, &req);
    }

    q4_vtcm_release(ctx);
}

static void q4_pkt_callback(dspqueue_t queue, int error, void * context) {
    (void) queue;
    (void) error;
    q4_htp_handle * h = (q4_htp_handle *) context;
    if (h && h->sess && atomic_load_explicit(&h->sess->ready, memory_order_acquire) && h->sess->ctx) {
        q4_drain_queue(h->sess);
    }
}

static void q4_err_callback(dspqueue_t queue, int error, void * context) {
    (void) queue;
    (void) context;
    FARF(ERROR, "qwen4-hexagon: dspqueue error callback: 0x%08x", (unsigned) error);
}

static void q4_main_thread(void * context) {
    q4_htp_session *     sess = (q4_htp_session *) context;
    struct htp_context * ctx  = sess->ctx;

    while (!atomic_load(&ctx->killed)) {
        uint32_t flags = 0u;
        uint32_t n_buf = 0u;
        uint32_t m_len = 0u;

        const int err = dspqueue_peek(ctx->dsp_queue, &flags, &n_buf, &m_len, 50000u);
        if (err == 0) {
            q4_drain_queue(sess);
        } else if (err == AEE_EWOULDBLOCK || err == AEE_EEXPIRED) {
            continue;
        } else {
            FARF(ERROR, "qwen4-hexagon: dspqueue_peek failed: 0x%08x", (unsigned) err);
            break;
        }
    }
}

struct htp_power_profile {
    boolean  dcvs_enable;
    uint32_t bus_min_corner;
    uint32_t bus_max_corner;
    uint32_t bus_target_corner;
    uint32_t core_min_corner;
    uint32_t core_max_corner;
    uint32_t core_target_corner;
    boolean  sleep_disable;
    uint32_t hmx_min_corner;
    uint32_t hmx_max_corner;
    uint32_t hmx_target_corner;
    uint32_t hmx_perf_mode;
};

#define HTP_POWER_PROFILE_ENTRY(min_c, max_c, hmx_c) \
    { \
        .dcvs_enable        = TRUE, \
        .bus_min_corner     = (min_c), \
        .bus_max_corner     = (max_c), \
        .bus_target_corner  = (max_c), \
        .core_min_corner    = (min_c), \
        .core_max_corner    = (max_c), \
        .core_target_corner = (max_c), \
        .sleep_disable      = TRUE, \
        .hmx_min_corner     = (hmx_c), \
        .hmx_max_corner     = (hmx_c), \
        .hmx_target_corner  = (hmx_c), \
        .hmx_perf_mode      = HAP_CLK_PERF_HIGH, \
    }

static const struct htp_power_profile q4_power_profiles[HTP_POWER_MODE_COUNT] = {
    [HTP_POWER_MODE_LOW_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS2, HAP_DCVS_VCORNER_SVS2, HAP_DCVS_EXP_VCORNER_MIN_SVS),
    [HTP_POWER_MODE_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS, HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_EXP_VCORNER_SVS),
    [HTP_POWER_MODE_HIGH_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_VCORNER_NOM, HAP_DCVS_EXP_VCORNER_SVS_L2),
    [HTP_POWER_MODE_LOW_BALANCED] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_EXP_VCORNER_NOM),
    [HTP_POWER_MODE_BALANCED] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_EXP_VCORNER_NOM_L1),
    [HTP_POWER_MODE_HIGH_PERFORMANCE] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2),
    [HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2),
    [HTP_POWER_MODE_BURST] = {
        .dcvs_enable        = FALSE,
        .bus_min_corner     = HAP_DCVS_VCORNER_MAX,
        .bus_max_corner     = HAP_DCVS_VCORNER_MAX,
        .bus_target_corner  = HAP_DCVS_VCORNER_MAX,
        .core_min_corner    = HAP_DCVS_VCORNER_MAX,
        .core_max_corner    = HAP_DCVS_VCORNER_MAX,
        .core_target_corner = HAP_DCVS_VCORNER_MAX,
        .sleep_disable      = TRUE,
        .hmx_min_corner     = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_max_corner     = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_target_corner  = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_perf_mode      = HAP_CLK_PERF_HIGH,
    },
};

#undef HTP_POWER_PROFILE_ENTRY

static int q4_configure_power(void * pwr_ctx, uint32_t power_mode) {
    if (power_mode >= HTP_POWER_MODE_COUNT) {
        FARF(ERROR, "qwen4-hexagon: invalid power-mode %u, falling back to burst", (unsigned) power_mode);
        power_mode = HTP_POWER_MODE_BURST;
    }
    const struct htp_power_profile * pwr = &q4_power_profiles[power_mode];
    FARF(ALWAYS, "qwen4-hexagon: power-mode %u : dcvs-enable %d bus[%u,%u,%u] core[%u,%u,%u] sleep-disable %d hmx[%u,%u,%u]",
         (unsigned) power_mode, (int) pwr->dcvs_enable,
         (unsigned) pwr->bus_min_corner, (unsigned) pwr->bus_max_corner, (unsigned) pwr->bus_target_corner,
         (unsigned) pwr->core_min_corner, (unsigned) pwr->core_max_corner, (unsigned) pwr->core_target_corner,
         (int) pwr->sleep_disable,
         (unsigned) pwr->hmx_min_corner, (unsigned) pwr->hmx_max_corner, (unsigned) pwr->hmx_target_corner);

    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type    = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    int err = HAP_power_set(pwr_ctx, &req);
    if (err != 0) {
        return err;
    }

    memset(&req, 0, sizeof(req));
    req.type                              = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable           = TRUE;
    req.dcvs_v3.dcvs_enable               = pwr->dcvs_enable;
    req.dcvs_v3.set_bus_params            = TRUE;
    req.dcvs_v3.bus_params.min_corner     = pwr->bus_min_corner;
    req.dcvs_v3.bus_params.max_corner     = pwr->bus_max_corner;
    req.dcvs_v3.bus_params.target_corner  = pwr->bus_target_corner;
    req.dcvs_v3.set_core_params           = TRUE;
    req.dcvs_v3.core_params.min_corner    = pwr->core_min_corner;
    req.dcvs_v3.core_params.max_corner    = pwr->core_max_corner;
    req.dcvs_v3.core_params.target_corner = pwr->core_target_corner;
    req.dcvs_v3.set_sleep_disable         = TRUE;
    req.dcvs_v3.sleep_disable             = pwr->sleep_disable;
#if (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&req, 1);
    if (power_mode >= HTP_POWER_MODE_HIGH_PERFORMANCE) {
        HAP_set_ddr_perf_mode(&req, 1);
    }
#endif

    err = HAP_power_set(pwr_ctx, &req);
    if (err != 0) {
        return err;
    }

    memset(&req, 0, sizeof(req));
    req.type         = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    err = HAP_power_set(pwr_ctx, &req);
    if (err != 0) {
        return err;
    }

#if __HVX_ARCH__ >= 75
    memset(&req, 0, sizeof(req));
    req.type                 = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power     = TRUE;
    req.hmx_v2.power_up      = TRUE;
    req.hmx_v2.set_clock     = TRUE;
    req.hmx_v2.min_corner    = pwr->hmx_min_corner;
    req.hmx_v2.max_corner    = pwr->hmx_max_corner;
    req.hmx_v2.target_corner = pwr->hmx_target_corner;
    req.hmx_v2.perf_mode     = pwr->hmx_perf_mode;
    return HAP_power_set(pwr_ctx, &req);
#else
    memset(&req, 0, sizeof(req));
    req.type         = HAP_power_set_HMX;
    req.hmx.power_up = TRUE;
    return HAP_power_set(pwr_ctx, &req);
#endif
}

AEEResult qwen4_htp_open(const char * uri, remote_handle64 * handle) {
    (void) uri;
    if (!handle) {
        return AEE_EBADPARM;
    }
    q4_htp_handle * h = (q4_htp_handle *) calloc(1, sizeof(*h));
    if (!h) {
        return AEE_ENOMEMORY;
    }
    *handle = (remote_handle64) (uintptr_t) h;
    return AEE_SUCCESS;
}

AEEResult qwen4_htp_close(remote_handle64 handle) {
    q4_htp_handle * h = (q4_htp_handle *) (uintptr_t) handle;
    if (!h) {
        return AEE_EBADPARM;
    }
    if (h->sess) {
        qwen4_htp_stop(handle);
    }
    free(h);
    return AEE_SUCCESS;
}

AEEResult qwen4_htp_start(
        remote_handle64       handle,
        uint32                sess_id,
        uint64                dsp_queue_id,
        uint32                power_mode,
        const unsigned char * cfg_buf,
        int                   cfg_len) {
    (void) sess_id;

    q4_htp_handle * h = (q4_htp_handle *) (uintptr_t) handle;
    if (!h || !cfg_buf || cfg_len != (int) sizeof(q4_session_cfg)) {
        return AEE_EBADPARM;
    }
    if (h->sess) {
        return AEE_EITEMBUSY;
    }

    q4_session_cfg cfg;
    memcpy(&cfg, cfg_buf, sizeof(cfg));
    if (cfg.n_weight_slabs < 1u || cfg.n_weight_slabs > Q4_MAX_WEIGHT_SLABS ||
        cfg.exp_n_slabs > Q4_MAX_EXP_SLABS) {
        return AEE_EBADPARM;
    }
    const uint32_t n_npu = (cfg.n_npu == 0u) ? 1u : cfg.n_npu;
    if ((n_npu != 1u && n_npu != 2u && n_npu != 4u) || cfg.rank >= n_npu) {
        return AEE_EBADPARM;
    }

    q4_htp_session * sess = (q4_htp_session *) memalign(128, sizeof(q4_htp_session));
    if (!sess) {
        return AEE_ENOMEMORY;
    }
    memset(sess, 0, sizeof(*sess));
    for (uint32_t i = 0u; i < Q4_MAX_MMAPS; ++i) {
        sess->mmaps[i].fd = -1;
    }

    dspqueue_t dsp_queue = NULL;
    int err = dspqueue_import(dsp_queue_id, NULL, NULL, (void *) h, &dsp_queue);
    if (err == AEE_EBADPARM) {
        sess->use_callbacks = true;
        err = dspqueue_import(dsp_queue_id, q4_pkt_callback, q4_err_callback, (void *) h, &dsp_queue);
    }
    if (err != 0) {
        free(sess);
        return err;
    }

    const int      fastrpc_tid  = qurt_thread_get_id();
    const int      fastrpc_prio = qurt_thread_get_priority(fastrpc_tid);
    const int      main_prio    = (fastrpc_prio > 11) ? (fastrpc_prio - 10) : 1;
    const uint32_t n_hvx        = Q4_N_HVX;
    const uint32_t n_threads    = HTP_MAX_NTHREADS;

    size_t offset = sizeof(struct htp_context);

    size_t offset_main_stack = 0u;
    size_t size_main_stack   = 0u;
    if (!sess->use_callbacks) {
        offset_main_stack = hex_align_up(offset, 4096);
        size_main_stack   = Q4_MAIN_STACK_SIZE;
        offset            = offset_main_stack + size_main_stack;
    }

    const size_t offset_spmd = hex_align_up(offset, q4_spmd_alignof());
    const size_t size_spmd   = q4_spmd_sizeof(n_hvx, Q4_SPMD_STACK_SIZE);
    offset                   = offset_spmd + size_spmd;

    const size_t offset_dma = hex_align_up(offset, dma_queue_alignof());
    size_t       size_dma   = 0u;
    for (uint32_t i = 0u; i < n_threads; ++i) {
        size_dma  = hex_align_up(size_dma, dma_queue_alignof());
        size_dma += dma_queue_sizeof(256);
    }
    offset = offset_dma + size_dma;

    const size_t offset_hmx = hex_align_up(offset, hmx_queue_alignof());
    const size_t size_hmx   = hmx_queue_sizeof(Q4_HMX_QUEUE_CAP, Q4_HMX_QUEUE_STACK);
    offset                  = offset_hmx + size_hmx;

    const size_t footprint = hex_align_up(offset, 128);
    void *       block     = memalign(4096, footprint);
    if (!block) {
        dspqueue_close(dsp_queue);
        free(sess);
        return AEE_ENOMEMORY;
    }
    memset(block, 0, footprint);

    struct htp_context * ctx = (struct htp_context *) block;
    sess->ctx        = ctx;
    h->sess          = sess;
    ctx->thread_prio = main_prio;
    ctx->dsp_queue   = dsp_queue;
    ctx->n_threads   = n_threads;
    ctx->n_hvx       = n_hvx;
    for (uint32_t i = 1u; i <= HTP_MAX_NHVX; ++i) {
        ctx->n_hvx_divs[i] = init_fastdiv_values(i);
    }

    unsigned int req_vtcm = (unsigned int) Q4_VTCM_SIZE;
    {
        unsigned int            vtcm_avail = 0u;
        compute_res_vtcm_page_t total_layout;
        compute_res_vtcm_page_t avail_layout;
        HAP_compute_res_query_VTCM(0, &req_vtcm, &total_layout, &vtcm_avail, &avail_layout);
    }
    compute_res_attr_t res_attr;
    HAP_compute_res_attr_init(&res_attr);
    HAP_compute_res_attr_set_serialize(&res_attr, 0);
    HAP_compute_res_attr_set_cache_mode(&res_attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&res_attr, req_vtcm, req_vtcm, req_vtcm);
    HAP_compute_res_attr_set_release_callback(&res_attr, q4_vtcm_release_cb, (void *) ctx);
    HAP_compute_res_attr_set_hmx_param(&res_attr, 1);

    ctx->vtcm_rctx = HAP_compute_res_acquire(&res_attr, 1000000u);
    if (!ctx->vtcm_rctx) {
        qwen4_htp_stop(handle);
        return AEE_ENOMEMORY;
    }

    void * vtcm_ptr = NULL;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&res_attr, &vtcm_ptr, &req_vtcm) != 0) {
        qwen4_htp_stop(handle);
        return AEE_ENOMEMORY;
    }
    ctx->vtcm_base = (uint8_t *) vtcm_ptr;
    ctx->vtcm_size = htp_vtcm_usable_size(req_vtcm);
    atomic_store(&ctx->vtcm_valid, false);
    atomic_store(&ctx->vtcm_needs_release, false);

    HAP_setFARFRuntimeLoggingParams(0xffff, NULL, 0);

    err = q4_configure_power((void *) ctx, power_mode);
    if (err != 0) {
        qwen4_htp_stop(handle);
        return err;
    }

    uint8_t *    dma_ptr    = (uint8_t *) ((uintptr_t) block + offset_dma);
    const size_t size_dma_q = dma_queue_sizeof(256);
    for (uint32_t i = 0u; i < n_threads; ++i) {
        dma_ptr     = (uint8_t *) hex_align_up((uintptr_t) dma_ptr, dma_queue_alignof());
        ctx->dma[i] = dma_queue_init(dma_ptr, 256, &ctx->trace[i]);
        dma_ptr    += size_dma_q;
    }

    ctx->ddr_spad_size = HTP_DDR_SPAD_SIZE;
    ctx->ddr_spad_base = memalign(128, ctx->ddr_spad_size);
    if (!ctx->ddr_spad_base) {
        qwen4_htp_stop(handle);
        return AEE_ENOMEMORY;
    }

    void * spmd_ptr  = (void *) ((uintptr_t) block + offset_spmd);
    ctx->spmd        = q4_spmd_init(spmd_ptr, n_hvx, Q4_SPMD_STACK_SIZE, ctx->dma, ctx->trace);
    if (!ctx->spmd) {
        qwen4_htp_stop(handle);
        return AEE_ENOMEMORY;
    }

    void * hmx_ptr   = (void *) ((uintptr_t) block + offset_hmx);
    ctx->hmx_queue   = hmx_queue_init(hmx_ptr, Q4_HMX_QUEUE_CAP, Q4_HMX_QUEUE_STACK, ctx->vtcm_rctx, n_hvx, ctx->dma, ctx->trace);
    ctx->hmx_enabled = (ctx->hmx_queue != NULL);

    // Map all session arenas once before starting dspqueue
    for (uint32_t s = 0u; s < cfg.n_weight_slabs; ++s) {
        sess->weights_addrs[s] = q4_resolve_fd(sess, cfg.weights_fd[s], cfg.weights_size[s], cfg.weights_is_ext != 0u, false);
        if (sess->weights_addrs[s] == 0u) {
            qwen4_htp_stop(handle);
            return AEE_EFAILED;
        }
    }
    sess->exp_n_slabs        = cfg.exp_n_slabs;
    sess->exp_units_per_slab = cfg.exp_units_per_slab;
    for (uint32_t s = 0u; s < cfg.exp_n_slabs; ++s) {
        if (cfg.exp_slab_fd[s] < 0 || cfg.exp_slab_size[s] == 0u) {
            qwen4_htp_stop(handle);
            return AEE_EBADPARM;
        }
        sess->exp_slab_addrs[s] = q4_resolve_fd(
            sess, cfg.exp_slab_fd[s], cfg.exp_slab_size[s], cfg.exp_slab_is_ext[s] != 0u, false);
        if (sess->exp_slab_addrs[s] == 0u) {
            qwen4_htp_stop(handle);
            return AEE_EFAILED;
        }
    }
    for (uint32_t b = 0u; b < 2u; ++b) {
        if (cfg.exp_ring_slab[b] >= 0 && (uint32_t) cfg.exp_ring_slab[b] < cfg.exp_n_slabs) {
            sess->exp_ring_addrs[b] = sess->exp_slab_addrs[cfg.exp_ring_slab[b]] + cfg.exp_ring_off[b];
        } else {
            sess->exp_ring_addrs[b] = 0u;
        }
    }
    sess->state_addr = q4_resolve_fd(sess, cfg.state_fd, cfg.state_size, cfg.state_is_ext != 0u, true);
    if (sess->state_addr == 0u) {
        qwen4_htp_stop(handle);
        return AEE_EFAILED;
    }
    sess->scratch_addr = q4_resolve_fd(sess, cfg.scratch_fd, cfg.scratch_size, cfg.scratch_is_ext != 0u, true);
    if (sess->scratch_addr == 0u) {
        qwen4_htp_stop(handle);
        return AEE_EFAILED;
    }
    const uint64_t io_va = q4_resolve_fd(sess, cfg.io_fd, cfg.io_size, cfg.io_is_ext != 0u, true);
    if (io_va == 0u || io_va > UINT32_MAX) {
        qwen4_htp_stop(handle);
        return AEE_EFAILED;
    }
    sess->io_base         = (uint8_t *) (uintptr_t) io_va;
    sess->n_npu           = n_npu;
    sess->rank            = cfg.rank;
    sess->comm_slot_bytes = cfg.comm_slot_bytes;
    sess->comm_seq        = 0u;
    if (n_npu > 1u) {
        if (cfg.comm_fd < 0 || cfg.comm_size <= Q4_COMM_DATA_OFF || cfg.comm_slot_bytes == 0u) {
            qwen4_htp_stop(handle);
            return AEE_EBADPARM;
        }
        sess->comm_addr = q4_resolve_fd(sess, cfg.comm_fd, cfg.comm_size, cfg.comm_is_ext != 0u, true);
        if (sess->comm_addr == 0u || sess->comm_addr > UINT32_MAX) {
            qwen4_htp_stop(handle);
            return AEE_EFAILED;
        }
    }

    // Load & validate weight directory once (brief VTCM acquire/release)
    q4_vtcm_acquire(ctx);
    const bool dir_ok = q4_load_weight_dir(sess, cfg.n_weight_slabs, sess->weights_addrs[0]);
    q4_vtcm_release(ctx);
    if (!dir_ok) {
        qwen4_htp_stop(handle);
        return AEE_EBADPARM;
    }

    // Bind all session-invariant layouts and specialized handlers once
    q4_hmx_init_type_tables();
    sess->state_layout    = cfg.state_layout;
    sess->io_layout       = cfg.io;
    sess->exp_slot_stride = cfg.exp_slot_stride;
    sess->exp_resident    = (cfg.exp_resident != 0u);
    memcpy(sess->exp_layer_unit_base, cfg.exp_layer_unit_base, sizeof(sess->exp_layer_unit_base));
    memcpy(sess->exp_layer_unit_step, cfg.exp_layer_unit_step, sizeof(sess->exp_layer_unit_step));
    sess->use_fp16_hmx    = (cfg.flags & Q4_FLAG_FP16_HMX) != 0u;
    sess->attn_ops        = q4_attn_get_ops(sess->state_layout.kvd_slot_bytes > 0u);

    for (uint32_t il = 0u; il < sess->dir_cache.n_layer; ++il) {
        q4_resolve_exp_plan(&sess->dir_cache.layers[il].exp, &sess->exp_plans[il]);
    }
    if (sess->dir_cache.has_mtp && sess->dir_cache.mtp.present) {
        q4_resolve_exp_plan(&sess->dir_cache.mtp.exp, &sess->mtp_exp_plan);
    }

    atomic_store(&ctx->killed, false);
    atomic_store_explicit(&sess->ready, true, memory_order_release);

    if (!sess->use_callbacks) {
        ctx->main_stack = (void *) ((uintptr_t) block + offset_main_stack);

        qurt_thread_attr_t tattr;
        qurt_thread_attr_init(&tattr);
        qurt_thread_attr_set_stack_addr(&tattr, ctx->main_stack);
        qurt_thread_attr_set_stack_size(&tattr, size_main_stack);
        qurt_thread_attr_set_priority(&tattr, main_prio);
        qurt_thread_attr_set_name(&tattr, "q4-htp-main");

        if (qurt_thread_create(&ctx->main_thread, &tattr, q4_main_thread, sess) != 0) {
            qwen4_htp_stop(handle);
            return AEE_ENOMEMORY;
        }
    }

    return AEE_SUCCESS;
}

AEEResult qwen4_htp_stop(remote_handle64 handle) {
    q4_htp_handle * h = (q4_htp_handle *) (uintptr_t) handle;
    if (!h || !h->sess) {
        return AEE_EBADPARM;
    }
    q4_htp_session *     sess = h->sess;
    atomic_store_explicit(&sess->ready, false, memory_order_release);
    struct htp_context * ctx  = sess->ctx;

    if (ctx) {
        atomic_store(&ctx->killed, true);
        if (ctx->main_thread) {
            int status = 0;
            (void) qurt_thread_join(ctx->main_thread, &status);
            ctx->main_thread = 0;
        }

        if (ctx->dsp_queue) {
            dspqueue_close(ctx->dsp_queue);
            ctx->dsp_queue = NULL;
        }

        if (ctx->spmd) {
            q4_spmd_free(ctx->spmd);
            ctx->spmd = NULL;
        }

        if (ctx->hmx_queue) {
            hmx_queue_free(ctx->hmx_queue);
            ctx->hmx_queue = NULL;
        }
        ctx->hmx_enabled = false;

        for (uint32_t i = 0u; i < ctx->n_threads; ++i) {
            if (ctx->dma[i]) {
                dma_queue_free(ctx->dma[i]);
                ctx->dma[i] = NULL;
            }
        }

        if (ctx->vtcm_rctx) {
            q4_vtcm_release(ctx);
            HAP_compute_res_release(ctx->vtcm_rctx);
            ctx->vtcm_rctx = 0;
            ctx->vtcm_base = NULL;
        }

#if (__HEXAGON_ARCH__ >= 79)
        {
            HAP_power_request_t req;
            memset(&req, 0, sizeof(req));
            req.type                    = HAP_power_set_DCVS_v3;
            req.dcvs_v3.set_dcvs_enable = TRUE;
            req.dcvs_v3.dcvs_enable     = TRUE;
            HAP_set_ddr_perf_mode(&req, 0);
            HAP_power_set((void *) ctx, &req);
        }
#endif
        HAP_power_destroy((void *) ctx);

        if (ctx->ddr_spad_base) {
            free(ctx->ddr_spad_base);
            ctx->ddr_spad_base = NULL;
            ctx->ddr_spad_size = 0u;
        }

        free(ctx);
        sess->ctx = NULL;
    }

    for (uint32_t i = 0u; i < Q4_MAX_MMAPS; ++i) {
        q4_unmap_entry(&sess->mmaps[i]);
    }
    sess->dir_cache.magic = 0u;

    free(sess);
    h->sess = NULL;
    return AEE_SUCCESS;
}

AEEResult qwen4_htp_unmap_fd(remote_handle64 handle, int32 fd) {
    q4_htp_handle * h = (q4_htp_handle *) (uintptr_t) handle;
    if (!h || !h->sess) {
        return AEE_EBADPARM;
    }
    q4_htp_session * sess = h->sess;
    for (uint32_t i = 0u; i < Q4_MAX_MMAPS; ++i) {
        if (sess->mmaps[i].fd == fd) {
            q4_unmap_entry(&sess->mmaps[i]);
        }
    }
    return AEE_SUCCESS;
}

AEEResult qwen4_htp_set_profiler(remote_handle64 handle, uint32 mode, const qwen4_htp_pmu_conf * pmu) {
    q4_htp_handle * h = (q4_htp_handle *) (uintptr_t) handle;
    if (!h || !h->sess) {
        return AEE_EBADPARM;
    }
    q4_htp_session * sess = h->sess;

    if (mode == Q4_PROF_PMU && pmu) {
        uint32_t evtcfg  = 0u;
        uint32_t evtcfg1 = 0u;
        uint32_t cfg     = 0u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            evtcfg  |= ((pmu->events[i + 0u] & 0xFFu) << (i * 8u));
            evtcfg1 |= ((pmu->events[i + 4u] & 0xFFu) << (i * 8u));
        }
        for (uint32_t i = 0u; i < Q4_PMU_NCNT; ++i) {
            cfg |= (((pmu->events[i] >> 8) & 0x3u) << (i * 2u));
        }
        qurt_pmu_set(QURT_PMUCFG,     cfg);
        qurt_pmu_set(QURT_PMUEVTCFG,  evtcfg);
        qurt_pmu_set(QURT_PMUEVTCFG1, evtcfg1);
        qurt_pmu_enable(1);
    }

    sess->prof_mode = mode;
    return AEE_SUCCESS;
}
