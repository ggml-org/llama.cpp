#ifndef HTP_CTX_H
#define HTP_CTX_H

#include "dma-proxy.h"
#include "dma-queue.h"
#include "hmx-queue.h"
#include "htp-ops.h"
#include "htp-thread.h"
#include "htp-trace.h"
#include "work-queue.h"
#include "hex-fastdiv.h"

#include <assert.h>
#include <dspqueue.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#define HTP_MAX_MMAPS 64

// Memory mapping
struct htp_mmap {
    uint64_t size;
    uint64_t base;
    uint32_t fd;
    uint32_t flags;
};

struct htp_mdev_group {
    uint16_t              idx;
    uint16_t              count;
    struct fastdiv_values count_div;
    uint8_t *             fence_base;
    uint32_t              fence_seq;
};

struct htp_context;

// Context while processing an Op
// TODO: fold this into the main context
struct htp_ops_context {
    struct htp_context * ctx;

    enum htp_op_code    op; // FIXME: rename to opcode
    int32_t             op_params[HTP_OP_MAX_PARAMS];
    int32_t             kernel_params[HTP_OP_MAX_KERN_PARAMS];

    const struct htp_tensor * src[HTP_OP_MAX_INPUTS];
    union {
        const struct htp_tensor * dst;
        const struct htp_tensor * dsts[HTP_OP_MAX_OUTPUTS];
    };

    uint32_t              flags;
    uint32_t              n_hvx;
    struct fastdiv_values n_hvx_div;
    int                   status;
    size_t                ddr_spad_used;

    // Must stay last: not cleared by htp_ops_context_reset(), ops init the caches they use
    union {
        dma_cache_dm dma_cache_dm[HTP_MAX_NHVX];
        dma_cache_fa dma_cache_fa[HTP_MAX_NHVX];
    } __attribute__((aligned(128)));
};

// Main context for htp DSP backend
struct htp_context {
    dspqueue_t             dsp_queue;

    struct htp_mmap        shm;
    struct htp_mmap        mmap[HTP_MAX_MMAPS];
    dma_queue_t            dma[HTP_MAX_NTHREADS];
    struct htp_thread_trace trace[HTP_MAX_NTHREADS];
    htp_thread_t           main_th;
    work_queue_t           hvx_queue;
    hmx_queue_t            hmx_queue;
    dma_proxy_t            dma_proxy;

    uint32_t               n_threads;
    uint32_t               n_hvx;
    struct fastdiv_values  n_hvx_div;

    int                    thread_id;
    int                    thread_prio;

    bool                   hmx_enabled;
    bool                   etm;
    uint32_t               profiler;

    uint8_t *              vtcm_base;
    size_t                 vtcm_size;
    uint32_t               vtcm_rctx;
    atomic_bool            vtcm_valid;
    atomic_bool            vtcm_needs_release;

    uint64_t               max_vmem;

    // Persistent DDR scratchpad for MUL_MAT_ID mappings
    void *                 ddr_spad_base;
    size_t                 ddr_spad_size;

    struct htp_mdev_group  mdev;
    struct htp_ops_context octx;

    qurt_thread_t          main_thread;
    void *                 main_stack;
    atomic_bool            killed;
    size_t                 footprint;
};

static inline void htp_ops_context_reset(struct htp_ops_context * octx, struct htp_context * ctx) {
    memset(octx, 0, offsetof(struct htp_ops_context, dma_cache_dm));
    octx->ctx       = ctx;
    octx->n_hvx     = ctx->n_hvx;
    octx->n_hvx_div = ctx->n_hvx_div;
}

static inline void * htp_ddr_spad_alloc(struct htp_ops_context * octx, size_t size) {
    const size_t aligned = (size + 127u) & ~(size_t) 127u;
    if (!octx->ctx->ddr_spad_base || aligned > octx->ctx->ddr_spad_size - octx->ddr_spad_used) {
        return NULL;
    }
    void * ptr = (uint8_t *) octx->ctx->ddr_spad_base + octx->ddr_spad_used;
    octx->ddr_spad_used += aligned;
    return ptr;
}

static inline void htp_ddr_spad_restore(struct htp_ops_context * octx, size_t mark) {
    octx->ddr_spad_used = mark;
}

static inline bool htp_ops_context_set_n_hvx_div(
        struct htp_ops_context * octx,
        uint32_t n_hvx,
        struct fastdiv_values n_hvx_div) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) {
        return false;
    }

    octx->n_hvx     = n_hvx;
    octx->n_hvx_div = n_hvx_div;

    return true;
}

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n_hvx) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) {
        return false;
    }
    if (n_hvx == octx->n_hvx) {
        return true;
    }

    const struct fastdiv_values n_hvx_div = n_hvx == octx->ctx->n_hvx
        ? octx->ctx->n_hvx_div
        : init_fastdiv_values(n_hvx);
    return htp_ops_context_set_n_hvx_div(octx, n_hvx, n_hvx_div);
}

static inline void htp_ops_context_set_status(struct htp_ops_context * octx, int status) {
    if (status > HTP_STATUS_OK && octx->status == HTP_STATUS_OK) {
        octx->status = status;
    }
}

int op_matmul(struct htp_ops_context * octx);
int op_matmul_id(struct htp_ops_context * octx);
int op_matmul_nx(struct htp_ops_context * octx);
int op_matmul_id_nx(struct htp_ops_context * octx);
int op_binary(struct htp_ops_context * octx);
int op_unary(struct htp_ops_context * octx);
int op_sum(struct htp_ops_context * octx);
int op_sum_rows(struct htp_ops_context * octx);
int op_argmax(struct htp_ops_context * octx);
int op_glu(struct htp_ops_context * octx);
int op_softmax(struct htp_ops_context * octx);
int op_add_id(struct htp_ops_context * octx);
int op_rope(struct htp_ops_context * octx);
int op_flash_attn_ext(struct htp_ops_context * octx);
int op_set_rows(struct htp_ops_context * octx);
int op_get_rows(struct htp_ops_context * octx);
int op_cpy(struct htp_ops_context * octx);
int op_repeat(struct htp_ops_context * octx);
int op_argsort(struct htp_ops_context * octx);
int op_top_k(struct htp_ops_context * octx);
int op_ssm_conv(struct htp_ops_context * octx);
int op_ssm_scan(struct htp_ops_context * octx);
int op_cumsum(struct htp_ops_context * octx);
int op_top_k_mask(struct htp_ops_context * octx);
int op_fill(struct htp_ops_context * octx);
int op_concat(struct htp_ops_context * octx);
int op_diag(struct htp_ops_context * octx);
int op_solve_tri(struct htp_ops_context * octx);
int op_gated_delta_net(struct htp_ops_context * octx);
int op_pad(struct htp_ops_context * octx);
int op_im2col(struct htp_ops_context * octx);
int op_im2col_3d(struct htp_ops_context * octx);
int op_conv_2d(struct htp_ops_context * octx);
int op_conv_2d_dw(struct htp_ops_context * octx);
int op_conv_transpose_1d(struct htp_ops_context * octx);
int op_pool_2d(struct htp_ops_context * octx);
int op_pool_1d(struct htp_ops_context * octx);
int op_allreduce(struct htp_ops_context * octx);
int op_roll(struct htp_ops_context * octx);
int op_timestep_embedding(struct htp_ops_context * octx);
int op_upscale(struct htp_ops_context * octx);
int op_lightning_indexer(struct htp_ops_context * octx);

#endif /* HTP_CTX_H */
