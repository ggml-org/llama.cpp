#pragma clang diagnostic ignored "-Wunused-function"

#include "htp-base.h"

#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <qurt.h>
#include <qurt_futex.h>
#include <qurt_hvx.h>
#include <qurt_thread.h>

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// DMA queue
// ---------------------------------------------------------------------------

static inline uint32_t pow2_ceil(uint32_t x) {
    if (x <= 1) {
        return 1;
    }
    int p = 2;
    x--;
    while (x >>= 1) {
        p <<= 1;
    }
    return p;
}

static inline uintptr_t align_up(uintptr_t addr, size_t align) {
    return (addr + align - 1) & ~(align - 1);
}

static inline size_t dma_ring_sizeof(size_t capacity) {
    capacity = pow2_ceil(capacity);

    size_t size_r      = sizeof(dma_ring);
    size_t offset_desc = align_up(size_r, HEX_L2_LINE_SIZE);
    size_t size_desc   = capacity * sizeof(dma_descriptor_2d);
    size_t offset_data = align_up(offset_desc + size_desc, HEX_L2_LINE_SIZE);
    size_t size_data   = capacity * sizeof(dma_data);

    return offset_data + size_data;
}

static inline dma_ring * dma_ring_init(void * ptr, size_t capacity, struct htp_thread_trace * trace) {
    capacity = pow2_ceil(capacity);

    size_t size_r      = sizeof(dma_ring);
    size_t offset_desc = align_up(size_r, HEX_L2_LINE_SIZE);
    size_t size_desc   = capacity * sizeof(dma_descriptor_2d);
    size_t offset_data = align_up(offset_desc + size_desc, HEX_L2_LINE_SIZE);

    dma_ring * r = (dma_ring *) ptr;
    r->trace     = trace;
    r->capacity  = capacity;
    r->idx_mask  = capacity - 1;
    r->push_idx  = 0;
    r->pop_idx   = 0;
    r->desc      = (dma_descriptor_2d *) ((uintptr_t) ptr + offset_desc);
    r->data      = (dma_data *) ((uintptr_t) ptr + offset_data);
    r->tail      = &r->desc[capacity - 1];

    return r;
}

size_t dma_queue_sizeof(size_t capacity) {
    size_t offset = align_up(sizeof(dma_queue), HEX_L2_LINE_SIZE);
    offset = align_up(offset + dma_ring_sizeof(capacity), HEX_L2_LINE_SIZE);
    for (uint32_t i = 1; i < DMA_NUM_RINGS; ++i) {
        offset = align_up(offset + dma_ring_sizeof(DMA_NEST_CAPACITY), HEX_L2_LINE_SIZE);
    }
    return offset;
}

size_t dma_queue_alignof(void) {
    return HEX_L2_LINE_SIZE;
}

dma_queue_t dma_queue_init(void * ptr, size_t capacity, struct htp_thread_trace * trace) {
    size_t total_size = dma_queue_sizeof(capacity);
    memset(ptr, 0, total_size);

    dma_queue * q = (dma_queue *) ptr;

    size_t offset = align_up(sizeof(dma_queue), HEX_L2_LINE_SIZE);
    q->ring[0] = dma_ring_init((void *) ((uintptr_t) ptr + offset), capacity, trace);
    offset = align_up(offset + dma_ring_sizeof(capacity), HEX_L2_LINE_SIZE);

    for (uint32_t i = 1; i < DMA_NUM_RINGS; ++i) {
        q->ring[i] = dma_ring_init((void *) ((uintptr_t) ptr + offset), DMA_NEST_CAPACITY, trace);
        offset = align_up(offset + dma_ring_sizeof(DMA_NEST_CAPACITY), HEX_L2_LINE_SIZE);
    }

    q->active = q->ring[0];
    q->level  = 0;

    FARF(HIGH, "dma-queue: capacity %u, unified memory size %zu\n", (unsigned) capacity, total_size);

    return q;
}

void dma_queue_free(dma_queue_t q) {
    (void) q;
}

bool dma_queue_push_fallback_2d(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    dma_ring * r0 = q->active;

    if (((r0->push_idx + 1) & r0->idx_mask) == r0->pop_idx) {
        return false;
    }

    dma_queue_save(q);
    dma_ring * r1 = q->active;

    size_t rem_rows    = nrows;
    dma_addr_t cur_dst = ddata.dst;
    dma_addr_t cur_src = ddata.src;

    while (rem_rows > 0) {
        const uint32_t cur_rows = MIN(rem_rows, DMA_MAX_NROWS);
        dma_data cur_data = dma_make_data(cur_dst, cur_src);
        if (!dma_ring_push_single_2d(r1, cur_data, dst_stride, src_stride, row_size, cur_rows)) {
            dma_ring_flush(r1);
            dma_ring_push_single_2d(r1, cur_data, dst_stride, src_stride, row_size, cur_rows);
        }
        cur_dst  += cur_rows * dst_stride;
        cur_src  += cur_rows * src_stride;
        rem_rows -= cur_rows;
    }

    dma_queue_restore(q);

    return dma_ring_push_single_1d(r0, ddata, /*size=*/ 0);
}

bool dma_queue_push_fallback_1d(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    dma_ring * r0 = q->active;

    if (((r0->push_idx + 1) & r0->idx_mask) == r0->pop_idx) {
        return false;
    }

    dma_queue_save(q);
    dma_ring * r1 = q->active;

    dma_addr_t row_dst = ddata.dst;
    dma_addr_t row_src = ddata.src;

    for (size_t i = 0; i < nrows; i++) {
        size_t     rem_bytes = row_size;
        dma_addr_t cur_dst   = row_dst;
        dma_addr_t cur_src   = row_src;

        while (rem_bytes > 0) {
            const uint32_t cur_bytes = MIN(rem_bytes, DMA_SAFE_CHUNK_SIZE);
            dma_data cur_data = dma_make_data(cur_dst, cur_src);
            if (!dma_ring_push_single_contig(r1, cur_data, cur_bytes)) {
                dma_ring_flush(r1);
                dma_ring_push_single_contig(r1, cur_data, cur_bytes);
            }
            cur_dst   += cur_bytes;
            cur_src   += cur_bytes;
            rem_bytes -= cur_bytes;
        }

        row_dst += dst_stride;
        row_src += src_stride;
    }

    dma_queue_restore(q);

    return dma_ring_push_single_1d(r0, ddata, /*size=*/ 0);
}

// ---------------------------------------------------------------------------
// HMX queue
// ---------------------------------------------------------------------------

#define QURT_LOWEST_PRIO (254)

static inline void hmx_lock(hmx_queue_t q) {
    if (!q->hmx_locked) {
        if (HAP_compute_res_hmx_lock(q->hap_rctx) == 0) {
            q->hmx_locked = true;
        } else {
            FARF(ERROR, "hmx-queue: HAP_compute_res_hmx_lock failed\n");
        }
    }
}

static inline void hmx_unlock(hmx_queue_t q) {
    if (q->hmx_locked) {
        HAP_compute_res_hmx_unlock(q->hap_rctx);
        q->hmx_locked = false;
    }
}

static inline void hmx_queue_process(hmx_queue_t q, bool * killed) {
    uint32_t ir = atomic_load_explicit(&q->idx_read, memory_order_relaxed);

    while (ir != atomic_load_explicit(&q->idx_write, memory_order_acquire)) {
        struct hmx_queue_desc * d = &q->desc[ir & q->idx_mask];

        FARF(HIGH, "hmx-queue-process: ir %u func %p data %p", ir, d->func, d->data);

        uintptr_t sig = (uintptr_t) d->func;
        switch (sig) {
            case HMX_QUEUE_KILL:
                hmx_unlock(q);
                *killed = true;
                break;
            case HMX_QUEUE_SUSPEND:
                hmx_unlock(q);
                break;
            case HMX_QUEUE_WAKEUP:
                hmx_lock(q);
                break;
            default:
                hmx_lock(q);
                htp_trace_event_start(q->th.trace, HTP_TRACE_EVT_HMX_COMP, ir);
                d->func(&q->th, d->data);
                htp_trace_event_stop(q->th.trace, HTP_TRACE_EVT_HMX_COMP, ir);
                break;
        }

        ir++;
        atomic_store_explicit(&q->idx_read, ir, memory_order_release);

        if (*killed) {
            break;
        }
    }
}

static void hmx_queue_thread(void * arg) {
    hmx_queue_t q = (hmx_queue_t) arg;

    FARF(HIGH, "hmx-queue-thread (tid %u): started", q->th.tid);

    bool killed = false;

    unsigned int poll_cnt  = HMX_QUEUE_POLL_COUNT;
    unsigned int prev_seqn = 0;
    while (!killed) {
        unsigned int seqn = atomic_load_explicit(&q->seqn, memory_order_acquire);
        if (seqn == prev_seqn) {
            // drop HVX context before spinning/sleeping
            if (poll_cnt == HMX_QUEUE_POLL_COUNT) {
                qurt_hvx_unlock();
            }
            if (--poll_cnt) {
                hex_pause();
                continue;
            }
            FARF(HIGH, "hmx-queue-thread: sleeping");
            qurt_futex_wait(&q->seqn, prev_seqn);
            poll_cnt = HMX_QUEUE_POLL_COUNT;
            continue;
        }
        prev_seqn = seqn;
        poll_cnt  = HMX_QUEUE_POLL_COUNT;

        FARF(HIGH, "hmx-queue-thread: new work");

        hmx_queue_process(q, &killed);
    }

    FARF(HIGH, "hmx-queue-thread (tid %u): stopped", q->th.tid);
}

size_t hmx_queue_sizeof(size_t capacity, uint32_t stack_size) {
    capacity = hex_ceil_pow2(capacity > 0 ? capacity : 1);
    size_t size_q     = hex_align_up(sizeof(struct hmx_queue_s), HEX_L2_LINE_SIZE);
    size_t size_desc  = hex_align_up(capacity * sizeof(struct hmx_queue_desc), HEX_L2_LINE_SIZE);
    size_t size_stack = stack_size;
    return size_q + size_desc + size_stack;
}

size_t hmx_queue_alignof(void) {
    return HEX_L2_LINE_SIZE;
}

hmx_queue_t hmx_queue_init(void * ptr, size_t capacity, uint32_t stack_size, uint32_t hap_rctx, unsigned int tid, dma_queue_t * dma, struct htp_thread_trace * trace) {
    capacity = hex_ceil_pow2(capacity > 0 ? capacity : 1);
    size_t size_q    = hex_align_up(sizeof(struct hmx_queue_s), HEX_L2_LINE_SIZE);
    size_t size_desc = hex_align_up(capacity * sizeof(struct hmx_queue_desc), HEX_L2_LINE_SIZE);

    uint8_t * block = (uint8_t *) ptr;

    hmx_queue_t q = (hmx_queue_t) block;
    block += size_q;
    memset(q, 0, sizeof(struct hmx_queue_s));

    q->capacity = capacity;
    q->idx_mask = capacity - 1;
    q->idx_pop  = 0;
    q->hap_rctx = hap_rctx;
    atomic_init(&q->idx_write, 0);
    atomic_init(&q->idx_read,  0);
    atomic_init(&q->seqn,      0);

    q->desc = (struct hmx_queue_desc *) block;
    block += size_desc;
    memset(q->desc, 0, capacity * sizeof(struct hmx_queue_desc));

    q->stack = block;
    memset(q->stack, 0, stack_size);

    htp_thread_init(&q->th, tid, dma, trace);

    // Match caller thread priority (same pattern as work-queue.c).
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) {
        prio = 1;
    }
    if (prio > QURT_LOWEST_PRIO) {
        prio = QURT_LOWEST_PRIO;
    }

    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, q->stack);
    qurt_thread_attr_set_stack_size(&attr, stack_size);
    qurt_thread_attr_set_priority(&attr, prio);
    qurt_thread_attr_set_name(&attr, "hmx-queue");

    int err = qurt_thread_create(&q->thread, &attr, hmx_queue_thread, q);
    if (err) {
        FARF(ERROR, "hmx-worker: thread create failed (%d)", err);
        return NULL;
    }

    FARF(HIGH, "hmx-queue: capacity %u\n", capacity);

    return q;
}

void hmx_queue_free(hmx_queue_t q) {
    if (!q) {
        return;
    }

    // Tell the worker to exit.
    hmx_queue_flush(q);
    hmx_queue_signal(q, HMX_QUEUE_KILL);
    hmx_queue_flush(q);

    int status;
    qurt_thread_join(q->thread, &status);
}

// ---------------------------------------------------------------------------
// SPMD worker pool
// ---------------------------------------------------------------------------

#define Q4_SPMD_LOWEST_PRIO 254

enum {
    Q4_SPMD_STATE_IDLE   = 0u,
    Q4_SPMD_STATE_ACTIVE = 1u,
    Q4_SPMD_STATE_KILLED = 2u,
};

typedef struct {
    q4_spmd_t * spmd;
    uint32_t    ith;
} q4_spmd_worker_arg;

// 2-cacheline asymmetric atomic barrier
struct q4_spmd_s {
    struct __attribute__((aligned(128))) {
        q4_spmd_fn_t fn;
        void *       arg;
        uint32_t     nth;
        atomic_uint  go_seq;
        atomic_uint  active;
    } ctrl;

    struct __attribute__((aligned(128))) {
        atomic_uint  done_count;
    } done;

    htp_thread_t       th[HTP_MAX_NTHREADS];
    q4_spmd_worker_arg wargs[HTP_MAX_NTHREADS];
    qurt_thread_t      thread[HTP_MAX_NTHREADS];
    void *             stack[HTP_MAX_NTHREADS];
    uint32_t           n_threads;
    uint32_t           n_workers;
};

static inline void q4_spmd_pause(void) {
    hex_pause();
}

static void q4_spmd_worker_main(void * arg) {
    const q4_spmd_worker_arg * w    = (const q4_spmd_worker_arg *) arg;
    q4_spmd_t *                spmd = w->spmd;
    const uint32_t             ith  = w->ith;
    const htp_thread_t *       th   = &spmd->th[ith];

    uint32_t local_seq = 0u;

    for (;;) {
        const uint32_t seq = atomic_load_explicit(&spmd->ctrl.go_seq, memory_order_acquire);
        if (seq == local_seq) {
            const uint32_t state = atomic_load_explicit(&spmd->ctrl.active, memory_order_acquire);
            if (state == Q4_SPMD_STATE_ACTIVE) {
                q4_spmd_pause();
                continue;
            }
            if (state >= Q4_SPMD_STATE_KILLED) {
                break;
            }
            qurt_hvx_unlock();
            qurt_futex_wait((void *) &spmd->ctrl.active, Q4_SPMD_STATE_IDLE);
            continue;
        }

        local_seq = seq;

        const q4_spmd_fn_t fn  = spmd->ctrl.fn;
        const uint32_t     nth = spmd->ctrl.nth;
        void *             job = spmd->ctrl.arg;

        if (ith < nth) {
            fn(th, nth, ith, job);
        }

        atomic_fetch_add_explicit(&spmd->done.done_count, 1u, memory_order_release);
    }

    qurt_hvx_unlock();
}

size_t q4_spmd_sizeof(uint32_t n_threads, uint32_t stack_size) {
    const uint32_t n_workers   = (n_threads > 1u) ? (n_threads - 1u) : 0u;
    const size_t   size_stacks = (size_t) stack_size * n_workers;
    const size_t   size_spmd   = hex_align_up(sizeof(struct q4_spmd_s), 128);
    return size_stacks + size_spmd;
}

size_t q4_spmd_alignof(void) {
    return 4096u;
}

q4_spmd_t * q4_spmd_init(
        void *                    ptr,
        uint32_t                  n_threads,
        uint32_t                  stack_size,
        dma_queue_t *             dma,
        struct htp_thread_trace * trace) {
    if (!ptr || n_threads == 0u || n_threads > HTP_MAX_NTHREADS) {
        return NULL;
    }

    const uint32_t n_workers = (n_threads > 1u) ? (n_threads - 1u) : 0u;
    uint8_t *      mem_blob  = (uint8_t *) ptr;
    q4_spmd_t *    spmd      = (q4_spmd_t *) (mem_blob + (size_t) stack_size * n_workers);
    memset(spmd, 0, sizeof(*spmd));

    spmd->n_threads = n_threads;
    spmd->n_workers = n_workers;

    atomic_init(&spmd->ctrl.go_seq, 0u);
    atomic_init(&spmd->ctrl.active, Q4_SPMD_STATE_IDLE);
    atomic_init(&spmd->done.done_count, 0u);

    for (uint32_t i = 0u; i < n_threads; ++i) {
        htp_thread_init(&spmd->th[i], i, dma, trace);
        spmd->wargs[i].spmd = spmd;
        spmd->wargs[i].ith  = i;
    }

    for (uint32_t i = 0u; i < n_workers; ++i) {
        spmd->stack[i]  = mem_blob;
        mem_blob       += stack_size;
        spmd->thread[i] = 0;
    }

    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) {
        prio = 1;
    }
    if (prio > Q4_SPMD_LOWEST_PRIO) {
        prio = Q4_SPMD_LOWEST_PRIO;
    }

    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);

    for (uint32_t i = 0u; i < n_workers; ++i) {
        qurt_thread_attr_set_stack_addr(&attr, spmd->stack[i]);
        qurt_thread_attr_set_stack_size(&attr, stack_size);

        char thread_name[32];
        snprintf(thread_name, sizeof(thread_name), "q4-spmd:%u", (unsigned) (i + 1u));
        qurt_thread_attr_set_name(&attr, thread_name);
        qurt_thread_attr_set_priority(&attr, prio);

        const int err = qurt_thread_create(&spmd->thread[i], &attr, q4_spmd_worker_main, (void *) &spmd->wargs[i + 1u]);
        if (err != 0) {
            FARF(ERROR, "q4-spmd: failed to launch worker %u (err=%d)", (unsigned) (i + 1u), err);
            q4_spmd_free(spmd);
            return NULL;
        }
    }

    return spmd;
}

void q4_spmd_free(q4_spmd_t * spmd) {
    if (!spmd) {
        return;
    }

    atomic_store_explicit(&spmd->ctrl.active, Q4_SPMD_STATE_KILLED, memory_order_release);
    qurt_futex_wake((void *) &spmd->ctrl.active, (int) spmd->n_workers);

    for (uint32_t i = 0u; i < spmd->n_workers; ++i) {
        if (spmd->thread[i]) {
            int status = 0;
            (void) qurt_thread_join(spmd->thread[i], &status);
            spmd->thread[i] = 0;
        }
    }
}

void q4_spmd_begin_step(q4_spmd_t * spmd) {
    if (!spmd) {
        return;
    }
    if (atomic_load_explicit(&spmd->ctrl.active, memory_order_relaxed) == Q4_SPMD_STATE_IDLE) {
        atomic_store_explicit(&spmd->ctrl.active, Q4_SPMD_STATE_ACTIVE, memory_order_release);
        qurt_futex_wake((void *) &spmd->ctrl.active, (int) spmd->n_workers);
    }
}

void q4_spmd_end_step(q4_spmd_t * spmd) {
    if (!spmd) {
        return;
    }
    atomic_store_explicit(&spmd->ctrl.active, Q4_SPMD_STATE_IDLE, memory_order_release);
}

void q4_spmd_dispatch(q4_spmd_t * spmd, q4_spmd_fn_t fn, void * arg, unsigned int nth) {
    if (nth == 0u) {
        return;
    }
    if (nth == 1u) {
        fn(&spmd->th[0], 1u, 0u, arg);
        return;
    }

    if (nth > spmd->n_threads) {
        FARF(ERROR, "q4-spmd: invalid nth %u > n_threads %u", (unsigned) nth, (unsigned) spmd->n_threads);
        return;
    }

    if (atomic_load_explicit(&spmd->ctrl.active, memory_order_relaxed) == Q4_SPMD_STATE_IDLE) {
        q4_spmd_begin_step(spmd);
    }

    const uint32_t n_workers = spmd->n_workers;
    atomic_store_explicit(&spmd->done.done_count, 0u, memory_order_relaxed);

    spmd->ctrl.fn  = fn;
    spmd->ctrl.arg = arg;
    spmd->ctrl.nth = nth;

    const uint32_t next_seq = atomic_load_explicit(&spmd->ctrl.go_seq, memory_order_relaxed) + 1u;
    atomic_store_explicit(&spmd->ctrl.go_seq, next_seq, memory_order_release);

    fn(&spmd->th[0], nth, 0u, arg);

    while (atomic_load_explicit(&spmd->done.done_count, memory_order_acquire) < n_workers) {
        q4_spmd_pause();
    }
}
