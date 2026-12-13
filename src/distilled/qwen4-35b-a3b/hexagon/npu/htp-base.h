#ifndef HTP_BASE_H
#define HTP_BASE_H

#include "qwen4-35b-config.h"
#include "qwen4-trace.h"
#include <HAP_farf.h>
#include <assert.h>
#include <dspqueue.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <qurt.h>
#include <qurt_futex.h>
#include <qurt_memory.h>
#include <qurt_thread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- qwen35 config compatibility aliases ---

// Compatibility shim mapping Q35_* kernel macros to qwen4-35b-a3b config

#define Q35_N_HVX               Q4_N_HVX

#define Q35_ATTN_N_HEAD_KV      Q4_ATTN_N_HEAD_KV
#define Q35_ATTN_D_HEAD         Q4_ATTN_HEAD_DIM
#define Q35_ATTN_GQA_RATIO      Q4_ATTN_GQA_RATIO
#define Q35_ATTN_Q_DIM          Q4_ATTN_Q_DIM

#define Q35_GDN_N_HEAD_K        Q4_GDN_K_HEADS
#define Q35_GDN_N_HEAD_V        Q4_GDN_V_HEADS
#define Q35_GDN_D_HEAD          Q4_GDN_HEAD_DIM
#define Q35_GDN_D_INNER         Q4_GDN_D_INNER
#define Q35_GDN_SCALE           Q4_GDN_SCALE

#define HTP_TYPE_Q4_1           3
#define Q35_TILE_SIZE_Q4_1      640u

static inline uint32_t q35_type_get_tile_size(int type) {
    if (type == HTP_TYPE_Q4_1) {
        return Q35_TILE_SIZE_Q4_1;
    }
    return q4_type_get_tile_size(type);
}

static inline uint32_t q35_type_get_tile_padded_size(int type) {
    return (q35_type_get_tile_size(type) + 127u) & ~127u;
}

static inline uint32_t q35_type_get_row_size(int type, uint32_t ne00) {
    switch (type) {
        case HTP_TYPE_F32:    return ne00 * 4u;
        case HTP_TYPE_F16:
        case HTP_TYPE_BF16:   return ne00 * 2u;
        case HTP_TYPE_Q8_0:   return (ne00 / 32u) * 34u;
        case HTP_TYPE_Q4_0:
        case HTP_TYPE_IQ4_NL: return (ne00 / 32u) * 18u;
        case HTP_TYPE_Q4_1:   return (ne00 / 32u) * 20u;
        case HTP_TYPE_Q6_K:   return (ne00 / 256u) * 210u;
        case HTP_TYPE_I32:    return ne00 * 4u;
        case HTP_TYPE_I64:    return ne00 * 8u;
        default:              return 0u;
    }
}

// --- hex-common.h ---

#ifndef SIZE_MAX
#define SIZE_MAX ((size_t)-1)
#endif

#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

#ifndef HEX_L2_LINE_SIZE
#define HEX_L2_LINE_SIZE 128
#endif

static inline uint32_t hex_ceil_pow2(uint32_t x) {
    if (x <= 1) { return 1; }
    int p = 2;
    x--;
    while (x >>= 1) { p <<= 1; }
    return p;
}

static inline size_t hmx_ceil_div(size_t num, size_t den) {
    return (num + den - 1) / den;
}

static inline int32_t hex_is_aligned(const void * addr, uint32_t align) {
    return ((size_t) addr & (align - 1)) == 0;
}

static inline size_t hex_align_up(size_t v, size_t align) {
    return hmx_ceil_div(v, align) * align;
}

static inline size_t hex_align_down(size_t v, size_t align) {
    return (v / align) * align;
}

static inline uint32_t hex_round_up(uint32_t n, uint32_t m) {
    return m * ((n + m - 1) / m);
}

static inline size_t hex_smin(size_t a, size_t b) {
    return a < b ? a : b;
}

static inline size_t hex_smax(size_t a, size_t b) {
    return a > b ? a : b;
}

static inline void hex_swap_ptr(void ** p1, void ** p2) {
    void * t = *p1;
    *p1      = *p2;
    *p2      = t;
}

// --- hex-fastdiv.h ---

// See https://gmplib.org/~tege/divcnst-pldi94.pdf figure 4.1.
// Precompute mp (m' in the paper) and L such that division
// can be computed using a multiply (high 32b of 64b result)
// and a shift:
//
// n/d = (mulhi(n, mp) + n) >> L;
struct fastdiv_values {
    uint32_t mp;
    uint32_t l;
};

static inline struct fastdiv_values init_fastdiv_values(uint32_t d) {
    struct fastdiv_values result = { 0, 0 };
    // compute L = ceil(log2(d));
    while (result.l < 32 && ((uint32_t) 1 << result.l) < d) {
        ++(result.l);
    }

    result.mp = (uint32_t) (((uint64_t) 1 << 32) * (((uint64_t) 1 << result.l) - d) / d + 1);
    return result;
}

static inline uint32_t fastdiv(uint32_t n, const struct fastdiv_values * vals) {
    // Compute high 32 bits of n * mp
    const uint32_t hi = (uint32_t) (((uint64_t) n * vals->mp) >> 32);  // mulhi(n, mp)
    // add n, apply bit shift
    return (hi + n) >> vals->l;
}

// --- hex-utils.h ---

static inline uint64_t hex_get_cycles() {
    uint64_t cycles = 0;
    asm volatile(" %0 = c15:14\n" : "=r"(cycles));
    return cycles;
}

#ifndef HEX_NUM_PMU_COUNTERS
#define HEX_NUM_PMU_COUNTERS 8
#endif

static inline void hex_l2flush(void * addr, size_t size) {
    if (size == 0) return;
    const uint32_t s = ((uint32_t) addr) & ~(HEX_L2_LINE_SIZE - 1);
    const uint32_t e = (((uint32_t) addr) + size + HEX_L2_LINE_SIZE - 1) & ~(HEX_L2_LINE_SIZE - 1);
    for (uint32_t i = s; i < e; i += HEX_L2_LINE_SIZE) {
        Q6_dccleaninva_A((void *) i);
    }
}

static inline void hex_pause() {
    asm volatile(" pause(#255)\n");
}

// --- htp-vtcm.h ---

// Reserve one HVX vector at the end of physical VTCM so tail hvx_vmemu loads cannot fault past the page end
#define HTP_VTCM_GUARD_SIZE 128

static inline size_t htp_vtcm_usable_size(size_t raw_size) {
    return (raw_size - HTP_VTCM_GUARD_SIZE) & ~(size_t) 127;
}

#define VTCM_LAYOUT_ALLOC(off, field, sz) do { (L)->field = (off); (off) += (sz); } while (0)
#define VTCM_LAYOUT_ALLOC_OPTIONAL(off, field, sz, cond) do { if (cond) { VTCM_LAYOUT_ALLOC(off, field, sz); } else { (L)->field = 0; } } while (0)

#define VTCM_LAYOUT_PTR(type, base, offset) ((type *)((uint8_t *)(base) + (offset)))
#define VTCM_LAYOUT_PTR_OPTIONAL(type, base, offset, cond) ((cond) ? VTCM_LAYOUT_PTR(type, base, offset) : NULL)

// --- htp-trace.h ---

#define HTP_TRACE_EVT_START 0
#define HTP_TRACE_EVT_STOP  1

struct htp_thread_trace {
    uint32_t count;
    uint32_t max_events;
    struct htp_trace_desc * events;
};

static inline void htp_trace_event(struct htp_thread_trace * tr, uint16_t id, uint16_t info, uint32_t type) {
    if (!tr->max_events) {
        return;
    }
    uint32_t i = tr->count++;
    if (i < tr->max_events) {
        tr->events[i].id     = id;
        tr->events[i].info   = info | (type == HTP_TRACE_EVT_STOP ? 0x8000 : 0);
        tr->events[i].cycles = (uint32_t) hex_get_cycles();
    }
}

static inline void htp_trace_event_start(struct htp_thread_trace * tr, uint16_t id, uint16_t info) {
    htp_trace_event(tr, id, info, HTP_TRACE_EVT_START);
}

static inline void htp_trace_event_stop(struct htp_thread_trace * tr, uint16_t id, uint16_t info) {
    htp_trace_event(tr, id, info, HTP_TRACE_EVT_STOP);
}

// --- dma-queue.h ---

// Define the HW descriptor structs here since the ones in HexSDK are a bit out of date
typedef struct dma_descriptor_1d_s {
    void *   next;
    uint32_t size:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
} dma_descriptor_1d;

#if __HVX_ARCH__ < 75

typedef struct dma_descriptor_2d_s {
    void *   next;
    uint32_t reserved0:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
    uint32_t reserved1:24;
    uint32_t row_size:16;
    uint32_t nrows:16;
    uint32_t src_stride:16;
    uint32_t dst_stride:16;
    uint32_t src_offset:16;
    uint32_t dst_offset:16;
} dma_descriptor_2d;

#else

typedef struct dma_descriptor_2d_s {
    void *   next;
    uint32_t dst_stride:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
#if __HVX_ARCH__ > 79
    uint32_t src_upper:8;
    uint32_t dst_upper:8;
    uint32_t allocation:2;
    uint32_t reserved0:2;
    uint32_t transform:4;
#else
    uint32_t reserved0:24;
#endif
    uint32_t row_size:24;
    uint32_t nrows_lo:8;
    uint32_t nrows_hi:8;
    uint32_t src_stride:24;
    uint32_t offset:24;
    uint32_t reserved1:8;
} dma_descriptor_2d;

#endif

#if __HVX_ARCH__ > 79
typedef uint64_t dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif

typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data;

// Hardware descriptor field limits
#define DMA_MAX_NROWS          0xFFFFu        // 16-bit HW descriptor limit (65535)
#define DMA_MAX_SIZE_16B       0xFFFFu        // 16-bit HW descriptor limit for row_size (65535)
#define DMA_MAX_STRIDE_16B     0xFFFFu        // 16-bit HW descriptor limit for strides (65535)
#define DMA_MAX_SIZE_24B       0x00FFFFFFu    // 24-bit HW descriptor limit for row_size / 1D size (16MB - 1)
#define DMA_MAX_STRIDE_24B     0x00FFFFFFu    // 24-bit HW descriptor limit for strides (16MB - 1)
#define DMA_SAFE_CHUNK_SIZE    0x00F00000u    // ~15MB safe contiguous chunk size

#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_ROW_SIZE    DMA_MAX_SIZE_16B
#define DMA_MAX_2D_STRIDE      DMA_MAX_STRIDE_16B
#else
#define DMA_MAX_2D_ROW_SIZE    DMA_MAX_SIZE_24B
#define DMA_MAX_2D_STRIDE      DMA_MAX_STRIDE_24B
#endif

#define DMA_NUM_RINGS          4u             // total nestable rings per queue
#define DMA_NEST_CAPACITY      32u            // descriptors in nested/fallback rings

typedef struct dma_ring_s dma_ring;
struct dma_ring_s {
    dma_descriptor_2d * desc;      // descriptor pointers
    dma_descriptor_2d * tail;      // tail pointer
    dma_data          * data;      // dst/src data
    uint32_t            push_idx;
    uint32_t            pop_idx;
    uint32_t            capacity;
    uint32_t            idx_mask;
    struct htp_thread_trace * trace;
};

typedef struct dma_queue_s dma_queue;
typedef dma_queue * dma_queue_t;

struct dma_queue_s {
    dma_ring *          ring[DMA_NUM_RINGS]; // Ring stack (0 = primary, 1..3 = nested/fallback)
    dma_ring *          active;              // Currently active ring (ring[level])
    uint32_t            level;               // Current nesting level (0 .. DMA_NUM_RINGS - 1)
};

size_t      dma_queue_sizeof(size_t capacity);
size_t      dma_queue_alignof(void);
dma_queue_t dma_queue_init(void * ptr, size_t capacity, struct htp_thread_trace * trace);
void        dma_queue_free(dma_queue_t q);

bool        dma_queue_push_fallback_2d(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows);
bool        dma_queue_push_fallback_1d(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows);

// TODO: technically we don't need these and could use Q6_dmstart/wait/etc instead
// but those do not seem to always compiler properly.

static inline void dmlink(void * cur, void * next) {
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));
}

static inline unsigned int dmpoll(void) {
    unsigned int ret = 0;
    asm volatile(" %0 = dmpoll" : "=r"(ret) : : "memory");
    return ret;
}

static inline dma_data dma_make_data_impl(dma_addr_t dst, dma_addr_t src)
{
    dma_data d = { dst, src };
    return d;
}

#define dma_make_data(dst, src) dma_make_data_impl((dma_addr_t) (dst), (dma_addr_t) (src))

static inline bool dma_ring_push_single_1d(dma_ring * r, dma_data ddata, size_t size) {
#if __HVX_ARCH__ > 79
    assert(!((ddata.src | ddata.dst) >> 32) || size == 0);
#endif

    if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) {
        return false;
    }

    dma_descriptor_1d * desc = (dma_descriptor_1d *) &r->desc[r->push_idx];
    desc->src  = (uint32_t) ddata.src;
    desc->dst  = (uint32_t) ddata.dst;
    desc->size = size;

    r->data[r->push_idx] = ddata;

    htp_trace_event_start(r->trace, HTP_TRACE_EVT_DMA, r->push_idx);

    if (size) {
        desc->next       = NULL;
        desc->desc_size  = 0; // 1D mode
        desc->src_bypass = 1;
        desc->dst_bypass = 1;
        desc->src_comp   = 0;
        desc->dst_comp   = 0;
        desc->order      = 0;
        desc->done       = 0;

        dmlink(r->tail, desc);
        r->tail = (dma_descriptor_2d *) desc;
    } else {
        desc->desc_size = 0;
        desc->done      = 1;
    }

    r->push_idx = (r->push_idx + 1) & r->idx_mask;
    return true;
}

static inline bool dma_ring_push_single_2d(dma_ring * r, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
#if __HVX_ARCH__ > 79
    assert(!((ddata.src | ddata.dst) >> 40) || nrows == 0);
    const uint32_t src_hi = (uint32_t) (ddata.src >> 32);
    const uint32_t dst_hi = (uint32_t) (ddata.dst >> 32);
    const bool is_ext     = (src_hi | dst_hi) != 0;
#endif

    if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) {
        return false;
    }

    dma_descriptor_2d * desc = &r->desc[r->push_idx];

    desc->next           = NULL;
    desc->reserved1      = 0;
    desc->desc_size      = 1; // 2d mode
    desc->src_bypass     = 1;
    desc->dst_bypass     = 1;
    desc->src_comp       = 0;
    desc->dst_comp       = 0;
    desc->order          = 0;
    desc->done           = 0;
    desc->src_stride     = src_stride;
    desc->dst_stride     = dst_stride;
    desc->src            = (uint32_t) ddata.src;
    desc->dst            = (uint32_t) ddata.dst;
    desc->row_size       = row_size;

#if __HVX_ARCH__ < 75
    desc->reserved0      = 0;
    desc->desc_type      = 0; // 2d (16-bit) mode
    desc->nrows          = nrows;
    desc->src_offset     = 0;
    desc->dst_offset     = 0;
#else
#if __HVX_ARCH__ > 79
    desc->src_upper      = src_hi;
    desc->dst_upper      = dst_hi;
    desc->allocation     = 0;
    desc->reserved0      = 0;
    desc->transform      = 0;
    desc->desc_type      = is_ext ? 10 : 9; // 2d 40-bit or 24-bit mode
#else
    desc->reserved0      = 0;
    desc->desc_type      = 9; // 2d (24-bit) mode
#endif
    desc->nrows_lo       = (nrows & 0xff);
    desc->nrows_hi       = (nrows >> 8);
    desc->offset         = 0;
#endif

    r->data[r->push_idx] = ddata;

    htp_trace_event_start(r->trace, HTP_TRACE_EVT_DMA, r->push_idx);

    if (nrows) {
        dmlink(r->tail, desc);
        r->tail = desc;
    } else {
        desc->done = 1;
    }

    r->push_idx = (r->push_idx + 1) & r->idx_mask;
    return true;
}

#if __HVX_ARCH__ < 75
static inline bool dma_ring_push_single_contig(dma_ring * r, dma_data ddata, size_t size) {
    return dma_ring_push_single_1d(r, ddata, size);
}
#else
static inline bool dma_ring_push_single_contig(dma_ring * r, dma_data ddata, size_t size) {
    return dma_ring_push_single_2d(r, ddata, size, size, size, 1);
}
#endif

static inline dma_data dma_ring_pop(dma_ring * r) {
    dma_data ddata = { 0 };

    if (r->push_idx == r->pop_idx) {
        return ddata;
    }

    ddata = r->data[r->pop_idx];

    volatile dma_descriptor_2d * desc = &r->desc[r->pop_idx];

    // Wait for desc to complete
    if (!desc->done) {
        // FARF(ALWAYS, "dma-poll: idx %u dst %p src %p", r->pop_idx, ddata.dst, ddata.src);
        while (!desc->done) {
            dmpoll();
        }
    }

    htp_trace_event_stop(r->trace, HTP_TRACE_EVT_DMA, r->pop_idx);

    r->pop_idx = (r->pop_idx + 1) & r->idx_mask;
    return ddata;
}

static inline bool dma_ring_empty(dma_ring * r) {
    return r->push_idx == r->pop_idx;
}

static inline void dma_ring_flush(dma_ring * r) {
    while (!dma_ring_empty(r)) {
        dma_ring_pop(r);
    }
}

static inline void dma_queue_save(dma_queue * q) {
    assert(q->level + 1 < DMA_NUM_RINGS);
    dma_ring * cur  = q->active;
    dma_ring * next = q->ring[++q->level];
    next->tail      = cur->tail;
    q->active       = next;
}

static inline void dma_queue_restore(dma_queue * q) {
    assert(q->level > 0);
    dma_ring * cur = q->active;
    dma_ring_flush(cur);
    dma_ring * prev = q->ring[--q->level];
    prev->tail      = cur->tail;
    q->active       = prev;
}

static inline bool dma_queue_push_single_1d(dma_queue * q, dma_data ddata, size_t size) {
    return dma_ring_push_single_1d(q->active, ddata, size);
}

static inline dma_data dma_queue_pop(dma_queue * q) {
    return dma_ring_pop(q->active);
}

static inline void dma_queue_flush(dma_queue * q) {
    dma_ring_flush(q->active);
}

static inline bool dma_queue_push(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    if (__builtin_expect(nrows == 0 || row_size == 0, 0)) {
        return dma_ring_push_single_1d(q->active, ddata, 0);
    }

    // 1. Hot path: Contiguous or single-row (80-90% of calls)
    if (nrows == 1 || !((row_size ^ src_stride) | (row_size ^ dst_stride))) {
        const size_t total = row_size * nrows;
        if (__builtin_expect(total <= DMA_MAX_SIZE_24B, 1)) {
            return dma_ring_push_single_contig(q->active, ddata, total);
        }
        return dma_queue_push_fallback_1d(q, ddata, 0, 0, total, 1);
    }

    // 2. Hot path: Standard strided 2D (10-20% of calls)
    if (__builtin_expect(nrows <= DMA_MAX_NROWS &&
                         (row_size | src_stride | dst_stride) <= DMA_MAX_2D_ROW_SIZE, 1)) {
        return dma_ring_push_single_2d(q->active, ddata, dst_stride, src_stride, row_size, nrows);
    }

    // 3. Cold path: Descriptor chunking fallbacks (< 0.1%)
    if ((row_size | src_stride | dst_stride) <= DMA_MAX_2D_ROW_SIZE) {
        return dma_queue_push_fallback_2d(q, ddata, dst_stride, src_stride, row_size, nrows);
    }
    return dma_queue_push_fallback_1d(q, ddata, dst_stride, src_stride, row_size, nrows);
}

static inline void dma_sync_read(dma_queue * dma_q, void * dst, dma_addr_t src, size_t bytes) {
    const uint32_t b = (uint32_t) bytes;
    if (b > 0) {
        dma_queue_push(dma_q, dma_make_data(dst, src), b, b, b, 1);
        dma_queue_pop(dma_q);
    }
}

static inline void dma_sync_write(dma_queue * dma_q, dma_addr_t dst, const void * src, size_t bytes) {
    const uint32_t b = (uint32_t) bytes;
    if (b > 0) {
        dma_queue_push(dma_q, dma_make_data(dst, src), b, b, b, 1);
        dma_queue_pop(dma_q);
    }
}

#define DMA_CACHE_MAX_SIZE 128U

// Fully assoc LRU cache
typedef struct __attribute__((aligned(128))) {
    uint8_t *base;
    uint32_t line_size;
    uint32_t capacity;
    dma_addr_t src[DMA_CACHE_MAX_SIZE];
    uint16_t age[DMA_CACHE_MAX_SIZE];
} dma_cache_fa;

static inline void dma_cache_fa_init(dma_cache_fa *c, uint8_t *base, uint32_t line_size, uint32_t capacity)
{
    c->capacity  = (capacity > DMA_CACHE_MAX_SIZE) ? DMA_CACHE_MAX_SIZE : capacity;
    c->base      = base;
    c->line_size = line_size;

    for (unsigned i=0; i < c->capacity; i++) {
        c->src[i] = 0;
        c->age[i] = 0;
    }
}

static inline bool dma_cache_fa_push(dma_queue *q, dma_cache_fa *c, dma_addr_t src_addr, uint32_t dst_stride, uint32_t src_stride, uint32_t row_size, uint32_t nrows)
{
    uint32_t o_idx = 0;
    uint16_t o_age = 0;
    uint8_t *  dst = 0;

    for (unsigned i=0; i < c->capacity; i++) {
        if (c->src[i] == src_addr) {
            c->age[i] = 0;
            dst = c->base + (i * c->line_size); nrows = 0; // dummy dma
        } else {
            c->age[i]++;
            if (c->age[i] > o_age) { o_age = c->age[i]; o_idx = i; }
        }
    }
    if (!dst) {
        c->age[o_idx] = 0;
        c->src[o_idx] = src_addr;
        dst = c->base + o_idx * c->line_size; // normal nrows dma
        return dma_queue_push(q, dma_make_data(dst, src_addr), dst_stride, src_stride, row_size, nrows);
    }

    return dma_queue_push_single_1d(q, dma_make_data(dst, src_addr), 0);
}

// --- htp-thread.h ---

typedef struct {
    unsigned int              tid;
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;

static inline void htp_thread_init(htp_thread_t * th, unsigned int tid, dma_queue_t * dma, struct htp_thread_trace * trace) {
    th->tid   = tid;
    th->dma_q = dma   ? dma[tid]    : NULL;
    th->trace = trace ? &trace[tid] : NULL;
}

// --- qwen4-spmd.h ---

typedef void (*q4_spmd_fn_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * arg);

struct q4_spmd_s;
typedef struct q4_spmd_s q4_spmd_t;

size_t       q4_spmd_sizeof(uint32_t n_threads, uint32_t stack_size);
size_t       q4_spmd_alignof(void);
q4_spmd_t *  q4_spmd_init(void * ptr, uint32_t n_threads, uint32_t stack_size, dma_queue_t * dma, struct htp_thread_trace * trace);
void         q4_spmd_free(q4_spmd_t * spmd);

void q4_spmd_begin_step(q4_spmd_t * spmd);
void q4_spmd_end_step(q4_spmd_t * spmd);
void q4_spmd_dispatch(q4_spmd_t * spmd, q4_spmd_fn_t fn, void * arg, unsigned int nth);

// --- qwen35 spmd compatibility aliases ---

// Compatibility shim mapping q35_spmd_* symbols to q4_spmd_*

typedef q4_spmd_fn_t q35_spmd_fn_t;
typedef q4_spmd_t    q35_spmd_t;

#define q35_spmd_dispatch   q4_spmd_dispatch

// --- hmx-queue.h ---

#if __HVX_ARCH__ > 79
#define HMX_QUEUE_POLL_COUNT 2000
#else
#define HMX_QUEUE_POLL_COUNT 1
#endif

typedef void (*hmx_queue_func)(const htp_thread_t * th, void *);

// Dummy funcs used as signals (non-zero so NULL remains the empty sentinel)
enum hmx_queue_signal {
    HMX_QUEUE_WAKEUP  = 1,
    HMX_QUEUE_SUSPEND = 2,
    HMX_QUEUE_KILL    = 3,
};

struct hmx_queue_desc {
    hmx_queue_func func;
    void *         data;
};

struct hmx_queue_s {
    struct hmx_queue_desc * desc;
    atomic_uint             idx_write; // monotonic, updated by producer (push)
    uint32_t                idx_pop;   // monotonic, updated by producer (pop)
    uint32_t                idx_mask;
    uint32_t                capacity;
    atomic_uint             seqn;      // incremented for all pushes, used with futex

    atomic_uint             idx_read __attribute__((aligned(HEX_L2_LINE_SIZE))); // monotonic, updated by consumer
    bool                    hmx_locked;

    qurt_thread_t           thread;
    htp_thread_t            th;
    void *                  stack;
    uint32_t                hap_rctx;
};

typedef struct hmx_queue_s * hmx_queue_t;

size_t      hmx_queue_sizeof(size_t capacity, uint32_t stack_size);
size_t      hmx_queue_alignof(void);
hmx_queue_t hmx_queue_init(void * ptr, size_t capacity, uint32_t stack_size, uint32_t hap_rctx, unsigned int tid, dma_queue_t * dma, struct htp_thread_trace * trace);
void        hmx_queue_free(hmx_queue_t q);

static inline struct hmx_queue_desc hmx_queue_make_desc(hmx_queue_func func, void * data) {
    struct hmx_queue_desc d = { func, data };
    return d;
}

static inline bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    uint32_t iw = atomic_load_explicit(&q->idx_write, memory_order_relaxed);

    if ((iw - q->idx_pop) >= q->capacity) {
        FARF(HIGH, "hmx-queue-push: queue is full\n");
        return false;
    }

    FARF(HIGH, "hmx-queue-push: iw %u func %p data %p\n", iw, d.func, d.data);

    q->desc[iw & q->idx_mask] = d;
    atomic_store_explicit(&q->idx_write, iw + 1, memory_order_release);

    // wake up our thread
    unsigned int seqn = atomic_load_explicit(&q->seqn, memory_order_relaxed) + 1;
    atomic_store_explicit(&q->seqn, seqn, memory_order_release);
    qurt_futex_wake(&q->seqn, 1);

    return true;
}

static inline bool hmx_queue_signal(hmx_queue_t q, enum hmx_queue_signal sig) {
    return hmx_queue_push(q, hmx_queue_make_desc((hmx_queue_func) (uintptr_t) sig, NULL));
}

static inline struct hmx_queue_desc hmx_queue_pop_one(hmx_queue_t q) {
    uint32_t ip = q->idx_pop;
    uint32_t iw = atomic_load_explicit(&q->idx_write, memory_order_relaxed);

    struct hmx_queue_desc rd = { NULL, NULL };
    if (ip == iw) {
        return rd;
    }

    // Wait for consumer to finish slot ip
    while ((int32_t) (atomic_load_explicit(&q->idx_read, memory_order_relaxed) - ip) <= 0) {
        FARF(HIGH, "hmx-queue-pop: waiting for HMX queue : %u\n", ip);
        hex_pause();
    }
    atomic_thread_fence(memory_order_acquire);

    rd = q->desc[ip & q->idx_mask];
    q->idx_pop = ip + 1;

    FARF(HIGH, "hmx-queue-pop: ip %u func %p data %p\n", ip, rd.func, rd.data);
    return rd;
}

static inline struct hmx_queue_desc hmx_queue_pop(hmx_queue_t q) {
    while (1) {
        struct hmx_queue_desc d = hmx_queue_pop_one(q);

        uintptr_t sig = (uintptr_t) d.func;
        if (sig && sig <= HMX_QUEUE_KILL) {
            continue;
        }

        return d;
    }
}

static inline void hmx_queue_flush(hmx_queue_t q) {
    while (hmx_queue_pop_one(q).func != NULL) ;
}

static inline void hmx_queue_wakeup(hmx_queue_t q) {
    hmx_queue_signal(q, HMX_QUEUE_WAKEUP);
}

static inline void hmx_queue_suspend(hmx_queue_t q) {
    hmx_queue_signal(q, HMX_QUEUE_SUSPEND);
}

// --- htp-ctx.h ---

#define HTP_DDR_SPAD_SIZE (8 * 1024 * 1024)

struct htp_context {
    dspqueue_t              dsp_queue;

    dma_queue_t             dma[HTP_MAX_NTHREADS];
    struct htp_thread_trace trace[HTP_MAX_NTHREADS];
    q35_spmd_t *            spmd;
    hmx_queue_t             hmx_queue;

    uint32_t                n_threads;
    uint32_t                n_hvx;
    struct fastdiv_values   n_hvx_divs[HTP_MAX_NHVX + 1];

    int                     thread_prio;

    bool                    hmx_enabled;

    uint8_t *               vtcm_base;
    size_t                  vtcm_size;
    uint32_t                vtcm_rctx;
    atomic_bool             vtcm_valid;
    atomic_bool             vtcm_needs_release;

    uint8_t *               ddr_spad_base;
    size_t                  ddr_spad_size;

    dma_cache_fa            dma_cache_fa[HTP_MAX_NHVX] __attribute__((aligned(128)));

    qurt_thread_t           main_thread;
    void *                  main_stack;
    atomic_bool             killed;
};

static inline void q35_spmd_run(struct htp_context * ctx, q35_spmd_fn_t fn, void * arg, unsigned int nth) {
    q35_spmd_dispatch(ctx->spmd, fn, arg, nth);
}

#ifdef __cplusplus
}
#endif

#endif /* HTP_BASE_H */
