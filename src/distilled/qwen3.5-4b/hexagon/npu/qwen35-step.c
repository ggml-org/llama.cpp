#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "htp-base.h"
#include "hvx-ops.h"
#include "qwen35-npu.h"

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <hexagon_protos.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#define stage_begin q35_stage_begin
#define stage_end   q35_stage_end

static inline uint64_t wt_data_addr(const uint64_t * weights_addrs, const q35_wt_desc * d) {
    return weights_addrs[d->slab_idx] + d->off;
}

typedef struct {
    uint32_t tok;
    uint32_t idx;
} q35_tok_entry;

typedef struct {
    struct htp_context *   ctx;
    uint64_t               w_data;
    uint64_t               dst_addr;
    const q35_tok_entry *  ddr_order;
    uint8_t *              vtcm_work_base;
    q35_tiled_dequant_fn_t compute_tiled;
    uint32_t               w_bounds[Q35_N_WORKERS + 1u];
    uint32_t               n_k_tiles;
    uint32_t               tile_size;
    uint32_t               tile_stride;
    uint32_t               src_half_bytes;
    uint32_t               dst_half_bytes;
} q35_tok_embd_ctx;

__attribute__((noinline)) uint32_t q35_read_vtcm_i32(const uint8_t * vtcm_arr, uint32_t idx) {
    const uint32_t   off = idx * (uint32_t) sizeof(int32_t);
    const HVX_Vector v   = hvx_vmem(vtcm_arr + (off & ~127u));
    return (uint32_t) Q6_R_vextract_VR(v, (int) (off & 127u));
}

static inline uint32_t q35_tok_run_end(const q35_tok_entry * ord, uint32_t start, uint32_t end) {
    const uint32_t ct = ord[start].tok >> 5;
    uint32_t       p  = start + 1u;
    while (p < end && (ord[p].tok >> 5) == ct) {
        ++p;
    }
    return p;
}

static void q35_tok_embd_prefill_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_tok_embd_ctx * ectx  = (const q35_tok_embd_ctx *) data;
    dma_queue *              dma_q = th->dma_q;

    const uint32_t ir0 = ectx->w_bounds[ith];
    const uint32_t ir1 = ectx->w_bounds[ith + 1u];
    if (ir0 >= ir1) {
        return;
    }

    const size_t   worker_stride = 2u * ectx->src_half_bytes + 2u * ectx->dst_half_bytes;
    uint8_t *      w_base        = ectx->vtcm_work_base + (size_t) ith * worker_stride;
    uint8_t *      src_buf[2]    = { w_base, w_base + ectx->src_half_bytes };
    uint8_t *      dst_buf[2]    = {
        w_base + 2u * ectx->src_half_bytes,
        w_base + 2u * ectx->src_half_bytes + ectx->dst_half_bytes,
    };
    const uint32_t dst_row_bytes = Q35_N_EMBD * (uint32_t) sizeof(__fp16);
    const q35_tok_entry * ord    = ectx->ddr_order;

    // Fetch each unique 32-row col_tile once and reuse cached row for duplicate token IDs
    uint32_t r_start    = ir0;
    uint32_t r_end      = q35_tok_run_end(ord, r_start, ir1);
    uint32_t s_slot     = 0u;
    bool     has_dst    = false;
    uint32_t cached_tok = UINT32_MAX;
    uint32_t cached_d   = 0u;

    {
        const uint32_t col_tile = ord[r_start].tok >> 5;
        const uint64_t tile_src = ectx->w_data + (uint64_t) (col_tile * ectx->n_k_tiles) * ectx->tile_size;
        dma_queue_push(dma_q,
                       dma_make_data(src_buf[0], tile_src),
                       ectx->tile_stride, ectx->tile_size, ectx->tile_size, ectx->n_k_tiles);
    }

    while (r_start < ir1) {
        uint8_t * const src_cur    = (uint8_t *) dma_queue_pop(dma_q).dst;
        const uint32_t  next_start = r_end;
        const uint32_t  next_end   = (next_start < ir1) ? q35_tok_run_end(ord, next_start, ir1) : ir1;

        for (uint32_t k = r_start; k + 1u < r_end; ++k) {
            const uint32_t tok     = ord[k].tok;
            const uint64_t dst_ddr = ectx->dst_addr + (uint64_t) ord[k].idx * dst_row_bytes;
            if (tok != cached_tok) {
                const uint32_t out_d = cached_d ^ 1u;
                ectx->compute_tiled(dst_buf[out_d], src_cur, ectx->n_k_tiles, ectx->tile_stride, tok & 31u);
                hvx_copy_f16_f32_aa(dst_buf[out_d], dst_buf[out_d], Q35_N_EMBD);
                if (has_dst) {
                    dma_queue_pop(dma_q);
                }
                dma_queue_push(dma_q,
                               dma_make_data(dst_ddr, dst_buf[out_d]),
                               dst_row_bytes, ectx->dst_half_bytes, dst_row_bytes, 1u);
                has_dst    = true;
                cached_tok = tok;
                cached_d   = out_d;
            } else {
                if (has_dst) {
                    dma_queue_pop(dma_q);
                }
                dma_queue_push(dma_q,
                               dma_make_data(dst_ddr, dst_buf[cached_d]),
                               dst_row_bytes, ectx->dst_half_bytes, dst_row_bytes, 1u);
                has_dst = true;
            }
        }

        if (next_start < ir1) {
            if (has_dst) {
                dma_queue_pop(dma_q);
                has_dst = false;
            }
            s_slot ^= 1u;
            const uint32_t next_ct  = ord[next_start].tok >> 5;
            const uint64_t tile_src = ectx->w_data + (uint64_t) (next_ct * ectx->n_k_tiles) * ectx->tile_size;
            dma_queue_push(dma_q,
                           dma_make_data(src_buf[s_slot], tile_src),
                           ectx->tile_stride, ectx->tile_size, ectx->tile_size, ectx->n_k_tiles);
        }

        {
            const uint32_t last_k  = r_end - 1u;
            const uint32_t tok     = ord[last_k].tok;
            const uint64_t dst_ddr = ectx->dst_addr + (uint64_t) ord[last_k].idx * dst_row_bytes;
            if (tok != cached_tok) {
                const uint32_t out_d = cached_d ^ 1u;
                ectx->compute_tiled(dst_buf[out_d], src_cur, ectx->n_k_tiles, ectx->tile_stride, tok & 31u);
                hvx_copy_f16_f32_aa(dst_buf[out_d], dst_buf[out_d], Q35_N_EMBD);
                if (has_dst) {
                    dma_queue_pop(dma_q);
                }
                dma_queue_push(dma_q,
                               dma_make_data(dst_ddr, dst_buf[out_d]),
                               dst_row_bytes, ectx->dst_half_bytes, dst_row_bytes, 1u);
                has_dst    = true;
                cached_tok = tok;
                cached_d   = out_d;
            } else {
                if (has_dst) {
                    dma_queue_pop(dma_q);
                }
                dma_queue_push(dma_q,
                               dma_make_data(dst_ddr, dst_buf[cached_d]),
                               dst_row_bytes, ectx->dst_half_bytes, dst_row_bytes, 1u);
                has_dst = true;
            }
        }

        r_start = next_start;
        r_end   = next_end;
    }

    if (has_dst) {
        dma_queue_pop(dma_q);
    }
    dma_queue_flush(dma_q);
}

static void q35_radix_sort_tokens(
        const uint32_t * toks,
        uint32_t         n_tokens,
        q35_tok_entry *  out_order,
        q35_tok_entry *  tmp_order) {
    if (n_tokens <= 8u) {
        for (uint32_t i = 0u; i < n_tokens; ++i) {
            out_order[i].tok = toks[i];
            out_order[i].idx = i;
        }
        return;
    }

    uint32_t max_tok = 0u;
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        if (toks[i] > max_tok) {
            max_tok = toks[i];
        }
    }

    const uint32_t n_passes = (max_tok >= 65536u) ? 3u : ((max_tok >= 256u) ? 2u : 1u);
    q35_tok_entry * src     = ((n_passes & 1u) != 0u) ? tmp_order : out_order;
    q35_tok_entry * dst     = ((n_passes & 1u) != 0u) ? out_order : tmp_order;

    for (uint32_t i = 0u; i < n_tokens; ++i) {
        src[i].tok = toks[i];
        src[i].idx = i;
    }

    uint16_t cnt[256];
    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        const uint32_t shift = pass * 8u;
        memset(cnt, 0, sizeof(cnt));
        for (uint32_t i = 0u; i < n_tokens; ++i) {
            cnt[(src[i].tok >> shift) & 255u]++;
        }
        uint16_t sum = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint16_t c = cnt[b];
            cnt[b]           = sum;
            sum              = (uint16_t) (sum + c);
        }
        for (uint32_t i = 0u; i < n_tokens; ++i) {
            const q35_tok_entry e = src[i];
            dst[cnt[(e.tok >> shift) & 255u]++] = e;
        }
        q35_tok_entry * swp = src;
        src                 = dst;
        dst                 = swp;
    }
}

static int q35_stage_tok_embd(
        struct htp_context * ctx,
        const q35_step_ops * ops,
        uint64_t             tokens_addr,
        uint64_t             dst_addr,
        uint32_t             n_tokens) {
    if (n_tokens == 0u) {
        return HTP_STATUS_OK;
    }
    if (!ops->tok_embd_dequant) {
        return HTP_STATUS_NO_SUPPORT;
    }

    dma_queue *  dma_q          = ctx->dma[0];
    uint8_t *    vtcm_toks      = ctx->vtcm_base;
    const size_t tok_bytes      = (size_t) n_tokens * sizeof(int32_t);
    const size_t tok_spad_bytes = hex_round_up((size_t) Q35_MAX_UBATCH * sizeof(int32_t), 128u);
    const size_t ord_bytes      = hex_round_up((size_t) Q35_MAX_UBATCH * sizeof(q35_tok_entry), 128u);
    dma_sync_read(dma_q, vtcm_toks, (dma_addr_t) tokens_addr, tok_bytes);

    // Stage token IDs and radix sort in L2-cached ddr_spad to avoid uncached scalar VTCM stalls
    uint32_t *      ddr_toks  = (uint32_t *) ctx->ddr_spad_base;
    q35_tok_entry * ddr_order = (q35_tok_entry *) (ctx->ddr_spad_base + tok_spad_bytes);
    q35_tok_entry * ddr_tmp   = (q35_tok_entry *) (ctx->ddr_spad_base + tok_spad_bytes + ord_bytes);
    const uint32_t  n_vecs    = (n_tokens + 31u) >> 5;
    for (uint32_t v = 0u; v < n_vecs; ++v) {
        hvx_vmem((uint8_t *) ddr_toks + (size_t) v * 128u) = hvx_vmem(vtcm_toks + (size_t) v * 128u);
    }

    q35_radix_sort_tokens(ddr_toks, n_tokens, ddr_order, ddr_tmp);

    // Balance workers by weighted cost (tile DMA = 16, row = 1) so unique tiles spread evenly
    q35_tok_embd_ctx ectx = {
        .ctx            = ctx,
        .w_data         = ops->tok_embd_w_data,
        .dst_addr       = dst_addr,
        .ddr_order      = ddr_order,
        .vtcm_work_base = ctx->vtcm_base + tok_spad_bytes,
        .compute_tiled  = ops->tok_embd_dequant,
        .n_k_tiles      = ops->tok_embd_n_k_tiles,
        .tile_size      = ops->tok_embd_tile_size,
        .tile_stride    = ops->tok_embd_tile_stride,
        .src_half_bytes = (uint32_t) hex_round_up(ops->tok_embd_n_k_tiles * ops->tok_embd_tile_stride, 128u),
        .dst_half_bytes = (uint32_t) hex_round_up(Q35_N_EMBD * sizeof(float), 128u),
    };

    uint32_t total_cost = 0u;
    uint32_t prev_ct    = UINT32_MAX;
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        const uint32_t ct = ddr_order[i].tok >> 5;
        total_cost       += (ct != prev_ct) ? 17u : 1u;
        prev_ct           = ct;
    }

    ectx.w_bounds[0] = 0u;
    uint32_t cum     = 0u;
    uint32_t w_idx   = 1u;
    prev_ct          = UINT32_MAX;
    for (uint32_t i = 0u; i < n_tokens && w_idx < Q35_N_WORKERS; ++i) {
        const uint32_t ct = ddr_order[i].tok >> 5;
        cum              += (ct != prev_ct) ? 17u : 1u;
        prev_ct           = ct;
        while (w_idx < Q35_N_WORKERS && cum * Q35_N_WORKERS >= total_cost * w_idx) {
            ectx.w_bounds[w_idx++] = i + 1u;
        }
    }
    while (w_idx <= Q35_N_WORKERS) {
        ectx.w_bounds[w_idx++] = n_tokens;
    }

    q35_spmd_run(ctx, q35_tok_embd_prefill_worker, &ectx, Q35_N_WORKERS);
    return HTP_STATUS_OK;
}

typedef struct {
    const uint8_t *    vtcm_pos;
    const HVX_Vector * vtcm_kv_pos;
    uint8_t *          vtcm_out_base;
    uint64_t           kq_mask_addr;
    uint32_t           n_tokens;
    uint32_t           kv_slot_base;
    uint32_t           row_start;
    uint32_t           n_mask_rows;
    uint32_t           n_kv_padded;
    uint32_t           kv_chunk;
    uint32_t           rows_per_worker;
} q35_kq_mask_ctx;

static __attribute__((noinline)) void q35_kq_mask_pad_kv_pos_hvx(
        HVX_Vector * kv_pos_v,
        uint32_t     slice_max_slot,
        uint32_t     n_kv_padded) {
    const HVX_Vector v_neg1 = Q6_V_vsplat_R(-1);
    const uint32_t   rem    = slice_max_slot & 31u;
    uint32_t         v_idx  = slice_max_slot >> 5;
    if (rem != 0u) {
        const HVX_VectorPred p_keep = Q6_Q_vsetq_R(rem * 4u);
        kv_pos_v[v_idx] = Q6_V_vmux_QVV(p_keep, kv_pos_v[v_idx], v_neg1);
        ++v_idx;
    }
    const uint32_t n_vecs = n_kv_padded >> 5;
    for (; v_idx < n_vecs; ++v_idx) {
        kv_pos_v[v_idx] = v_neg1;
    }
}

static __attribute__((noinline)) void q35_kq_mask_fill_row_hvx(
        HVX_Vector * restrict       dst_v,
        const HVX_Vector * restrict kp_v,
        HVX_Vector                  v_qpos,
        uint32_t                    n_vecs) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_neg1 = Q6_V_vsplat_R(-1);
    const HVX_Vector v_ninf = Q6_Vh_vsplat_R(0xFC00);
    for (uint32_t b = 0u; b < n_vecs; ++b) {
        const HVX_Vector     kp0 = kp_v[2u * b + 0u];
        const HVX_Vector     kp1 = kp_v[2u * b + 1u];
        const HVX_VectorPred ok0 = Q6_Q_and_QQn(Q6_Q_vcmp_gt_VwVw(kp0, v_neg1), Q6_Q_vcmp_gt_VwVw(kp0, v_qpos));
        const HVX_VectorPred ok1 = Q6_Q_and_QQn(Q6_Q_vcmp_gt_VwVw(kp1, v_neg1), Q6_Q_vcmp_gt_VwVw(kp1, v_qpos));
        const HVX_Vector     m0  = Q6_V_vmux_QVV(ok0, v_zero, v_ninf);
        const HVX_Vector     m1  = Q6_V_vmux_QVV(ok1, v_zero, v_ninf);
        dst_v[b] = Q6_Vh_vpacke_VwVw(m1, m0);
    }
}

static __attribute__((noinline)) void q35_kq_mask_fill_ninf_hvx(
        HVX_Vector * restrict dst_v,
        uint32_t              n_vecs) {
    const HVX_Vector v_ninf = Q6_Vh_vsplat_R(0xFC00);
    for (uint32_t b = 0u; b < n_vecs; ++b) {
        dst_v[b] = v_ninf;
    }
}

static __attribute__((noinline)) void q35_kq_mask_range_ninf_hvx(
        HVX_Vector * restrict dst_v,
        uint32_t              c_lo,
        uint32_t              c_hi) {
    const HVX_Vector v_ninf = Q6_Vh_vsplat_R(0xFC00);
    uint32_t         pos    = c_lo;
    while (pos < c_hi) {
        const uint32_t       v_idx  = pos >> 6;
        const uint32_t       v_off  = pos & 63u;
        const uint32_t       v_end  = MIN(c_hi - (v_idx << 6), 64u);
        const HVX_VectorPred p_lo   = Q6_Q_vsetq_R(v_off * (uint32_t) sizeof(__fp16));
        const HVX_VectorPred p_hi   = Q6_Q_vsetq2_R(v_end * (uint32_t) sizeof(__fp16));
        const HVX_VectorPred p_mask = Q6_Q_and_QQn(p_hi, p_lo);
        dst_v[v_idx] = Q6_V_vmux_QVV(p_mask, v_ninf, dst_v[v_idx]);
        pos = (v_idx << 6) + v_end;
    }
}

static void q35_build_kq_mask_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_kq_mask_ctx * mctx  = (const q35_kq_mask_ctx *) data;
    dma_queue *             dma_q = th->dma_q;

    const uint32_t r0 = ith * mctx->rows_per_worker;
    if (r0 >= mctx->n_mask_rows) {
        return;
    }
    const uint32_t r1          = MIN(r0 + mctx->rows_per_worker, mctx->n_mask_rows);
    const uint32_t kv_chunk    = mctx->kv_chunk;
    const uint32_t chunk_bytes = kv_chunk * (uint32_t) sizeof(__fp16);
    const uint32_t row_bytes   = mctx->n_kv_padded * (uint32_t) sizeof(__fp16);

    uint8_t * buf[2];
    buf[0] = mctx->vtcm_out_base + (size_t) ith * 2u * chunk_bytes;
    buf[1] = buf[0] + chunk_bytes;

    // Prologue: push 2 dummy outputs to seed ping-pong buffer recycling
    dma_queue_push(dma_q, dma_make_data(0u, buf[0]), 0u, 0u, 0u, 0u);
    dma_queue_push(dma_q, dma_make_data(0u, buf[1]), 0u, 0u, 0u, 0u);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint32_t   iq        = mctx->row_start + r;
        const bool       valid_row = (iq < mctx->n_tokens);
        const int32_t    q_pos     = valid_row ? (int32_t) q35_read_vtcm_i32(mctx->vtcm_pos, iq) : -1;
        const HVX_Vector v_qpos    = Q6_V_vsplat_R(q_pos);
        // For sequential T<=4 decode, mask unwritten slots [kv_slot_base + iq + 1, kv_slot_base + T)
        const bool       mask_future = valid_row && (mctx->n_tokens <= 4u) && (iq + 1u < mctx->n_tokens);
        const uint32_t   fut_lo      = mctx->kv_slot_base + iq + 1u;
        const uint32_t   fut_hi      = mctx->kv_slot_base + mctx->n_tokens;

        for (uint32_t kv0 = 0u; kv0 < mctx->n_kv_padded; kv0 += kv_chunk) {
            uint8_t * const out_buf   = (uint8_t *) dma_queue_pop(dma_q).src;
            const uint32_t  cur_kv    = MIN(kv_chunk, mctx->n_kv_padded - kv0);
            const uint32_t  n_vecs    = cur_kv >> 6;
            HVX_Vector *    dst_v     = (HVX_Vector *) out_buf;
            if (valid_row) {
                q35_kq_mask_fill_row_hvx(dst_v, mctx->vtcm_kv_pos + (kv0 >> 5), v_qpos, n_vecs);
                if (mask_future && fut_lo < kv0 + cur_kv && fut_hi > kv0) {
                    const uint32_t c_lo = (fut_lo > kv0) ? (fut_lo - kv0) : 0u;
                    const uint32_t c_hi = (fut_hi < kv0 + cur_kv) ? (fut_hi - kv0) : cur_kv;
                    q35_kq_mask_range_ninf_hvx(dst_v, c_lo, c_hi);
                }
            } else {
                q35_kq_mask_fill_ninf_hvx(dst_v, n_vecs);
            }

            const uint32_t cur_bytes = cur_kv * (uint32_t) sizeof(__fp16);
            const uint64_t dst_ddr   = mctx->kq_mask_addr + (uint64_t) iq * row_bytes + (uint64_t) kv0 * sizeof(__fp16);
            dma_queue_push(dma_q, dma_make_data(dst_ddr, out_buf), cur_bytes, cur_bytes, cur_bytes, 1u);
        }
    }

    dma_queue_flush(dma_q);
}

static int q35_stage_build_kq_mask(
        struct htp_context * ctx,
        uint64_t             pos_addr,
        uint64_t             kv_pos_addr,
        uint64_t             kq_mask_addr,
        uint32_t             n_tokens,
        uint32_t             kv_slot_base,
        uint32_t             row_start,
        uint32_t             n_mask_rows,
        uint32_t             slice_max_slot,
        uint32_t             n_kv_padded) {
    if (n_mask_rows == 0u || n_kv_padded == 0u) {
        return HTP_STATUS_OK;
    }

    const size_t pos_buf_bytes    = hex_round_up((size_t) n_tokens * sizeof(int32_t), 128u);
    const size_t kv_pos_buf_bytes = hex_round_up((size_t) n_kv_padded * sizeof(int32_t), 128u);
    const uint32_t kv_chunk       = (n_kv_padded > 16384u) ? 16384u : n_kv_padded;
    const size_t out_total_bytes  = (size_t) Q35_N_WORKERS * 2u * kv_chunk * sizeof(__fp16);

    if (pos_buf_bytes + kv_pos_buf_bytes + out_total_bytes > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    dma_queue * dma0        = ctx->dma[0];
    uint8_t *   vtcm_pos    = ctx->vtcm_base;
    uint8_t *   vtcm_kv_pos = vtcm_pos + pos_buf_bytes;
    uint8_t *   vtcm_out    = vtcm_kv_pos + kv_pos_buf_bytes;

    dma_sync_read(dma0, vtcm_pos, (dma_addr_t) pos_addr, (size_t) n_tokens * sizeof(int32_t));
    if (slice_max_slot > 0u) {
        dma_sync_read(dma0, vtcm_kv_pos, (dma_addr_t) kv_pos_addr, (size_t) slice_max_slot * sizeof(int32_t));
    }
    if (slice_max_slot < n_kv_padded) {
        q35_kq_mask_pad_kv_pos_hvx((HVX_Vector *) vtcm_kv_pos, slice_max_slot, n_kv_padded);
    }

    const uint32_t n_workers       = (n_mask_rows <= Q35_N_WORKERS) ? n_mask_rows : Q35_N_WORKERS;
    const uint32_t rows_per_worker = (n_mask_rows <= Q35_N_WORKERS) ? 1u : ((n_mask_rows + 7u) >> 3);

    q35_kq_mask_ctx mctx = {
        .vtcm_pos        = vtcm_pos,
        .vtcm_kv_pos     = (const HVX_Vector *) vtcm_kv_pos,
        .vtcm_out_base   = vtcm_out,
        .kq_mask_addr    = kq_mask_addr,
        .n_tokens        = n_tokens,
        .kv_slot_base    = kv_slot_base,
        .row_start       = row_start,
        .n_mask_rows     = n_mask_rows,
        .n_kv_padded     = n_kv_padded,
        .kv_chunk        = kv_chunk,
        .rows_per_worker = rows_per_worker,
    };

    q35_spmd_run(ctx, q35_build_kq_mask_worker, &mctx, n_workers);
    return HTP_STATUS_OK;
}

static uint32_t q35_execute_ubatch(q35_step_env * env, uint32_t slice_max_slot) {
    struct htp_context *     ctx = env->ctx;
    const q35_weight_dir *   dir = env->dir;
    const q35_step_req *     req = env->req;
    const q35_io_layout *    io  = env->io;
    const q35_state_layout * sl  = env->state_layout;
    const q35_step_ops *     ops = env->step_ops;

    const uint32_t T           = req->n_tokens;
    const uint32_t n_outputs   = req->n_outputs;
    const uint32_t seq_id      = req->seq_id;
    const uint32_t n_kv_padded = req->n_kv_padded;
    const uint32_t n_q_padded  = req->n_q_padded;

    const uint64_t   io_addr       = (uint64_t) (uintptr_t) env->io_base;
    const uint64_t * weights_addrs = env->weights_addrs;
    const uint64_t   state_addr    = env->state_addr;
    const uint64_t   scratch_addr  = env->scratch_addr;

    const uint64_t tokens_addr   = io_addr + io->tokens_off;
    const uint64_t pos_addr      = io_addr + io->pos_off;
    const uint64_t pos_out_addr  = io_addr + io->pos_out_off;
    const uint64_t out_rows_addr = io_addr + io->out_rows_off;
    const uint64_t kv_pos_addr   = io_addr + io->kv_pos_off;
    const uint64_t kq_mask_addr  = scratch_addr + io->kq_mask_off;

    const uint32_t n_npu = env->n_npu;
    const uint32_t rank  = env->rank;
    uint32_t       err_status = Q35_STATUS_COMPUTE_ERR;

    q35_stage_snap snap;

    // 0. Build causal FP16 kq_mask directly into scratch_arena
    const uint32_t n_mask_rows = (T <= 4u) ? T : n_q_padded;
    stage_begin(env, &snap);
    {
        uint32_t mr0 = 0u;
        uint32_t mr_cnt = n_mask_rows;
        if (n_npu > 1u) {
            if (n_mask_rows < n_npu) {
                mr0    = 0u;
                mr_cnt = (rank == 0u) ? n_mask_rows : 0u;
            } else {
                q35_mdev_partition(n_mask_rows, 1u, rank, n_npu, &mr0, &mr_cnt);
            }
        }
        if (mr_cnt > 0u) {
            if (q35_stage_build_kq_mask(
                    ctx, pos_addr, kv_pos_addr, kq_mask_addr,
                    T, req->kv_slot_base, mr0, mr_cnt, slice_max_slot, n_kv_padded) != HTP_STATUS_OK) {
                goto fail;
            }
        }
        if (n_npu > 1u && q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
            return Q35_STATUS_COMPUTE_ERR;
        }
    }
    stage_end(env, &snap, Q35_STAGE_KQ_MASK, -1, T, n_kv_padded);

    if (q35_decode_t1_can_run(env)) {
        return q35_decode_t1_all_layers(env);
    }

    if (T <= 4u) {
        goto fail;
    }

    uint64_t       cur_h_addr  = scratch_addr + io->buf_h0_off;
    uint64_t       alt_h_addr  = scratch_addr + io->buf_h1_off;
    const uint64_t buf_a_addr  = scratch_addr + io->buf_a_off;
    const uint64_t buf_b_addr  = scratch_addr + io->buf_b_off;
    const uint64_t buf_c_addr  = scratch_addr + io->buf_c_off;
    const uint64_t buf_s0_addr = scratch_addr + io->buf_s0_off;
    const uint64_t buf_s1_addr = scratch_addr + io->buf_s1_off;
    const uint64_t logits_addr = io_addr + io->logits_off;

    const uint32_t t_align = (T >= 64u * n_npu) ? 64u : ((T >= 32u * n_npu) ? 32u : 1u);
    uint32_t       t0      = 0u;
    uint32_t       t_local = T;
    q35_mdev_partition(T, t_align, rank, n_npu, &t0, &t_local);

    const uint64_t h_off_r = (uint64_t) t0 * Q35_N_EMBD * sizeof(__fp16);

    // 1. Token embedding lookup -> cur_h [2560, T]
    stage_begin(env, &snap);
    if (t_local > 0u) {
        if (q35_stage_tok_embd(
                ctx, ops,
                tokens_addr + (uint64_t) t0 * sizeof(int32_t),
                cur_h_addr + h_off_r,
                t_local) != HTP_STATUS_OK) {
            goto fail;
        }
    }
    stage_end(env, &snap, Q35_STAGE_TOK_EMBD, -1, T, 0u);

    const uint64_t ffn_rt_bytes = (uint64_t) 32u * Q35_N_FF * sizeof(__fp16);
    const uint64_t ffn_buf_a_r  = (n_npu == 1u)
        ? buf_a_addr
        : (buf_a_addr + ((T >= 32u * n_npu) ? (uint64_t) (t0 >> 5) : (uint64_t) rank) * ffn_rt_bytes);

    bool did_crop_last = false;

    // 2. 32 transformer layers
    for (uint32_t il = 0u; il < Q35_N_LAYER; ++il) {
        const q35_layer_weights * lw = &dir->layers[il];
        const q35_wt_desc *       ffn_handoff_norm = ops->ffn_handoff_norm[il];
        bool     preq_ffn_u8 = false;
        uint64_t cur_h_r     = cur_h_addr + h_off_r;
        uint64_t alt_h_r     = alt_h_addr + h_off_r;

        if (lw->is_gdn) {
            const uint32_t gdn_idx = il - (il >> 2);

            // wqkv is worker-major [8][T][1024] F16 so conv1d reads 1D contiguous chunks
            const uint64_t buf_a_r  = buf_a_addr  + (uint64_t) t0 * (1024u * sizeof(__fp16));
            const uint64_t buf_b_r  = buf_b_addr  + (uint64_t) t0 * Q35_GDN_D_INNER * sizeof(__fp16);
            const uint64_t buf_s0_r = buf_s0_addr + (uint64_t) t0 * Q35_GDN_N_HEAD_V * sizeof(__fp16);
            const uint64_t buf_s1_r = buf_s1_addr + (uint64_t) t0 * Q35_GDN_N_HEAD_V * sizeof(__fp16);

            // 2a. GDN attn_norm + projections
            stage_begin(env, &snap);
            if (t_local > 0u) {
                if (q35_stage_gdn_proj_prefill_hmx(
                        env, lw, t_local, T, cur_h_r,
                        buf_a_r, buf_b_r, buf_s0_r, buf_s1_r) != Q35_STATUS_OK) {
                    goto fail;
                }
            }
            stage_end(env, &snap, Q35_STAGE_GDN_PROJ, (int16_t) il, T, 0u);

            // 2b. Fused scalar gates + causal conv1d + SiLU + Q/K L2 norm + chunked GDN
            stage_begin(env, &snap);
            const uint32_t qk_bytes     = Q35_GDN_D_HEAD * Q35_GDN_N_HEAD_K * (uint32_t) sizeof(__fp16);
            const uint64_t q_norm_addr  = buf_c_addr;
            const uint64_t k_norm_addr  = buf_c_addr + (uint64_t) qk_bytes * T;
            // v_out is disjoint from wqkv (buf_a_addr) for all n_npu; gdn_out reuses buf_a_addr after conv1d
            const uint64_t v_out_addr   = buf_a_addr + (uint64_t) T * Q35_GDN_CONV_CHANNELS * sizeof(__fp16);
            const uint64_t gdn_out_addr = buf_a_addr;
            const uint64_t half_s       = (uint64_t) Q35_GDN_N_HEAD_V * T * sizeof(float);
            const uint64_t beta_addr    = buf_s0_addr + half_s;
            const uint64_t gate_addr    = buf_s1_addr + half_s;
            const uint64_t conv_st_addr = state_addr + sl->conv_base_off +
                (uint64_t) gdn_idx * sl->conv_layer_bytes + (uint64_t) seq_id * sl->conv_seq_bytes;
            const uint64_t ssm_st_addr  = state_addr + sl->ssm_base_off +
                (uint64_t) gdn_idx * sl->ssm_layer_bytes + (uint64_t) seq_id * sl->ssm_seq_bytes;

            if (n_npu == 1u) {
                if (q35_gdn_pre_core_f16(
                        ctx,
                        T,
                        buf_s0_addr,
                        buf_s1_addr,
                        wt_data_addr(weights_addrs, &lw->ssm_dt_bias),
                        wt_data_addr(weights_addrs, &lw->ssm_a),
                        beta_addr,
                        gate_addr,
                        buf_a_addr,
                        wt_data_addr(weights_addrs, &lw->ssm_conv1d),
                        conv_st_addr,
                        sl->conv_worker_bytes,
                        q_norm_addr,
                        k_norm_addr,
                        v_out_addr) != HTP_STATUS_OK) {
                    goto fail;
                }
                if (q35_stage_gdn_conv_rec(
                        ctx, T,
                        q_norm_addr, k_norm_addr, v_out_addr,
                        gate_addr, beta_addr, ssm_st_addr, gdn_out_addr) != HTP_STATUS_OK) {
                    goto fail;
                }
            } else {
                if (t_local > 0u) {
                    if (q35_gdn_scalar_gates_f16(
                            ctx, t_local,
                            buf_s0_r, buf_s1_r,
                            wt_data_addr(weights_addrs, &lw->ssm_dt_bias),
                            wt_data_addr(weights_addrs, &lw->ssm_a),
                            beta_addr + (uint64_t) t0 * Q35_GDN_N_HEAD_V * sizeof(float),
                            gate_addr + (uint64_t) t0 * Q35_GDN_N_HEAD_V * sizeof(float)) != HTP_STATUS_OK) {
                        goto fail;
                    }
                }
                if (q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
                    return Q35_STATUS_COMPUTE_ERR;
                }

                const uint32_t w_count = (n_npu == 4u) ? 2u : 4u;
                const uint32_t w_start = rank * w_count;
                if (q35_gdn_conv_range_f16(
                        ctx, T,
                        buf_a_addr,
                        wt_data_addr(weights_addrs, &lw->ssm_conv1d),
                        conv_st_addr,
                        sl->conv_worker_bytes,
                        q_norm_addr,
                        k_norm_addr,
                        v_out_addr,
                        w_start, w_count) != HTP_STATUS_OK) {
                    goto fail;
                }
                // Barrier so all 16 Q/K heads from conv1d are visible to all ranks before head-split recurrence
                if (q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
                    return Q35_STATUS_COMPUTE_ERR;
                }

                const uint32_t h_count = (n_npu == 4u) ? 8u : 16u;
                const uint32_t h_start = rank * h_count;
                if (q35_stage_gdn_conv_rec_range(
                        ctx, T,
                        q_norm_addr, k_norm_addr, v_out_addr,
                        gate_addr, beta_addr, ssm_st_addr, gdn_out_addr,
                        h_start, h_count) != HTP_STATUS_OK) {
                    goto fail;
                }
                if (q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
                    return Q35_STATUS_COMPUTE_ERR;
                }
            }
            stage_end(env, &snap, Q35_STAGE_GDN_CONV_REC, (int16_t) il, T, 1u);

            // 2c. GDN output projection + residual -> cur_h
            stage_begin(env, &snap);
            if (t_local > 0u) {
                const uint64_t gdn_out_r = gdn_out_addr + (uint64_t) t0 * Q35_GDN_D_INNER * sizeof(__fp16);
                if (q35_stage_gdn_out_prefill_hmx(
                        env, lw, t_local, gdn_out_r, buf_b_r,
                        &cur_h_r, &alt_h_r, ffn_handoff_norm, &preq_ffn_u8) != Q35_STATUS_OK) {
                    goto fail;
                }
            }
            if (cur_h_r != cur_h_addr + h_off_r) {
                const uint64_t tmp = cur_h_addr;
                cur_h_addr = alt_h_addr;
                alt_h_addr = tmp;
            }
            stage_end(env, &snap, Q35_STAGE_GDN_OUT, (int16_t) il, T, 1u);
        } else {
            const uint32_t attn_idx  = il >> 2;
            const bool     is_last   = (il == Q35_N_LAYER - 1u);
            const bool     skip_out  = is_last && (n_outputs == 0u);
            const bool     crop_last = is_last && (n_outputs > 0u) && (n_outputs < T) &&
                                       (env->dec_plan != NULL) && env->dec_plan->can_run;

            const uint64_t k_cache_addr = state_addr + sl->k_base_off +
                (uint64_t) attn_idx * sl->kv_layer_bytes + (uint64_t) seq_id * sl->kv_seq_bytes;
            const uint64_t v_cache_addr = state_addr + sl->v_base_off +
                (uint64_t) attn_idx * sl->kv_layer_bytes + (uint64_t) seq_id * sl->kv_seq_bytes;
            const bool     kv_is_q8      = (sl->kv_type == HTP_TYPE_Q8_0);
            const uint64_t kd_cache_addr = kv_is_q8 ? (state_addr + sl->kd_base_off +
                (uint64_t) attn_idx * sl->kvd_layer_bytes + (uint64_t) seq_id * sl->kvd_seq_bytes) : 0u;
            const uint64_t vd_cache_addr = kv_is_q8 ? (state_addr + sl->vd_base_off +
                (uint64_t) attn_idx * sl->kvd_layer_bytes + (uint64_t) seq_id * sl->kvd_seq_bytes) : 0u;

            const uint64_t pos_r   = pos_addr   + (uint64_t) t0 * sizeof(int32_t);
            const uint64_t buf_a_r = buf_a_addr + (uint64_t) t0 * Q35_ATTN_Q_DIM * sizeof(__fp16);
            const uint64_t buf_b_r = buf_b_addr + (uint64_t) t0 * Q35_ATTN_Q_DIM * sizeof(__fp16);
            const uint64_t buf_c_r = buf_c_addr + (uint64_t) t0 * Q35_ATTN_Q_DIM * sizeof(__fp16);

            // 2a. Full-Attention norm, Q/G/K/V projections, QK RMSNorm, RoPE, head-major KV cache write
            stage_begin(env, &snap);
            if (t_local > 0u) {
                if (q35_stage_attn_proj_prefill_w8a8(
                        env, lw, t_local, cur_h_r, pos_r,
                        k_cache_addr, v_cache_addr, kd_cache_addr, vd_cache_addr,
                        sl->kv_head_bytes, sl->kvd_head_bytes, req->kv_slot_base + t0, kv_is_q8,
                        buf_a_r, buf_b_r, !(skip_out || crop_last)) != Q35_STATUS_OK) {
                    goto fail;
                }
            }
            if (n_npu > 1u && q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
                return Q35_STATUS_COMPUTE_ERR;
            }
            stage_end(env, &snap, Q35_STAGE_ATTN_PROJ_ROPE, (int16_t) il, crop_last ? n_outputs : T, 0u);

            if (skip_out) {
                return Q35_STATUS_OK;
            }

            if (crop_last) {
                if (rank == 0u) {
                    if (q35_stage_layer31_crop_tail(
                            env, lw, k_cache_addr, v_cache_addr, kd_cache_addr, vd_cache_addr,
                            out_rows_addr, pos_out_addr, kq_mask_addr,
                            &cur_h_addr, &alt_h_addr) != Q35_STATUS_OK) {
                        goto fail;
                    }
                } else {
                    const uint64_t tmp = cur_h_addr;
                    cur_h_addr = alt_h_addr;
                    alt_h_addr = tmp;
                }
                if (n_npu > 1u && q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
                    return Q35_STATUS_COMPUTE_ERR;
                }
                did_crop_last = true;
                break;
            }

            // 2b. FlashAttention (zig-zag 2-slice on multi-NPU to balance causal triangle)
            stage_begin(env, &snap);
            if (n_npu > 1u && T >= 2u * n_npu * 32u) {
                const uint32_t n_slices  = n_npu << 1;
                const uint32_t idxs[2]   = { rank, n_slices - 1u - rank };
                const uint64_t q_row_nb  = (uint64_t) Q35_ATTN_Q_DIM * sizeof(__fp16);
                const uint64_t m_row_nb  = (uint64_t) n_kv_padded * sizeof(__fp16);
                for (uint32_t si = 0u; si < 2u; ++si) {
                    uint32_t s_off = 0u, s_cnt = 0u;
                    q35_mdev_partition(T, 32u, idxs[si], n_slices, &s_off, &s_cnt);
                    if (s_cnt > 0u) {
                        if (q35_stage_attn_fa_prefill(
                                ctx,
                                buf_a_addr + (uint64_t) s_off * q_row_nb,
                                k_cache_addr, v_cache_addr, kd_cache_addr, vd_cache_addr,
                                kq_mask_addr + (uint64_t) s_off * m_row_nb,
                                buf_c_addr + (uint64_t) s_off * q_row_nb,
                                s_cnt, n_kv_padded, (uint32_t) sl->kv_slot_bytes, (uint32_t) sl->kv_head_bytes,
                                (uint32_t) sl->kvd_slot_bytes, (uint32_t) sl->kvd_head_bytes, kv_is_q8,
                                Q35_ATTN_SCALE) != HTP_STATUS_OK) {
                            goto fail;
                        }
                    }
                }
                if (q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
                    return Q35_STATUS_COMPUTE_ERR;
                }
            } else if (t_local > 0u) {
                const uint64_t kq_mask_r = kq_mask_addr + (uint64_t) t0 * n_kv_padded * sizeof(__fp16);
                if (q35_stage_attn_fa_prefill(
                        ctx,
                        buf_a_r, k_cache_addr, v_cache_addr, kd_cache_addr, vd_cache_addr,
                        kq_mask_r, buf_c_r,
                        t_local, n_kv_padded, (uint32_t) sl->kv_slot_bytes, (uint32_t) sl->kv_head_bytes,
                        (uint32_t) sl->kvd_slot_bytes, (uint32_t) sl->kvd_head_bytes, kv_is_q8,
                        Q35_ATTN_SCALE) != HTP_STATUS_OK) {
                    goto fail;
                }
            }
            stage_end(env, &snap, Q35_STAGE_ATTN_FA_GATE, (int16_t) il, n_kv_padded, 2u);

            // 2c. Sigmoid gate + attn_wo + residual -> cur_h
            stage_begin(env, &snap);
            if (t_local > 0u) {
                if (q35_stage_attn_out_prefill_hmx(
                        env, lw, t_local, buf_c_r, buf_b_r,
                        &cur_h_r, &alt_h_r, ffn_handoff_norm, &preq_ffn_u8) != Q35_STATUS_OK) {
                    goto fail;
                }
            }
            if (cur_h_r != cur_h_addr + h_off_r) {
                const uint64_t tmp = cur_h_addr;
                cur_h_addr = alt_h_addr;
                alt_h_addr = tmp;
            }
            stage_end(env, &snap, Q35_STAGE_ATTN_OUT, (int16_t) il, T, 1u);
        }

        // 2d. Post-attention RMSNorm + SwiGLU FFN + residual
        if (t_local > 0u) {
            cur_h_r = cur_h_addr + h_off_r;
            alt_h_r = alt_h_addr + h_off_r;
            const uint32_t ffn_st = q35_stage_ffn_prefill_hmx(
                env, lw, il, t_local, &cur_h_r, &alt_h_r, ffn_buf_a_r, preq_ffn_u8);
            if (ffn_st != Q35_STATUS_OK) {
                err_status = ffn_st;
                goto fail;
            }
            if (cur_h_r != cur_h_addr + h_off_r) {
                const uint64_t tmp = cur_h_addr;
                cur_h_addr = alt_h_addr;
                alt_h_addr = tmp;
            }
        }
    }

    // 3. Final RMSNorm + LM head -> logits [248320, n_outputs] (bypass DMA to io_arena)
    if (n_outputs > 0u) {
        if (n_npu > 1u && q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
            return Q35_STATUS_COMPUTE_ERR;
        }
        if (!did_crop_last && n_outputs < T) {
            if (rank == 0u) {
                const size_t   idx_bytes = (size_t) n_outputs * sizeof(int32_t);
                const size_t   idx_pad   = hex_align_up(idx_bytes, 128u);
                const uint64_t row_bytes = (uint64_t) Q35_N_EMBD * sizeof(__fp16);
                uint8_t *      vtcm_idx  = (uint8_t *) ctx->vtcm_base;
                uint8_t *      vtcm_row  = vtcm_idx + idx_pad;
                dma_sync_read(ctx->dma[0], vtcm_idx, (dma_addr_t) out_rows_addr, idx_bytes);
                for (uint32_t o = 0u; o < n_outputs; ++o) {
                    const uint32_t row_idx = q35_read_vtcm_i32(vtcm_idx, o);
                    dma_sync_read(ctx->dma[0], vtcm_row, (dma_addr_t) (cur_h_addr + (uint64_t) row_idx * row_bytes), (size_t) row_bytes);
                    dma_sync_write(ctx->dma[0], (dma_addr_t) (alt_h_addr + (uint64_t) o * row_bytes), vtcm_row, (size_t) row_bytes);
                }
            }
            const uint64_t tmp = cur_h_addr;
            cur_h_addr = alt_h_addr;
            alt_h_addr = tmp;
            if (n_npu > 1u && q35_npu_barrier(env->comm_addr, n_npu, rank, env->comm_seq) != Q35_STATUS_OK) {
                return Q35_STATUS_COMPUTE_ERR;
            }
        }
        stage_begin(env, &snap);
        if (q35_stage_output_norm_lm_head(env, cur_h_addr, logits_addr, n_outputs) != Q35_STATUS_OK) {
            goto fail;
        }
        stage_end(env, &snap, Q35_STAGE_LM_HEAD, -1, n_outputs, 0u);
    }

    return Q35_STATUS_OK;

fail:
    if (n_npu > 1u) {
        q35_npu_abort(env->comm_addr, rank, env->comm_seq, err_status);
    }
    return err_status;
}

uint32_t q35_execute_step(q35_step_env * env) {
    struct htp_context *     ctx = env->ctx;
    const q35_step_req *     req = env->req;
    const q35_io_layout *    io  = env->io;
    const q35_state_layout * sl  = env->state_layout;

    const uint32_t total_tokens  = req->n_tokens;
    const uint32_t total_outputs = req->n_outputs;
    if (total_tokens == 0u || total_tokens > Q35_MAX_BATCH_TOKENS ||
        req->seq_id >= sl->n_seq_max || total_outputs > Q35_MAX_OUTPUTS_PER_STEP) {
        return Q35_STATUS_BAD_PARAM;
    }

    uint32_t out_slices[Q35_MAX_OUTPUTS_PER_STEP];
    if (total_outputs > 0u) {
        const uint64_t io_addr = (uint64_t) (uintptr_t) env->io_base;
        dma_sync_read(ctx->dma[0], ctx->vtcm_base,
                      (dma_addr_t) (io_addr + io->out_slice_off),
                      (size_t) total_outputs * sizeof(int32_t));
        for (uint32_t o = 0u; o < total_outputs; ++o) {
            out_slices[o] = q35_read_vtcm_i32(ctx->vtcm_base, o);
        }
    }

    uint32_t out_cursor = 0u;
    uint32_t slice_idx  = 0u;
    uint32_t status     = Q35_STATUS_OK;

    q35_spmd_begin_step(ctx->spmd);

    for (uint32_t u0 = 0u; u0 < total_tokens; u0 += Q35_MAX_UBATCH, ++slice_idx) {
        const uint32_t T_slice   = MIN(Q35_MAX_UBATCH, total_tokens - u0);
        const uint32_t out_begin = out_cursor;
        while (out_cursor < total_outputs && out_slices[out_cursor] == slice_idx) {
            ++out_cursor;
        }
        const uint32_t slice_n_out        = out_cursor - out_begin;
        const uint32_t slice_kv_slot_base = req->kv_slot_base + u0;
        const uint32_t slice_end_slot     = slice_kv_slot_base + T_slice;
        const uint32_t slice_max_slot     = (req->prev_max_slot > slice_end_slot) ? req->prev_max_slot : slice_end_slot;
        const uint32_t min_kv             = (slice_max_slot > 0u) ? slice_max_slot : 1u;
        const uint32_t kv_pad_raw         = (min_kv + Q35_KQ_MASK_PAD - 1u) & ~(Q35_KQ_MASK_PAD - 1u);
        const uint32_t slice_n_kv_padded  = (kv_pad_raw < sl->seq_kv_cap) ? kv_pad_raw : sl->seq_kv_cap;
        const uint32_t slice_n_q_padded   = (T_slice + Q35_KQ_MASK_PAD - 1u) & ~(Q35_KQ_MASK_PAD - 1u);

        q35_step_req slice_req       = *req;
        slice_req.n_tokens           = T_slice;
        slice_req.n_outputs          = slice_n_out;
        slice_req.kv_slot_base       = slice_kv_slot_base;
        slice_req.n_kv_padded        = slice_n_kv_padded;
        slice_req.n_q_padded         = slice_n_q_padded;

        q35_io_layout slice_io       = *io;
        slice_io.tokens_off          = io->tokens_off   + u0 * (uint32_t) sizeof(int32_t);
        slice_io.pos_off             = io->pos_off      + u0 * (uint32_t) sizeof(int32_t);
        slice_io.pos_out_off         = io->pos_out_off  + out_begin * (uint32_t) sizeof(int32_t);
        slice_io.out_rows_off        = io->out_rows_off + out_begin * (uint32_t) sizeof(int32_t);
        slice_io.logits_off          = io->logits_off   + out_begin * Q35_N_VOCAB * (uint32_t) sizeof(float);

        env->req = &slice_req;
        env->io  = &slice_io;
        status   = q35_execute_ubatch(env, slice_max_slot);
        env->req = req;
        env->io  = io;
        if (status != Q35_STATUS_OK) {
            break;
        }
    }

    q35_spmd_end_step(ctx->spmd);
    return status;
}

typedef struct {
    uint64_t dst;
    uint64_t src;
    uint64_t size;
} q35_dma_mem_span;

typedef struct {
    struct htp_context *     ctx;
    const q35_dma_mem_span * spans;
    uint32_t                 n_spans;
} q35_dma_mem_ctx;

typedef struct {
    struct htp_context *     ctx;
    const q35_state_layout * sl;
    uint64_t                 state_addr;
    uint32_t                 usrc;
    uint32_t                 udst;
    uint32_t                 max_slot;
    int32_t                  p0;
    int32_t                  p1;
    const int32_t *          src_pos;
    uint8_t *                vtcm_scratch_base;
} q35_dma_kv_partial_ctx;

static void q35_dma_zero_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q35_dma_mem_ctx * mctx  = (const q35_dma_mem_ctx *) data;
    if (ith >= mctx->n_spans) {
        return;
    }
    struct htp_context *    ctx   = mctx->ctx;
    dma_queue *             dma_q = th->dma_q;

    const uint32_t chunk_cap = 65536u;
    uint8_t *      vtcm_zero = ctx->vtcm_base + (size_t) ith * chunk_cap;
    HVX_Vector *   vptr      = (HVX_Vector *) vtcm_zero;
    const HVX_Vector v0      = Q6_V_vzero();
    for (uint32_t v = 0; v < chunk_cap / 128u; ++v) {
        vptr[v] = v0;
    }

    // Prologue: push 16 dummy outputs to bound in-flight writes with a branch-free loop
    for (uint32_t k = 0u; k < 16u; ++k) {
        dma_queue_push(dma_q, dma_make_data(0u, vtcm_zero), 0u, 0u, 0u, 0u);
    }

    for (uint32_t r = ith; r < mctx->n_spans; r += nth) {
        uint64_t cur = mctx->spans[r].dst;
        uint64_t rem = mctx->spans[r].size;
        while (rem > 0u) {
            const uint32_t chunk = (rem > chunk_cap) ? chunk_cap : (uint32_t) rem;
            (void) dma_queue_pop(dma_q);
            dma_queue_push(dma_q, dma_make_data(cur, vtcm_zero), chunk, chunk, chunk, 1u);
            cur += chunk;
            rem -= chunk;
        }
    }
    dma_queue_flush(dma_q);
}

static void q35_dma_copy_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q35_dma_mem_ctx * mctx  = (const q35_dma_mem_ctx *) data;
    if (ith >= mctx->n_spans) {
        return;
    }
    struct htp_context *    ctx   = mctx->ctx;
    dma_queue *             dma_q = th->dma_q;

    const uint32_t chunk_cap = 65536u;
    uint8_t *      buf[2];
    buf[0] = ctx->vtcm_base + (size_t) ith * (2u * chunk_cap);
    buf[1] = buf[0] + chunk_cap;

    for (uint32_t r = ith; r < mctx->n_spans; r += nth) {
        const uint64_t dst_base = mctx->spans[r].dst;
        const uint64_t src_base = mctx->spans[r].src;
        const uint64_t total    = mctx->spans[r].size;
        if (total == 0u) {
            continue;
        }
        const uint64_t n_chunks = (total + chunk_cap - 1u) >> 16;
        const uint32_t c0_len   = (total > chunk_cap) ? chunk_cap : (uint32_t) total;

        // Prologue: dummy write on buf[1] + read chunk 0 into buf[0]
        dma_queue_push(dma_q, dma_make_data(0u, buf[1]), 0u, 0u, 0u, 0u);
        dma_queue_push(dma_q, dma_make_data(buf[0], src_base), c0_len, c0_len, c0_len, 1u);

        for (uint64_t c = 0u; c < n_chunks; ++c) {
            const uint64_t off = c * chunk_cap;
            const uint64_t rem = total - off;
            const uint32_t len = (rem > chunk_cap) ? chunk_cap : (uint32_t) rem;

            uint8_t * const free_buf = (uint8_t *) dma_queue_pop(dma_q).src;
            uint8_t * const cur_buf  = (uint8_t *) dma_queue_pop(dma_q).dst;

            dma_queue_push(dma_q, dma_make_data(dst_base + off, cur_buf), len, len, len, 1u);
            if (c + 1u < n_chunks) {
                const uint64_t next_off = (c + 1u) * chunk_cap;
                const uint64_t next_rem = total - next_off;
                const uint32_t next_len = (next_rem > chunk_cap) ? chunk_cap : (uint32_t) next_rem;
                dma_queue_push(dma_q, dma_make_data(free_buf, src_base + next_off), next_len, next_len, next_len, 1u);
            }
        }

        // Epilogue: drain final write
        (void) dma_queue_pop(dma_q);
    }
}

static inline __attribute__((always_inline)) void q35_dma_kv_partial_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        const bool           kv_is_q8) {
    const q35_dma_kv_partial_ctx * pctx  = (const q35_dma_kv_partial_ctx *) data;
    const q35_state_layout *       sl    = pctx->sl;
    dma_queue *                    dma_q = th->dma_q;

    const uint32_t slot_bytes   = (uint32_t) sl->kv_slot_bytes;
    const uint32_t d_slot_bytes = (uint32_t) sl->kvd_slot_bytes;
    uint8_t *      vtcm_buf     = pctx->vtcm_scratch_base + (size_t) ith * 65536u;

    for (uint32_t idx = ith; idx < 2u * Q35_N_ATTN_LAYERS; idx += nth) {
        const uint32_t a       = idx >> 1;
        const uint64_t kv_base = (idx & 1u) ? sl->v_base_off : sl->k_base_off;
        const uint64_t l_base  = pctx->state_addr + kv_base + (uint64_t) a * sl->kv_layer_bytes;
        const uint64_t dst_seq = l_base + (uint64_t) pctx->udst * sl->kv_seq_bytes;
        const uint64_t src_seq = l_base + (uint64_t) pctx->usrc * sl->kv_seq_bytes;

        const uint64_t kvd_base  = (idx & 1u) ? sl->vd_base_off : sl->kd_base_off;
        const uint64_t ld_base   = pctx->state_addr + kvd_base + (uint64_t) a * sl->kvd_layer_bytes;
        const uint64_t dst_d_seq = ld_base + (uint64_t) pctx->udst * sl->kvd_seq_bytes;
        const uint64_t src_d_seq = ld_base + (uint64_t) pctx->usrc * sl->kvd_seq_bytes;

        for (uint32_t hk = 0u; hk < Q35_ATTN_N_HEAD_KV; ++hk) {
            const uint64_t hk_off  = (uint64_t) hk * sl->kv_head_bytes;
            const uint64_t hkd_off = (uint64_t) hk * sl->kvd_head_bytes;
            for (uint32_t i = 0u; i < pctx->max_slot; ++i) {
                const int32_t pos = pctx->src_pos[i];
                if (pos >= pctx->p0 && (pctx->p1 < 0 || pos < pctx->p1)) {
                    const uint64_t slot_off = hk_off + (uint64_t) i * slot_bytes;
                    dma_sync_read(dma_q, vtcm_buf, (dma_addr_t) (src_seq + slot_off), slot_bytes);
                    dma_sync_write(dma_q, (dma_addr_t) (dst_seq + slot_off), vtcm_buf, slot_bytes);
                    if (kv_is_q8) {
                        const uint64_t d_off = hkd_off + (uint64_t) i * d_slot_bytes;
                        dma_sync_read(dma_q, vtcm_buf, (dma_addr_t) (src_d_seq + d_off), d_slot_bytes);
                        dma_sync_write(dma_q, (dma_addr_t) (dst_d_seq + d_off), vtcm_buf, d_slot_bytes);
                    }
                }
            }
        }
    }
}

static void q35_dma_kv_partial_q8_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_dma_kv_partial_worker_impl(th, nth, ith, data, true);
}

static void q35_dma_kv_partial_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_dma_kv_partial_worker_impl(th, nth, ith, data, false);
}

void q35_step_init_ops(
        q35_step_ops *           ops,
        const q35_weight_dir *   dir,
        const uint64_t *         weights_addrs,
        const q35_state_layout * sl,
        uint32_t                 flags) {
    memset(ops, 0, sizeof(*ops));
    ops->kv_is_q8 = (sl->kv_type == HTP_TYPE_Q8_0);
    ops->use_w8a8 = (flags & Q35_FLAG_FP16_HMX) == 0u;
    ops->kv_partial_worker = ops->kv_is_q8 ? (void *) q35_dma_kv_partial_q8_worker
                                           : (void *) q35_dma_kv_partial_f16_worker;

    switch (dir->tok_embd.type) {
        case HTP_TYPE_F16:  ops->tok_embd_dequant = hvx_dequantize_row_tiled_f16_f32;  break;
        case HTP_TYPE_Q8_0: ops->tok_embd_dequant = hvx_dequantize_row_tiled_q8_0_f32; break;
        case HTP_TYPE_Q4_0: ops->tok_embd_dequant = hvx_dequantize_row_tiled_q4_0_f32; break;
        case HTP_TYPE_Q4_1: ops->tok_embd_dequant = hvx_dequantize_row_tiled_q4_1_f32; break;
        case HTP_TYPE_Q6_K: ops->tok_embd_dequant = hvx_dequantize_row_tiled_q6_k_f32; break;
        default:            ops->tok_embd_dequant = NULL; break;
    }
    ops->tok_embd_w_data      = wt_data_addr(weights_addrs, &dir->tok_embd);
    ops->tok_embd_n_k_tiles   = Q35_N_EMBD >> q35_type_get_tile_k_shift((int) dir->tok_embd.type);
    ops->tok_embd_tile_size   = q35_type_get_tile_size((int) dir->tok_embd.type);
    ops->tok_embd_tile_stride = q35_type_get_tile_padded_size((int) dir->tok_embd.type);

    for (uint32_t il = 0u; il < Q35_N_LAYER; ++il) {
        const q35_layer_weights * lw = &dir->layers[il];
        ops->ffn_handoff_norm[il] =
            (ops->use_w8a8 &&
             htp_is_int_hmx_weight_type((int) lw->ffn_gate.type) &&
             htp_is_int_hmx_weight_type((int) lw->ffn_up.type) &&
             htp_is_int_hmx_weight_type((int) lw->ffn_down.type))
                ? &lw->post_attn_norm
                : NULL;
    }

    // Precomputed Q35_ROPE_FREQ_BASE^(-2*p/Q35_ATTN_N_ROT) for 1e7 and n_rot=64
    static const float k_theta_powers[32] = {
        1.0f, 0.604296386f, 0.365174115f, 0.220673412f,
        0.133352146f, 0.0805842206f, 0.0486967526f, 0.0294272713f,
        0.0177827943f, 0.0107460786f, 0.00649381615f, 0.0039241896f,
        0.00237137382f, 0.00143301254f, 0.000865964335f, 0.000523299095f,
        0.000316227757f, 0.0001910953f, 0.0001154782f, 6.97830619e-05f,
        4.21696495e-05f, 2.54829683e-05f, 1.5399266e-05f, 9.3057206e-06f,
        5.62341347e-06f, 3.39820826e-06f, 2.05352512e-06f, 1.24093776e-06f,
        7.49894184e-07f, 4.5315835e-07f, 2.73841977e-07f, 1.65481708e-07f,
    };
    memcpy(ops->theta_powers, k_theta_powers, sizeof(k_theta_powers));
}

uint32_t q35_execute_mem_op(q35_step_env * env) {
    if (env->n_npu > 1u && env->rank != 0u) {
        return Q35_STATUS_OK;
    }
    struct htp_context *     ctx  = env->ctx;
    const q35_step_req *     req  = env->req;
    const q35_state_layout * sl   = env->state_layout;
    const q35_io_layout *    io   = env->io;
    const uint64_t           base = env->state_addr;

    q35_stage_snap snap;
    stage_begin(env, &snap);

    uint32_t status = Q35_STATUS_OK;
    q35_spmd_begin_step(ctx->spmd);

    switch (req->mem_op) {
        case Q35_MEM_CLEAR: {
            // Zero recurrent GDN conv + ssm state only (untouched KV slots are masked by kv_pos == -1)
            const uint64_t recr_end = sl->ssm_base_off + (uint64_t) Q35_N_GDN_LAYERS * sl->ssm_layer_bytes;
            q35_dma_mem_span spans[Q35_N_HVX];
            const uint32_t   nth       = (ctx->n_hvx < Q35_N_HVX) ? ctx->n_hvx : Q35_N_HVX;
            const uint64_t   per_chunk = (((recr_end + nth - 1u) / nth) + 127ull) & ~127ull;
            uint32_t         n_spans   = 0u;
            uint64_t         cur_off   = 0u;
            for (uint32_t i = 0u; i < nth && cur_off < recr_end; ++i) {
                const uint64_t rem  = recr_end - cur_off;
                const uint64_t sz   = (rem > per_chunk) ? per_chunk : rem;
                spans[n_spans].dst  = base + cur_off;
                spans[n_spans].src  = 0u;
                spans[n_spans].size = sz;
                n_spans++;
                cur_off += sz;
            }
            q35_dma_mem_ctx mctx = { ctx, spans, n_spans };
            q35_spmd_run(ctx, q35_dma_zero_worker, &mctx, nth);
            break;
        }
        case Q35_MEM_SEQ_RM: {
            if (req->seq_src < 0 || (uint32_t) req->seq_src >= sl->n_seq_max) {
                status = Q35_STATUS_BAD_PARAM;
                break;
            }
            const uint32_t   s = (uint32_t) req->seq_src;
            q35_dma_mem_span spans[2u * Q35_N_GDN_LAYERS];
            uint32_t         n = 0u;
            for (uint32_t g = 0u; g < Q35_N_GDN_LAYERS; ++g) {
                spans[n].dst  = base + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) s * sl->conv_seq_bytes;
                spans[n].src  = 0u;
                spans[n].size = sl->conv_seq_bytes;
                n++;
                spans[n].dst  = base + sl->ssm_base_off + (uint64_t) g * sl->ssm_layer_bytes + (uint64_t) s * sl->ssm_seq_bytes;
                spans[n].src  = 0u;
                spans[n].size = sl->ssm_seq_bytes;
                n++;
            }
            q35_dma_mem_ctx mctx = { ctx, spans, n };
            q35_spmd_run(ctx, q35_dma_zero_worker, &mctx, ctx->n_hvx);
            break;
        }
        case Q35_MEM_SEQ_CP: {
            if (req->seq_src < 0 || req->seq_dst < 0 ||
                (uint32_t) req->seq_src >= sl->n_seq_max ||
                (uint32_t) req->seq_dst >= sl->n_seq_max) {
                status = Q35_STATUS_BAD_PARAM;
                break;
            }
            const uint32_t usrc = (uint32_t) req->seq_src;
            const uint32_t udst = (uint32_t) req->seq_dst;
            if (usrc == udst) {
                break;
            }

            q35_dma_mem_span spans[2u * Q35_N_GDN_LAYERS + 4u * Q35_N_ATTN_LAYERS];
            uint32_t         n = 0u;
            for (uint32_t g = 0u; g < Q35_N_GDN_LAYERS; ++g) {
                spans[n].dst  = base + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) udst * sl->conv_seq_bytes;
                spans[n].src  = base + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) usrc * sl->conv_seq_bytes;
                spans[n].size = sl->conv_seq_bytes;
                n++;
                spans[n].dst  = base + sl->ssm_base_off + (uint64_t) g * sl->ssm_layer_bytes + (uint64_t) udst * sl->ssm_seq_bytes;
                spans[n].src  = base + sl->ssm_base_off + (uint64_t) g * sl->ssm_layer_bytes + (uint64_t) usrc * sl->ssm_seq_bytes;
                spans[n].size = sl->ssm_seq_bytes;
                n++;
            }

            if (req->p0 == 0 && req->p1 < 0) {
                for (uint32_t a = 0u; a < Q35_N_ATTN_LAYERS; ++a) {
                    spans[n].dst  = base + sl->k_base_off + (uint64_t) a * sl->kv_layer_bytes + (uint64_t) udst * sl->kv_seq_bytes;
                    spans[n].src  = base + sl->k_base_off + (uint64_t) a * sl->kv_layer_bytes + (uint64_t) usrc * sl->kv_seq_bytes;
                    spans[n].size = sl->kv_seq_bytes;
                    n++;
                    spans[n].dst  = base + sl->v_base_off + (uint64_t) a * sl->kv_layer_bytes + (uint64_t) udst * sl->kv_seq_bytes;
                    spans[n].src  = base + sl->v_base_off + (uint64_t) a * sl->kv_layer_bytes + (uint64_t) usrc * sl->kv_seq_bytes;
                    spans[n].size = sl->kv_seq_bytes;
                    n++;
                    if (sl->kv_type == HTP_TYPE_Q8_0) {
                        spans[n].dst  = base + sl->kd_base_off + (uint64_t) a * sl->kvd_layer_bytes + (uint64_t) udst * sl->kvd_seq_bytes;
                        spans[n].src  = base + sl->kd_base_off + (uint64_t) a * sl->kvd_layer_bytes + (uint64_t) usrc * sl->kvd_seq_bytes;
                        spans[n].size = sl->kvd_seq_bytes;
                        n++;
                        spans[n].dst  = base + sl->vd_base_off + (uint64_t) a * sl->kvd_layer_bytes + (uint64_t) udst * sl->kvd_seq_bytes;
                        spans[n].src  = base + sl->vd_base_off + (uint64_t) a * sl->kvd_layer_bytes + (uint64_t) usrc * sl->kvd_seq_bytes;
                        spans[n].size = sl->kvd_seq_bytes;
                        n++;
                    }
                }
                q35_dma_mem_ctx mctx = { ctx, spans, n };
                q35_spmd_run(ctx, q35_dma_copy_worker, &mctx, ctx->n_hvx);
            } else {
                q35_dma_mem_ctx mctx = { ctx, spans, n };
                q35_spmd_run(ctx, q35_dma_copy_worker, &mctx, ctx->n_hvx);

                const uint32_t * max_slots = (const uint32_t *) (env->io_base + io->seq_max_slot_off);
                uint32_t         max_slot  = max_slots[usrc];
                if (max_slot > sl->seq_kv_cap) {
                    max_slot = sl->seq_kv_cap;
                }

                if (max_slot > 0u) {
                    const int32_t * src_pos = (const int32_t *) (env->io_base + io->seq_kv_pos_off +
                        (uint64_t) usrc * sl->seq_kv_cap * sizeof(int32_t));

                    q35_dma_kv_partial_ctx pctx = {
                        ctx,
                        sl,
                        base,
                        usrc,
                        udst,
                        max_slot,
                        req->p0,
                        req->p1,
                        src_pos,
                        ctx->vtcm_base,
                    };
                    q35_spmd_run(ctx, (q35_spmd_fn_t) env->step_ops->kv_partial_worker, &pctx, ctx->n_hvx);
                }
            }
            break;
        }
        default:
            status = Q35_STATUS_BAD_PARAM;
            break;
    }

    q35_spmd_end_step(ctx->spmd);
    if (status == Q35_STATUS_OK) {
        stage_end(env, &snap, Q35_STAGE_MEM_OP, -1, req->mem_op, 0u);
    }
    return status;
}

// -----------------------------------------------------------------------------
// Multi-NPU barrier and collective comm (merged from qwen35-comm.c)
// -----------------------------------------------------------------------------

#define Q35_FENCE_TIMEOUT 1000000000ull

static inline atomic_uint * q35_fence_slot(uint64_t comm_addr, uint32_t r) {
    return (atomic_uint *) (uintptr_t) (comm_addr + (uint64_t) r * Q35_COMM_FENCE_SLOT_BYTES);
}

static inline void q35_fence_write(atomic_uint * fence, uint32_t seq, uint32_t status) {
    atomic_store(&fence[1], status);
    atomic_store(&fence[0], seq);
    asm volatile ("syncht" : : : "memory");
    Q6_dccleaninva_A((void *) fence);
    asm volatile ("syncht" : : : "memory");
}

static inline void q35_fence_read(const atomic_uint * fence, uint32_t * seq, uint32_t * status) {
    Q6_dccleaninva_A((void *) fence);
    asm volatile ("syncht" : : : "memory");
    *seq    = atomic_load(&fence[0]);
    *status = atomic_load(&fence[1]);
}

uint32_t q35_npu_barrier(
        uint64_t   comm_addr,
        uint32_t   n_npu,
        uint32_t   rank,
        uint32_t * seq) {
    if (n_npu <= 1u) {
        return Q35_STATUS_OK;
    }

    const uint32_t next_seq = ++(*seq);
    atomic_uint *  my_fence = q35_fence_slot(comm_addr, rank);
    q35_fence_write(my_fence, next_seq, Q35_STATUS_OK);

    for (uint32_t r = 0u; r < n_npu; ++r) {
        if (r == rank) {
            continue;
        }
        const atomic_uint * peer_fence = q35_fence_slot(comm_addr, r);
        uint64_t            spins      = 0u;
        while (1) {
            uint32_t peer_seq    = 0u;
            uint32_t peer_status = 0u;
            q35_fence_read(peer_fence, &peer_seq, &peer_status);
            if ((int32_t) (peer_seq - next_seq) >= 0) {
                if (peer_status != Q35_STATUS_OK) {
                    q35_fence_write(my_fence, next_seq, peer_status);
                    return peer_status;
                }
                break;
            }
            if (++spins > Q35_FENCE_TIMEOUT) {
                FARF(ERROR, "qwen35-hexagon: barrier timeout rank=%u/%u waiting peer=%u seq=%u peer_seq=%u",
                     (unsigned) rank, (unsigned) n_npu, (unsigned) r, (unsigned) next_seq, (unsigned) peer_seq);
                q35_fence_write(my_fence, next_seq, Q35_STATUS_COMPUTE_ERR);
                return Q35_STATUS_COMPUTE_ERR;
            }
            hex_pause();
        }
    }
    asm volatile ("syncht" : : : "memory");
    return Q35_STATUS_OK;
}

void q35_npu_abort(
        uint64_t   comm_addr,
        uint32_t   rank,
        uint32_t * seq,
        uint32_t   status) {
    if (comm_addr == 0u || !seq) {
        return;
    }
    const uint32_t next_seq = ++(*seq);
    atomic_uint *  my_fence = q35_fence_slot(comm_addr, rank);
    q35_fence_write(my_fence, next_seq, (status != Q35_STATUS_OK) ? status : Q35_STATUS_COMPUTE_ERR);
}

uint32_t q35_comm_t1_allgather_slice(
        dma_queue *  dma_q,
        uint64_t     comm_addr,
        uint32_t     n_npu,
        uint32_t     rank,
        uint32_t *   seq,
        const void * vtcm_slice,
        size_t       slice_byte_off,
        size_t       slice_bytes,
        uint32_t *   out_slot) {
    if (n_npu <= 1u) {
        *out_slot = 0u;
        return Q35_STATUS_OK;
    }
    const uint32_t slot = (*seq + 1u) & 1u;
    if (slice_bytes > 0u) {
        const uint64_t dst = q35_comm_slot_addr(comm_addr, slot) + (uint64_t) slice_byte_off;
        dma_sync_write(dma_q, (dma_addr_t) dst, vtcm_slice, slice_bytes);
    }
    asm volatile ("syncht" : : : "memory");
    const uint32_t st = q35_npu_barrier(comm_addr, n_npu, rank, seq);
    *out_slot = slot;
    return st;
}

void q35_comm_t1_read_full(
        dma_queue * dma_q,
        uint64_t    comm_addr,
        uint32_t    slot,
        void *      vtcm_dst,
        size_t      total_bytes) {
    if (total_bytes == 0u) {
        return;
    }
    const uint64_t src = q35_comm_slot_addr(comm_addr, slot);
    dma_sync_read(dma_q, vtcm_dst, (dma_addr_t) src, total_bytes);
}
