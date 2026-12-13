#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"

#include "qwen4-npu.h"
#include "htp-base.h"
#include "hvx-ops.h"

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <stdatomic.h>
#include <string.h>

static void q4_dma_zero_ddr(struct htp_context * ctx, uint64_t dst_addr, uint64_t n_bytes) {
    if (n_bytes == 0u) {
        return;
    }
    const size_t       chunk_max = hex_align_down(hex_smin(ctx->vtcm_size, 512u * 1024u), 128u);
    const HVX_Vector   v_zero    = Q6_V_vzero();
    HVX_Vector *       vz        = (HVX_Vector *) ctx->vtcm_base;
    for (size_t i = 0u; i < chunk_max / 128u; ++i) {
        vz[i] = v_zero;
    }
    dma_queue * dq = ctx->dma[0];

    uint64_t off = 0u;
    while (off < n_bytes) {
        const size_t chunk = (size_t) ((n_bytes - off < chunk_max) ? (n_bytes - off) : chunk_max);
        dma_sync_write(dq, dst_addr + off, ctx->vtcm_base, chunk);
        off += chunk;
    }
}

static void q4_dma_copy_ddr(struct htp_context * ctx, uint64_t dst_addr, uint64_t src_addr, uint64_t n_bytes) {
    if (n_bytes == 0u || dst_addr == src_addr) {
        return;
    }
    const size_t chunk_max = hex_smin(ctx->vtcm_size, 512u * 1024u);
    dma_queue *  dq        = ctx->dma[0];

    uint64_t off = 0u;
    while (off < n_bytes) {
        const size_t chunk = (size_t) ((n_bytes - off < chunk_max) ? (n_bytes - off) : chunk_max);
        dma_sync_read(dq,  ctx->vtcm_base, src_addr + off, chunk);
        dma_sync_write(dq, dst_addr + off, ctx->vtcm_base, chunk);
        off += chunk;
    }
}

uint32_t q4_execute_step(q4_step_env * env) {
    struct htp_context *    ctx = env->ctx;
    const q4_weight_dir *   dir = env->dir;
    const q4_step_req *     req = env->req;
    const q4_state_layout * sl  = env->state_layout;
    const q4_io_layout *    io  = env->io;

    const uint32_t T = req->n_tokens;
    if (T == 0u || T > Q4_MAX_UBATCH || dir->n_layer == 0u || dir->n_layer > Q4_MAX_LAYER) {
        return Q4_STATUS_BAD_PARAM;
    }

    const bool use_fp16_hmx = env->use_fp16_hmx;
    const bool snap_enable  = (req->snap_enable != 0u);

    const uint64_t res_hc_addr   = env->scratch_addr + io->buf_res_hc_off;
    const uint64_t x_in_addr     = env->scratch_addr + io->buf_x_in_off;
    const uint64_t buf_a_addr    = env->scratch_addr + io->buf_a_off;
    const uint64_t buf_b_addr    = env->scratch_addr + io->buf_b_off;
    const uint64_t buf_c_addr    = env->scratch_addr + io->buf_c_off;
    const uint64_t buf_moe_addr  = env->scratch_addr + io->buf_moe_off;
    const uint64_t buf_s0_addr   = env->scratch_addr + io->buf_s0_off;
    const uint64_t kq_mask_addr  = env->scratch_addr + io->kq_mask_off;

    // HC inject buffer lives in the upper half of buf_s0 (T * 64 * 4 = 256 KB max; inj needs only T * 4 * 4 = 16 KB)
    const uint64_t inj_addr      = buf_s0_addr + (uint64_t) T * Q4_GDN_BA_DIM * sizeof(float);

    const uint64_t tok_embd_addr = (uint64_t) (uintptr_t) (env->io_base + io->tok_embd_in_off);
    const uint64_t ple_in_addr   = (uint64_t) (uintptr_t) (env->io_base + io->ple_in_off);
    const uint64_t logits_addr   = (uint64_t) (uintptr_t) (env->io_base + io->logits_off);
    const int32_t * pos_arr      = (const int32_t *) (env->io_base + io->pos_off);
    const int32_t * kv_pos_arr   = (const int32_t *) (env->io_base + io->kv_pos_off);
    const int32_t * out_rows_arr = (const int32_t *) (env->io_base + io->out_rows_off);
    q4_exp_doorbell * doorbell   = (q4_exp_doorbell *) (env->io_base + io->doorbell_off);
    uint32_t * prefill_hist      = (io->prefill_hist_off != 0u) ? (uint32_t *) (env->io_base + io->prefill_hist_off) : NULL;

    // Host zeroes q4_exp_doorbell before every step; keep NPU sequence counters in sync
    if (env->db_state != NULL) {
        memset(env->db_state, 0, sizeof(*env->db_state));
    }

    uint32_t status = Q4_STATUS_OK;
    q4_spmd_begin_step(ctx->spmd);

    // 1. Broadcast tok_embd[T, 2048] -> res_hc[T, 4, 2048]
    int rc = q4_hc_init(ctx, tok_embd_addr, res_hc_addr, T);
    if (rc != HTP_STATUS_OK) {
        status = Q4_STATUS_COMPUTE_ERR;
        goto done;
    }

    // 2. Build causal FP16 attention mask once for prefill (T > 4)
    q4_stage_snap st_snap;
    if (T > 4u && req->n_kv_padded > 0u) {
        q4_stage_begin(env, &st_snap);
        q4_build_kq_mask(ctx, pos_arr, kv_pos_arr, kq_mask_addr, T, req->n_q_padded, req->kv_slot_base + T, req->n_kv_padded);
        q4_stage_end(env, &st_snap, Q4_STAGE_KQ_MASK, -1, T, req->n_kv_padded);
    }

    // 3. Execute transformer layers 0 .. dir->n_layer - 1
    uint32_t gdn_idx  = 0u;
    uint32_t attn_idx = 0u;

    for (uint32_t il = 0u; il < dir->n_layer; ++il) {
        const q4_layer_weights * lw = &dir->layers[il];

        // blk.1 PLE (Per-Layer Embedding) gated dilated conv1d residual
        if (il == Q4_PLE_LAYER && dir->has_ple && lw->has_ple) {
            q4_stage_begin(env, &st_snap);
            if ((req->step_flags & Q4_FLAG_ASYNC_PLE) != 0u && doorbell != NULL) {
                uint32_t ple_st = 0u;
                for (;;) {
                    q4_db_inval_line((void *) &doorbell->ple_ready_seq, 128u);
                    ple_st = __atomic_load_n(&doorbell->ple_ready_seq, __ATOMIC_ACQUIRE);
                    if (ple_st != 0u) {
                        break;
                    }
                    hex_pause();
                }
                if (ple_st != 1u) {
                    FARF(ERROR, "qwen4-hexagon: async ple gather failed st=%u", ple_st);
                    status = Q4_STATUS_COMPUTE_ERR;
                    goto done;
                }
            }
            rc = q4_ple_execute(ctx, env->weights_addrs, lw, sl, env->state_addr,
                                ple_in_addr, res_hc_addr, x_in_addr,
                                buf_a_addr, buf_b_addr, buf_c_addr,
                                T, req->seq_id, snap_enable, req->snap_ring_idx, use_fp16_hmx);
            q4_stage_end(env, &st_snap, Q4_STAGE_PLE, (int16_t) il, T, 0u);
            if (rc != HTP_STATUS_OK) {
                FARF(ERROR, "qwen4-hexagon: ple failed il=%u T=%u rc=%d", il, T, rc);
                status = Q4_STATUS_COMPUTE_ERR;
                goto done;
            }
        }

        // Attention / GDN Hyper-Connections mix
        q4_stage_begin(env, &st_snap);
        rc = q4_hc_mix(ctx, env->weights_addrs,
                       &lw->hc_attn_norm, &lw->hc_attn_down_inj, &lw->hc_attn_up,
                       res_hc_addr, x_in_addr, inj_addr,
                       buf_a_addr, buf_b_addr, buf_c_addr,
                       T, true, use_fp16_hmx);
        q4_stage_end(env, &st_snap, Q4_STAGE_HC_MIX, (int16_t) il, T, 0u);
        if (rc != HTP_STATUS_OK) {
            FARF(ERROR, "qwen4-hexagon: hc_attn failed il=%u T=%u rc=%d", il, T, rc);
            status = Q4_STATUS_COMPUTE_ERR;
            goto done;
        }

        q4_stage_begin(env, &st_snap);
        if (lw->is_gdn) {
            rc = q4_gdn_layer(ctx, env->weights_addrs, lw, sl, env->state_addr,
                              x_in_addr, inj_addr, res_hc_addr,
                              buf_a_addr, buf_b_addr, buf_c_addr, buf_s0_addr,
                              gdn_idx, T, req->seq_id, snap_enable, req->snap_ring_idx, use_fp16_hmx,
                              env->comm_addr, env->comm_slot_bytes, env->n_npu, env->rank, env->comm_seq);
            q4_stage_end(env, &st_snap, Q4_STAGE_GDN, (int16_t) il, T, gdn_idx);
            gdn_idx++;
        } else {
            rc = q4_attn_layer(ctx, env->weights_addrs, lw, sl, env->attn_ops, env->state_addr,
                               x_in_addr, inj_addr, res_hc_addr,
                               buf_a_addr, buf_b_addr, buf_c_addr, kq_mask_addr,
                               pos_arr, kv_pos_arr,
                               attn_idx, T, req->seq_id, req->kv_slot_base, req->n_kv_padded, use_fp16_hmx,
                               env->comm_addr, env->comm_slot_bytes, env->n_npu, env->rank, env->comm_seq);
            q4_stage_end(env, &st_snap, Q4_STAGE_ATTN, (int16_t) il, T, attn_idx);
            attn_idx++;
        }
        if (rc != HTP_STATUS_OK) {
            FARF(ERROR, "qwen4-hexagon: %s failed il=%u T=%u rc=%d", lw->is_gdn ? "gdn" : "attn", il, T, rc);
            status = Q4_STATUS_COMPUTE_ERR;
            goto done;
        }

        // MoE Hyper-Connections mix
        q4_stage_begin(env, &st_snap);
        rc = q4_hc_mix(ctx, env->weights_addrs,
                       &lw->hc_ffn_norm, &lw->hc_ffn_down_inj, &lw->hc_ffn_up,
                       res_hc_addr, x_in_addr, inj_addr,
                       buf_a_addr, buf_b_addr, buf_c_addr,
                       T, true, use_fp16_hmx);
        q4_stage_end(env, &st_snap, Q4_STAGE_HC_MIX, (int16_t) il, T, 1u);
        if (rc != HTP_STATUS_OK) {
            FARF(ERROR, "qwen4-hexagon: hc_ffn failed il=%u T=%u rc=%d", il, T, rc);
            status = Q4_STATUS_COMPUTE_ERR;
            goto done;
        }

        // MoE (256 experts, top-8 + shared expert)
        rc = q4_moe_layer(ctx, env->weights_addrs, lw, &lw->exp, &env->exp_plans[il],
                          doorbell, env->db_state,
                          env->exp_slab_addrs, env->exp_units_per_slab, env->exp_ring_addrs, 0u,
                          req->exp_mode, env->exp_slot_stride,
                          env->exp_layer_unit_base[il], env->exp_layer_unit_step[il],
                          prefill_hist, dir->expert_weights_scale,
                          x_in_addr, inj_addr, res_hc_addr,
                          buf_a_addr, buf_b_addr, buf_c_addr, buf_moe_addr,
                          il, T, use_fp16_hmx,
                          env->comm_addr, env->comm_slot_bytes, env->n_npu, env->rank, env->comm_seq,
                          env);
        if (rc != HTP_STATUS_OK) {
            FARF(ERROR, "qwen4-hexagon: moe failed il=%u T=%u rc=%d", il, T, rc);
            status = Q4_STATUS_COMPUTE_ERR;
            goto done;
        }
    }

    // 4. Save h_nextn (rank 0) and post-prefill GDN/PLE rollback snapshot (all ranks) when model has MTP
    if (dir->has_mtp && sl->h_nextn_seq_bytes > 0u) {
        if (env->rank == 0u) {
            const uint64_t h_seq_base = env->state_addr + sl->h_nextn_base_off + (uint64_t) req->seq_id * sl->h_nextn_seq_bytes;
            const size_t   hc_row_b   = Q4_HC_DIM * sizeof(__fp16);
            dma_queue *    dq         = ctx->dma[0];

            if (snap_enable) {
                for (uint32_t t = 0u; t < T; ++t) {
                    const uint32_t slot = (req->snap_ring_idx + t) % Q4_GDN_SNAP_SLOTS;
                    dma_sync_read(dq,  ctx->vtcm_base, res_hc_addr + (uint64_t) t * hc_row_b, hc_row_b);
                    dma_sync_write(dq, h_seq_base + (uint64_t) slot * hc_row_b, ctx->vtcm_base, hc_row_b);
                }
            } else {
                const uint32_t slot = req->snap_ring_idx % Q4_GDN_SNAP_SLOTS;
                dma_sync_read(dq,  ctx->vtcm_base, res_hc_addr + (uint64_t) (T - 1u) * hc_row_b, hc_row_b);
                dma_sync_write(dq, h_seq_base + (uint64_t) slot * hc_row_b, ctx->vtcm_base, hc_row_b);
            }
        }

        // Snapshot final GDN + PLE state on every rank so mem_seq_rm can roll back to prompt_len - 1
        if (!snap_enable && sl->snap_slot_bytes > 0u) {
            const uint32_t slot = req->snap_ring_idx % Q4_GDN_SNAP_SLOTS;
            const uint64_t st   = env->state_addr;
            const uint32_t s    = req->seq_id;
            for (uint32_t g = 0u; g < sl->n_gdn_layers; ++g) {
                const uint64_t src_ssm  = st + sl->ssm_base_off  + (uint64_t) g * sl->ssm_layer_bytes  + (uint64_t) s * sl->ssm_seq_bytes;
                const uint64_t src_conv = st + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) s * sl->conv_seq_bytes;
                q4_dma_copy_ddr(ctx, q4_snap_gdn_ssm_addr(st, sl, s, slot, g),  src_ssm,  sl->ssm_seq_bytes);
                q4_dma_copy_ddr(ctx, q4_snap_gdn_conv_addr(st, sl, s, slot, g), src_conv, sl->conv_seq_bytes);
            }
            if (sl->ple_conv_seq_bytes > 0u) {
                const uint64_t src_ple = st + sl->ple_conv_base_off + (uint64_t) s * sl->ple_conv_seq_bytes;
                q4_dma_copy_ddr(ctx, q4_snap_ple_conv_addr(st, sl, s, slot), src_ple, sl->ple_conv_seq_bytes);
            }
        }
    }

    // 5. Final output_hc + lm_head for requested output rows
    if (req->n_outputs > 0u) {
        q4_stage_begin(env, &st_snap);
        const uint32_t n_out    = hex_smin(req->n_outputs, Q4_MAX_OUTPUTS_PER_STEP);
        const size_t   hc_row_b = Q4_HC_DIM * sizeof(__fp16);
        dma_queue *    dq       = ctx->dma[0];

        // Gather selected output rows into buf_moe_addr (disjoint from buf_a/b/c used by q4_hc_head)
        const uint64_t out_hc_addr = buf_moe_addr;
        for (uint32_t o = 0u; o < n_out; ++o) {
            uint32_t row_idx = (uint32_t) out_rows_arr[o];
            if (row_idx >= T) {
                row_idx = T - 1u;
            }
            dma_sync_read(dq,  ctx->vtcm_base, res_hc_addr + (uint64_t) row_idx * hc_row_b, hc_row_b);
            dma_sync_write(dq, out_hc_addr + (uint64_t) o * hc_row_b, ctx->vtcm_base, hc_row_b);
        }

        rc = q4_hc_head(ctx, env->weights_addrs,
                        &dir->output_norm, &dir->output_hc_down, &dir->output_hc_up,
                        out_hc_addr, x_in_addr,
                        buf_a_addr, buf_b_addr, buf_c_addr,
                        n_out, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            status = Q4_STATUS_COMPUTE_ERR;
            goto done;
        }

        if (env->n_npu > 1u && (dir->lm_head.flags & Q4_BUF_TILED) != 0u &&
            (dir->lm_head.ne1 % (env->n_npu * 32u)) == 0u) {
            const uint32_t v_count = dir->lm_head.ne1 / env->n_npu;
            const uint32_t v_start = env->rank * v_count;
            if (n_out == 1u) {
                rc = q4_linear_f16_slice(
                    ctx, x_in_addr,
                    env->weights_addrs[dir->lm_head.slab_idx] + dir->lm_head.off,
                    dir->lm_head.type, dir->lm_head.flags,
                    logits_addr + (uint64_t) v_start * sizeof(float),
                    1u, dir->lm_head.ne0, v_start, v_count, true, use_fp16_hmx);
            } else {
                const size_t x_row_b = (size_t) dir->lm_head.ne0 * sizeof(__fp16);
                rc = HTP_STATUS_OK;
                for (uint32_t o = 0u; o < n_out && rc == HTP_STATUS_OK; ++o) {
                    rc = q4_linear_f16_slice(
                        ctx, x_in_addr + (uint64_t) o * x_row_b,
                        env->weights_addrs[dir->lm_head.slab_idx] + dir->lm_head.off,
                        dir->lm_head.type, dir->lm_head.flags,
                        logits_addr + ((uint64_t) o * dir->lm_head.ne1 + v_start) * sizeof(float),
                        1u, dir->lm_head.ne0, v_start, v_count, true, use_fp16_hmx);
                }
            }
            if (rc != HTP_STATUS_OK) {
                status = Q4_STATUS_COMPUTE_ERR;
                goto done;
            }
            if (snap_enable && dir->has_mtp && dir->mtp.present && req->mtp_n_draft_max > 0u && req->n_outputs == T) {
                asm volatile ("syncht" : : : "memory");
                if (q4_npu_barrier(env->comm_addr, env->n_npu, env->rank, env->comm_seq) != Q4_STATUS_OK) {
                    status = Q4_STATUS_COMPUTE_ERR;
                    goto done;
                }
            }
        } else {
            rc = q4_linear_desc(ctx, env->weights_addrs, &dir->lm_head, x_in_addr, logits_addr, n_out, true, use_fp16_hmx);
            if (rc != HTP_STATUS_OK) {
                status = Q4_STATUS_COMPUTE_ERR;
                goto done;
            }
        }
        q4_stage_end(env, &st_snap, Q4_STAGE_LM_HEAD, -1, n_out, 0u);
    }

    // 6. Populate blk.40 KV cache after a prefill chunk, or run fused MTP pre-draft after decode/verify
    if (env->rank == 0u) {
        if (!snap_enable && dir->has_mtp && dir->mtp.present && T > 1u) {
            rc = q4_mtp_prefill_catchup(env, req->mtp_pos0);
            if (rc != HTP_STATUS_OK) {
                FARF(ERROR, "qwen4-hexagon: mtp prefill catchup failed T=%u rc=%d", T, rc);
                status = Q4_STATUS_COMPUTE_ERR;
                goto done;
            }
        } else if (snap_enable && dir->has_mtp && dir->mtp.present && req->mtp_n_draft_max > 0u && req->n_outputs == T) {
            rc = q4_mtp_fused_predraft(env);
            if (rc != HTP_STATUS_OK) {
                FARF(ERROR, "qwen4-hexagon: mtp fused predraft failed T=%u rc=%d", T, rc);
                status = Q4_STATUS_COMPUTE_ERR;
                goto done;
            }
        }
    }

done:
    q4_spmd_end_step(ctx->spmd);

    // Signal step_done_seq to Host expert server thread on both success and error
    if (doorbell != NULL && env->rank == 0u) {
        const uint32_t done_seq = __atomic_load_n(&doorbell->step_done_seq, __ATOMIC_RELAXED) + 1u;
        __atomic_store_n(&doorbell->step_done_seq, done_seq, __ATOMIC_RELEASE);
        q4_db_flush_line((void *) &doorbell->ring_done_seq[0], 128u);
    }

    return status;
}

uint32_t q4_execute_mem_op(q4_step_env * env) {
    struct htp_context *    ctx = env->ctx;
    const q4_step_req *     req = env->req;
    const q4_state_layout * sl  = env->state_layout;
    const uint64_t          st  = env->state_addr;

    if (req->mem_op == Q4_MEM_CLEAR) {
        const uint32_t s_begin = (req->seq_src < 0) ? 0u : (uint32_t) req->seq_src;
        const uint32_t s_end   = (req->seq_src < 0) ? sl->n_seq_max : (s_begin + 1u);
        if (s_end > sl->n_seq_max) {
            return Q4_STATUS_BAD_PARAM;
        }

        for (uint32_t s = s_begin; s < s_end; ++s) {
            for (uint32_t g = 0u; g < sl->n_gdn_layers; ++g) {
                q4_dma_zero_ddr(ctx, st + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) s * sl->conv_seq_bytes, sl->conv_seq_bytes);
                q4_dma_zero_ddr(ctx, st + sl->ssm_base_off  + (uint64_t) g * sl->ssm_layer_bytes  + (uint64_t) s * sl->ssm_seq_bytes,  sl->ssm_seq_bytes);
            }
            if (sl->ple_conv_seq_bytes > 0u) {
                q4_dma_zero_ddr(ctx, st + sl->ple_conv_base_off + (uint64_t) s * sl->ple_conv_seq_bytes, sl->ple_conv_seq_bytes);
            }
            if (sl->h_nextn_seq_bytes > 0u) {
                q4_dma_zero_ddr(ctx, st + sl->h_nextn_base_off + (uint64_t) s * sl->h_nextn_seq_bytes, sl->h_nextn_seq_bytes);
            }
        }
        return Q4_STATUS_OK;
    }

    if (req->mem_op == Q4_MEM_SEQ_RM) {
        if (req->seq_src < 0 || (uint32_t) req->seq_src >= sl->n_seq_max) {
            return Q4_STATUS_BAD_PARAM;
        }
        const uint32_t s = (uint32_t) req->seq_src;

        // Full sequence clear when p0 <= 0 and p1 < 0: zero recurrent state only
        if (req->p0 <= 0 && req->p1 < 0) {
            for (uint32_t g = 0u; g < sl->n_gdn_layers; ++g) {
                q4_dma_zero_ddr(ctx, st + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) s * sl->conv_seq_bytes, sl->conv_seq_bytes);
                q4_dma_zero_ddr(ctx, st + sl->ssm_base_off  + (uint64_t) g * sl->ssm_layer_bytes  + (uint64_t) s * sl->ssm_seq_bytes,  sl->ssm_seq_bytes);
            }
            if (sl->ple_conv_seq_bytes > 0u) {
                q4_dma_zero_ddr(ctx, st + sl->ple_conv_base_off + (uint64_t) s * sl->ple_conv_seq_bytes, sl->ple_conv_seq_bytes);
            }
            if (sl->h_nextn_seq_bytes > 0u) {
                q4_dma_zero_ddr(ctx, st + sl->h_nextn_base_off + (uint64_t) s * sl->h_nextn_seq_bytes, sl->h_nextn_seq_bytes);
            }
            return Q4_STATUS_OK;
        }

        // O(1) GDN + PLE rollback from snapshot slot when snap_slot_bytes > 0
        if (sl->snap_slot_bytes > 0u) {
            const uint32_t slot = req->snap_ring_idx % Q4_GDN_SNAP_SLOTS;

            for (uint32_t g = 0u; g < sl->n_gdn_layers; ++g) {
                const uint64_t dst_ssm  = st + sl->ssm_base_off  + (uint64_t) g * sl->ssm_layer_bytes  + (uint64_t) s * sl->ssm_seq_bytes;
                const uint64_t dst_conv = st + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) s * sl->conv_seq_bytes;
                q4_dma_copy_ddr(ctx, dst_ssm,  q4_snap_gdn_ssm_addr(st, sl, s, slot, g),  sl->ssm_seq_bytes);
                q4_dma_copy_ddr(ctx, dst_conv, q4_snap_gdn_conv_addr(st, sl, s, slot, g), sl->conv_seq_bytes);
            }
            if (sl->ple_conv_seq_bytes > 0u) {
                const uint64_t dst_ple = st + sl->ple_conv_base_off + (uint64_t) s * sl->ple_conv_seq_bytes;
                q4_dma_copy_ddr(ctx, dst_ple, q4_snap_ple_conv_addr(st, sl, s, slot), sl->ple_conv_seq_bytes);
            }
        }
        return Q4_STATUS_OK;
    }

    if (req->mem_op == Q4_MEM_SEQ_CP) {
        if (req->seq_src < 0 || req->seq_dst < 0 ||
            (uint32_t) req->seq_src >= sl->n_seq_max || (uint32_t) req->seq_dst >= sl->n_seq_max) {
            return Q4_STATUS_BAD_PARAM;
        }
        const uint32_t s_src = (uint32_t) req->seq_src;
        const uint32_t s_dst = (uint32_t) req->seq_dst;
        if (s_src == s_dst) {
            return Q4_STATUS_OK;
        }

        for (uint32_t g = 0u; g < sl->n_gdn_layers; ++g) {
            q4_dma_copy_ddr(ctx,
                            st + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) s_dst * sl->conv_seq_bytes,
                            st + sl->conv_base_off + (uint64_t) g * sl->conv_layer_bytes + (uint64_t) s_src * sl->conv_seq_bytes,
                            sl->conv_seq_bytes);
            q4_dma_copy_ddr(ctx,
                            st + sl->ssm_base_off + (uint64_t) g * sl->ssm_layer_bytes + (uint64_t) s_dst * sl->ssm_seq_bytes,
                            st + sl->ssm_base_off + (uint64_t) g * sl->ssm_layer_bytes + (uint64_t) s_src * sl->ssm_seq_bytes,
                            sl->ssm_seq_bytes);
        }
        if (sl->ple_conv_seq_bytes > 0u) {
            q4_dma_copy_ddr(ctx,
                            st + sl->ple_conv_base_off + (uint64_t) s_dst * sl->ple_conv_seq_bytes,
                            st + sl->ple_conv_base_off + (uint64_t) s_src * sl->ple_conv_seq_bytes,
                            sl->ple_conv_seq_bytes);
        }
        for (uint32_t a = 0u; a < sl->n_attn_layers; ++a) {
            q4_dma_copy_ddr(ctx,
                            st + sl->k_base_off  + (uint64_t) a * sl->kv_layer_bytes  + (uint64_t) s_dst * sl->kv_seq_bytes,
                            st + sl->k_base_off  + (uint64_t) a * sl->kv_layer_bytes  + (uint64_t) s_src * sl->kv_seq_bytes,
                            sl->kv_seq_bytes);
            q4_dma_copy_ddr(ctx,
                            st + sl->v_base_off  + (uint64_t) a * sl->kv_layer_bytes  + (uint64_t) s_dst * sl->kv_seq_bytes,
                            st + sl->v_base_off  + (uint64_t) a * sl->kv_layer_bytes  + (uint64_t) s_src * sl->kv_seq_bytes,
                            sl->kv_seq_bytes);
            q4_dma_copy_ddr(ctx,
                            st + sl->kd_base_off + (uint64_t) a * sl->kvd_layer_bytes + (uint64_t) s_dst * sl->kvd_seq_bytes,
                            st + sl->kd_base_off + (uint64_t) a * sl->kvd_layer_bytes + (uint64_t) s_src * sl->kvd_seq_bytes,
                            sl->kvd_seq_bytes);
            q4_dma_copy_ddr(ctx,
                            st + sl->vd_base_off + (uint64_t) a * sl->kvd_layer_bytes + (uint64_t) s_dst * sl->kvd_seq_bytes,
                            st + sl->vd_base_off + (uint64_t) a * sl->kvd_layer_bytes + (uint64_t) s_src * sl->kvd_seq_bytes,
                            sl->kvd_seq_bytes);
            if (sl->idx_raw_seq_bytes > 0u) {
                q4_dma_copy_ddr(ctx,
                                st + sl->idx_raw_base_off + ((uint64_t) a * sl->n_seq_max + s_dst) * sl->idx_raw_seq_bytes,
                                st + sl->idx_raw_base_off + ((uint64_t) a * sl->n_seq_max + s_src) * sl->idx_raw_seq_bytes,
                                sl->idx_raw_seq_bytes);
            }
            if (sl->idx_pool_seq_bytes > 0u) {
                q4_dma_copy_ddr(ctx,
                                st + sl->idx_pool_base_off + ((uint64_t) a * sl->n_seq_max + s_dst) * sl->idx_pool_seq_bytes,
                                st + sl->idx_pool_base_off + ((uint64_t) a * sl->n_seq_max + s_src) * sl->idx_pool_seq_bytes,
                                sl->idx_pool_seq_bytes);
            }
        }
        if (sl->snap_seq_bytes > 0u) {
            q4_dma_copy_ddr(ctx,
                            st + sl->snap_base_off + (uint64_t) s_dst * sl->snap_seq_bytes,
                            st + sl->snap_base_off + (uint64_t) s_src * sl->snap_seq_bytes,
                            sl->snap_seq_bytes);
        }
        if (sl->h_nextn_seq_bytes > 0u) {
            q4_dma_copy_ddr(ctx,
                            st + sl->h_nextn_base_off + (uint64_t) s_dst * sl->h_nextn_seq_bytes,
                            st + sl->h_nextn_base_off + (uint64_t) s_src * sl->h_nextn_seq_bytes,
                            sl->h_nextn_seq_bytes);
        }
        return Q4_STATUS_OK;
    }

    return Q4_STATUS_BAD_PARAM;
}

// ---------------------------------------------------------------------------
// Multi-NPU barrier and collective communication
// ---------------------------------------------------------------------------

#define Q4_FENCE_TIMEOUT 1000000000ull

static inline atomic_uint * q4_fence_slot(uint64_t comm_addr, uint32_t r) {
    return (atomic_uint *) (uintptr_t) (comm_addr + (uint64_t) r * Q4_COMM_FENCE_SLOT_BYTES);
}

static inline void q4_fence_write(atomic_uint * fence, uint32_t seq, uint32_t status) {
    atomic_store(&fence[1], status);
    atomic_store(&fence[0], seq);
    asm volatile ("syncht" : : : "memory");
    Q6_dccleaninva_A((void *) fence);
    asm volatile ("syncht" : : : "memory");
}

static inline void q4_fence_read(const atomic_uint * fence, uint32_t * seq, uint32_t * status) {
    Q6_dccleaninva_A((void *) fence);
    asm volatile ("syncht" : : : "memory");
    *seq    = atomic_load(&fence[0]);
    *status = atomic_load(&fence[1]);
}

uint32_t q4_npu_barrier(
        uint64_t   comm_addr,
        uint32_t   n_npu,
        uint32_t   rank,
        uint32_t * seq) {
    if (n_npu <= 1u || comm_addr == 0u || seq == NULL) {
        return Q4_STATUS_OK;
    }

    const uint32_t next_seq = ++(*seq);
    atomic_uint *  my_fence = q4_fence_slot(comm_addr, rank);
    q4_fence_write(my_fence, next_seq, Q4_STATUS_OK);

    for (uint32_t r = 0u; r < n_npu; ++r) {
        if (r == rank) {
            continue;
        }
        const atomic_uint * peer_fence = q4_fence_slot(comm_addr, r);
        uint64_t            spins      = 0u;
        while (1) {
            uint32_t peer_seq    = 0u;
            uint32_t peer_status = 0u;
            q4_fence_read(peer_fence, &peer_seq, &peer_status);
            if ((int32_t) (peer_seq - next_seq) >= 0) {
                if (peer_status != Q4_STATUS_OK) {
                    q4_fence_write(my_fence, next_seq, peer_status);
                    return peer_status;
                }
                break;
            }
            if (++spins > Q4_FENCE_TIMEOUT) {
                FARF(ERROR, "qwen4-hexagon: barrier timeout rank=%u/%u waiting peer=%u seq=%u peer_seq=%u",
                     (unsigned) rank, (unsigned) n_npu, (unsigned) r, (unsigned) next_seq, (unsigned) peer_seq);
                q4_fence_write(my_fence, next_seq, Q4_STATUS_COMPUTE_ERR);
                return Q4_STATUS_COMPUTE_ERR;
            }
            hex_pause();
        }
    }
    asm volatile ("syncht" : : : "memory");
    return Q4_STATUS_OK;
}

int q4_comm_allgather_rows(
        struct htp_context * ctx,
        uint64_t             comm_addr,
        uint64_t             comm_slot_bytes,
        uint32_t             n_npu,
        uint32_t             rank,
        uint32_t *           seq,
        uint64_t             dst_ddr,
        uint32_t             T,
        uint32_t             total_row_bytes,
        uint32_t             slice_byte_off,
        uint32_t             slice_bytes) {
    if (n_npu <= 1u || comm_addr == 0u || seq == NULL || T == 0u ||
        slice_bytes == 0u || total_row_bytes == 0u) {
        return HTP_STATUS_OK;
    }

    const uint64_t total_bytes = (uint64_t) T * total_row_bytes;
    if (total_bytes > comm_slot_bytes) {
        FARF(ERROR, "qwen4-hexagon: allgather overflow total=%llu slot=%llu",
             (unsigned long long) total_bytes, (unsigned long long) comm_slot_bytes);
        return HTP_STATUS_INTERNAL_ERR;
    }

    const uint32_t slot      = (*seq + 1u) & 1u;
    const uint64_t slot_base = comm_addr + Q4_COMM_DATA_OFF + (uint64_t) slot * comm_slot_bytes;
    dma_queue *    dq        = ctx->dma[0];

    uint32_t max_rows = (uint32_t) (ctx->vtcm_size / slice_bytes);
    if (max_rows == 0u) {
        FARF(ERROR, "qwen4-hexagon: allgather slice_bytes=%u exceeds vtcm=%zu",
             (unsigned) slice_bytes, ctx->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    if (max_rows > T) {
        max_rows = T;
    }
    if (max_rows > DMA_MAX_NROWS) {
        max_rows = DMA_MAX_NROWS;
    }

    for (uint32_t t0 = 0u; t0 < T; t0 += max_rows) {
        const uint32_t nt          = hex_smin(max_rows, T - t0);
        const size_t   chunk_bytes = (size_t) nt * slice_bytes;
        dma_sync_read(dq, ctx->vtcm_base, dst_ddr + (uint64_t) t0 * slice_bytes, chunk_bytes);
        dma_queue_push(dq,
                       dma_make_data(slot_base + (uint64_t) t0 * total_row_bytes + slice_byte_off,
                                     ctx->vtcm_base),
                       total_row_bytes, slice_bytes, slice_bytes, nt);
        dma_queue_flush(dq);
    }

    asm volatile ("syncht" : : : "memory");
    if (q4_npu_barrier(comm_addr, n_npu, rank, seq) != Q4_STATUS_OK) {
        return HTP_STATUS_INTERNAL_ERR;
    }

    const size_t chunk_max = hex_smin(ctx->vtcm_size, 512u * 1024u);
    for (uint64_t off = 0u; off < total_bytes; off += chunk_max) {
        const size_t chunk = (size_t) ((total_bytes - off < chunk_max) ? (total_bytes - off) : chunk_max);
        dma_sync_read(dq,  ctx->vtcm_base, slot_base + off, chunk);
        dma_sync_write(dq, dst_ddr   + off, ctx->vtcm_base, chunk);
    }

    return HTP_STATUS_OK;
}

int q4_comm_allreduce_f32(
        struct htp_context * ctx,
        uint64_t             comm_addr,
        uint64_t             comm_slot_bytes,
        uint32_t             n_npu,
        uint32_t             rank,
        uint32_t *           seq,
        uint64_t             ddr_addr,
        float *              vtcm_ptr,
        uint32_t             T,
        uint32_t             n_elems) {
    if (n_npu <= 1u || comm_addr == 0u || seq == NULL || T == 0u || n_elems == 0u) {
        return HTP_STATUS_OK;
    }

    const size_t rank_bytes = (size_t) T * n_elems * sizeof(float);
    if ((uint64_t) n_npu * rank_bytes > comm_slot_bytes) {
        FARF(ERROR, "qwen4-hexagon: allreduce overflow n_npu=%u rank_bytes=%zu slot=%llu",
             (unsigned) n_npu, rank_bytes, (unsigned long long) comm_slot_bytes);
        return HTP_STATUS_INTERNAL_ERR;
    }

    const uint32_t slot      = (*seq + 1u) & 1u;
    const uint64_t slot_base = comm_addr + Q4_COMM_DATA_OFF + (uint64_t) slot * comm_slot_bytes;
    dma_queue *    dq        = ctx->dma[0];

    if (vtcm_ptr != NULL) {
        dma_sync_write(dq, slot_base + (uint64_t) rank * rank_bytes, vtcm_ptr, rank_bytes);
        asm volatile ("syncht" : : : "memory");
        if (q4_npu_barrier(comm_addr, n_npu, rank, seq) != Q4_STATUS_OK) {
            return HTP_STATUS_INTERNAL_ERR;
        }

        uint8_t *       peer_base  = (uint8_t *) vtcm_ptr + hex_align_up(rank_bytes, 128u);
        const uintptr_t vtcm_end   = (uintptr_t) (ctx->vtcm_base + ctx->vtcm_size);
        const size_t    peer_avail = ((uintptr_t) peer_base < vtcm_end) ? (size_t) (vtcm_end - (uintptr_t) peer_base) : 0u;
        const size_t    chunk_max  = hex_align_down(peer_avail, 128u);
        if (chunk_max == 0u) {
            FARF(ERROR, "qwen4-hexagon: allreduce vtcm scratch too small");
            return HTP_STATUS_VTCM_TOO_SMALL;
        }

        float * peer_buf = (float *) peer_base;
        for (size_t off = 0u; off < rank_bytes; off += chunk_max) {
            const size_t chunk  = hex_smin(chunk_max, rank_bytes - off);
            float *      dst_f  = (float *) ((uint8_t *) vtcm_ptr + off);
            const size_t n_vecs = chunk / 128u;
            const size_t n_f32  = chunk / sizeof(float);

            dma_sync_read(dq, dst_f, slot_base + off, chunk);
            for (uint32_t r = 1u; r < n_npu; ++r) {
                dma_sync_read(dq, peer_buf, slot_base + (uint64_t) r * rank_bytes + off, chunk);
                HVX_Vector *       vd = (HVX_Vector *) dst_f;
                const HVX_Vector * vp = (const HVX_Vector *) peer_buf;
                for (size_t v = 0u; v < n_vecs; ++v) {
                    vd[v] = hvx_vec_add_f32_f32(vd[v], vp[v]);
                }
                const size_t tail_f32 = n_f32 - n_vecs * 32u;
                if (tail_f32 > 0u) {
                    float *      dt = dst_f + n_vecs * 32u;
                    const float * pt = peer_buf + n_vecs * 32u;
                    hvx_vec_store_u(dt, tail_f32 * sizeof(float),
                                    hvx_vec_add_f32_f32(hvx_vmemu(dt), hvx_vmemu(pt)));
                }
            }
        }
        return HTP_STATUS_OK;
    }

    const size_t w_chunk = hex_align_down(hex_smin(ctx->vtcm_size, 512u * 1024u), 128u);
    for (size_t off = 0u; off < rank_bytes; off += w_chunk) {
        const size_t chunk = hex_smin(w_chunk, rank_bytes - off);
        dma_sync_read(dq,  ctx->vtcm_base, ddr_addr + off, chunk);
        dma_sync_write(dq, slot_base + (uint64_t) rank * rank_bytes + off, ctx->vtcm_base, chunk);
    }

    asm volatile ("syncht" : : : "memory");
    if (q4_npu_barrier(comm_addr, n_npu, rank, seq) != Q4_STATUS_OK) {
        return HTP_STATUS_INTERNAL_ERR;
    }

    const size_t half_chunk = hex_align_down(hex_smin(ctx->vtcm_size / 2u, 512u * 1024u), 128u);
    float *      acc_buf    = (float *) ctx->vtcm_base;
    float *      peer_buf   = (float *) (ctx->vtcm_base + half_chunk);
    for (size_t off = 0u; off < rank_bytes; off += half_chunk) {
        const size_t chunk  = hex_smin(half_chunk, rank_bytes - off);
        const size_t n_vecs = chunk / 128u;
        const size_t n_f32  = chunk / sizeof(float);

        dma_sync_read(dq, acc_buf, slot_base + off, chunk);
        for (uint32_t r = 1u; r < n_npu; ++r) {
            dma_sync_read(dq, peer_buf, slot_base + (uint64_t) r * rank_bytes + off, chunk);
            HVX_Vector *       va = (HVX_Vector *) acc_buf;
            const HVX_Vector * vp = (const HVX_Vector *) peer_buf;
            for (size_t v = 0u; v < n_vecs; ++v) {
                va[v] = hvx_vec_add_f32_f32(va[v], vp[v]);
            }
            const size_t tail_f32 = n_f32 - n_vecs * 32u;
            if (tail_f32 > 0u) {
                float *      at = acc_buf + n_vecs * 32u;
                const float * pt = peer_buf + n_vecs * 32u;
                hvx_vec_store_u(at, tail_f32 * sizeof(float),
                                hvx_vec_add_f32_f32(hvx_vmemu(at), hvx_vmemu(pt)));
            }
        }
        dma_sync_write(dq, ddr_addr + off, acc_buf, chunk);
    }

    return HTP_STATUS_OK;
}
