#define _USE_MATH_DEFINES

#include "htp-kparams.h"
#include "htp-opnode.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifndef M_LOG2E
#    define M_LOG2E 1.44269504088896340736
#endif

htp_op_code htp_op_remap(const struct ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_FLASH_ATTN_EXT:  return HTP_OP_FLASH_ATTN_EXT;
        case GGML_OP_MUL_MAT:         return htp_is_hadamard(t) ? HTP_OP_HADAMARD : HTP_OP_MUL_MAT;
        case GGML_OP_MUL_MAT_ID:      return HTP_OP_MUL_MAT_ID;
        case GGML_OP_MUL:             return HTP_OP_MUL;
        case GGML_OP_ADD:             return HTP_OP_ADD;
        case GGML_OP_ADD_ID:          return HTP_OP_ADD_ID;
        case GGML_OP_SUB:             return HTP_OP_SUB;
        case GGML_OP_DIV:             return HTP_OP_DIV;
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:            return HTP_OP_CPY;
        case GGML_OP_GET_ROWS:        return HTP_OP_GET_ROWS;
        case GGML_OP_SET_ROWS:        return HTP_OP_SET_ROWS;
        case GGML_OP_SUM:             return HTP_OP_SUM;
        case GGML_OP_SUM_ROWS:        return HTP_OP_SUM_ROWS;
        case GGML_OP_POOL_2D:         return HTP_OP_POOL_2D;
        case GGML_OP_POOL_1D:         return HTP_OP_POOL_1D;
        case GGML_OP_ARGSORT:         return HTP_OP_ARGSORT;
        case GGML_OP_TOP_K:           return HTP_OP_TOP_K;
        case GGML_OP_ARGMAX:          return HTP_OP_ARGMAX;
        case GGML_OP_NORM:            return HTP_OP_NORM;
        case GGML_OP_L2_NORM:         return HTP_OP_L2_NORM;
        case GGML_OP_RMS_NORM:        return HTP_OP_RMS_NORM;
        case GGML_OP_CONCAT:          return HTP_OP_CONCAT;
        case GGML_OP_SCALE:           return HTP_OP_SCALE;
        case GGML_OP_CLAMP:           return HTP_OP_CLAMP;
        case GGML_OP_LEAKY_RELU:      return HTP_OP_LEAKY_RELU;
        case GGML_OP_SQR:             return HTP_OP_SQR;
        case GGML_OP_SQRT:            return HTP_OP_SQRT;
        case GGML_OP_LOG:             return HTP_OP_UNARY_LOG;
        case GGML_OP_SOFT_MAX:        return HTP_OP_SOFTMAX;
        case GGML_OP_SSM_CONV:        return HTP_OP_SSM_CONV;
        case GGML_OP_SSM_SCAN:        return HTP_OP_SSM_SCAN;
        case GGML_OP_GATED_DELTA_NET: return HTP_OP_GATED_DELTA_NET;
        case GGML_OP_ROPE:            return HTP_OP_ROPE;
        case GGML_OP_REPEAT:          return HTP_OP_REPEAT;
        case GGML_OP_CUMSUM:          return HTP_OP_CUMSUM;
        case GGML_OP_TOP_K_MASK:      return HTP_OP_TOP_K_MASK;
        case GGML_OP_FILL:            return HTP_OP_FILL;
        case GGML_OP_DIAG:            return HTP_OP_DIAG;
        case GGML_OP_SOLVE_TRI:       return HTP_OP_SOLVE_TRI;
        case GGML_OP_DSV4_HC_PRE:     return HTP_OP_DSV4_HC_PRE;
        case GGML_OP_DSV4_HC_POST:    return HTP_OP_DSV4_HC_POST;
        case GGML_OP_DSV4_HC_COMB:    return HTP_OP_DSV4_HC_COMB;
        case GGML_OP_TRI:             return HTP_OP_TRI;
        case GGML_OP_PAD:             return HTP_OP_PAD;
        case GGML_OP_PAD_REFLECT_1D:  return HTP_OP_PAD_REFLECT_1D;
        case GGML_OP_IM2COL:          return HTP_OP_IM2COL;
        case GGML_OP_IM2COL_3D:       return HTP_OP_IM2COL_3D;
        case GGML_OP_CONV_2D:         return HTP_OP_CONV_2D;
        case GGML_OP_CONV_2D_DW:      return HTP_OP_CONV_2D_DW;
        case GGML_OP_CONV_3D:         return HTP_OP_CONV_3D;
        case GGML_OP_CONV_TRANSPOSE_1D: return HTP_OP_CONV_TRANSPOSE_1D;
        case GGML_OP_ROLL:            return HTP_OP_ROLL;
        case GGML_OP_TIMESTEP_EMBEDDING: return HTP_OP_TIMESTEP_EMBEDDING;
        case GGML_OP_UPSCALE:         return HTP_OP_UPSCALE;
        case GGML_OP_LIGHTNING_INDEXER: return HTP_OP_LIGHTNING_INDEXER;

        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(t)) {
                case GGML_UNARY_OP_SILU:       return HTP_OP_UNARY_SILU;
                case GGML_UNARY_OP_GELU:       return HTP_OP_UNARY_GELU;
                case GGML_UNARY_OP_GELU_QUICK: return HTP_OP_UNARY_GELU_QUICK;
                case GGML_UNARY_OP_GELU_ERF:   return HTP_OP_UNARY_GELU_ERF;
                case GGML_UNARY_OP_SIGMOID:    return HTP_OP_UNARY_SIGMOID;
                case GGML_UNARY_OP_NEG:        return HTP_OP_UNARY_NEG;
                case GGML_UNARY_OP_EXP:        return HTP_OP_UNARY_EXP;
                case GGML_UNARY_OP_SOFTPLUS:   return HTP_OP_UNARY_SOFTPLUS;
                case GGML_UNARY_OP_TANH:       return HTP_OP_UNARY_TANH;
                case GGML_UNARY_OP_ABS:        return HTP_OP_UNARY_ABS;
                case GGML_UNARY_OP_RELU:       return HTP_OP_UNARY_RELU;
                case GGML_UNARY_OP_STEP:       return HTP_OP_UNARY_STEP;
                case GGML_UNARY_OP_CEIL:       return HTP_OP_UNARY_CEIL;
                case GGML_UNARY_OP_SGN:        return HTP_OP_UNARY_SGN;
                default:                       break;
            }
            break;

        case GGML_OP_GLU:
            switch (ggml_get_glu_op(t)) {
                case GGML_GLU_OP_REGLU:        return HTP_OP_GLU_REGLU;
                case GGML_GLU_OP_SWIGLU:       return HTP_OP_GLU_SWIGLU;
                case GGML_GLU_OP_SWIGLU_OAI:   return HTP_OP_GLU_SWIGLU_OAI;
                case GGML_GLU_OP_SWIGLU_CLAMP: return HTP_OP_GLU_SWIGLU_CLAMP;
                case GGML_GLU_OP_GEGLU:        return HTP_OP_GLU_GEGLU;
                case GGML_GLU_OP_GEGLU_QUICK:  return HTP_OP_GLU_GEGLU_QUICK;
                case GGML_GLU_OP_GEGLU_ERF:    return HTP_OP_GLU_GEGLU_ERF;
                default:                       break;
            }
            break;

        default:
            break;
    }
    return HTP_OP_INVALID;
}

bool htp_kparams_solve_allreduce(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    uint32_t rank,
    uint32_t n_ranks,
    bool has_add,
    bool is_row_bcast,
    bool is_shard_ok,
    struct htp_allreduce_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->rank         = (int32_t) rank;
    kparams->n_ranks      = (int32_t) n_ranks;
    if (has_add && is_row_bcast) {
        kparams->flags |= HTP_ALLREDUCE_FLAG_ROW_BCAST;
    }

    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    const size_t   vtcm_size   = htp_session_vtcm_size(sess);

    const uint32_t nelem     = (uint32_t) ggml_nelements(dst);
    const uint32_t elem_size = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);
    const bool is_contiguous = ggml_is_contiguous(dst);

    const uint32_t ne0 = (uint32_t) dst->ne[0];
    const uint32_t ne1 = (uint32_t) ggml_nrows(dst);
    kparams->ne0 = (int32_t) ne0;

    const bool use_1d = is_contiguous && !(has_add && is_row_bcast && ne1 > 1);

    if (has_add) {
        if (opt_ar_scatter && is_shard_ok && use_1d && !is_row_bcast) {
            const uint32_t rank_chunk_elems = hex_round_up((nelem + n_ranks - 1) / n_ranks, 128);
            const uint32_t rank_elem_start  = (std::min)(rank * rank_chunk_elems, nelem);
            const uint32_t rank_elem_end    = (std::min)(rank_elem_start + rank_chunk_elems, nelem);
            kparams->n_dsts          = (int32_t) n_ranks;
            kparams->rank_elem_start = (int32_t) rank_elem_start;
            kparams->rank_nelem      = (int32_t) (rank_elem_end - rank_elem_start);
        } else if (use_1d) {
            kparams->n_dsts          = 1;
            kparams->rank_elem_start = 0;
            kparams->rank_nelem      = (int32_t) nelem;
        } else {
            kparams->n_dsts          = 1;
            kparams->rank_elem_start = 0;
            kparams->rank_nelem      = (int32_t) ne1;
        }
    } else {
        kparams->n_dsts = (int32_t) n_ranks;
        if (use_1d) {
            const uint32_t rank_chunk_elems = hex_round_up((nelem + n_ranks - 1) / n_ranks, 128);
            const uint32_t rank_elem_start  = (std::min)(rank * rank_chunk_elems, nelem);
            const uint32_t rank_elem_end    = (std::min)(rank_elem_start + rank_chunk_elems, nelem);
            const uint32_t rank_nelem       = rank_elem_end - rank_elem_start;
            kparams->rank_elem_start        = (int32_t) rank_elem_start;
            kparams->rank_nelem             = (int32_t) rank_nelem;
        } else {
            const uint32_t rank_chunk_rows = (ne1 + n_ranks - 1) / n_ranks;
            const uint32_t rank_r0         = (std::min)(rank * rank_chunk_rows, ne1);
            const uint32_t rank_r1         = (std::min)(rank_r0 + rank_chunk_rows, ne1);
            const uint32_t rank_nrows      = rank_r1 - rank_r0;
            kparams->rank_elem_start       = (int32_t) rank_r0;
            kparams->rank_nelem            = (int32_t) rank_nrows;
        }
    }

    if (kparams->n_dsts > 1) {
        kparams->flags |= HTP_ALLREDUCE_FLAG_SHARDED_FANOUT;
    }

    if (use_1d) {
        const uint32_t rank_nelem = (uint32_t) kparams->rank_nelem;
        const uint32_t n_hvx      = (std::min)(max_hvx, (std::max)(1u, rank_nelem / 128));
        kparams->n_hvx = n_hvx;
        const size_t n_vtcm_buffers = htp_allreduce_vtcm_buffer_count(n_ranks, n_hvx, has_add, is_row_bcast);

        uint32_t block_elems = 65536;
        if (block_elems > rank_nelem / n_hvx && rank_nelem / n_hvx > 128) {
            block_elems = hex_round_up(rank_nelem / (n_hvx * 2), 128);
        }
        block_elems = (std::max)(128u, block_elems);

        kparams->block_elems          = block_elems;
        kparams->vtcm_size_per_hvx    = 2 * block_elems * elem_size;
        kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_hvx;

        while ((size_t) kparams->vtcm_size > vtcm_size && block_elems > 128) {
            const size_t max_bytes_per_buf = vtcm_size / (n_vtcm_buffers * 2);
            block_elems = (uint32_t) hex_align_down((size_t) (max_bytes_per_buf / elem_size), 128);
            if (block_elems < 128) break;
            kparams->block_elems          = block_elems;
            kparams->vtcm_size_per_hvx    = 2 * block_elems * elem_size;
            kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_hvx;
        }

        if (vtcm_size < (size_t) kparams->vtcm_size || block_elems < 128) {
            HEX_VERBOSE("ggml-hex: %s allreduce 1D solver failed to fit VTCM (%d > %zu)\n",
                        htp_session_name(sess), kparams->vtcm_size, vtcm_size);
            return false;
        }

        kparams->elems_per_hvx    = hex_round_up((rank_nelem + n_hvx - 1) / n_hvx, block_elems);
        kparams->kernel_type      = HTP_ALLREDUCE_KERNEL_DMA_1D;
        return true;
    } else {
        const uint32_t rank_nrows = (uint32_t) kparams->rank_nelem;
        const uint32_t n_hvx      = (std::min)(max_hvx, (std::max)(1u, rank_nrows));
        kparams->n_hvx = n_hvx;
        const size_t n_vtcm_buffers = htp_allreduce_vtcm_buffer_count(n_ranks, n_hvx, has_add, is_row_bcast);

        const uint32_t row_bytes = ne0 * elem_size;
        const uint32_t row_size_aligned = (uint32_t) hex_align_up(row_bytes, 128);
        kparams->row_size_aligned = row_size_aligned;

        const uint32_t nrows_per_hvx = (rank_nrows + n_hvx - 1) / n_hvx;
        uint32_t block_rows = (std::min)(128u, nrows_per_hvx);
        block_rows = (std::max)(1u, block_rows);
        kparams->block_elems = block_rows;

        kparams->vtcm_size_per_hvx = 2 * (block_rows * row_size_aligned);
        kparams->vtcm_size         = n_vtcm_buffers * kparams->vtcm_size_per_hvx;

        while ((size_t) kparams->vtcm_size > vtcm_size && block_rows > 1) {
            const size_t max_rows_per_buf = vtcm_size / (n_vtcm_buffers * 2 * row_size_aligned);
            block_rows = (std::max)(1u, (uint32_t) max_rows_per_buf);
            kparams->block_elems          = block_rows;
            kparams->vtcm_size_per_hvx    = 2 * (block_rows * row_size_aligned);
            kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_hvx;
            if (max_rows_per_buf == 0) break;
        }

        if (vtcm_size < (size_t) kparams->vtcm_size || block_rows < 1) {
            HEX_VERBOSE("ggml-hex: %s allreduce 2D solver failed to fit VTCM (%d > %zu)\n",
                        htp_session_name(sess), kparams->vtcm_size, vtcm_size);
            return false;
        }

        kparams->elems_per_hvx    = nrows_per_hvx;
        kparams->kernel_type      = HTP_ALLREDUCE_KERNEL_DMA_2D;
        return true;
    }
}

static bool htp_flash_attn_is_hmx_eligible(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * v,
    const struct ggml_tensor * sinks
) {
    if (htp_session_n_hmx(sess) == 0 || opt_fa_select < 2) {
        return false;
    }

    if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0)) {
        return false;
    }

    const uint32_t DK = q->ne[0];
    const uint32_t DV = v->ne[0];

    if (DK % 8 != 0 || DV % 8 != 0) {
        return false;
    }

    GGML_UNUSED(sinks);

    if (opt_fa_select >= 4) {
        return true;
    }

    const uint32_t M = q->ne[1];
    if (M > 1) {
        return true;
    }

    const uint32_t n_hvx         = htp_session_n_hvx(sess);
    const uint32_t n_head        = q->ne[2];
    const uint32_t n_kv_heads    = k->ne[2];
    const uint32_t G             = n_kv_heads > 0 ? n_head / n_kv_heads : 1;
    const uint32_t S             = k->ne[1];
    const uint32_t total_threads = n_hvx * htp_session_mdev_count(sess);

    if (DK > 256 || DV > 256) {
        return true;
    }

    // W8A8 HMX pads M=1 decode rows to 64, so HVX is much faster for Q8_0 KV decode.
    if (k->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_Q8_0) {
        return false;
    }

    if (DK == 256 && n_kv_heads < total_threads) {
        return true;
    }

    const bool is_tile_aligned = (G > 0 && (32 % G == 0));
    if (!is_tile_aligned) {
        if (n_hvx >= 6) {
            return false;
        }
        return S >= 1024;
    }

    uint32_t s_cross = 512;
    if (DK == 256) {
        s_cross = 4096;
    } else if (DK <= 64) {
        s_cross = (n_hvx >= 8) ? 2048 : ((n_hvx >= 6) ? 768 : 512);
    } else {
        s_cross = (n_hvx >= 8) ? 1024 : 512;
    }

    return S >= s_cross;
}

static bool htp_kparams_solve_flash_attn(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_fa_kernel_params * kparams
) {
    if (opt_fa_select < 1) {
        return false;
    }

    // K/V row lists and dense (non-indexed) bias are not supported
    if (op->src[5] != nullptr || (ggml_flash_attn_ext_has_bias(op) && !ggml_flash_attn_ext_bias_is_indexed(op))) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * q     = op->src[0];
    const struct ggml_tensor * k     = op->src[1];
    const struct ggml_tensor * v     = op->src[2];
    const struct ggml_tensor * mask  = op->src[3];
    const struct ggml_tensor * sinks = op->src[4];
    const struct ggml_tensor * dst   = op;

    if ((q->type != GGML_TYPE_F16 && q->type != GGML_TYPE_F32) ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    if (mask && mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (sinks && sinks->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }

    const bool has_bias = ggml_flash_attn_ext_bias_is_indexed(op);
    uint32_t   n_bins   = 0;
    bool       bias_f32 = false;
    if (has_bias) {
        const struct ggml_tensor * table = op->src[6];
        if (table->type != GGML_TYPE_F32 && table->type != GGML_TYPE_F16) {
            return false;
        }
        // F16 bins are gathered with u16 byte offsets (bin * 2)
        if (table->ne[0] > 32768) {
            return false;
        }
        n_bins   = (uint32_t) table->ne[0];
        bias_f32 = (table->type == GGML_TYPE_F32);
    }

    const uint32_t n_hvx     = htp_session_n_hvx(sess);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);

    const uint32_t neq0 = q->ne[0];
    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];
    const uint32_t nek1 = k->ne[1];
    const uint32_t nev0 = v->ne[0];

    const uint32_t DK = neq0;
    const uint32_t DV = nev0;

    const uint32_t n_kv_heads = k->ne[2];
    const uint32_t G          = neq2 / n_kv_heads;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         &op->op_params[0], sizeof(float));
    memcpy(&max_bias,      &op->op_params[1], sizeof(float));
    memcpy(&logit_softcap, &op->op_params[2], sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    kparams->scale         = scale;
    kparams->max_bias      = max_bias;
    kparams->logit_softcap = logit_softcap;
    kparams->flags         = (opt_fa_split != 0) ? HTP_FA_FLAG_HEAD_SPLIT : 0;
    kparams->G             = G;
    kparams->n_bins        = n_bins;
    if (has_bias) {
        kparams->flags |= HTP_FA_FLAG_INDEXED_BIAS;
        if (bias_f32) {
            kparams->flags |= HTP_FA_FLAG_BIAS_F32;
        }
    }

    // team-split only when a team has >1 member (n_kv_heads < N_cores)
    uint32_t fa_teams = 1, fa_team_size = 1;
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    if (opt_fa_split && mdev_count > 1) {
        htp_fa_mdev_teams(n_kv_heads, mdev_count, (kparams->flags & HTP_FA_FLAG_HEAD_SPLIT) != 0, &fa_teams, &fa_team_size);
        if (fa_team_size > 1) {
            kparams->flags |= HTP_FA_FLAG_TEAM_SPLIT;
        }
    }

    const uint32_t n_head = q->ne[2];
    kparams->n_head_log2 = 1u << (uint32_t) std::floor(std::log2(n_head));
    kparams->m0 = std::pow(2.0f, -(max_bias) / kparams->n_head_log2);
    kparams->m1 = std::pow(2.0f, -(max_bias / 2.0f) / kparams->n_head_log2);
    kparams->broadcast_rk2 = init_fastdiv_values(q->ne[2] / k->ne[2]);
    kparams->broadcast_rk3 = init_fastdiv_values(q->ne[3] / k->ne[3]);
    kparams->broadcast_rv2 = init_fastdiv_values(q->ne[2] / v->ne[2]);
    kparams->broadcast_rv3 = init_fastdiv_values(q->ne[3] / v->ne[3]);

    if (htp_flash_attn_is_hmx_eligible(sess, q, k, v, sinks)) {
        const uint32_t DK_pad = hex_round_up(DK, 64);
        const uint32_t DV_pad = hex_round_up(DV, 64);
        const bool use_w8a8 = (opt_fa_select >= 3 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
                               DK % 32 == 0 && DV % 32 == 0 && DK <= 768);
        const bool has_mask       = (mask != nullptr);
        const bool mask_broadcast = (has_mask && mask->ne[2] == 1);

        struct hmx_fa_layout_params lp = {};
        lp.kernel_type    = use_w8a8 ? HTP_FA_KERNEL_HMX_W8A8 : HTP_FA_KERNEL_HMX_F16;
        lp.q_type         = q->type;
        lp.gqa_factor     = G;
        lp.DK             = DK_pad;
        lp.DV             = DV_pad;
        lp.n_hvx          = n_hvx;
        lp.n_heads        = n_head;
        lp.has_mask       = has_mask;
        lp.mask_broadcast = mask_broadcast;
        lp.has_sinks      = (sinks != nullptr);
        lp.has_bias       = has_bias;
        lp.n_bins         = n_bins;
        lp.bias_es        = bias_f32 ? 4 : 2;

        if (hmx_fa_find_chunk_size(&lp, neq1, nek1, vtcm_size, fa_team_size) == 0 &&
            (nek1 + lp.Bc - 1) / lp.Bc <= FA_MAX_KV_BLOCKS) {
            const uint32_t n_kv_blocks = (nek1 + lp.Bc - 1) / lp.Bc;
            kparams->kernel_type = lp.kernel_type;
            if (logit_softcap == 0.0f) {
                kparams->scale         = scale * (float) M_LOG2E;
                kparams->logit_softcap = 0.0f;
            } else {
                kparams->scale         = scale;
                kparams->logit_softcap = logit_softcap * (float) M_LOG2E;
            }
            kparams->Br                   = lp.Br;
            kparams->Bc                   = lp.Bc;
            kparams->n_kv_blocks          = (uint16_t) n_kv_blocks;
            kparams->n_hvx                = (kparams->n_kv_blocks >= 3 && n_hvx >= 2) ? n_hvx : 1;
            kparams->u.hmx.g_br           = hex_align_up(G * lp.Br, use_w8a8 ? HMX_W8A8_ACT_TILE_N_ROWS : HMX_FP16_TILE_N_ROWS);
            if (mask_broadcast) {
                kparams->flags |= HTP_FA_FLAG_MASK_BCAST;
            }
            // vtcm_mask_buf is single-buffered for non-broadcast masks, so disable block pipelining.
            const bool pipeline = (kparams->n_kv_blocks >= 3 && n_hvx >= 2 && (!has_mask || mask_broadcast));
            if (pipeline) {
                kparams->flags |= HTP_FA_FLAG_PIPELINE;
            }
            lp.n_hvx                      = kparams->n_hvx;
            lp.pipeline                   = pipeline;
            kparams->vtcm_size            = hmx_fa_compute_vtcm_usage(&lp);
            kparams->u.hmx.div_G          = init_fastdiv_values(G);
            if (mask) {
                kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
                kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
            }
            return true;
        }
    }

    const uint32_t n_kv_blocks = (k->ne[1] + 64 - 1) / 64;
    if (n_kv_blocks > FA_MAX_KV_BLOCKS || n_head > 512) {
        return false;
    }

    kparams->kernel_type = HTP_FA_KERNEL_HVX;
    kparams->Br          = 1;
    kparams->Bc          = 64;
    kparams->n_kv_blocks = (uint16_t) n_kv_blocks;
    kparams->n_hvx       = n_hvx;

    const size_t size_q_row_padded = hex_round_up(htp_tensor_get_row_size(q->type, q->ne[0]), 128);
    const size_t size_k_row_padded = hex_round_up(k->ne[0] * 2, 128);
    const size_t size_v_row_padded = hex_round_up(v->ne[0] * 2, 128);

    struct hvx_fa_layout_params hvx_lp = {};
    hvx_lp.q_type    = q->type;
    hvx_lp.DK        = DK;
    hvx_lp.DV        = DV;
    hvx_lp.n_heads   = n_head;
    hvx_lp.n_hvx     = n_hvx;
    hvx_lp.has_mask  = (mask != nullptr);
    hvx_lp.has_sinks = (sinks != nullptr);
    hvx_lp.has_bias  = has_bias;
    hvx_lp.n_bins    = n_bins;
    hvx_lp.bias_es   = bias_f32 ? 4 : 2;

    kparams->vtcm_size = hvx_fa_compute_vtcm_usage(&hvx_lp);
    if ((size_t) kparams->vtcm_size > vtcm_size) {
        HEX_VERBOSE("ggml-hex: skip flash_attn_ext because VTCM needed (%d) > budget (%zu)\n",
                    kparams->vtcm_size, vtcm_size);
        return false;
    }

    kparams->u.hvx.size_q_row_padded = size_q_row_padded;
    kparams->u.hvx.size_k_row_padded = size_k_row_padded;
    kparams->u.hvx.size_v_row_padded = size_v_row_padded;
    kparams->u.hvx.src0_div21        = init_fastdiv_values(q->ne[2] * q->ne[1]);
    kparams->u.hvx.src0_div1         = init_fastdiv_values(q->ne[1]);
    if (mask) {
        kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
        kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
    }

    return true;
}

static bool htp_kparams_solve_gated_delta_net(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    const struct ggml_tensor * dst_cache,
    struct htp_gdn_kernel_params * kparams
) {
    if (opt_gdn_select < 1) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * q     = op->src[0];
    const struct ggml_tensor * k     = op->src[1];
    const struct ggml_tensor * v     = op->src[2];
    const struct ggml_tensor * g     = op->src[3];
    const struct ggml_tensor * beta  = op->src[4];
    const struct ggml_tensor * state = op->src[5];
    const bool has_ids = op->src[6] != nullptr && op->src[7] == nullptr &&
                         (op->src[6]->type == GGML_TYPE_I32 || op->src[6]->type == GGML_TYPE_I64);
    const struct ggml_tensor * ids     = has_ids ? op->src[6] : nullptr;
    const struct ggml_tensor * pend_k  = has_ids ? nullptr    : op->src[6];
    const struct ggml_tensor * pend_v  = op->src[7];
    const struct ggml_tensor * pend_gb = op->src[8];
    const struct ggml_tensor * n_rep   = op->src[9];
    const struct ggml_tensor * dst     = op;
    const bool replay = pend_k != nullptr;

    auto is_act_type = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16;
    };

    if (!is_act_type(q->type) || !is_act_type(k->type) || !is_act_type(v->type) ||
        g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst_cache && (dst_cache->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst_cache))) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && !(dst_cache != nullptr && dst->type == GGML_TYPE_F16)) {
        return false;
    }

    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v) ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || (!ids && !ggml_is_contiguous(state)) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t K        = ggml_get_op_params_i32(op, 0);

    if (S_v <= 0 || S_v > 128 || H <= 0 || n_tokens <= 0 || n_seqs <= 0) {
        return false;
    }
    if (q->ne[0] != S_v || k->ne[0] != S_v || q->ne[1] <= 0 || k->ne[1] <= 0 ||
        q->ne[2] != n_tokens || k->ne[2] != n_tokens || q->ne[3] <= 0 || k->ne[3] <= 0 ||
        (n_seqs % q->ne[3]) != 0 || (n_seqs % k->ne[3]) != 0) {
        return false;
    }
    if ((g->ne[0] != 1 && g->ne[0] != S_v) || beta->ne[0] != 1) {
        return false;
    }
    if (ids) {
        if ((ids->type != GGML_TYPE_I32 && ids->type != GGML_TYPE_I64) ||
            !ggml_is_contiguous_rows(ids) ||
            ids->ne[0] < n_seqs || !ggml_is_vector(ids) ||
            state->ne[0] != S_v * S_v * H || !ggml_is_contiguous_rows(state) ||
            (state->nb[1] % sizeof(float)) != 0 || !ggml_is_matrix(state)) {
            return false;
        }
    } else if (state->ne[0] != S_v || state->ne[1] != S_v || state->ne[2] != H || state->ne[3] != n_seqs) {
        return false;
    }
    if (dst->ne[0] != S_v * H || dst->ne[1] != n_tokens * n_seqs + S_v * n_seqs * K ||
        !ggml_is_matrix(dst)) {
        return false;
    }
    if ((pend_v != nullptr) != replay || (pend_gb != nullptr) != replay || (n_rep != nullptr) != replay) {
        return false;
    }
    if (replay) {
        const int64_t n_pend = ggml_get_op_params_i32(op, 1);

        if (K != 1 || n_pend < 0 || pend_k->type != GGML_TYPE_F32 || pend_v->type != GGML_TYPE_F32 ||
            pend_gb->type != GGML_TYPE_F32 || n_rep->type != GGML_TYPE_I32 ||
            pend_k->nb[0] != sizeof(float) || pend_v->nb[0] != sizeof(float) || pend_gb->nb[0] != sizeof(float) ||
            pend_k->ne[0] != k->ne[0] || pend_k->ne[1] != k->ne[1] || pend_k->ne[2] != n_pend || pend_k->ne[3] != n_seqs ||
            pend_v->ne[0] != S_v || pend_v->ne[1] != H || pend_v->ne[2] != n_pend || pend_v->ne[3] != n_seqs ||
            pend_gb->ne[0] != g->ne[0] || pend_gb->ne[1] != H || pend_gb->ne[2] != 2*n_pend || pend_gb->ne[3] != n_seqs ||
            !ggml_is_contiguous(n_rep) || ggml_nelements(n_rep) != n_seqs) {
            return false;
        }
    }

    const uint32_t mdev_count     = htp_session_mdev_count(sess);
    const uint32_t rq3            = (uint32_t) (n_seqs / q->ne[3]);
    const uint32_t rk3            = (uint32_t) (n_seqs / k->ne[3]);
    const uint32_t total_rows     = (uint32_t) (H * n_seqs);
    const uint32_t nrows_per_mdev = (total_rows < mdev_count) ? total_rows : (total_rows + mdev_count - 1) / mdev_count;
    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), (std::max)(1u, nrows_per_mdev));
    const size_t   vtcm_size      = htp_session_vtcm_size(sess);

    const bool can_use_hmx = (opt_gdn_select >= 2) &&
                             (htp_session_n_hmx(sess) > 0) &&
                             (S_v % 64 == 0) &&
                             (n_tokens >= HTP_GDN_MIN_TOKENS) &&
                             (g->ne[0] == 1) &&
                             (K == 1);

    const size_t q_elem_sz = (q->type   == GGML_TYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    const size_t k_elem_sz = (k->type   == GGML_TYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    const size_t v_elem_sz = (v->type   == GGML_TYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    const size_t o_elem_sz = (dst->type == GGML_TYPE_F16) ? sizeof(uint16_t) : sizeof(float);

    struct htp_gdn_hmx_vtcm_layout hmx_layout;
    struct htp_gdn_vtcm_layout hvx_layout;
    uint32_t n_heads_group = 1;
    uint32_t n_groups      = 1;
    uint8_t  hmx_flags     = 0;

    if (can_use_hmx && htp_gdn_hmx_solve_layout(&hmx_layout, (uint32_t) S_v, HTP_GDN_CHUNK_SIZE, nrows_per_mdev,
                                                q_elem_sz, k_elem_sz, v_elem_sz, o_elem_sz,
                                                vtcm_size, n_hvx, &n_heads_group, &n_groups, &hmx_flags)) {
        kparams->kernel_type   = HTP_GDN_KERNEL_HMX_CHUNKED;
        kparams->hmx_flags     = hmx_flags;
        kparams->chunk_size    = HTP_GDN_CHUNK_SIZE;
        kparams->n_chunks      = ((uint32_t) n_tokens + HTP_GDN_CHUNK_SIZE - 1) / HTP_GDN_CHUNK_SIZE;
        kparams->n_heads_group = (uint8_t) n_heads_group;
        kparams->n_groups      = (uint8_t) n_groups;
        kparams->vtcm_size     = (uint32_t) hmx_layout.total_bytes;
    } else {
        htp_gdn_vtcm_layout_build(&hvx_layout, (uint32_t) S_v, n_hvx);
        if (hvx_layout.total_bytes > vtcm_size) {
            return false;
        }
        kparams->kernel_type   = HTP_GDN_KERNEL_HVX_RECURRENT;
        kparams->n_heads_group = 1;
        kparams->n_groups      = 1;
        kparams->vtcm_size     = (uint32_t) hvx_layout.total_bytes;
    }

    kparams->n_hvx               = n_hvx;
    kparams->S_v                 = (uint32_t) S_v;
    kparams->H                   = (uint32_t) H;
    kparams->n_tokens            = (uint32_t) n_tokens;
    kparams->n_seqs              = (uint32_t) n_seqs;
    kparams->K                   = (uint32_t) K;
    kparams->total_rows          = total_rows;
    kparams->kda                 = (g->ne[0] == S_v) ? 1 : 0;
    kparams->state_seq_stride    = (uint32_t) ((ids ? state->nb[1] : state->nb[3]) / sizeof(float));
    kparams->state_size_per_snap = (uint32_t) (S_v * S_v * H * n_seqs);
    kparams->scale               = 1.0f / sqrtf((float) S_v);

    if (H > 0)        kparams->div_H   = init_fastdiv_values((uint32_t) H);
    if (q->ne[1] > 0) kparams->div_q1  = init_fastdiv_values((uint32_t) q->ne[1]);
    if (k->ne[1] > 0) kparams->div_k1  = init_fastdiv_values((uint32_t) k->ne[1]);
    if (rq3 > 0)      kparams->div_rq3 = init_fastdiv_values(rq3);
    if (rk3 > 0)      kparams->div_rk3 = init_fastdiv_values(rk3);
    return true;
}

// Flat (non-tiled) F16/F32 src0 with K % 32 != 0: non-batched 2D HMX zero-pads weight rows in VTCM.
static bool htp_matmul_flat_k_pad(const struct ggml_tensor * src0, bool is_matmul_id, bool is_batched) {
    return !is_matmul_id && !is_batched && !ggml_hexagon_tensor_will_tile(src0) &&
           (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32) &&
           src0->nb[0] == ggml_type_size(src0->type) &&
           src0->ne[0] % HTP_TENSOR_TILE_N_COLS != 0;
}

static bool htp_matmul_is_hmx_eligible(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    bool is_matmul_id,
    bool is_batched,
    bool flat_k_pad = false
) {
    GGML_UNUSED(dst);

    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }

    const int ne00  = src0->ne[0];
    const int ne01  = src0->ne[1];
    const int ne11  = src1->ne[1];
    const int ne12  = src1->ne[2];
    const int wtype = src0->type;

    if (ne01 % HTP_TENSOR_TILE_N_ROWS != 0 && is_matmul_id) {
        return false;
    }

    if (!htp_is_tiled_weight_type((ggml_type) wtype)) {
        return false;
    }

    if (ne00 % HTP_TENSOR_TILE_N_COLS != 0 && !flat_k_pad) {
        return false;
    }

    const bool is_tiled = ggml_hexagon_tensor_will_tile(src0);
    if (htp_is_quantized_weight_type((ggml_type) wtype) && !is_tiled) {
        return false;
    }
    if (!is_matmul_id && is_batched && is_tiled) {
        return false;
    }

    if (ggml_is_transposed(src0) || ggml_is_transposed(src1)) {
        return false;
    }

    const int m = is_matmul_id ? ne12 : ne11;
    if (m <= HTP_MM_HMX_MIN_NROWS) {
        return false;
    }

    return true;
}

static inline uint8_t htp_mm_scale_to_fused_mode(enum htp_mm_scale_mode mode) {
    switch (mode) {
        case HTP_MM_SCALE_PER_TENSOR:         return HTP_MM_FUSED_SCALE_PER_TENSOR;
        case HTP_MM_SCALE_PER_CHANNEL:        return HTP_MM_FUSED_SCALE_PER_CHANNEL;
        case HTP_MM_SCALE_PER_EXPERT:         return HTP_MM_FUSED_SCALE_PER_EXPERT;
        case HTP_MM_SCALE_PER_CHANNEL_EXPERT: return HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT;
        default:                              return 0;
    }
}

static inline size_t htp_mm_scale_vtcm_bytes(const struct ggml_tensor * src0, enum htp_mm_scale_mode mode, bool for_hmx) {
    switch (mode) {
        case HTP_MM_SCALE_PER_TENSOR:
            return 128;
        case HTP_MM_SCALE_PER_CHANNEL:
            return hex_round_up((size_t) src0->ne[1] * sizeof(float), 128);
        case HTP_MM_SCALE_PER_EXPERT:
            return for_hmx ? 128 : hex_round_up((size_t) src0->ne[2] * sizeof(float), 128);
        case HTP_MM_SCALE_PER_CHANNEL_EXPERT:
            return for_hmx
                ? hex_round_up((size_t) src0->ne[1] * sizeof(float), 128)
                : hex_round_up((size_t) src0->ne[1] * (size_t) src0->ne[2] * sizeof(float), 128);
        default:
            return 0;
    }
}

static inline bool htp_mm_use_fwht(int wtype, const struct ggml_tensor * act) {
    if (opt_mm_fwht <= 0) {
        return false;
    }
    if (opt_mm_fwht >= 2) {
        return true;
    }
    const struct ggml_tensor * a = (act && act->view_src) ? act->view_src : act;
    if (htp_is_hadamard(act) || htp_is_hadamard(a)) {
        return false;
    }
    return wtype == GGML_TYPE_Q6_K || wtype == GGML_TYPE_Q8_0 || wtype == GGML_TYPE_F8_E4M3;
}

static inline bool htp_mm_can_fuse_scale(const struct ggml_tensor * src0, const struct ggml_tensor * scale) {
    return scale != nullptr &&
           scale->type == GGML_TYPE_F32 &&
           ggml_hexagon_tensor_will_tile(src0) &&
           ggml_is_contiguous(scale);
}

static bool htp_kparams_solve_hmx_mm(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * bias,
    const struct ggml_tensor * dst,
    int wtype,
    int ne00_padded,
    int ne01_padded,
    int ne02,
    int ne11,
    int ne12,
    int ne11_padded,
    bool is_matmul_id,
    bool is_batched,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams,
    bool is_glu = false,
    size_t scale_size = 0,
    uint32_t norm_len = 0,
    bool has_norm_glu = false
) {
    const bool     bias_is_2d        = bias && (bias->ne[1] > 1);
    const bool     bias_batched      = bias && (bias->ne[2] > 1 || bias->ne[3] > 1);
    const bool     is_tiled          = ggml_hexagon_tensor_will_tile(src0);
    const int      aligned_tile_size = is_tiled ? htp_tensor_get_tile_padded_size(wtype) : 0;
    const int      n_hvx             = (int) htp_session_n_hvx(sess);
    const uint32_t mdev_count        = htp_session_mdev_count(sess);

    int m_for_solver        = ne11;
    int m_for_solver_padded = ne11_padded;
    if (!is_matmul_id && mdev_count > 1 && ((uint32_t) ne11 >= mdev_count)) {
        const uint32_t m_dev0 = ((uint32_t) ne11 + mdev_count - 1) / mdev_count;
        const uint32_t m_last = (uint32_t) ne11 > (mdev_count - 1) * m_dev0 ? (uint32_t) ne11 - (mdev_count - 1) * m_dev0 : 0;
        m_for_solver          = (int) std::max(m_dev0, m_last);
        m_for_solver_padded   = hex_round_up(std::max(m_for_solver, 32), 32);
    }
    const bool pipeline       = is_matmul_id ? false : htp_mm_hmx_pipeline(m_for_solver);
    const bool is_batched_val = is_matmul_id ? false : is_batched;
    const int  group_size     = (ne02 > 0 ? ne12 / ne02 : 1);

    size_t m_chunk = 0;
    size_t n_chunk = 0;
    size_t vtcm_size = 0;
    bool use_grouped = false;
    int act_hvx_selected = 0;

    const uint8_t  f16_kernel_type = (is_batched && !is_matmul_id) ? HTP_MM_KERNEL_HMX_F16_BATCHED : HTP_MM_KERNEL_HMX_F16_2D;
    uint8_t        kernel_type     = f16_kernel_type;
    const uint32_t min_k           = htp_hmx_w8a8_min_k((int) wtype);
    const bool     needs_scale     = ggml_needs_scale((ggml_type) wtype);
    const bool     allow_w8a8      = (opt_mm_select >= 3) && (!dst || ggml_prec_get_acc(dst) != GGML_PREC_F32);
    if (is_tiled && htp_is_hmx_w8a8_weight_type((int) wtype) && allow_w8a8 &&
        ne00_padded >= (int) min_k && (ne00_padded % min_k) == 0) {
        kernel_type = (is_batched && !is_matmul_id) ? HTP_MM_KERNEL_HMX_W8A8_BATCHED : HTP_MM_KERNEL_HMX_W8A8_2D;
    }

    // unscaled NVFP4/F8_E4M3 weights can overflow FP16 HMX accumulation
    const bool has_fused_scale = (scale_size > 0);
    if (needs_scale && !has_fused_scale && !htp_mm_kernel_is_hmx_w8a8(kernel_type)) {
        return false;
    }

    const bool has_norm = (norm_len != 0);
    if (is_glu && !htp_mm_kernel_is_hmx_2d(kernel_type)) {
        return false;
    }
    if (has_norm_glu && !htp_mm_kernel_is_hmx_2d(kernel_type)) {
        return false;
    }
    if (has_norm && (ne00_padded % 64) != 0) {
        return false;
    }

    const uint32_t norm_vtcm = (norm_len < (uint32_t) act->ne[0]) ? norm_len : (uint32_t) ne00_padded;
    const size_t   norm_size = has_norm ? htp_mm_fused_norm_vtcm_bytes(norm_vtcm) : 0;
    size_t bias_size = bias ? hex_round_up(ggml_nbytes(bias), 128) : 0;
    const size_t res_out_elem_size = dst ? ggml_type_size(dst->type) : sizeof(float);
    if (!is_glu && !has_norm && is_batched_val && wtype == GGML_TYPE_F16 && !is_tiled && group_size > 1 && !bias_batched) {
        if (htp_mm_hmx_solve_batched_params(wtype, ne00_padded, ne01_padded, m_for_solver, group_size, n_hvx, pipeline, bias_size, res_out_elem_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
            use_grouped = true;
        }
    }

    if (!use_grouped) {
        // HMX 2D DMA-writes output slices per (mc, nc) chunk and streams 2D residual slices when pipelined.
        const size_t res_in_elem_size  = (pipeline && !is_matmul_id && bias_is_2d) ? ggml_type_size(bias->type) : 0;
        if (res_in_elem_size > 0) {
            bias_size = 0;
        }

        int m_id_rows = 0;
        if (dst && is_matmul_id) {
            const int n_experts = ne02 > 0 ? ne02 : 1;
            const size_t total_expert_rows = (size_t) dst->ne[1] * dst->ne[2];
            int m_per_expert = (int) ((total_expert_rows + n_experts - 1) / n_experts);
            if (mdev_count > 1) {
                m_per_expert = (m_per_expert + (int) mdev_count - 1) / (int) mdev_count;
            }
            m_id_rows = hex_round_up(std::max(m_per_expert, 32), 32);
        }
        const uint32_t cost_m = is_matmul_id ? (uint32_t) m_id_rows : (uint32_t) m_for_solver;
        // Non-grouped HMX_F16_BATCHED dispatches to hmx_f16_mm_2d (full 2D layout, not grouped-batched layout).
        const uint8_t solve_ktype = htp_mm_kernel_is_hmx_w8a8(kernel_type) ? kernel_type : HTP_MM_KERNEL_HMX_F16_2D;
        if (is_glu) {
            if (!htp_mm_hmx_solve_2d_params_glu(solve_ktype, wtype, ne00_padded, ne01_padded, m_for_solver_padded, cost_m, n_hvx, pipeline, aligned_tile_size, res_out_elem_size, scale_size, norm_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
                if (htp_mm_kernel_is_hmx_w8a8(kernel_type) && !(needs_scale && !has_fused_scale)) {
                    kernel_type = HTP_MM_KERNEL_HMX_F16_2D;
                    if (!htp_mm_hmx_solve_2d_params_glu(HTP_MM_KERNEL_HMX_F16_2D, wtype, ne00_padded, ne01_padded, m_for_solver_padded, cost_m, n_hvx, pipeline, aligned_tile_size, res_out_elem_size, scale_size, norm_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        } else if (!htp_mm_hmx_solve_2d_params_ex_scaled(solve_ktype, wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, scale_size, norm_size, res_in_elem_size, res_out_elem_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
            if (htp_mm_kernel_is_hmx_w8a8(kernel_type) && !(needs_scale && !has_fused_scale)) {
                kernel_type = f16_kernel_type;
                if (!htp_mm_hmx_solve_2d_params_ex_scaled(HTP_MM_KERNEL_HMX_F16_2D, wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, scale_size, norm_size, res_in_elem_size, res_out_elem_size, vtcm_budget, &m_chunk, &n_chunk, &act_hvx_selected, &vtcm_size)) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }

    const uint32_t hmx_n_groups = htp_mm_kernel_is_hmx_w8a8(kernel_type)
                                ? (((uint32_t) ne00_padded + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP)
                                : 1u;
    const uint32_t n_k_tiles    = std::max(1, ne00_padded / 32);

    uint8_t flags = 0;
    if (pipeline) {
        flags |= HTP_MM_FLAG_PIPELINE;
    }
    if (htp_mm_kernel_is_hmx_w8a8(kernel_type) && htp_mm_use_fwht(wtype, act)) {
        flags |= HTP_MM_FLAG_FWHT;
    }
    if (use_grouped) {
        flags |= HTP_MM_FLAG_GROUPED;
    }

    kparams->n_hmx              = 1;
    kparams->hmx_n_groups       = (int32_t) hmx_n_groups;
    kparams->flags              = flags;
    kparams->m_chunk            = m_chunk;
    kparams->n_chunk            = n_chunk;
    kparams->n_hvx              = n_hvx;
    kparams->n_act_hvx          = act_hvx_selected;
    kparams->tile_size          = is_tiled ? htp_tensor_get_tile_size(wtype) : 0;
    kparams->aligned_tile_size  = aligned_tile_size;
    kparams->vtcm_size          = vtcm_size;
    kparams->div_n_act_hvx      = init_fastdiv_values(act_hvx_selected);
    kparams->div_ne00_padded    = init_fastdiv_values(ne00_padded);
    kparams->div_hmx_n_groups   = init_fastdiv_values(hmx_n_groups);
    kparams->div_n_k_tiles      = init_fastdiv_values(n_k_tiles);
    kparams->vtcm_bias_size     = (int32_t) bias_size;
    kparams->vtcm_scale_size    = (int32_t) scale_size;
    kparams->kernel_type        = kernel_type;
    kparams->vtcm_wtype         = (uint8_t) wtype;
    return true;
}

static void htp_kparams_solve_hvx_mm(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int wtype,
    bool is_tiled,
    int ne02,
    int ne03,
    int ne10,
    int ne11,
    int ne12,
    int ne13,
    bool is_matmul_id,
    const size_t bias_row_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams,
    size_t scale_size = 0,
    uint32_t norm_len = 0,
    size_t gate_elem_size = 0
) {
    if (opt_mm_select < 1) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }

    if (norm_len != 0 && (is_matmul_id || (ne10 % 64) != 0)) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }

    const size_t norm_size = norm_len ? htp_mm_fused_norm_vtcm_bytes(norm_len) : 0;

    const uint32_t n_hvx = htp_session_n_hvx(sess);
    kparams->n_hmx      = 0;
    kparams->n_hvx      = n_hvx;
    kparams->vtcm_wtype = (uint8_t) wtype;

    GGML_UNUSED(ne02);
    GGML_UNUSED(ne03);

    const int src1_nrows = ne11 * ne12 * ne13;
    const size_t act_elem_size = ggml_type_size(src1->type);
    const size_t dst_row_size  = dst ? (size_t) dst->ne[0] * sizeof(float) : 0;

    if (is_tiled) {
        kparams->tile_size         = htp_tensor_get_tile_size(wtype);
        kparams->aligned_tile_size = htp_mm_hvx_aligned_tile_size(wtype, (uint32_t) ne10);

        const bool k_align = (ne10 % htp_tensor_get_tile_k(wtype) == 0);

        if (is_matmul_id) {
            kparams->kernel_type  = (src1_nrows < (int) n_hvx)
                                  ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
            kparams->act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);

            struct htp_mm_hvx_vtcm_layout L;
            uint32_t max_prefetch    = (src1_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
            uint32_t best_n_prefetch = 2;
            for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                htp_mm_hvx_vtcm_layout_build_ex(
                    &L, kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                    dst_row_size, src0->nb[1], act_elem_size, 0, scale_size, 0, 0, d, true, false
                );
                if (L.total_bytes <= vtcm_budget) {
                    best_n_prefetch = d;
                    break;
                }
            }
            if (L.total_bytes > vtcm_budget) {
                kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
                return;
            }
            kparams->n_prefetch      = best_n_prefetch;
            kparams->vtcm_size       = L.total_bytes;
            kparams->vtcm_bias_size  = 0;
            kparams->vtcm_scale_size = (int32_t) L.scale_bytes;
            return;
        } else {
            if (k_align && opt_mm_select >= 1) {
                kparams->act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
                kparams->kernel_type  = (src1_nrows < (int) n_hvx)
                                      ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;

                struct htp_mm_hvx_vtcm_layout L;
                uint32_t max_prefetch    = (src1_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
                uint32_t best_n_prefetch = 2;
                for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                    htp_mm_hvx_vtcm_layout_build_ex(
                        &L, kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                        dst_row_size, src0->nb[1], act_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, d, false, false
                    );
                    if (L.total_bytes <= vtcm_budget) {
                        best_n_prefetch = d;
                        break;
                    }
                }

                uint32_t m_chunk = 0;
                if (htp_mm_hvx_solve_vtcm_params_ex(
                        kparams->kernel_type, wtype, ne10, src1_nrows, n_hvx,
                        dst_row_size, src0->nb[1], act_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, best_n_prefetch, vtcm_budget,
                        &L, &m_chunk)) {
                    kparams->n_prefetch      = best_n_prefetch;
                    kparams->m_chunk         = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
                    kparams->vtcm_size       = L.total_bytes;
                    kparams->vtcm_bias_size  = L.bias_bytes;
                    kparams->vtcm_scale_size = (int32_t) L.scale_bytes;
                    return;
                }
            }

            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
    } else if (is_matmul_id) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    } else if (wtype == GGML_TYPE_F16 || wtype == GGML_TYPE_F32 || wtype == GGML_TYPE_BF16) {
        int32_t ktype = HTP_MM_KERNEL_HVX_F16_F16_VTCM;
        int32_t act_elem = 2;
        if (wtype == GGML_TYPE_F32) {
            ktype    = HTP_MM_KERNEL_HVX_F32_F32_VTCM;
            act_elem = 4;
        } else if (wtype == GGML_TYPE_BF16) {
            ktype    = HTP_MM_KERNEL_HVX_BF16_F32_VTCM;
            act_elem = 4;
        }
        struct htp_mm_hvx_vtcm_layout L;
        uint32_t m_chunk = 0;
        if (htp_mm_hvx_solve_vtcm_params_ex(
                ktype, wtype, ne10, src1_nrows, n_hvx,
                dst_row_size, src0->nb[1], act_elem_size, bias_row_size, 0, norm_size, gate_elem_size, 16, vtcm_budget,
                &L, &m_chunk)) {
            kparams->kernel_type    = ktype;
            kparams->m_chunk        = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
            kparams->act_row_size   = hex_round_up(ne10 * act_elem, 128);
            kparams->vtcm_size      = L.total_bytes;
            kparams->vtcm_bias_size = L.bias_bytes;
            kparams->n_prefetch     = 16;
            return;
        }
    }

    kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
}

// Tiny-K batched MUL_MAT on HVX: dst[q, n] = sum_{k<K} S[k, q] * L[k, n] with K <= 8, Q <= 4
// and a long operand of N >= 32 columns, all K-contiguous F32 or F16.
static bool htp_kparams_solve_smallk_mm(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
) {
    if (opt_mm_select < 1) {
        return false;
    }

    const auto is_f32_f16 = [](const struct ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16;
    };
    if (!is_f32_f16(src0) || !is_f32_f16(src1) || !is_f32_f16(dst)) {
        return false;
    }

    if (src0->ne[0] < 1 || src0->ne[0] > HTP_MM_SMALLK_MAX_K || src1->ne[0] != src0->ne[0]) {
        return false;
    }
    const uint32_t K = (uint32_t) src0->ne[0];

    const size_t es  = ggml_type_size(dst->type);
    const size_t es0 = ggml_type_size(src0->type);
    const size_t es1 = ggml_type_size(src1->type);
    if (src0->nb[0] != es0 || src1->nb[0] != es1 || dst->nb[0] != es ||
        src0->nb[1] != K * es0 || src1->nb[1] != K * es1) {
        return false;
    }

    if (src0->ne[1] < 1 || src0->ne[1] > UINT32_MAX ||
        src1->ne[1] < 1 || src1->ne[1] > UINT32_MAX) {
        return false;
    }
    const uint32_t ne01 = (uint32_t) src0->ne[1];
    const uint32_t ne11 = (uint32_t) src1->ne[1];

    bool     swap;
    uint32_t Q;
    uint32_t N;
    if (ne01 <= HTP_MM_SMALLK_MAX_Q && ne11 >= HTP_MM_SMALLK_MIN_N) {
        swap = false;
        Q    = ne01;
        N    = ne11;
        if (dst->nb[1] != Q * es) {  // interleaved [Q, N] output has to be dense
            return false;
        }
    } else if (ne11 <= HTP_MM_SMALLK_MAX_Q && ne01 >= HTP_MM_SMALLK_MIN_N) {
        swap = true;
        Q    = ne11;
        N    = ne01;
    } else {
        return false;
    }

    const uint32_t n_hvx   = htp_session_n_hvx(sess);
    const uint32_t n_batch = (uint32_t) (src1->ne[2] * src1->ne[3]);

    struct htp_mm_smallk_vtcm_layout L;
    uint32_t cb = 0;
    if (!htp_mm_smallk_solve(K, Q, N, n_batch, n_hvx, htp_session_vtcm_size(sess), &L, &cb)) {
        return false;
    }

    kparams->kernel_type = HTP_MM_KERNEL_HVX_SMALLK;
    kparams->n_hvx       = n_hvx;
    kparams->m_chunk     = (int32_t) cb;
    kparams->vtcm_size   = (int32_t) L.total;
    kparams->flags       = swap ? HTP_MM_FLAG_SWAP : 0;
    kparams->n_chunk     = (N + cb - 1) / cb;   // column blocks per batch
    return true;
}

static bool htp_kparams_solve_matmul_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * bias,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams,
    enum htp_mm_scale_mode scale_mode = HTP_MM_SCALE_NONE,
    size_t hmx_scale_size_override = 0,
    size_t hvx_scale_size_override = 0,
    uint32_t norm_len = 0,
    size_t gate_elem_size = 0
) {
    memset(kparams, 0, sizeof(*kparams));

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne13 = src1->ne[3];

    const bool is_tiled     = ggml_hexagon_tensor_will_tile(src0);
    const int  wtype        = (is_tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    const bool is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);
    const bool is_batched   = (ne02 * ne03 > 1 || ne12 * ne13 > 1);
    const bool flat_k_pad   = htp_matmul_flat_k_pad(src0, is_matmul_id, is_batched);
    const int  ne00_padded  = is_tiled ? hex_round_up(ne00, htp_tensor_get_tile_k(wtype)) : (flat_k_pad ? hex_round_up(ne00, 32) : ne00);
    const int  ne11_padded  = hex_round_up(ne11, 32);
    const int  ne01_tiled   = hex_round_up(ne01, 32);

    const size_t vtcm_budget    = htp_session_vtcm_size(sess);
    const size_t hmx_scale_size = hmx_scale_size_override ? hmx_scale_size_override : htp_mm_scale_vtcm_bytes(src0, scale_mode, true);
    const size_t hvx_scale_size = hvx_scale_size_override ? hvx_scale_size_override : htp_mm_scale_vtcm_bytes(src0, scale_mode, false);

    const bool hmx_enabled = (htp_session_n_hmx(sess) > 0) && (opt_mm_select >= 2);
    const bool has_norm    = (norm_len != 0);
    if (!bias && !is_matmul_id && !is_tiled && !has_norm && scale_mode == HTP_MM_SCALE_NONE &&
        htp_kparams_solve_smallk_mm(sess, src0, src1, dst, kparams)) {
        goto finalize;
    }

    if (hmx_enabled && htp_matmul_is_hmx_eligible(src0, src1, dst, is_matmul_id, is_batched, flat_k_pad)) {
        if (htp_kparams_solve_hmx_mm(sess, src0, src1, bias, dst, wtype, ne00_padded, ne01_tiled, ne02, ne11, ne12, ne11_padded, is_matmul_id, is_batched, vtcm_budget, kparams, false, hmx_scale_size, norm_len, gate_elem_size != 0)) {
            if (flat_k_pad) {
                kparams->flags |= HTP_MM_FLAG_PAD_K;
            }
            goto finalize;
        }
    }

    htp_kparams_solve_hvx_mm(sess, src0, src1, dst, wtype, is_tiled, ne02, ne03, ne10, ne11, ne12, ne13, is_matmul_id, bias ? bias->nb[1] : 0, vtcm_budget, kparams, hvx_scale_size, norm_len, gate_elem_size);

finalize:
    if (scale_mode != HTP_MM_SCALE_NONE) {
        kparams->scale_mask = 1;
        kparams->scale_mode = htp_mm_scale_to_fused_mode(scale_mode);
    }
    kparams->div_ne12_ne1 = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1      = init_fastdiv_values(ne11);
    kparams->div_r2       = init_fastdiv_values((ne02 > 0 && ne12 >= ne02) ? ne12 / ne02 : 1);
    kparams->div_r3       = init_fastdiv_values((ne03 > 0 && ne13 >= ne03) ? ne13 / ne03 : 1);
    kparams->div_ne12     = init_fastdiv_values(ne12);

    if (kparams->kernel_type == HTP_MM_KERNEL_UNSUPPORTED || (size_t) kparams->vtcm_size > vtcm_budget) {
        HEX_VERBOSE("ggml-hex: %s supported %s VTCM size needed (%d) > budget (%zu)\n",
                    htp_session_name(sess), is_matmul_id ? "MUL_MAT_ID" : "MUL_MAT", kparams->vtcm_size, vtcm_budget);
        return false;
    }
    return true;
}

static bool htp_matmul_check_types(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst
) {
    const bool is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }

    if (ggml_prec_get_src(dst, 1) == GGML_PREC_BF16 || ggml_prec_get_src(dst, 1) == GGML_PREC_F32) {
        return false;
    }

    if (is_matmul_id) {
        const struct ggml_tensor * src2 = dst->src[2];
        const bool src1_ok = (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
        if (!src1_ok || !src2 || src2->type != GGML_TYPE_I32) {
            return false;
        }
        switch (src0->type) {
            case GGML_TYPE_Q1_0:
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_MXFP4:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_NVFP4:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q2_K:
                if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
                    return false;
                }
                if (src0->ne[0] % ggml_blck_size(src0->type) != 0) {
                    return false;
                }
                return true;

            case GGML_TYPE_F8_E4M3:
                if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
                    return false;
                }
                return src0->ne[0] >= 32 && (src0->ne[0] % 32 == 0) && src0->ne[3] == 1;

            case GGML_TYPE_F16:
            case GGML_TYPE_F32:
            case GGML_TYPE_BF16:
                if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0)) {
                    return false;
                }
                return src0->ne[0] % 32 == 0;

            default:
                return false;
        }
    }

    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }
    if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3] ||
        src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
        return false;
    }

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
            if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
                return false;
            }
            return src0->ne[0] % ggml_blck_size(src0->type) == 0;

        case GGML_TYPE_F8_E4M3:
            if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
                return false;
            }
            return src0->ne[0] >= 32 && (src0->ne[0] % 32 == 0) && src0->ne[3] == 1;

        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return src0->nb[1] >= src0->nb[0];

        default:
            return false;
    }
}

htp_opnode htp_mm_make_scale_opnode(
    const struct ggml_tensor * op,
    const struct ggml_tensor * scale
) {
    const enum htp_mm_scale_mode mode = htp_get_mm_scale_mode(op);
    const bool use_mul_id = (mode == HTP_MM_SCALE_PER_EXPERT || mode == HTP_MM_SCALE_PER_CHANNEL_EXPERT);
    htp_opnode scale_node(use_mul_id ? HTP_OP_MUL_ID : HTP_OP_MUL);
    scale_node.inputs.push_back(op);
    scale_node.inputs.push_back(scale);
    if (use_mul_id) {
        scale_node.inputs.push_back(op->src[2]);
        scale_node.params[0] = (mode == HTP_MM_SCALE_PER_EXPERT) ? 1 : 0;
    }
    scale_node.outputs.push_back(op);
    return scale_node;
}

static bool htp_kparams_solve_matmul(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_mm_kernel_params * kparams
) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!htp_matmul_check_types(src0, src1, dst)) {
        return false;
    }

    const bool can_collapse = htp_matmul_can_collapse(src0, src1, dst);
    const ggml_tensor src1_collapsed = can_collapse ? htp_tensor_collapse_rows(src1) : *src1;
    const ggml_tensor dst_collapsed  = can_collapse ? htp_tensor_collapse_rows(dst)  : *dst;
    const struct ggml_tensor * p_src1 = can_collapse ? &src1_collapsed : src1;
    const struct ggml_tensor * p_dst  = can_collapse ? &dst_collapsed  : dst;

    if (const struct ggml_tensor * scale = ggml_get_src_scale(op, 0)) {
        const enum htp_mm_scale_mode mode = htp_get_mm_scale_mode(op);
        if (htp_mm_can_fuse_scale(src0, scale)) {
            if (htp_kparams_solve_matmul_impl(sess, src0, p_src1, nullptr, p_dst, kparams, mode)) {
                return true;
            }
        }
        htp_opnode scale_node = htp_mm_make_scale_opnode(op, scale);
        if (!htp_kparams_solve(sess, scale_node)) {
            return false;
        }
    }

    return htp_kparams_solve_matmul_impl(sess, src0, p_src1, nullptr, p_dst, kparams);
}

static bool htp_kparams_solve_mmnx(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams,
    size_t hmx_scale_size,
    size_t hvx_scale_size,
    uint32_t norm_len = 0,
    size_t gate_elem_size = 0
) {
    const uint32_t n_hvx       = htp_session_n_hvx(sess);
    const uint32_t n_hmx       = htp_session_n_hmx(sess);
    const size_t   vtcm_budget = htp_session_vtcm_size(sess);

    memset(kparams, 0, sizeof(*kparams));
    kparams->n_hvx = n_hvx;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const int ne10 = act->ne[0];
    const int ne11 = act->ne[1];
    const int ne12 = act->ne[2];
    const int ne13 = act->ne[3];

    const bool is_tiled    = ggml_hexagon_tensor_will_tile(src0);
    const int  wtype       = (is_tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    const int  ne00_padded = is_tiled ? hex_round_up(ne00, htp_tensor_get_tile_k(wtype)) : ne00;
    const int  ne11_padded = hex_round_up(ne11, 32);
    const int  ne01_tiled  = hex_round_up(ne01, 32);
    const bool is_batched  = (ne02 * ne03 > 1 || ne12 * ne13 > 1);

    const bool hmx_enabled = (n_hmx > 0) && (opt_mm_select >= 2);
    if (hmx_enabled && htp_matmul_is_hmx_eligible(src0, act, dst, false, is_batched)) {
        if (htp_kparams_solve_hmx_mm(sess, src0, act, nullptr, dst, wtype, ne00_padded, ne01_tiled, ne02, ne11, ne12, ne11_padded, false, is_batched, vtcm_budget, kparams, false, hmx_scale_size, norm_len, gate_elem_size != 0)) {
            kparams->n_weights = n_weights;
            goto finalize;
        }
    }

    if (!is_tiled || (act->type != GGML_TYPE_F32 && act->type != GGML_TYPE_F16) || ne10 % 32 != 0 ||
        (norm_len != 0 && (ne10 % 64) != 0)) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return false;
    }

    {
        const int     act_nrows     = ne11 * ne12 * ne13;
        const int32_t hvx_ktype     = (act_nrows < (int) n_hvx)
                                    ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
        const size_t  act_row_size  = htp_mm_tiled_act_row_size(wtype, ne10);
        const size_t  act_elem_size = ggml_type_size(act->type);
        const size_t  src0_row_size = src0->nb[1];
        const size_t  dst_row_size  = (size_t) src0->ne[1] * sizeof(float);
        const size_t  norm_size     = norm_len ? htp_mm_fused_norm_vtcm_bytes(norm_len) : 0;

        const uint32_t max_prefetch = (act_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
        uint32_t best_n_prefetch = 2;
        for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
            struct htp_mm_hvx_vtcm_layout L;
            htp_mm_hvx_vtcm_layout_build_ex(
                &L, hvx_ktype, wtype, ne10, act_nrows, n_hvx,
                dst_row_size, src0_row_size, act_elem_size, 0, hvx_scale_size, norm_size, gate_elem_size, d, false, true
            );
            if (L.total_bytes <= vtcm_budget) {
                best_n_prefetch = d;
                break;
            }
        }

        struct htp_mm_hvx_vtcm_layout L;
        htp_mm_hvx_vtcm_layout_build_ex(
            &L, hvx_ktype, wtype, ne10, act_nrows, n_hvx,
            dst_row_size, src0_row_size, act_elem_size, 0, hvx_scale_size, norm_size, gate_elem_size, best_n_prefetch, false, true
        );

        if (opt_mm_select >= 1 && L.total_bytes <= vtcm_budget) {
            kparams->kernel_type       = hvx_ktype;
            kparams->tile_size         = htp_tensor_get_tile_size(wtype);
            kparams->aligned_tile_size = htp_mm_hvx_aligned_tile_size(wtype, (uint32_t) ne10);
            kparams->act_row_size      = act_row_size;
            kparams->vtcm_bias_size    = 0;
            kparams->vtcm_scale_size   = (uint32_t) L.scale_bytes;
            kparams->vtcm_size         = L.total_bytes;
            kparams->n_prefetch        = best_n_prefetch;
            kparams->n_weights         = n_weights;
            kparams->vtcm_wtype        = (uint8_t) wtype;
        } else {
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return false;
        }
    }

finalize:
    kparams->div_ne12_ne1 = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1      = init_fastdiv_values(ne11);
    kparams->div_r2       = init_fastdiv_values((ne02 > 0 && ne12 >= ne02) ? ne12 / ne02 : 1);
    kparams->div_r3       = init_fastdiv_values((ne03 > 0 && ne13 >= ne03) ? ne13 / ne03 : 1);
    kparams->div_ne12     = init_fastdiv_values(ne12);
    return (size_t) kparams->vtcm_size <= vtcm_budget;
}

static bool htp_kparams_solve_mmnx_glu(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    uint8_t glu_op,
    struct htp_mm_kernel_params * kparams,
    size_t scale_size,
    uint32_t norm_len = 0,
    bool has_norm_glu = false
) {
    if (htp_session_n_hmx(sess) == 0 || opt_mm_select < 2) {
        return false;
    }
    if (w_gate->type != w_up->type || w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1] ||
        !ggml_is_matrix(w_gate) || !ggml_is_matrix(w_up) ||
        !ggml_is_contiguous(w_up) || w_gate->nb[1] != w_up->nb[1] ||
        ggml_hexagon_tensor_will_tile(w_gate) != ggml_hexagon_tensor_will_tile(w_up)) {
        return false;
    }
    if (!htp_matmul_check_types(w_gate, act, dst) || !htp_matmul_check_types(w_up, act, dst)) {
        return false;
    }

    const size_t vtcm_budget = htp_session_vtcm_size(sess);
    memset(kparams, 0, sizeof(*kparams));
    kparams->n_hvx = htp_session_n_hvx(sess);

    const int ne00 = w_gate->ne[0];
    const int ne01 = w_gate->ne[1];
    const int ne02 = w_gate->ne[2];
    const int ne03 = w_gate->ne[3];
    const int ne11 = act->ne[1];
    const int ne12 = act->ne[2];
    const int ne13 = act->ne[3];

    const bool is_tiled    = ggml_hexagon_tensor_will_tile(w_gate);
    const int  wtype       = (is_tiled && (w_gate->type == GGML_TYPE_F32 || w_gate->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : w_gate->type;
    const int  tile_k      = htp_tensor_get_tile_k(wtype);
    const int  ne00_padded = is_tiled ? hex_round_up(ne00, tile_k) : ne00;
    const int  ne11_padded = hex_round_up(ne11, 32);
    const int  ne01_tiled  = hex_round_up(ne01, 32);
    const bool is_batched  = (ne02 * ne03 > 1 || ne12 * ne13 > 1);

    const bool k_ok = is_tiled ? (tile_k > 0 && (ne00 % tile_k) == 0) : ((ne00 & 31) == 0);
    if (is_batched || !k_ok ||
        !htp_matmul_is_hmx_eligible(w_gate, act, dst, false, false)) {
        return false;
    }
    if (!htp_kparams_solve_hmx_mm(sess, w_gate, act, nullptr, dst, wtype, ne00_padded, ne01_tiled, ne02, ne11, ne12, ne11_padded, false, false, vtcm_budget, kparams, /*is_glu=*/ true, scale_size, norm_len, has_norm_glu)) {
        return false;
    }

    kparams->n_weights    = 2;
    kparams->glu_op       = glu_op;
    kparams->div_ne12_ne1 = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1      = init_fastdiv_values(ne11);
    kparams->div_r2       = init_fastdiv_values((ne02 > 0 && ne12 >= ne02) ? ne12 / ne02 : 1);
    kparams->div_r3       = init_fastdiv_values((ne03 > 0 && ne13 >= ne03) ? ne13 / ne03 : 1);
    kparams->div_ne12     = init_fastdiv_values(ne12);
    return kparams->n_hmx == 1 && htp_mm_kernel_is_hmx_2d(kparams->kernel_type) && (size_t) kparams->vtcm_size <= vtcm_budget;
}

static bool htp_kparams_solve_mmidnx(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams,
    size_t hmx_scale_size,
    size_t hvx_scale_size
) {
    const bool ok = htp_kparams_solve_matmul_impl(sess, src0, act, nullptr, dst, kparams, HTP_MM_SCALE_NONE, hmx_scale_size, hvx_scale_size);
    kparams->n_weights = n_weights;
    return ok;
}

static bool htp_kparams_solve_binary_impl(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst,
    struct htp_binary_kernel_params * kparams,
    bool mul_id_scalar = false
) {
    memset(kparams, 0, sizeof(*kparams));

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
        (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_F16) ||
        !ggml_are_same_shape(src0, dst)) {
        return false;
    }

    const bool is_add_id = (op == HTP_OP_ADD_ID);
    const bool is_mul_id = (op == HTP_OP_MUL_ID);
    const bool is_id_op  = is_add_id || is_mul_id;
    if (is_id_op) {
        if (!src2 || src2->type != GGML_TYPE_I32 ||
            src2->ne[0] != src0->ne[1] || src2->ne[1] != src0->ne[2] || !ggml_is_matrix(src2)) {
            return false;
        }
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) || !ggml_is_contiguous_rows(src2) ||
            src2->nb[1] < ggml_row_size(src2->type, src2->ne[0])) {
            return false;
        }
        if (mul_id_scalar) {
            if (!ggml_is_vector(src1)) {
                return false;
            }
        } else {
            if (src1->ne[0] != src0->ne[0] || !ggml_is_matrix(src1)) {
                return false;
            }
            if (is_add_id ? !ggml_is_contiguous(src1) : (!ggml_is_contiguous_rows(src1) && !ggml_is_permuted(src1))) {
                return false;
            }
        }
    } else {
        // permuted src0/dst are fine as long as the rows are contiguous (checked in htp_binary_strides_safe), the kernels address rows through nb[1..3]
        if (!ggml_can_repeat(src1, src0)) {
            return false;
        }
        if (!ggml_is_contiguous_rows(src1) && !ggml_is_permuted(src1)) {
            return false;
        }
    }

    const uint32_t max_hvx_sess     = htp_session_n_hvx(sess);
    const size_t   vtcm_size        = htp_session_vtcm_size(sess);

    const size_t src0_elem_size  = ggml_type_size(src0->type);
    const size_t src1_elem_size  = ggml_type_size(src1->type);
    const size_t dst_elem_size   = ggml_type_size(dst->type);
    const size_t table_elem_size = (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16)
                                 ? sizeof(ggml_fp16_t)
                                 : sizeof(float);
    const size_t src0_row_size   = src0->ne[0] * src0_elem_size;
    const size_t src1_row_size   = src1->ne[0] * src1_elem_size;
    const size_t dst_row_size    = dst->ne[0]  * dst_elem_size;

    const size_t src0_row_size_aligned = hex_round_up(src0_row_size, 128);
    const size_t src1_row_size_aligned = hex_round_up(src1_row_size, 128);
    const size_t dst_row_size_aligned  = hex_round_up(dst_row_size,  128);

    if (!htp_binary_strides_safe(src0, src1, dst, src0_elem_size, src1_elem_size, dst_elem_size)) {
        return false;
    }

    kparams->src0_elem_size = (uint8_t) src0_elem_size;
    kparams->src1_elem_size = (uint8_t) src1_elem_size;
    kparams->dst_elem_size  = (uint8_t) dst_elem_size;

    enum htp_binary_kernel_type kernel_type;
    size_t src1_size = 0;
    size_t src2_size = 0;

    if (is_id_op) {
        if (is_add_id) {
            kernel_type = HTP_BINARY_KERNEL_ADD_ID;
            src1_size   = hex_round_up(src1->ne[1] * src1_row_size_aligned, 128);
        } else if (mul_id_scalar) {
            kernel_type           = HTP_BINARY_KERNEL_MUL_ID_SCALAR;
            src1_size             = hex_round_up(src1->ne[0] * table_elem_size, 128);
            if (src1->nb[0] != src1_elem_size) {
                kparams->flags |= HTP_BINARY_FLAG_SRC1_STRIDED;
            }
        } else {
            kernel_type           = HTP_BINARY_KERNEL_MUL_ID;
            src1_size             = hex_round_up(src1->ne[1] * src1_row_size_aligned, 128);
            if (src1->nb[0] != src1_elem_size) {
                kparams->flags |= HTP_BINARY_FLAG_SRC1_STRIDED;
            }
        }
        src2_size = hex_round_up(ggml_nelements(src2) * sizeof(int32_t), 128);
        if (src1_size + src2_size > vtcm_size) {
            return false;
        }
    } else {
        const bool is_contig           = ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst);
        const bool is_scalar_broadcast = ggml_nelements(src1) == 1;
        if (is_contig && (ggml_are_same_shape(src0, src1) || is_scalar_broadcast)) {
            kparams->src0_row_size_aligned = src0_row_size_aligned;
            kparams->src1_row_size_aligned = src1_row_size_aligned;
            kparams->dst_row_size_aligned  = dst_row_size_aligned;
            struct htp_binary_vtcm_layout L;
            return htp_binary_solve_chunked(&L, kparams, (uint32_t) ggml_nelements(src0),
                                            (uint32_t) src0_elem_size, (uint32_t) src1_elem_size, (uint32_t) dst_elem_size,
                                            max_hvx_sess, 2, is_scalar_broadcast, vtcm_size);
        }

        const bool is_scalar = src1->ne[0] == 1;
        const bool is_row_bcast = !is_scalar &&
            src1->ne[0] == src0->ne[0] &&
            ggml_nrows(src0) > 1 &&
            ggml_is_vector(src1);
        const bool is_same_shape = !is_scalar &&
            src1->nb[0] == src1_elem_size &&
            src1->ne[0] == src0->ne[0] &&
            src1->ne[1] == src0->ne[1] &&
            (src1->ne[2] == src0->ne[2] || src1->ne[2] == 1) &&
            (src1->ne[3] == src0->ne[3] || src1->ne[3] == 1);

        if (is_row_bcast) {
            kernel_type           = HTP_BINARY_KERNEL_ROW_BCAST;
            src1_size             = hex_round_up(src1->ne[0] * table_elem_size, 128);
            if (src1->nb[0] != src1_elem_size) {
                kparams->flags |= HTP_BINARY_FLAG_SRC1_STRIDED;
            }
        } else if (is_scalar) {
            src1_size = hex_round_up(ggml_nelements(src1) * table_elem_size, 128);
            if (src1_size > vtcm_size) {
                return false;
            }
            kernel_type           = HTP_BINARY_KERNEL_SCALAR;
            if (!ggml_is_contiguous(src1)) {
                kparams->flags |= HTP_BINARY_FLAG_SRC1_STRIDED;
            }
        } else if (is_same_shape) {
            kernel_type = HTP_BINARY_KERNEL_SAME_SHAPE;
        } else {
            src1_size = hex_round_up(ggml_nelements(src1) * src1_elem_size + 128, 128);
            if (src1_size > vtcm_size) {
                return false;
            }
            kernel_type           = (src1->ne[0] == src0->ne[0]) ? HTP_BINARY_KERNEL_COMPLEX : HTP_BINARY_KERNEL_REPEAT;
            if (!ggml_is_contiguous(src1)) {
                kparams->flags |= HTP_BINARY_FLAG_SRC1_STRIDED;
            }
        }
    }

    const uint32_t src0_nrows          = ggml_nrows(src0);
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_row_size - 1) / dst_row_size));
    const uint32_t max_hvx             = (std::max)(1u, src0_nrows / min_rows_per_hvx);

    kparams->kernel_type           = kernel_type;
    kparams->n_hvx                 = (std::min)(max_hvx_sess, max_hvx);
    kparams->n_srcs                = 2;
    kparams->src0_row_size_aligned = src0_row_size_aligned;
    kparams->src1_row_size_aligned = src1_row_size_aligned;
    kparams->dst_row_size_aligned  = dst_row_size_aligned;
    kparams->src1_size             = src1_size;
    kparams->src2_size             = src2_size;

    const bool src0_contig_dim1 = (src0->nb[2] == src0->ne[1] * src0->nb[1]);
    const bool src1_contig_dim1 = (src1->nb[2] == src1->ne[1] * src1->nb[1]);
    const bool dst_contig_dim1  = (dst->nb[2]  == dst->ne[1]  * dst->nb[1]);

    const bool src0_contig_dim2 = (src0->nb[3] == src0->ne[2] * src0->ne[1] * src0->nb[1]);
    const bool src1_contig_dim2 = (src1->nb[3] == src1->ne[2] * src1->ne[1] * src1->nb[1]);
    const bool dst_contig_dim2  = (dst->nb[3]  == dst->ne[2]  * dst->ne[1]  * dst->nb[1]);

    bool split_at_ne01 = false;
    if (src0->ne[2] > 1) {
        if (kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) {
            split_at_ne01 = (src1->ne[2] != src0->ne[2]) || !src0_contig_dim1 || !src1_contig_dim1 || !dst_contig_dim1;
        } else if (kernel_type == HTP_BINARY_KERNEL_ROW_BCAST) {
            split_at_ne01 = !src0_contig_dim1 || !dst_contig_dim1;
        } else {
            split_at_ne01 = true;
        }
    }
    if (split_at_ne01) {
        kparams->flags |= HTP_BINARY_FLAG_SPLIT_NE01;
    }

    bool split_at_ne02 = false;
    if (src0->ne[3] > 1) {
        if (kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) {
            split_at_ne02 = (src1->ne[3] != src0->ne[3]) || !src0_contig_dim2 || !src1_contig_dim2 || !dst_contig_dim2;
        } else if (kernel_type == HTP_BINARY_KERNEL_ROW_BCAST) {
            split_at_ne02 = !src0_contig_dim2 || !dst_contig_dim2;
        } else {
            split_at_ne02 = true;
        }
    }
    if (split_at_ne02) {
        kparams->flags |= HTP_BINARY_FLAG_SPLIT_NE02;
    }

    kparams->div_ne01  = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->div_ne012 = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[2]));
    kparams->div_ne11  = init_fastdiv_values((uint32_t) src1->ne[1]);
    kparams->div_ne12  = init_fastdiv_values((uint32_t) src1->ne[2]);
    kparams->div_ne13  = init_fastdiv_values((uint32_t) src1->ne[3]);

    struct htp_binary_vtcm_layout L;
    htp_binary_vtcm_layout_build(&L, kparams, vtcm_size);
    if (L.rows_per_buffer == 0 || L.total_bytes > vtcm_size) {
        return false;
    }

    kparams->rows_per_buffer = L.rows_per_buffer;
    kparams->vtcm_size       = L.total_bytes;

    return true;
}

static bool htp_kparams_solve_binary(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op_tensor,
    struct htp_binary_kernel_params * kparams
) {
    const uint32_t op = htp_op_remap(op_tensor);
    const struct ggml_tensor * src2 = (op == HTP_OP_ADD_ID) ? op_tensor->src[2] : nullptr;
    return htp_kparams_solve_binary_impl(sess, op, op_tensor->src[0], op_tensor->src[1], src2, op_tensor, kparams);
}

static bool htp_kparams_solve_binary_nx(
    const struct ggml_hexagon_session * sess,
    const htp_opnode & node,
    struct htp_binary_kernel_params * kparams
) {
    const uint32_t n_srcs = (uint32_t) node.inputs.size();
    if (n_srcs <= 2 || n_srcs > HTP_OP_MAX_INPUTS || node.outputs.size() != 1) {
        return false;
    }

    const struct ggml_tensor * src0 = node.inputs[0];
    const struct ggml_tensor * src1 = node.inputs[1];
    const struct ggml_tensor * dst  = node.outputs[0];

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
        return false;
    }
    if (dst->type != src0->type || ggml_is_permuted(dst) || !ggml_are_same_shape(src0, dst)) {
        return false;
    }

    const size_t elem_size = ggml_type_size(src0->type);
    bool all_contig = ggml_is_contiguous(dst);
    for (uint32_t s = 0; s < n_srcs; ++s) {
        const struct ggml_tensor * in = node.inputs[s];
        if (in->type != src0->type || ggml_is_permuted(in) || !ggml_are_same_shape(src0, in)) {
            return false;
        }
        if (!htp_binary_strides_safe(src0, in, dst, elem_size, elem_size, elem_size) ||
            !htp_binary_strides_safe(in, src0, dst, elem_size, elem_size, elem_size)) {
            return false;
        }
        all_contig = all_contig && ggml_is_contiguous(in);
    }
    if (!all_contig && src0->ne[0] <= 1) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const uint32_t max_hvx_sess     = htp_session_n_hvx(sess);
    const size_t   vtcm_size        = htp_session_vtcm_size(sess);
    const size_t   row_size         = src0->ne[0] * elem_size;
    const size_t   row_size_aligned = hex_round_up(row_size, 128);

    kparams->src0_elem_size        = (uint8_t) elem_size;
    kparams->src1_elem_size        = (uint8_t) elem_size;
    kparams->dst_elem_size         = (uint8_t) elem_size;
    kparams->src0_row_size_aligned = (uint32_t) row_size_aligned;
    kparams->src1_row_size_aligned = (uint32_t) row_size_aligned;
    kparams->dst_row_size_aligned  = (uint32_t) row_size_aligned;

    if (all_contig) {
        struct htp_binary_vtcm_layout L;
        return htp_binary_solve_chunked(&L, kparams, (uint32_t) ggml_nelements(src0),
                                        (uint32_t) elem_size, (uint32_t) elem_size, (uint32_t) elem_size,
                                        max_hvx_sess, n_srcs, false, vtcm_size);
    }

    const uint32_t src0_nrows       = ggml_nrows(src0);
    const uint32_t min_rows_per_hvx = (uint32_t) (std::max<size_t>(1, (128 + row_size - 1) / row_size));
    const uint32_t max_hvx          = (std::max)(1u, src0_nrows / min_rows_per_hvx);

    kparams->kernel_type = HTP_BINARY_KERNEL_SAME_SHAPE;
    kparams->n_hvx       = (std::min)(max_hvx_sess, max_hvx);
    kparams->n_srcs      = (uint8_t) n_srcs;

    for (uint32_t s = 0; s < n_srcs; ++s) {
        const struct ggml_tensor * in = node.inputs[s];
        if (src0->ne[2] > 1 && in->nb[2] != in->ne[1] * in->nb[1]) {
            kparams->flags |= HTP_BINARY_FLAG_SPLIT_NE01;
        }
        if (src0->ne[3] > 1 && in->nb[3] != in->ne[2] * in->nb[2]) {
            kparams->flags |= HTP_BINARY_FLAG_SPLIT_NE02;
        }
    }
    if (src0->ne[2] > 1 && dst->nb[2] != dst->ne[1] * dst->nb[1]) {
        kparams->flags |= HTP_BINARY_FLAG_SPLIT_NE01;
    }
    if (src0->ne[3] > 1 && dst->nb[3] != dst->ne[2] * dst->nb[2]) {
        kparams->flags |= HTP_BINARY_FLAG_SPLIT_NE02;
    }

    kparams->div_ne01  = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->div_ne012 = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[2]));
    kparams->div_ne11  = init_fastdiv_values((uint32_t) src1->ne[1]);
    kparams->div_ne12  = init_fastdiv_values((uint32_t) src1->ne[2]);
    kparams->div_ne13  = init_fastdiv_values((uint32_t) src1->ne[3]);

    struct htp_binary_vtcm_layout L;
    htp_binary_vtcm_layout_build(&L, kparams, vtcm_size);
    if (L.rows_per_buffer == 0 || L.total_bytes > vtcm_size) {
        return false;
    }

    kparams->rows_per_buffer = L.rows_per_buffer;
    kparams->vtcm_size       = (uint32_t) L.total_bytes;

    return true;
}

static bool htp_kparams_solve_unary_impl(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst,
    struct htp_unary_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (!htp_op_is_unary((htp_op_code) op)) {
        return false;
    }

    const bool is_rms_norm = (op == HTP_OP_RMS_NORM || op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU);

    if (op == HTP_OP_HADAMARD) {
        const int64_t n = src0->ne[0];
        if (n < 32 || (n & (n - 1)) != 0) {
            return false;
        }
        if (dst->src[0]->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16)) {
            return false;
        }
    } else if (is_rms_norm) {
        if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
            (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_F16)) {
            return false;
        }
        if (op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU) {
            if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
                !ggml_is_contiguous_rows(src1) || src1->ne[0] != src0->ne[0]) {
                return false;
            }
        }
        if (op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU) {
            if ((src2->type != GGML_TYPE_F32 && src2->type != GGML_TYPE_F16) ||
                !ggml_is_contiguous_rows(src2) || !ggml_are_same_shape(src0, src2)) {
                return false;
            }
        }
    } else {
        if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || dst->type != src0->type) {
            return false;
        }
        if (op == HTP_OP_TRI && (src0->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0))) {
            return false;
        }
        if (src0->type == GGML_TYPE_F16) {
            switch (op) {
                case HTP_OP_NORM:
                case HTP_OP_L2_NORM:
                case HTP_OP_SCALE:
                case HTP_OP_CLAMP:
                case HTP_OP_LEAKY_RELU:
                case HTP_OP_SQR:
                case HTP_OP_SQRT:
                case HTP_OP_UNARY_NEG:
                case HTP_OP_UNARY_EXP:
                case HTP_OP_UNARY_SIGMOID:
                case HTP_OP_UNARY_SILU:
                case HTP_OP_UNARY_GELU:
                case HTP_OP_UNARY_GELU_QUICK:
                case HTP_OP_UNARY_GELU_ERF:
                case HTP_OP_UNARY_SOFTPLUS:
                case HTP_OP_UNARY_TANH:
                case HTP_OP_UNARY_LOG:
                case HTP_OP_UNARY_ABS:
                case HTP_OP_UNARY_RELU:
                case HTP_OP_UNARY_STEP:
                case HTP_OP_UNARY_CEIL:
                case HTP_OP_UNARY_SGN:
                    break;
                default:
                    return false;
            }
        }
    }

    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous(dst) || !ggml_are_same_shape(src0, dst)) {
        return false;
    }

    const size_t src0_elem_size = ggml_type_size(src0->type);
    const size_t dst_elem_size  = ggml_type_size(dst->type);

    const size_t dst_data_row_size  = dst->ne[0] * dst_elem_size;

    const uint32_t mdev_count     = htp_session_mdev_count(sess);
    const uint32_t src0_nrows     = (uint32_t) ggml_nrows(src0);
    const uint32_t nrows_per_mdev = (src0_nrows < mdev_count) ? src0_nrows : (src0_nrows + mdev_count - 1) / mdev_count;
    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), (std::max)(1u, nrows_per_mdev));
    const size_t   vtcm_size      = htp_session_vtcm_size(sess);

    kparams->n_hvx = n_hvx;

    const bool has_src1_mul = (op == HTP_OP_RMS_NORM_MUL || op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU);
    const bool has_src2     = (op == HTP_OP_RMS_NORM_MUL_ADD || op == HTP_OP_RMS_NORM_MUL_GLU);
    const bool is_row_bcast = has_src1_mul && ggml_is_vector(src1);
    bool broadcast_src1     = false;
    if (op == HTP_OP_RMS_NORM_MUL) {
        const bool is_dim1_bcast = (src1->ne[1] == src0->ne[1] && ggml_is_matrix(src1) && !ggml_is_matrix(src0));
        if (!is_row_bcast && !is_dim1_bcast && !ggml_are_same_shape(src0, src1)) {
            return false;
        }
        broadcast_src1 = is_row_bcast || is_dim1_bcast;
    } else if (has_src2) {
        if (!is_row_bcast && !(src1->ne[1] == src0->ne[1] && ggml_is_matrix(src1))) {
            return false;
        }
        broadcast_src1 = true;
    }
    const uint32_t src1_nrows = broadcast_src1 ? (uint32_t) src1->ne[1] : 0;
    if (broadcast_src1) {
        kparams->flags |= HTP_UNARY_FLAG_BCAST_SRC1;
    }

    const size_t   src1_elem_size     = has_src1_mul ? ggml_type_size(src1->type) : sizeof(float);
    const size_t   src2_elem_size     = has_src2 ? ggml_type_size(src2->type) : sizeof(float);
    const size_t   src0_data_row_size = (size_t) src0->ne[0] * src0_elem_size;
    const size_t   src2_data_row_size = has_src2 ? (size_t) src2->ne[0] * src2_elem_size : 0;
    const uint32_t ne01               = (uint32_t) src0->ne[1];
    const auto     is_slice_dma       = [](const ggml_tensor * t, size_t row_bytes, bool is_contig) {
        return !is_contig && t->ne[1] > 1 && t->ne[2] > 1 && ggml_is_3d(t) &&
               ggml_is_contiguous_to_2(t) && (row_bytes & 127) == 0;
    };
    const bool     src0_contig        = ggml_is_contiguous_1(src0);
    const bool     src1_contig        = (has_src1_mul && !broadcast_src1) ? ggml_is_contiguous_1(src1) : true;
    const bool     src2_contig        = has_src2 ? ggml_is_contiguous_1(src2) : true;
    const bool     src0_slice_dma     = (!has_src1_mul || broadcast_src1) && is_slice_dma(src0, src0_data_row_size, src0_contig);
    const bool     src2_slice_dma     = has_src2 && is_slice_dma(src2, src2_data_row_size, src2_contig);
    const bool     all_contig         = src0_contig && src1_contig && src2_contig;
    const bool     block_slice_dma    = !all_contig && (src0_contig || src0_slice_dma) && src1_contig && (src2_contig || src2_slice_dma);
    const uint32_t src0_nrows_per_hvx = (nrows_per_mdev + n_hvx - 1) / n_hvx;
    const uint32_t min_block_rows     = (uint32_t) (std::max<size_t>(1, 2048 / dst_data_row_size));
    uint32_t       max_block          = (all_contig || block_slice_dma) ? src0_nrows : ne01;
    if (src0_nrows_per_hvx >= 2 * min_block_rows) {
        max_block = (std::min)(max_block, (std::max)(min_block_rows, src0_nrows_per_hvx / 4));
    }
    if (block_slice_dma && max_block > ne01) {
        max_block = (max_block / ne01) * ne01;
    }

    if (src0_contig)    { kparams->flags |= HTP_UNARY_FLAG_SRC0_CONTIG; }
    if (src1_contig)    { kparams->flags |= HTP_UNARY_FLAG_SRC1_CONTIG; }
    if (src2_contig)    { kparams->flags |= HTP_UNARY_FLAG_SRC2_CONTIG; }
    if (src0_slice_dma) { kparams->flags |= HTP_UNARY_FLAG_SRC0_SLICE_DMA; }
    if (src2_slice_dma) { kparams->flags |= HTP_UNARY_FLAG_SRC2_SLICE_DMA; }

    struct htp_unary_vtcm_layout L;
    uint32_t col_tile            = 0;
    uint32_t vtcm_row_per_hvx    = 0;

    htp_unary_solve_layout(&L, op, src0->ne[0], dst->ne[0],
                           has_src1_mul ? src1->ne[0] : 0,
                           max_block, broadcast_src1, src1_nrows, n_hvx, vtcm_size,
                           src0_elem_size, dst_elem_size, src1_elem_size, src2_elem_size,
                           &col_tile, &vtcm_row_per_hvx);

    kparams->col_tile  = col_tile;
    kparams->vtcm_size = L.total_bytes;
    kparams->block     = col_tile ? 0 : vtcm_row_per_hvx;

    const uint32_t tiles_per_row = col_tile > 0 ? (src0->ne[0] + col_tile - 1) / col_tile : 1;
    kparams->tiles_per_row       = tiles_per_row;
    kparams->div_ne01            = init_fastdiv_values(src0->ne[1]);
    kparams->div_ne02            = init_fastdiv_values(src0->ne[2]);
    kparams->div_ne012           = init_fastdiv_values(src0->ne[1] * src0->ne[2]);

    if (op == HTP_OP_RMS_NORM_MUL_GLU && col_tile > 0) {
        return false;
    }

    return (col_tile > 0 || vtcm_row_per_hvx > 0) && L.total_bytes <= vtcm_size;
}

static bool htp_kparams_solve_repeat_get_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (src0->type != GGML_TYPE_F32  && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_I32  &&
        src0->type != GGML_TYPE_Q1_0 && src0->type != GGML_TYPE_Q2_0 && src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_Q8_0 &&
        src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }

    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(src1) || !ggml_is_contiguous_rows(dst)) {
        return false;
    }

    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }

    const bool tiled = ggml_hexagon_tensor_is_tiled(src0);

    if (src0->type == GGML_TYPE_I32) {
        if (dst->type != GGML_TYPE_I32 || tiled) {
            return false;
        }
    } else if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne02 = src0->ne[2];
    const uint32_t ne03 = src0->ne[3];

    const uint32_t ne10 = src1->ne[0];
    const uint32_t ne11 = src1->ne[1];
    const uint32_t ne12 = src1->ne[2];
    const uint32_t nr   = ne10 * ne11 * ne12;

    const int wtype = (tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;

    if (tiled) {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_TILED;
    } else if (src0->type == dst->type) {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_SAMETYPE;
    } else {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_FLAT;
    }

    const uint32_t total_tasks          = nr;
    const uint32_t min_tasks_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst->nb[1] - 1) / dst->nb[1]));
    const uint32_t max_hvx              = (std::max)(1u, total_tasks / min_tasks_per_hvx);
    const size_t   vtcm_size            = htp_session_vtcm_size(sess);

    kparams->n_hvx = (std::min)(htp_session_n_hvx(sess), max_hvx);

    struct htp_get_rows_vtcm_layout vtcm_layout = {};
    while (kparams->n_hvx > 0) {
        htp_get_rows_vtcm_layout_build(&vtcm_layout, kparams->kernel_type, wtype, dst->type, ne00, kparams->n_hvx);
        if (vtcm_layout.total_bytes <= vtcm_size) {
            break;
        }
        --kparams->n_hvx;
    }

    if (kparams->n_hvx == 0 && total_tasks > 0) {
        htp_get_rows_vtcm_layout_build(&vtcm_layout, kparams->kernel_type, wtype, dst->type, ne00, 1);
    }

    kparams->vtcm_size   = (total_tasks == 0) ? 0 : vtcm_layout.total_bytes;
    kparams->total_tasks = total_tasks;

    kparams->div_ne10      = ne10 > 0 ? init_fastdiv_values(ne10) : fastdiv_values{0, 0};
    kparams->div_ne10_ne11 = (ne10 * ne11) > 0 ? init_fastdiv_values(ne10 * ne11) : fastdiv_values{0, 0};
    kparams->div_ne02      = ne02 > 0 ? init_fastdiv_values(ne02) : fastdiv_values{0, 0};
    kparams->div_ne03      = ne03 > 0 ? init_fastdiv_values(ne03) : fastdiv_values{0, 0};

    if (total_tasks == 0) {
        return true;
    }
    return kparams->n_hvx > 0 && (size_t) kparams->vtcm_size <= vtcm_size;
}

static bool htp_kparams_solve_get_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_get_rows_kernel_params * kparams
) {
    return htp_kparams_solve_repeat_get_rows(sess, op->src[0], op->src[1], op, kparams);
}

static bool htp_kparams_solve_set_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_set_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op->src[2] ? op->src[2] : op;

    if (dst->type == GGML_TYPE_Q8_0 && src0->ne[0] < 32) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
        return false;
    }
    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_Q8_0) {
        return false;
    }

    const uint32_t nr = src0->ne[1];

    kparams->n_hvx       = (std::min)(htp_session_n_hvx(sess), nr);
    kparams->total_tasks = nr;

    struct htp_set_rows_vtcm_layout vtcm_layout;
    htp_set_rows_vtcm_layout_build(&vtcm_layout, src0->type, dst->type, src0->ne[0], kparams->n_hvx);
    kparams->vtcm_size = vtcm_layout.total_bytes;

    return vtcm_layout.total_bytes <= htp_session_vtcm_size(sess);
}

static bool htp_kparams_solve_softmax(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_softmax_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_F16)) {
        return false;
    }
    if (src1) {
        if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
            src0->ne[0] != src1->ne[0] || src1->ne[1] < src0->ne[1] ||
            src0->ne[2] % src1->ne[2] != 0 || src0->ne[3] % src1->ne[3] != 0 ||
            !ggml_is_contiguous(src1)) {
            return false;
        }
    }
    if (src2) {
        if (src2->type != GGML_TYPE_F32 ||
            src2->ne[0] != src0->ne[2] ||
            src2->ne[1] != 1 || src2->ne[2] != 1 || src2->ne[3] != 1 ||
            !ggml_is_contiguous(src2)) {
            return false;
        }
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const uint32_t src0_nrows          = ggml_nrows(src0);
    const size_t   dst_data_row_size   = op->ne[0] * ggml_type_size(op->type);
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_data_row_size - 1) / dst_data_row_size));
    const uint32_t max_hvx             = (std::max)(1u, src0_nrows / min_rows_per_hvx);
    const uint32_t n_hvx               = (std::min)(htp_session_n_hvx(sess), max_hvx);

    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    &op->op_params[0], sizeof(float));
    memcpy(&max_bias, &op->op_params[1], sizeof(float));

    if (max_bias > 0.0f && src1 != nullptr && src0->ne[2] > 512) {
        return false;
    }

    kparams->scale    = scale;
    kparams->max_bias = max_bias;

    const uint32_t n_head      = src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    kparams->n_head      = n_head;
    kparams->n_head_log2 = n_head_log2;

    if (max_bias > 0.0f && n_head_log2 > 0) {
        kparams->m0 = powf(2.0f, -(max_bias) / n_head_log2);
        kparams->m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    } else {
        kparams->m0 = 1.0f;
        kparams->m1 = 1.0f;
    }

    const bool src0_f16 = (src0->type == GGML_TYPE_F16);
    const bool dst_f16  = (dst->type  == GGML_TYPE_F16);
    const bool use_src1 = (src1 != nullptr);
    const bool use_f16  = (src1 != nullptr && src1->type == GGML_TYPE_F16);
    const bool use_src2 = (src2 != nullptr);

    kparams->flags = (src0_f16 ? HTP_SOFTMAX_FLAG_SRC0_F16 : 0) |
                     (dst_f16  ? HTP_SOFTMAX_FLAG_DST_F16  : 0) |
                     (use_src1 ? HTP_SOFTMAX_FLAG_USE_SRC1 : 0) |
                     (use_f16  ? HTP_SOFTMAX_FLAG_SRC1_F16 : 0) |
                     (use_src2 ? HTP_SOFTMAX_FLAG_USE_SRC2 : 0);

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne10 = src1 ? src1->ne[0] : 1;

    struct htp_softmax_vtcm_layout layout;
    htp_softmax_vtcm_layout_build(&layout,
                                  ne00,
                                  ne10,
                                  n_head,
                                  src0_f16,
                                  dst_f16,
                                  use_src1,
                                  use_f16,
                                  use_src2,
                                  n_hvx);
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->n_hvx     = n_hvx;
    kparams->vtcm_size = (uint32_t) layout.total_bytes;

    if (src0_f16) {
        if (!use_src1) {
            kparams->kernel_type = HTP_SOFTMAX_KERNEL_SRC16_NOMASK;
        } else if (use_f16) {
            kparams->kernel_type = HTP_SOFTMAX_KERNEL_SRC16_MASK_F16;
        } else {
            kparams->kernel_type = HTP_SOFTMAX_KERNEL_SRC16_MASK_F32;
        }
    } else {
        if (!use_src1) {
            kparams->kernel_type = HTP_SOFTMAX_KERNEL_NOMASK;
        } else if (use_f16) {
            kparams->kernel_type = HTP_SOFTMAX_KERNEL_MASK_F16;
        } else {
            kparams->kernel_type = HTP_SOFTMAX_KERNEL_MASK_F32;
        }
    }

    if (src0->ne[1] > 0) kparams->div_ne01 = init_fastdiv_values(src0->ne[1]);
    if (src0->ne[2] > 0) kparams->div_ne02 = init_fastdiv_values(src0->ne[2]);
    const uint32_t ne12 = src1 ? src1->ne[2] : 1;
    const uint32_t ne13 = src1 ? src1->ne[3] : 1;
    if (ne12 > 0) kparams->div_ne12 = init_fastdiv_values(ne12);
    if (ne13 > 0) kparams->div_ne13 = init_fastdiv_values(ne13);

    return true;
}

static bool htp_kparams_solve_rope(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_rope_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    if (!ggml_rope_get_truncate(op)) {
        return false;
    }

    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }
    const bool is_f32 = (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const bool is_f16 = (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16);
    if ((!is_f32 && !is_f16) || src1->type != GGML_TYPE_I32) {
        return false;
    }
    if (src0->ne[0] <= 0) {
        return false;
    }

    const uint32_t src0_nrows = ggml_nrows(src0);
    if (src0_nrows == 0) {
        return false;
    }

    const int32_t * op_params = &op->op_params[0];
    const int n_dims = op_params[1];
    const int mode   = op_params[2];
    const int n_offs = op_params[15];

    if (n_dims < 0 || n_dims % 2 != 0) {
        return false;
    }
    if (n_offs < 0 || (n_offs % 32 != 0) || (n_offs + n_dims > src0->ne[0])) {
        return false;
    }

    float freq_base;
    memcpy(&freq_base, op_params + 5, sizeof(float));
    if (freq_base < 0.0f) {
        return false;
    }

    if (mode != GGML_ROPE_TYPE_NORMAL &&
        mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_VISION &&
        mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    const bool is_mrope = (mode & GGML_ROPE_TYPE_MROPE) != 0;

    if (mode == GGML_ROPE_TYPE_VISION && (n_dims != (int) (src0->ne[0] / 2) || n_offs != 0)) {
        return false;
    }
    if (is_mrope) {
        const int32_t * sections = op_params + 11;
        if (sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) {
            return false;
        }
    }

    const int64_t min_pos_len = (is_mrope || mode == GGML_ROPE_TYPE_VISION) ? src0->ne[2] * 4 : src0->ne[2];
    if (src1->ne[0] < min_pos_len || !ggml_is_contiguous(src1)) {
        return false;
    }

    if (src2) {
        if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2) || src2->ne[0] < (n_dims / 2)) {
            return false;
        }
    }

    const size_t elem_size = is_f16 ? sizeof(ggml_fp16_t) : sizeof(float);
    if (src0->nb[0] != elem_size || dst->nb[0] != elem_size ||
        src0->nb[1] < src0->ne[0] * elem_size || dst->nb[1] < dst->ne[0] * elem_size) {
        return false;
    }

    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), src0_nrows);
    const uint32_t n_freq_factors = src2 ? (uint32_t) src2->ne[0] : 0;

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build(&layout, src0->ne[0], elem_size, n_hvx, n_freq_factors);
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    const int n_ctx_orig = op_params[4];
    float beta_fast, beta_slow;
    memcpy(&beta_fast, op_params + 9,  sizeof(float));
    memcpy(&beta_slow, op_params + 10, sizeof(float));

    kparams->n_hvx          = n_hvx;
    kparams->vtcm_size      = (uint32_t) layout.total_bytes;
    kparams->theta_scale    = (n_dims > 0) ? std::pow(freq_base, -2.0f / n_dims) : 0.0f;
    kparams->theta_scale_32 = (n_dims > 0) ? std::pow(freq_base, -64.0f / n_dims) : 0.0f;
    {
        const float inv_2log_fb = 1.0f / (2.0f * std::log(freq_base));
        const float start       = std::floor(n_dims * std::log(n_ctx_orig / (beta_fast * 2.0f * (float) M_PI)) * inv_2log_fb);
        const float end         = std::ceil(n_dims * std::log(n_ctx_orig / (beta_slow * 2.0f * (float) M_PI)) * inv_2log_fb);
        kparams->corr_dims[0]   = std::max(0.0f, start);
        kparams->corr_dims[1]   = std::min((float) (n_dims - 1), end);
    }
    kparams->div_ne2_ne1 = init_fastdiv_values(dst->ne[2] * dst->ne[1]);
    kparams->div_ne1     = init_fastdiv_values(dst->ne[1]);

    return true;
}

static bool htp_kparams_solve_sum_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_sum_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    const uint32_t ne00         = src0->ne[0];
    const uint32_t src0_nrows   = ggml_nrows(src0);
    const uint32_t max_hvx_sess = htp_session_n_hvx(sess);

    if (op->op == GGML_OP_SUM_ROWS) {
        if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
            (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_F16)) {
            return false;
        }
        if (dst->ne[0] != 1 ||
            dst->ne[1] != src0->ne[1] ||
            dst->ne[2] != src0->ne[2] ||
            dst->ne[3] != src0->ne[3]) {
            return false;
        }
        if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous(dst)) {
            return false;
        }

        const size_t src0_elem_size        = ggml_type_size(src0->type);
        const size_t dst_elem_size         = ggml_type_size(dst->type);
        const size_t src0_data_row_size    = (size_t) ne00 * src0_elem_size;
        const size_t src0_row_size_aligned = hex_round_up(src0_data_row_size, 128);
        const size_t vtcm_size             = htp_session_vtcm_size(sess);

        const uint32_t min_rpt = (src0_data_row_size < 1024) ? 32 : 1;
        const uint32_t max_hvx = (std::max)(1u, src0_nrows / min_rpt);
        uint32_t       n_hvx   = (std::min)(max_hvx_sess, max_hvx);

        while (n_hvx > 1 && 2 * (src0_row_size_aligned + 128) * n_hvx > vtcm_size) {
            n_hvx--;
        }
        if (n_hvx == 0 || 2 * (src0_row_size_aligned + 128) * n_hvx > vtcm_size) {
            return false;
        }

        const bool can_2d_dma  = (src0_nrows > 1) &&
                                 (src0->nb[1] >= src0_data_row_size);
        const bool src0_contig = can_2d_dma && ggml_is_contiguous_1(src0);

        const uint32_t src0_nrows_per_hvx = (src0_nrows + n_hvx - 1) / n_hvx;
        const uint32_t min_block_rows     = (uint32_t) (std::max<size_t>(1, 2048 / src0_data_row_size));
        uint32_t       max_block          = !can_2d_dma ? 1u : (src0_contig ? src0_nrows : (uint32_t) src0->ne[1]);
        if (max_block > 1 && src0_nrows_per_hvx >= 2 * min_block_rows) {
            max_block = (std::min)(max_block, (std::max)(min_block_rows, src0_nrows_per_hvx / 4));
        }
        max_block = (std::min)(max_block, 512u);
        max_block = (std::max)(max_block, 1u);

        const size_t per_hvx_budget = vtcm_size / (2 * n_hvx);
        uint32_t block = (per_hvx_budget > 128)
            ? (uint32_t) ((per_hvx_budget - 128) / (src0_row_size_aligned + dst_elem_size))
            : 1u;
        block = (std::min)(block, max_block);
        block = (std::max)(block, 1u);

        struct htp_sum_rows_vtcm_layout L;
        htp_sum_rows_vtcm_layout_build(&L, src0_data_row_size, dst_elem_size, block, n_hvx);
        while (block > 1 && L.total_bytes > vtcm_size) {
            block--;
            htp_sum_rows_vtcm_layout_build(&L, src0_data_row_size, dst_elem_size, block, n_hvx);
        }
        if (L.total_bytes > vtcm_size) {
            return false;
        }

        kparams->n_hvx       = n_hvx;
        kparams->block       = block;
        kparams->src0_contig = src0_contig ? 1 : 0;
        kparams->vtcm_size   = (uint32_t) L.total_bytes;
        kparams->div_ne01    = init_fastdiv_values((uint32_t) src0->ne[1]);
        kparams->div_ne02    = init_fastdiv_values((uint32_t) src0->ne[2]);
        kparams->div_ne012   = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[2]));

        return true;
    }

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
        return false;
    }
    if (op->op == GGML_OP_ARGMAX) {
        if (dst->type != GGML_TYPE_I32) {
            return false;
        }
    } else if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const size_t   vtcm_size      = htp_session_vtcm_size(sess);
    const size_t   src0_elem_size = ggml_type_size(src0->type);
    const uint32_t elems_per_vec  = (uint32_t) (128 / src0_elem_size);

    auto fit_vtcm = [&](struct htp_sum_vtcm_layout * L, uint32_t & chunk_elems, uint32_t & n_hvx) -> bool {
        htp_sum_vtcm_layout_build(L, chunk_elems, src0_elem_size, n_hvx);
        while (L->total_bytes > vtcm_size && chunk_elems > elems_per_vec) {
            chunk_elems = (std::max)(elems_per_vec, (chunk_elems / 2) & ~(elems_per_vec - 1));
            htp_sum_vtcm_layout_build(L, chunk_elems, src0_elem_size, n_hvx);
        }
        while (L->total_bytes > vtcm_size && n_hvx > 1) {
            n_hvx--;
            htp_sum_vtcm_layout_build(L, chunk_elems, src0_elem_size, n_hvx);
        }
        return L->total_bytes <= vtcm_size;
    };

    if (op->op == GGML_OP_SUM) {
        const uint32_t total_elems = (uint32_t) ggml_nelements(src0);
        uint32_t       n_hvx       = (total_elems >= 1024) ? max_hvx_sess : 1;
        uint32_t       chunk_elems = (std::min)(4096u, (uint32_t) hex_round_up((std::max)(1u, total_elems), elems_per_vec));

        struct htp_sum_vtcm_layout L;
        if (!fit_vtcm(&L, chunk_elems, n_hvx)) {
            return false;
        }

        const uint32_t raw_chunk = (total_elems + n_hvx - 1) / n_hvx;

        kparams->n_hvx         = n_hvx;
        kparams->elems_per_hvx = hex_round_up(raw_chunk, elems_per_vec);
        kparams->chunk_elems   = chunk_elems;
        kparams->vtcm_size     = (uint32_t) L.total_bytes;
    } else if (op->op == GGML_OP_ARGMAX && src0_nrows <= 1) {
        uint32_t n_hvx       = (ne00 >= 1024) ? max_hvx_sess : 1;
        uint32_t chunk_elems = (std::min)(4096u, (uint32_t) hex_round_up((std::max)(1u, ne00), elems_per_vec));

        struct htp_sum_vtcm_layout L;
        if (!fit_vtcm(&L, chunk_elems, n_hvx)) {
            return false;
        }

        const uint32_t raw_chunk = (ne00 + n_hvx - 1) / n_hvx;

        kparams->n_hvx         = n_hvx;
        kparams->elems_per_hvx = hex_round_up(raw_chunk, elems_per_vec);
        kparams->chunk_elems   = chunk_elems;
        kparams->vtcm_size     = (uint32_t) L.total_bytes;
    } else {
        const uint32_t min_rpt = (src0->nb[1] < 1024) ? 32 : 1;
        const uint32_t max_hvx = (std::max)(1u, src0_nrows / min_rpt);
        uint32_t       n_hvx   = (std::min)(max_hvx_sess, max_hvx);
        uint32_t       chunk_elems = (std::min)(4096u, (uint32_t) hex_round_up((std::max)(1u, ne00), elems_per_vec));

        struct htp_sum_vtcm_layout L;
        if (!fit_vtcm(&L, chunk_elems, n_hvx)) {
            return false;
        }

        kparams->n_hvx       = n_hvx;
        kparams->chunk_elems = chunk_elems;
        kparams->vtcm_size   = (uint32_t) L.total_bytes;
    }

    return true;
}

static bool htp_kparams_solve_unary_mul_glu(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_glu_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (!htp_op_is_glu((htp_op_code) op)) {
        return false;
    }
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || dst->type != src0->type) {
        return false;
    }
    if ((op == HTP_OP_GLU_GEGLU_QUICK || op == HTP_OP_GLU_GEGLU_ERF) && src0->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t elem_size = ggml_type_size(src0->type);
    const auto is_valid_src = [elem_size](const struct ggml_tensor * t) {
        return ggml_is_contiguous_1(t) && t->nb[0] == elem_size &&
               (t->ne[1] <= 1 || t->nb[1] >= (size_t) t->ne[0] * elem_size);
    };

    if (!is_valid_src(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src1 && (src1->type != src0->type || !ggml_are_same_shape(src0, src1) || !is_valid_src(src1))) {
        return false;
    }

    const uint32_t mdev_count     = htp_session_mdev_count(sess);
    const size_t   dst_row_size   = dst->ne[0] * elem_size;
    const uint32_t src0_nrows     = (uint32_t) ggml_nrows(src0);
    const uint32_t nrows_per_mdev = (src0_nrows < mdev_count) ? src0_nrows : (src0_nrows + mdev_count - 1) / mdev_count;
    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), (std::max)(1u, nrows_per_mdev));
    const size_t   vtcm_size      = htp_session_vtcm_size(sess);

    const size_t   row_size_aligned    = hex_round_up(dst_row_size, 128);
    uint32_t       vtcm_row_per_hvx    = (uint32_t) (vtcm_size / (n_hvx * 3 * row_size_aligned));
    vtcm_row_per_hvx                  &= ~1u;
    if (vtcm_row_per_hvx < 2) {
        return false;
    }

    const uint32_t src0_nrows_per_hvx = (nrows_per_mdev + n_hvx - 1) / n_hvx;
    if (src0_nrows_per_hvx >= 2 && vtcm_row_per_hvx > src0_nrows_per_hvx) {
        uint32_t target_rpt = (src0_nrows_per_hvx >= 4) ? (src0_nrows_per_hvx / 2) & ~1u : 2;
        vtcm_row_per_hvx    = (std::max)(2u, (std::min)(vtcm_row_per_hvx, target_rpt));
    }

    struct htp_glu_vtcm_layout L;
    htp_glu_vtcm_layout_build(&L, dst_row_size, n_hvx, vtcm_row_per_hvx);

    kparams->n_hvx               = n_hvx;
    kparams->vtcm_row_per_hvx    = L.vtcm_row_per_hvx;
    kparams->vtcm_size           = (uint32_t) L.total_bytes;

    return true;
}

static bool htp_kparams_solve_repeat(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_repeat_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        (dst->type != src0->type && !(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16))) {
        return false;
    }
    const size_t src_elem_size = ggml_type_size(src0->type);
    const size_t dst_elem_size = ggml_type_size(dst->type);

    if (!ggml_can_repeat(src0, dst) || ggml_is_transposed(src0) || ggml_is_transposed(dst)) {
        return false;
    }
    if (src0->nb[0] != src_elem_size || dst->nb[0] != dst_elem_size) {
        return false;
    }

    const uint32_t ne00                = (uint32_t) src0->ne[0];
    const uint32_t nr0                 = (uint32_t) (dst->ne[0] / src0->ne[0]);
    const uint32_t total_dst_rows      = (uint32_t) ggml_nrows(dst);
    const size_t   src_row_size        = (size_t) ne00 * src_elem_size;
    const size_t   dst_row_size        = (size_t) dst->ne[0] * dst_elem_size;
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_row_size - 1) / dst_row_size));
    const uint32_t max_hvx             = (std::max)(1u, total_dst_rows / min_rows_per_hvx);
    const uint32_t orig_n_hvx          = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const size_t   vtcm_size           = htp_session_vtcm_size(sess);

    uint32_t n_hvx      = orig_n_hvx;
    uint32_t tile_elems = ne00;
    uint32_t dst_reps   = nr0;
    uint32_t pipelined  = 1;

    struct htp_repeat_vtcm_layout L;
    htp_repeat_vtcm_layout_build(&L, src_row_size, dst_row_size, 2, n_hvx);
    while (L.total_bytes > vtcm_size && n_hvx > 1) {
        n_hvx--;
        htp_repeat_vtcm_layout_build(&L, src_row_size, dst_row_size, 2, n_hvx);
    }

    if (L.total_bytes > vtcm_size) {
        // Fallback to single-buffered row or column-tiled DMA
        pipelined = 0;
        n_hvx     = orig_n_hvx;
        const size_t dst_unit_bytes = (size_t) ne00 * dst_elem_size;

        htp_repeat_vtcm_layout_build(&L, src_row_size, dst_unit_bytes, 1, n_hvx);
        while (L.total_bytes > vtcm_size && n_hvx > 1) {
            n_hvx--;
            htp_repeat_vtcm_layout_build(&L, src_row_size, dst_unit_bytes, 1, n_hvx);
        }

        if (L.total_bytes <= vtcm_size) {
            tile_elems = ne00;
            const size_t per_hvx_budget = vtcm_size / n_hvx;
            const size_t dst_budget     = per_hvx_budget > L.src_buf_bytes ? (per_hvx_budget - L.src_buf_bytes) : dst_unit_bytes;
            dst_reps = (uint32_t) (std::min<size_t>(nr0, (std::max<size_t>(1, dst_budget / dst_unit_bytes))));
            htp_repeat_vtcm_layout_build(&L, src_row_size, (size_t) dst_reps * dst_unit_bytes, 1, n_hvx);
            while (L.total_bytes > vtcm_size && dst_reps > 1) {
                dst_reps = (std::max)(1u, dst_reps / 2);
                htp_repeat_vtcm_layout_build(&L, src_row_size, (size_t) dst_reps * dst_unit_bytes, 1, n_hvx);
            }
        } else {
            // Single src row exceeds VTCM: column-tile along dim0
            dst_reps   = 1;
            n_hvx      = orig_n_hvx;
            tile_elems = (std::min)(ne00, 4096u);
            if (tile_elems > 64) {
                tile_elems = (tile_elems / 64) * 64;
            }
            htp_repeat_vtcm_layout_build(&L, (size_t) tile_elems * src_elem_size, (size_t) tile_elems * dst_elem_size, 1, n_hvx);
            while (L.total_bytes > vtcm_size && tile_elems > 64) {
                tile_elems = (std::max)(64u, ((tile_elems / 2) / 64) * 64);
                htp_repeat_vtcm_layout_build(&L, (size_t) tile_elems * src_elem_size, (size_t) tile_elems * dst_elem_size, 1, n_hvx);
            }
            while (L.total_bytes > vtcm_size && n_hvx > 1) {
                n_hvx--;
                htp_repeat_vtcm_layout_build(&L, (size_t) tile_elems * src_elem_size, (size_t) tile_elems * dst_elem_size, 1, n_hvx);
            }
        }
    }

    if (L.total_bytes > vtcm_size) {
        return false;
    }

    kparams->n_hvx      = n_hvx;
    kparams->nr0        = nr0;
    kparams->tile_elems = tile_elems;
    kparams->dst_reps   = dst_reps;
    kparams->pipelined  = pipelined;
    kparams->vtcm_size  = (uint32_t) L.total_bytes;

    kparams->div_ne1  = init_fastdiv_values(dst->ne[1]);
    kparams->div_ne12 = init_fastdiv_values(dst->ne[1] * dst->ne[2]);
    kparams->div_ne01 = init_fastdiv_values(src0->ne[1]);
    kparams->div_ne02 = init_fastdiv_values(src0->ne[2]);
    kparams->div_ne03 = init_fastdiv_values(src0->ne[3]);

    return true;
}

static bool htp_kparams_solve_ssm_conv(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_ssm_conv_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const auto is_valid_type = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16;
    };
    if (!is_valid_type(src0->type) || !is_valid_type(src1->type) || !is_valid_type(dst->type)) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t d_conv_64  = src1->ne[0];
    const int64_t d_inner_64 = src0->ne[1];
    const int64_t n_t_64     = dst->ne[1];
    const int64_t n_s_64     = dst->ne[2];

    if (d_conv_64 <= 0 || d_conv_64 > 32 || d_inner_64 <= 0) {
        return false;
    }
    if (src0->ne[0] != d_conv_64 - 1 + n_t_64 || src0->ne[1] != d_inner_64 || src0->ne[2] != n_s_64) {
        return false;
    }
    if (src1->ne[0] != d_conv_64 || src1->ne[1] != d_inner_64) {
        return false;
    }
    if (dst->ne[0] != d_inner_64 || dst->ne[1] != n_t_64 || dst->ne[2] != n_s_64) {
        return false;
    }

    const size_t src0_elem_size = ggml_type_size(src0->type);
    const size_t src1_elem_size = ggml_type_size(src1->type);
    const size_t dst_elem_size  = ggml_type_size(dst->type);

    if (src0->nb[0] != src0_elem_size || src1->nb[0] != src1_elem_size || dst->nb[0] != dst_elem_size) {
        return false;
    }
    if (src1->nb[1] != (size_t) src1->ne[0] * src1_elem_size) {
        return false;
    }
    if ((d_inner_64 > 1 && src0->nb[1] < (size_t) src0->ne[0] * src0_elem_size) ||
        (n_s_64 > 1 && src0->nb[2] < (size_t) d_inner_64 * src0->nb[1])) {
        return false;
    }
    if ((n_t_64 > 1 && dst->nb[1] < (size_t) d_inner_64 * dst_elem_size) ||
        (n_s_64 > 1 && dst->nb[2] < (size_t) n_t_64 * dst->nb[1])) {
        return false;
    }

    const uint32_t d_conv  = (uint32_t) d_conv_64;
    const uint32_t d_inner = (uint32_t) d_inner_64;
    const uint32_t n_t     = (uint32_t) n_t_64;
    const uint32_t n_s     = (uint32_t) n_s_64;

    const uint32_t n_hvx     = (std::min)(htp_session_n_hvx(sess), (d_inner + 31) / 32);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);

    kparams->n_hvx     = n_hvx;
    kparams->d_conv    = d_conv;
    kparams->d_inner   = d_inner;
    kparams->n_t       = n_t;
    kparams->n_s       = n_s;

    const uint32_t raw_rpt         = (d_inner + n_hvx - 1) / n_hvx;
    const uint32_t d_inner_per_hvx = hex_round_up(raw_rpt, 32);

    struct htp_ssm_conv_vtcm_layout L;
    if (n_t == 1) {
        kparams->d_inner_tile = d_inner_per_hvx;
        kparams->n_t_tile     = 1;
        kparams->n_t_blocks   = 1;
        htp_ssm_conv_vtcm_layout_build(&L, d_inner_per_hvx, d_conv, 1, kparams->d_inner_tile, n_hvx, src0_elem_size);
    } else {
        const uint32_t src1_raw_bytes    = hex_round_up(d_inner_per_hvx * d_conv * sizeof(float), 128) + 128;
        const uint32_t src1_T_bytes      = hex_round_up(d_conv * d_inner_per_hvx * sizeof(float), 128);
        const uint32_t vtcm_src1_per_hvx = src1_raw_bytes + src1_T_bytes;
        const size_t   vtcm_budget       = vtcm_size / n_hvx;

        uint32_t target_max_tile = hex_round_up((d_inner_per_hvx + 3) / 4, 32);
        target_max_tile          = (std::max)(target_max_tile, 32u);
        target_max_tile          = (std::min)(target_max_tile, 128u);

        uint32_t n_t_tile = n_t;
        while (true) {
            const uint32_t ncs_tile         = d_conv - 1 + n_t_tile;
            const uint32_t src0_block_T     = hex_round_up(ncs_tile * 32 * sizeof(float), 128);
            const size_t   fixed_bytes      = vtcm_src1_per_hvx + src0_block_T;
            const size_t   avail_for_tiles  = vtcm_budget > fixed_bytes ? vtcm_budget - fixed_bytes : (128 * 1024);
            const size_t   raw_stride_bytes = htp_ssm_conv_raw_stride_bytes(ncs_tile, src0_elem_size);

            uint32_t d_inner_tile = (uint32_t) (avail_for_tiles / (2 * (raw_stride_bytes + n_t_tile * sizeof(float))));
            d_inner_tile          = (d_inner_tile / 32) * 32;
            if (d_inner_tile == 0) {
                d_inner_tile = 32;
            }
            if (d_inner_tile > target_max_tile) {
                d_inner_tile = target_max_tile;
            }
            if (d_inner_tile > d_inner_per_hvx) {
                d_inner_tile = d_inner_per_hvx;
            }

            htp_ssm_conv_vtcm_layout_build(&L, d_inner_per_hvx, d_conv, n_t_tile, d_inner_tile, n_hvx, src0_elem_size);
            kparams->d_inner_tile = d_inner_tile;
            kparams->n_t_tile     = n_t_tile;
            kparams->n_t_blocks   = (n_t + n_t_tile - 1) / n_t_tile;

            if (L.total_bytes <= vtcm_size || n_t_tile <= 2) {
                break;
            }
            n_t_tile = (std::max)(2u, (n_t_tile + 1) / 2);
        }
    }

    kparams->vtcm_size        = (uint32_t) L.total_bytes;
    kparams->div_d_inner_tile = init_fastdiv_values(kparams->d_inner_tile);

    return L.total_bytes <= vtcm_size;
}

static bool htp_kparams_solve_ssm_conv_token_major(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * state,
    const struct ggml_tensor * weight,
    const struct ggml_tensor * x,
    const struct ggml_tensor * dst,
    const struct ggml_tensor * dst_state,
    const struct ggml_tensor * dst_q,
    const struct ggml_tensor * dst_k,
    float                      l2_rms_eps,
    float                      l2_q_scale,
    float                      l2_k_scale,
    struct htp_ssm_conv_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const auto is_valid_type = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16;
    };
    if (!is_valid_type(state->type) || !is_valid_type(weight->type) ||
        !is_valid_type(x->type) || !is_valid_type(dst->type)) {
        return false;
    }
    if (dst_state && !is_valid_type(dst_state->type)) {
        return false;
    }
    const bool has_l2 = (dst_q != nullptr || dst_k != nullptr);
    if (has_l2 && (!dst_q || !dst_k || dst_q->type != dst->type || dst_k->type != dst->type)) {
        return false;
    }
    if (state->ne[3] != 1 || weight->ne[2] != 1 || weight->ne[3] != 1 ||
        x->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t d_conv_64  = weight->ne[0];
    const int64_t d_inner_64 = weight->ne[1];
    const int64_t n_t_64     = dst->ne[1];
    const int64_t n_s_64     = dst->ne[2];
    const int64_t S_64       = d_conv_64 - 1;

    if (d_conv_64 < 2 || d_conv_64 > 32 || d_inner_64 <= 0 || n_t_64 <= 0 || n_s_64 <= 0) {
        return false;
    }
    if (state->ne[0] != S_64 || state->ne[1] != d_inner_64 || state->ne[2] != n_s_64) {
        return false;
    }
    if (x->ne[0] != d_inner_64 || x->ne[1] != n_t_64 || x->ne[2] != n_s_64) {
        return false;
    }
    if (dst->ne[0] != d_inner_64) {
        return false;
    }

    const size_t state_elem_size  = ggml_type_size(state->type);
    const size_t weight_elem_size = ggml_type_size(weight->type);
    const size_t x_elem_size      = ggml_type_size(x->type);
    const size_t dst_elem_size    = ggml_type_size(dst->type);

    if (state->nb[0] != state_elem_size || weight->nb[0] != weight_elem_size ||
        x->nb[0] != x_elem_size || dst->nb[0] != dst_elem_size) {
        return false;
    }
    if (weight->nb[1] != (size_t) d_conv_64 * weight_elem_size) {
        return false;
    }
    if ((d_inner_64 > 1 && state->nb[1] != (size_t) S_64 * state_elem_size) ||
        (n_s_64 > 1 && state->nb[2] < (size_t) d_inner_64 * state->nb[1])) {
        return false;
    }
    if ((n_t_64 > 1 && x->nb[1] < (size_t) d_inner_64 * x_elem_size) ||
        (n_s_64 > 1 && x->nb[2] < (size_t) n_t_64 * x->nb[1])) {
        return false;
    }
    if ((n_t_64 > 1 && dst->nb[1] < (size_t) d_inner_64 * dst_elem_size) ||
        (n_s_64 > 1 && dst->nb[2] < (size_t) n_t_64 * dst->nb[1])) {
        return false;
    }

    if (dst_state) {
        const size_t dst_state_elem_size = ggml_type_size(dst_state->type);
        if (dst_state->ne[0] != S_64 * d_inner_64 || dst_state->ne[1] != n_s_64 ||
            dst_state->ne[2] != 1 || dst_state->ne[3] != 1 ||
            dst_state->nb[0] != dst_state_elem_size ||
            (n_s_64 > 1 && dst_state->nb[1] < (size_t) S_64 * d_inner_64 * dst_state_elem_size)) {
            return false;
        }
    }

    const uint32_t d_conv  = (uint32_t) d_conv_64;
    const uint32_t d_inner = (uint32_t) d_inner_64;
    const uint32_t n_t     = (uint32_t) n_t_64;
    const uint32_t n_s     = (uint32_t) n_s_64;

    uint32_t head_dim = 0;
    if (has_l2) {
        const int64_t head_dim_64 = dst_q->ne[0];
        if (head_dim_64 < 64 || (head_dim_64 % 64) != 0 || dst_k->ne[0] != head_dim_64 ||
            dst_q->ne[1] <= 0 || dst_k->ne[1] <= 0 ||
            dst_q->ne[2] != n_t_64 || dst_q->ne[3] != n_s_64 ||
            dst_k->ne[2] != n_t_64 || dst_k->ne[3] != n_s_64 ||
            !ggml_is_contiguous(dst_q) || !ggml_is_contiguous(dst_k)) {
            return false;
        }
        head_dim = (uint32_t) head_dim_64;
        const uint64_t q_end_64 = (uint64_t) head_dim * (uint64_t) dst_q->ne[1];
        const uint64_t k_len_64 = (uint64_t) head_dim * (uint64_t) dst_k->ne[1];
        if (q_end_64 + k_len_64 > (uint64_t) d_inner || (d_inner % head_dim) != 0) {
            return false;
        }
    }

    const uint32_t ch_align        = has_l2 ? head_dim : 32u;
    const uint32_t total_chunks    = (d_inner + ch_align - 1) / ch_align;
    const uint32_t n_hvx           = (std::min)(htp_session_n_hvx(sess), total_chunks);
    const size_t   vtcm_size       = htp_session_vtcm_size(sess);
    const uint32_t max_chunks      = (total_chunks + n_hvx - 1) / n_hvx;
    const uint32_t d_inner_per_hvx = max_chunks * ch_align;

    const uint32_t tile_align   = has_l2 ? head_dim : 64u;
    uint32_t       d_inner_tile = hex_round_up(d_inner_per_hvx, tile_align);
    uint32_t       n_t_tile     = (std::min)(n_t, 64u);

    struct htp_ssm_conv_vtcm_layout L;
    while (true) {
        htp_ssm_conv_token_vtcm_layout_build(&L, d_inner_per_hvx, d_conv, n_t_tile, d_inner_tile, n_hvx, x_elem_size, dst_elem_size);
        if (L.total_bytes <= vtcm_size) {
            break;
        }
        if (n_t_tile > 8) {
            n_t_tile /= 2;
        } else if (d_inner_tile > tile_align) {
            d_inner_tile = hex_round_up(d_inner_tile / 2, tile_align);
        } else if (n_t_tile > 1) {
            n_t_tile /= 2;
        } else {
            return false;
        }
    }

    kparams->n_hvx            = n_hvx;
    kparams->d_conv           = d_conv;
    kparams->d_inner          = d_inner;
    kparams->n_t              = n_t;
    kparams->n_s              = n_s;
    kparams->d_inner_tile     = d_inner_tile;
    kparams->vtcm_size        = (uint32_t) L.total_bytes;
    kparams->flags           |= HTP_SSM_CONV_FLAG_TOKEN_MAJOR;
    if (dst_state) {
        kparams->flags       |= HTP_SSM_CONV_FLAG_HAS_DST_STATE;
    }
    if (has_l2) {
        kparams->flags       |= HTP_SSM_CONV_FLAG_L2_NORM;
        kparams->l2_rms_eps   = l2_rms_eps;
        kparams->l2_q_scale   = l2_q_scale;
        kparams->l2_k_scale   = l2_k_scale;
    }
    kparams->n_t_tile         = n_t_tile;
    kparams->n_t_blocks       = (n_t + n_t_tile - 1) / n_t_tile;

    return true;
}

static bool htp_kparams_solve_ssm_scan(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_ssm_scan_kernel_params * kparams
) {
    if (opt_ssm_select < 1) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * s  = op->src[0];
    const struct ggml_tensor * x  = op->src[1];
    const struct ggml_tensor * dt = op->src[2];
    const struct ggml_tensor * A  = op->src[3];
    const struct ggml_tensor * B  = op->src[4];
    const struct ggml_tensor * C  = op->src[5];

    if (s->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 || A->type != GGML_TYPE_F32 ||
        B->type != GGML_TYPE_F32 || C->type != GGML_TYPE_F32) {
        return false;
    }

    const uint32_t d_state  = (uint32_t) s->ne[0];
    const uint32_t n_a      = (uint32_t) A->ne[0];
    const uint32_t head_dim = (uint32_t) x->ne[0];
    const uint32_t n_head   = (uint32_t) x->ne[1];
    const uint32_t n_tokens = (uint32_t) x->ne[2];
    const uint32_t n_seqs   = (uint32_t) x->ne[3];
    const uint32_t n_group  = (uint32_t) B->ne[1];
    const uint32_t K        = (uint32_t) ggml_get_op_params_i32(op, 0);

    if (n_head % n_group != 0 || (n_a != 1 && n_a != d_state)) {
        return false;
    }

    const uint8_t  fast_step4  = (n_a == 1 && (d_state & 31U) == 0) ? 1 : 0;
    const uint32_t sess_hvx    = htp_session_n_hvx(sess);
    const size_t   vtcm_size   = htp_session_vtcm_size(sess);

    const uint64_t y_token_stride = (uint64_t) n_head * head_dim * sizeof(float);
    const uint64_t y_seq_stride   = (uint64_t) n_tokens * y_token_stride;
    const uint64_t y_bytes        = (uint64_t) n_seqs * y_seq_stride;
    if (y_bytes > UINT32_MAX) {
        return false;
    }

    const bool can_use_hmx = (opt_ssm_select >= 2) &&
                             (htp_session_n_hmx(sess) > 0) &&
                             (n_tokens >= HTP_SSM_SCAN_HMX_TOKEN_TILE) &&
                             (n_a == 1) &&
                             (K == 1) &&
                             (d_state >= 32U && d_state <= HTP_SSM_SCAN_HMX_MAX_DIM && (d_state & 31U) == 0) &&
                             (head_dim >= 32U && head_dim <= HTP_SSM_SCAN_HMX_MAX_DIM && (head_dim & 31U) == 0);

    struct htp_ssm_scan_vtcm_layout layout;
    bool hmx_selected = false;

    if (can_use_hmx) {
        const uint64_t total_units = (uint64_t) n_seqs * n_head;
        if (total_units <= UINT32_MAX) {
            const uint32_t n_hvx = (std::min)(sess_hvx, (uint32_t) total_units);
            htp_ssm_scan_vtcm_layout_build(&layout, d_state, head_dim, HTP_SSM_SCAN_HMX_TOKEN_TILE, n_hvx, true);
            if (layout.total_bytes <= vtcm_size) {
                kparams->kernel_type     = HTP_SSM_SCAN_KERNEL_HMX;
                kparams->fast_step4      = fast_step4;
                kparams->row_tile        = (uint16_t) head_dim;
                kparams->token_tile      = (uint16_t) HTP_SSM_SCAN_HMX_TOKEN_TILE;
                kparams->n_chunks        = (n_tokens + HTP_SSM_SCAN_HMX_TOKEN_TILE - 1) / HTP_SSM_SCAN_HMX_TOKEN_TILE;
                kparams->d_state         = d_state;
                kparams->n_a             = n_a;
                kparams->head_dim        = head_dim;
                kparams->n_tokens        = n_tokens;
                kparams->n_seqs          = n_seqs;
                kparams->K               = K;
                kparams->heads_per_group = n_head / n_group;
                kparams->n_row_blocks    = 1;
                kparams->group_units     = kparams->heads_per_group;
                kparams->units_per_seq   = n_head;
                kparams->total_units     = (uint32_t) total_units;
                kparams->n_hvx           = (uint16_t) n_hvx;
                kparams->units_per_hvx   = (kparams->total_units + kparams->n_hvx - 1) / kparams->n_hvx;
                hmx_selected             = true;
            }
        }
    }

    if (!hmx_selected) {
        const uint8_t kernel_type = (n_tokens == 1) ? HTP_SSM_SCAN_KERNEL_HVX_DECODE : HTP_SSM_SCAN_KERNEL_HVX_PREFILL;
        uint32_t      row_tile    = (std::min)(head_dim, (n_tokens > 1 && head_dim >= 64) ? 64U : HTP_SSM_SCAN_ROW_TILE_DEFAULT);
        uint32_t      token_tile  = (K > 1) ? 1U : (std::min)(n_tokens, HTP_SSM_SCAN_TOKEN_TILE_DEFAULT);

        for (;;) {
            const uint32_t n_row_blocks = (head_dim + row_tile - 1) / row_tile;
            const uint64_t total_units  = (uint64_t) n_seqs * n_head * n_row_blocks;
            if (total_units > UINT32_MAX) {
                return false;
            }

            kparams->kernel_type     = kernel_type;
            kparams->fast_step4      = fast_step4;
            kparams->row_tile        = (uint16_t) row_tile;
            kparams->token_tile      = (uint16_t) token_tile;
            kparams->n_chunks        = (n_tokens + token_tile - 1) / token_tile;
            kparams->d_state         = d_state;
            kparams->n_a             = n_a;
            kparams->head_dim        = head_dim;
            kparams->n_tokens        = n_tokens;
            kparams->n_seqs          = n_seqs;
            kparams->K               = K;
            kparams->heads_per_group = n_head / n_group;
            kparams->n_row_blocks    = n_row_blocks;
            kparams->group_units     = kparams->heads_per_group * n_row_blocks;
            kparams->units_per_seq   = n_head * n_row_blocks;
            kparams->total_units     = (uint32_t) total_units;
            kparams->n_hvx           = (uint16_t) (std::min)(sess_hvx, kparams->total_units);
            kparams->units_per_hvx   = (kparams->total_units + kparams->n_hvx - 1) / kparams->n_hvx;

            htp_ssm_scan_vtcm_layout_build(&layout, d_state, kparams->row_tile, kparams->token_tile, kparams->n_hvx, false);
            if (layout.total_bytes <= vtcm_size) {
                break;
            }
            if (row_tile > 1) {
                row_tile = (row_tile > 4) ? ((row_tile / 2) & ~3U) : 1U;
            } else if (token_tile > 1) {
                token_tile /= 2;
            } else {
                kparams->kernel_type = HTP_SSM_SCAN_KERNEL_UNSUPPORTED;
                return false;
            }
        }
    }

    kparams->y_token_stride    = (uint32_t) y_token_stride;
    kparams->y_seq_stride      = (uint32_t) y_seq_stride;
    kparams->y_bytes           = (uint32_t) y_bytes;
    kparams->vtcm_per_hvx      = (uint32_t) layout.bytes_per_hvx;
    kparams->vtcm_size         = (uint32_t) layout.total_bytes;
    kparams->div_units_per_seq = init_fastdiv_values(kparams->units_per_seq);
    kparams->div_group_units   = init_fastdiv_values(kparams->group_units);
    kparams->div_n_row_blocks  = init_fastdiv_values(kparams->n_row_blocks);
    kparams->div_n_hvx         = init_fastdiv_values(kparams->n_hvx);

    return true;
}

static bool htp_kparams_solve_sort(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_sort_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;
    const bool is_top_k             = (op->op == GGML_OP_TOP_K);

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || dst->type != GGML_TYPE_I32) {
        return false;
    }

    const uint32_t total_rows    = ggml_nrows(src0);
    const uint32_t ne00          = src0->ne[0];
    const uint32_t k             = dst->ne[0];
    const uint32_t n_hvx_max     = htp_session_n_hvx(sess);
    const size_t   vtcm_budget   = htp_session_vtcm_size(sess);

    int32_t order = GGML_SORT_ORDER_DESC;
    if (!is_top_k) {
        order = ((const int32_t *) op->op_params)[0];
    }

    struct htp_sort_vtcm_layout layout;
    if (!htp_sort_solve_layout(&layout, ne00, total_rows, k, n_hvx_max, vtcm_budget, is_top_k)) {
        return false;
    }

    kparams->n_hvx         = layout.n_hvx;
    kparams->order         = (uint32_t) order;
    kparams->is_top_k      = is_top_k ? 1 : 0;
    kparams->chunk_elems   = layout.chunk_elems;
    kparams->n_chunks      = layout.n_chunks;
    kparams->vtcm_size     = (uint32_t) layout.total_bytes;
    kparams->merge_elems   = layout.merge_elems;
    kparams->n_slots       = layout.n_slots;
    kparams->div_ne01      = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->div_ne01_ne02 = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[2]));

    return true;
}

static void htp_pool_interior_range(
    uint32_t src_x, uint32_t dst_x, uint32_t kernel_x, uint32_t stride_x, int32_t pad_x,
    uint32_t * ox_lo, uint32_t * ox_hi
) {
    const uint32_t lo_raw = ((uint32_t) pad_x + stride_x - 1) / stride_x;
    *ox_lo = (lo_raw < dst_x) ? lo_raw : dst_x;

    const int32_t numer_hi = (int32_t) src_x - (int32_t) kernel_x + pad_x;
    if (numer_hi < 0) {
        *ox_hi = 0;
    } else {
        const uint32_t hi_raw = (uint32_t) numer_hi / stride_x + 1;
        *ox_hi = (hi_raw < dst_x) ? hi_raw : dst_x;
    }
    if (*ox_hi < *ox_lo) {
        *ox_hi = *ox_lo;
    }
}

static bool htp_kparams_solve_pool_2d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_pool_2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;
    const bool is_pool_1d           = (op->op == GGML_OP_POOL_1D);

    const int32_t * params = dst->op_params;
    if (params[0] != GGML_OP_POOL_AVG && params[0] != GGML_OP_POOL_MAX) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_nbytes(src0) > UINT32_MAX - 256 || ggml_nbytes(dst) > UINT32_MAX - 256) {
        return false;
    }

    const int32_t kernel_x = params[1];
    const int32_t kernel_y = is_pool_1d ? 1 : params[2];
    const int32_t stride_x = params[is_pool_1d ? 2 : 3];
    const int32_t stride_y = is_pool_1d ? 1 : params[4];
    const int32_t pad_x    = params[is_pool_1d ? 3 : 5];
    const int32_t pad_y    = is_pool_1d ? 0 : params[6];

    if (kernel_x <= 0 || kernel_y <= 0 || stride_x <= 0 || stride_y <= 0 ||
        pad_x < 0 || pad_y < 0) {
        return false;
    }

    const uint32_t src_x            = (uint32_t) src0->ne[0];
    const uint32_t src_y            = is_pool_1d ? 1 : (uint32_t) src0->ne[1];
    const uint32_t dst_x            = (uint32_t) dst->ne[0];
    const uint32_t dst_y            = is_pool_1d ? 1 : (uint32_t) dst->ne[1];
    const uint32_t planes           = (uint32_t) (is_pool_1d
        ? (uint64_t) src0->ne[1] * (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3]
        : (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3]);
    const uint32_t n_hvx            = (std::min)(htp_session_n_hvx(sess), planes > 0 ? planes : 1);

    struct htp_pool_vtcm_layout layout;
    if (!htp_pool_solve_layout(&layout, src_x, src_y, dst_x, dst_y, n_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    kparams->src_x            = src_x;
    kparams->src_y            = src_y;
    kparams->dst_x            = dst_x;
    kparams->dst_y            = dst_y;
    kparams->kernel_x         = (uint32_t) kernel_x;
    kparams->kernel_y         = (uint32_t) kernel_y;
    kparams->stride_x         = (uint32_t) stride_x;
    kparams->stride_y         = (uint32_t) stride_y;
    kparams->pad_x            = pad_x;
    kparams->pad_y            = pad_y;
    kparams->n_hvx            = n_hvx;
    kparams->planes           = planes;
    kparams->pool_op          = (uint32_t) params[0];

    const bool exact_tiling = (kparams->pad_x == 0 && kparams->pad_y == 0 &&
                               kparams->stride_x == kparams->kernel_x && kparams->stride_y == kparams->kernel_y);
    const bool fast_ok      = exact_tiling && (kparams->kernel_x == 1 || kparams->kernel_x == 2);
    const bool narrow_ok    = fast_ok && ((uint64_t) kparams->dst_x * kparams->kernel_x <= 32);
    const bool global_ok    = exact_tiling &&
                              kparams->kernel_x == kparams->src_x && kparams->kernel_y == kparams->src_y &&
                              kparams->dst_x == 1 && kparams->dst_y == 1;
    const bool block_ok     = exact_tiling &&
                              kparams->kernel_y == 1 && kparams->stride_y == 1 &&
                              kparams->kernel_x >= 32;

    if (global_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_GLOBAL;
    } else if (block_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_BLOCK;
    } else if (narrow_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_HVX_NARROW;
    } else if (fast_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_HVX;
    } else {
        kparams->kernel_type = HTP_POOL_KERNEL_GENERAL;
    }

    kparams->avg_divide_count = (is_pool_1d && kparams->pool_op == GGML_OP_POOL_AVG) ? 1 : 0;
    htp_pool_interior_range(kparams->src_x, kparams->dst_x, kparams->kernel_x,
                            kparams->stride_x, kparams->pad_x,
                            &kparams->ox_lo, &kparams->ox_hi);
    kparams->inv_kernel_area = 1.0f / (float) (kparams->kernel_x * kparams->kernel_y);

    return true;
}

static bool htp_kparams_solve_upscale(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    struct htp_upscale_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const uint32_t src_x = (uint32_t) src0->ne[0];
    const uint32_t src_y = (uint32_t) src0->ne[1];
    const uint32_t src_z = (uint32_t) src0->ne[2];
    const uint32_t src_w = (uint32_t) src0->ne[3];

    const uint32_t dst_x = (uint32_t) dst->ne[0];
    const uint32_t dst_y = (uint32_t) dst->ne[1];
    const uint32_t dst_z = (uint32_t) dst->ne[2];
    const uint32_t dst_w = (uint32_t) dst->ne[3];

    if (src_x == 0 || src_y == 0 || src_z == 0 || src_w == 0 ||
        dst_x == 0 || dst_y == 0 || dst_z == 0 || dst_w == 0) {
        return false;
    }

    const bool is_src_contig_row = (src0->nb[0] == sizeof(float));
    const bool is_src_strided_2d = (src0->nb[0] > sizeof(float)) &&
                                   (src0->nb[0] % sizeof(float) == 0) &&
                                   (src0->nb[1] == (size_t) src_x * src0->nb[0]);

    if ((!is_src_contig_row && !is_src_strided_2d) || dst->nb[0] != sizeof(float)) {
        return false;
    }

    const int32_t mode_flags = dst->op_params[0];
    const uint32_t mode_raw  = (uint32_t) (mode_flags & 0xFF);
    if (mode_raw >= GGML_SCALE_MODE_COUNT) {
        return false;
    }

    const bool align_corners = (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) != 0;
    const bool antialias     = (mode_flags & GGML_SCALE_FLAG_ANTIALIAS) != 0;

    float sf0 = (float) dst_x / (float) src_x;
    float sf1 = (float) dst_y / (float) src_y;
    float sf2 = (float) dst_z / (float) src_z;
    float sf3 = (float) dst_w / (float) src_w;
    float pixel_offset = 0.5f;

    if (align_corners) {
        pixel_offset = 0.0f;
        sf0 = (dst_x > 1 && src_x > 1) ? (float) (dst_x - 1) / (float) (src_x - 1) : sf0;
        sf1 = (dst_y > 1 && src_y > 1) ? (float) (dst_y - 1) / (float) (src_y - 1) : sf1;
    }

    const float inv_sf0 = 1.0f / sf0;
    const float inv_sf1 = 1.0f / sf1;
    const float inv_sf2 = 1.0f / sf2;
    const float inv_sf3 = 1.0f / sf3;

    const float filter_radius0 = antialias ? (std::max)(1.0f, inv_sf0) : 0.0f;
    const float filter_radius1 = antialias ? (std::max)(1.0f, inv_sf1) : 0.0f;
    const float invscale0      = antialias ? (1.0f / filter_radius0) : 0.0f;
    const float invscale1      = antialias ? (1.0f / filter_radius1) : 0.0f;

    const uint32_t total_slices = dst_z * dst_w;
    uint32_t       n_hvx        = htp_session_n_hvx(sess);

    struct htp_upscale_vtcm_layout layout;
    uint32_t dst_nrows_per_chunk = 0;
    while (n_hvx > 0) {
        if (htp_upscale_solve_layout(&layout, src_x, src_y, dst_x, dst_y, inv_sf1, filter_radius1, n_hvx,
                                     htp_session_vtcm_size(sess), &dst_nrows_per_chunk)) {
            break;
        }
        n_hvx--;
    }
    if (n_hvx == 0) {
        return false;
    }

    size_t lut_x_size = 0;
    size_t elem_y_sz  = sizeof(uint32_t);
    if (mode_raw == HTP_UPSCALE_MODE_BICUBIC) {
        lut_x_size = hex_round_up(dst_x * sizeof(struct upscale_bicubic_x), 128);
        elem_y_sz  = sizeof(struct upscale_bicubic_y);
    } else if (antialias) {
        lut_x_size = hex_round_up(dst_x * sizeof(struct upscale_antialias_x), 128);
        elem_y_sz  = sizeof(struct upscale_antialias_y);
    } else if (mode_raw == HTP_UPSCALE_MODE_BILINEAR) {
        const uint32_t n_chunks = (dst_x + 31) / 32;
        lut_x_size = hex_round_up(n_chunks * sizeof(struct upscale_bilinear_x_chunk), 128);
        elem_y_sz  = sizeof(struct upscale_bilinear_y);
    } else {
        lut_x_size = hex_round_up(dst_x * sizeof(uint32_t), 128);
    }
    const size_t total_lut_size = lut_x_size + hex_round_up(dst_y * elem_y_sz, 128);
    if (total_lut_size > HTP_DDR_SPAD_SIZE) {
        return false;
    }

    const uint32_t chunks_per_slice = (dst_y + dst_nrows_per_chunk - 1) / dst_nrows_per_chunk;
    const uint32_t total_chunks     = total_slices * chunks_per_slice;

    n_hvx = (std::min)(n_hvx, total_chunks > 0 ? total_chunks : 1);
    htp_upscale_vtcm_layout_build(&layout, src_x, src_y, dst_x, dst_y, dst_nrows_per_chunk, inv_sf1, filter_radius1, n_hvx);

    uint8_t kernel_type = HTP_UPSCALE_KERNEL_BILINEAR;
    if (mode_raw == HTP_UPSCALE_MODE_NEAREST) {
        if (dst_x == 2 * src_x && dst_y == 2 * src_y && !align_corners) {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST_2X;
        } else if (dst_x == 4 * src_x && dst_y == 4 * src_y && !align_corners) {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST_4X;
        } else {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST;
        }
    } else if (mode_raw == HTP_UPSCALE_MODE_BICUBIC) {
        kernel_type = HTP_UPSCALE_KERNEL_BICUBIC;
    } else if (antialias) {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR_AA;
    } else if (dst_x == 2 * src_x && dst_y == 2 * src_y && !align_corners && (src_x % 32 == 0)) {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR_2X;
    } else {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR;
    }

    kparams->kernel_type          = kernel_type;
    kparams->mode                 = (uint8_t) mode_raw;
    kparams->flags                = (align_corners ? HTP_UPSCALE_FLAG_ALIGN_CORNERS : 0) |
                                    (antialias     ? HTP_UPSCALE_FLAG_ANTIALIAS     : 0);

    kparams->inv_sf0              = inv_sf0;
    kparams->inv_sf1              = inv_sf1;
    kparams->inv_sf2              = inv_sf2;
    kparams->inv_sf3              = inv_sf3;
    kparams->pixel_offset         = pixel_offset;

    kparams->filter_radius0       = filter_radius0;
    kparams->filter_radius1       = filter_radius1;
    kparams->invscale0            = invscale0;
    kparams->invscale1            = invscale1;

    kparams->n_hvx                = n_hvx;

    kparams->dst_nrows_per_chunk  = dst_nrows_per_chunk;
    kparams->chunks_per_slice     = chunks_per_slice;
    kparams->total_chunks         = total_chunks;
    kparams->vtcm_size            = (uint32_t) layout.total_bytes;

    kparams->div_chunks_per_slice = init_fastdiv_values(chunks_per_slice > 0 ? chunks_per_slice : 1);
    kparams->div_dst_z            = init_fastdiv_values(dst_z > 0 ? dst_z : 1);

    return true;
}

static bool htp_kparams_solve_concat(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_concat_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_CONCAT_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    int dim = ((const int32_t *) op->op_params)[0];
    if (dim < 0 || dim >= GGML_MAX_DIMS) {
        return false;
    }
    kparams->dim = dim;

    const bool all_same = (src0->type == dst->type && src1->type == dst->type);
    if (dst->type == GGML_TYPE_I32) {
        if (!all_same) {
            return false;
        }
    } else if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
               (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
               (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_F16)) {
        return false;
    }

    const uint32_t src0_es    = ggml_type_size(src0->type);
    const uint32_t src1_es    = ggml_type_size(src1->type);
    const uint32_t dst_es     = ggml_type_size(dst->type);
    const uint32_t n_hvx      = htp_session_n_hvx(sess);
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    const size_t   vtcm_size  = htp_session_vtcm_size(sess);

    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        const int64_t ne_d = (d == dim) ? src0->ne[d] + src1->ne[d] : src0->ne[d];
        if (dst->ne[d] != ne_d || (d != dim && src1->ne[d] != dst->ne[d])) {
            return false;
        }
    }

    const uint32_t max_gather_ne0 = 128 / dst_es;
    const uint32_t total_rows     = (uint32_t) ggml_nrows(dst);
    const bool     b_dense        = (src1->nb[0] == src1_es);
    const bool     gather_strides_ok =
        src0->nb[1] >= (size_t) src0->ne[0] * src0_es &&
        (b_dense ? src1->nb[1] >= (size_t) src1->ne[0] * src1_es
                 : src1->nb[0] >= (size_t) src1->ne[1] * src1_es);

    if (dim == 0 &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16) &&
        dst->ne[0] <= max_gather_ne0 &&
        dst->nb[0] == dst_es && dst->nb[1] == (size_t) dst->ne[0] * dst_es &&
        src0->nb[0] == src0_es &&
        (src1->nb[0] == src1_es || src1->nb[1] == src1_es) &&
        gather_strides_ok &&
        htp_gather_rows_tensor_outer_contiguous(dst) &&
        htp_gather_rows_tensor_outer_contiguous(src0) &&
        htp_gather_rows_tensor_outer_contiguous(src1)) {

        if (htp_concat_gather_rows_solve_layout(&kparams->u.gather,
                                                (uint32_t) src0->ne[0], (uint32_t) src0->nb[1],
                                                (uint32_t) src1->ne[0], (uint32_t) src1->nb[1], b_dense,
                                                src0_es, src1_es, dst_es, total_rows,
                                                n_hvx, mdev_count, vtcm_size)) {
            kparams->kernel_type = HTP_CONCAT_KERNEL_GATHER_ROWS;
            kparams->n_hvx       = (uint8_t) n_hvx;
            kparams->vtcm_size   = kparams->u.gather.slice * n_hvx;
            return true;
        }
    }

    const bool dma_strides_ok = (src0->nb[0] == src0_es && src1->nb[0] == src1_es && dst->nb[0] == dst_es);
    if (dma_strides_ok) {
        kparams->kernel_type = HTP_CONCAT_KERNEL_REGULAR;
        if (all_same) {
            kparams->n_hvx     = 1;
            kparams->vtcm_size = 0;
        } else {
            const uint32_t req_vt = n_hvx * 4 * HTP_CONCAT_REG_BLK_BYTES;
            if (req_vt > vtcm_size) {
                return false;
            }
            kparams->n_hvx                   = (uint8_t) n_hvx;
            kparams->vtcm_size               = req_vt;
            kparams->u.regular.div_ne01      = init_fastdiv_values((uint32_t) src0->ne[1]);
            kparams->u.regular.div_ne02_ne01 = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[2]));
            kparams->u.regular.div_ne11      = init_fastdiv_values((uint32_t) src1->ne[1]);
            kparams->u.regular.div_ne12_ne11 = init_fastdiv_values((uint32_t) (src1->ne[1] * src1->ne[2]));
        }
        return true;
    }

    const bool is_src1_transposed = ggml_is_transposed(src1);
    const bool is_src0_transposed = ggml_is_transposed(src0);
    const bool src0_trans_ok = is_src0_transposed ? (src0->nb[1] == src0_es) : (src0->nb[0] == src0_es);
    const bool src1_trans_ok = is_src1_transposed ? (src1->nb[1] == src1_es) : (src1->nb[0] == src1_es);

    if (dim == 0 && (is_src0_transposed || is_src1_transposed) &&
        src0_trans_ok && src1_trans_ok && dst->nb[0] == dst_es &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16)) {

        uint32_t req_vtcm = 0;

        if (!is_src0_transposed && is_src1_transposed) {
            struct htp_concat_transposed_vtcm_layout layout;
            htp_concat_transposed_vtcm_layout_build(&layout, (uint32_t) src0->ne[0], (uint32_t) src1->ne[0], src0_es, src1_es, dst_es, n_hvx);
            req_vtcm = layout.total_bytes;
        } else {
            struct htp_concat_transposed_vtcm_layout layout0;
            htp_concat_transposed_vtcm_layout_build(&layout0, 0, (uint32_t) src0->ne[0], dst_es, src0_es, dst_es, n_hvx);
            req_vtcm = layout0.total_bytes;
            if (is_src1_transposed) {
                struct htp_concat_transposed_vtcm_layout layout1;
                htp_concat_transposed_vtcm_layout_build(&layout1, 0, (uint32_t) src1->ne[0], dst_es, src1_es, dst_es, n_hvx);
                if (layout1.total_bytes > req_vtcm) {
                    req_vtcm = layout1.total_bytes;
                }
            } else if (src1_es != dst_es) {
                const uint32_t reg_vtcm = n_hvx * 4 * HTP_CONCAT_REG_BLK_BYTES;
                if (reg_vtcm > req_vtcm) {
                    req_vtcm = reg_vtcm;
                }
            }
        }

        if (req_vtcm > vtcm_size) {
            return false;
        }

        kparams->kernel_type                = HTP_CONCAT_KERNEL_TRANSPOSED;
        kparams->n_hvx                      = (uint8_t) n_hvx;
        kparams->vtcm_size                  = req_vtcm;
        kparams->u.transposed.div_ne2       = init_fastdiv_values((uint32_t) dst->ne[2]);
        kparams->u.transposed.div_ne11      = init_fastdiv_values((uint32_t) src1->ne[1]);
        kparams->u.transposed.div_ne12_ne11 = init_fastdiv_values((uint32_t) (src1->ne[1] * src1->ne[2]));
        return true;
    }

    return false;
}

// Permuted copy with strided dim 0 (e.g. channel-first <-> channel-last)
static bool htp_kparams_solve_cpy_transpose(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    uint32_t type_size,
    struct htp_copy_kernel_params * kparams) {

    // View contiguous dst with src shape to support CPY with reshape
    const bool dst_cont = ggml_is_contiguous(dst);
    if (!dst_cont && !ggml_are_same_shape(src0, dst)) {
        return false;
    }

    // Drop size-1 dims and merge dims adjacent in both tensors
    size_t ne[GGML_MAX_DIMS];
    size_t nbs[GGML_MAX_DIMS];
    size_t nbd[GGML_MAX_DIMS];
    size_t dst_stride = type_size;
    int    n          = 0;
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        const size_t sd = dst_cont ? dst_stride : dst->nb[d];
        dst_stride *= (size_t) src0->ne[d];
        if (src0->ne[d] == 1) {
            continue;
        }
        if (n > 0 && src0->nb[d] == nbs[n - 1] * ne[n - 1] && sd == nbd[n - 1] * ne[n - 1]) {
            ne[n - 1] *= (size_t) src0->ne[d];
            continue;
        }
        ne[n]  = (size_t) src0->ne[d];
        nbs[n] = src0->nb[d];
        nbd[n] = sd;
        n++;
    }

    // Fold leading dense dim into element block
    size_t es = type_size;
    for (int i = 0; i < n; i++) {
        if (nbs[i] == type_size && nbd[i] == type_size) {
            es *= ne[i];
            for (int j = i; j + 1 < n; j++) {
                ne[j]  = ne[j + 1];
                nbs[j] = nbs[j + 1];
                nbd[j] = nbd[j + 1];
            }
            n--;
            break;
        }
    }
    if (es > 128 || (es & (es - 1)) != 0) {
        return false;
    }

    // Transpose axes: dim a dense in dst, dim k dense in src
    int a = -1;
    int k = -1;
    for (int i = 0; i < n; i++) {
        if (a < 0 && nbd[i] == es) {
            a = i;
        }
        if (k < 0 && nbs[i] == es) {
            k = i;
        }
    }
    if (a < 0 || k < 0 || a == k) {
        return false;
    }

    struct htp_copy_transpose_params tp = {};
    tp.elem_size = (uint8_t) es;
    tp.ne[0]     = (uint32_t) ne[a];
    tp.ne[1]     = (uint32_t) ne[k];
    tp.ne[2]     = 1;
    tp.src_nb[0] = (uint32_t) nbs[a];
    tp.dst_nb[0] = (uint32_t) nbd[k];
    tp.packed = 0;
    if (nbd[k] == ne[a] * es && ne[a] * es < 128) {
        // Period in HVX vectors: P = ne[a] / gcd(ne[a], 128 / es) (1 for power-of-2 ne[a]).
        const size_t g = ne[a] & ((size_t) 0 - ne[a]);
        const size_t P = ne[a] / g;
        if (P <= HTP_COPY_TRANSPOSE_MAX_PERIOD) {
            tp.packed = (uint8_t) P;
        }
    }

    size_t ne3 = 1;
    int    m   = 0;
    for (int i = 0; i < n; i++) {
        if (i == a || i == k) {
            continue;
        }
        if (m == 0) {
            tp.ne[2] = (uint32_t) ne[i];
        } else {
            ne3 = ne[i];
        }
        tp.src_nb[1 + m] = (uint32_t) nbs[i];
        tp.dst_nb[1 + m] = (uint32_t) nbd[i];
        m++;
    }

    const uint32_t n_hvx     = htp_session_n_hvx(sess);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);
    uint64_t       vtcm      = 0;
    for (uint32_t blk_bytes = HTP_COPY_TRANSPOSE_BLK_BYTES; ; blk_bytes /= 2) {
        if (!htp_copy_transpose_layout_build(&tp, blk_bytes)) {
            return false;
        }
        vtcm = (uint64_t) n_hvx * 2 * (tp.in_buf_size + tp.out_buf_size);
        if (vtcm <= vtcm_size) {
            break;
        }
    }

    const uint64_t total_tiles = (uint64_t) tp.n0b * tp.nkb * tp.ne[2] * ne3;
    if (total_tiles > UINT32_MAX) {
        return false;
    }
    tp.total_tiles = (uint32_t) total_tiles;
    tp.div_nkb     = init_fastdiv_values(tp.nkb);
    tp.div_n0b     = init_fastdiv_values(tp.n0b);
    tp.div_ne2     = init_fastdiv_values(tp.ne[2]);

    kparams->kernel_type = HTP_COPY_KERNEL_TRANSPOSE;
    kparams->n_hvx       = (uint8_t) n_hvx;
    kparams->vtcm_size   = (uint32_t) vtcm;
    kparams->u.transpose = tp;
    return true;
}

static bool htp_kparams_solve_cpy(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_copy_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_COPY_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !dst) {
        return false;
    }

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_I32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t nelem_src = ggml_nelements(src0);
    const int64_t nelem_dst = ggml_nelements(dst);
    if (nelem_src != nelem_dst || nelem_src < 0) {
        return false;
    }

    const uint32_t src_type_size = ggml_type_size(src0->type);
    const uint32_t dst_type_size = ggml_type_size(dst->type);

    kparams->src0_type_size = (uint8_t) src_type_size;
    kparams->dst_type_size  = (uint8_t) dst_type_size;
    kparams->total_elems    = (uint32_t) nelem_src;

    if (nelem_src == 0) {
        kparams->kernel_type = HTP_COPY_KERNEL_1D_CONTIG;
        return true;
    }

    if (nelem_src == 1) {
        if (src0->type == dst->type) {
            kparams->kernel_type = HTP_COPY_KERNEL_SCALAR;
            return true;
        }
        if ((src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
            (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32) ||
            (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
            (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32)) {
            kparams->kernel_type = HTP_COPY_KERNEL_SCALAR;
            return true;
        }
        return false;
    }

    const bool sametype = (src0->type == dst->type);
    const bool same_extents = ggml_are_same_shape(src0, dst);

    const bool transposed = ggml_is_transposed(src0) || ggml_is_transposed(dst) ||
                            (src0->nb[0] != src_type_size) || (dst->nb[0] != dst_type_size) ||
                            (src0->nb[1] < ggml_row_size(src0->type, src0->ne[0])) || (dst->nb[1] < ggml_row_size(dst->type, dst->ne[0]));
    const bool sameshape  = same_extents && !transposed;

    const bool src_is_contiguous = ggml_is_contiguous(src0);
    const bool dst_is_contiguous = ggml_is_contiguous(dst);

    const uint32_t n_hvx      = htp_session_n_hvx(sess);
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    const size_t   vtcm_size  = htp_session_vtcm_size(sess);

    if (sametype && src_is_contiguous && dst_is_contiguous) {
        kparams->kernel_type = HTP_COPY_KERNEL_1D_CONTIG;
        return true;
    }

    const uint32_t max_gather_ne0 = 128 / src_type_size;
    const uint32_t total_rows     = (uint32_t) ggml_nrows(src0);
    if ((src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
        (dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_F16) &&
        dst_is_contiguous && !src_is_contiguous &&
        src0->nb[0] == src_type_size && src0->ne[0] <= max_gather_ne0 &&
        src0->nb[1] >= (size_t) src0->ne[0] * src_type_size &&
        total_rows > 1 &&
        htp_gather_rows_tensor_outer_contiguous(src0)) {

        if (htp_gather_rows_solve_layout(&kparams->u.gather,
                                         (uint32_t) src0->ne[0], (uint32_t) src0->nb[1],
                                         0, 0, false,
                                         src_type_size, dst_type_size, total_rows,
                                         n_hvx, mdev_count, vtcm_size)) {
            kparams->kernel_type = HTP_COPY_KERNEL_GATHER_ROWS;
            kparams->n_hvx       = (uint8_t) n_hvx;
            kparams->vtcm_size   = kparams->u.gather.slice * n_hvx;
            return true;
        }
    }

    if (sametype) {
        if (htp_kparams_solve_cpy_transpose(sess, src0, dst, src_type_size, kparams)) {
            return true;
        }

        if (sameshape) {
            kparams->kernel_type = HTP_COPY_KERNEL_SAMESHAPE_SAMETYPE;
            kparams->total_rows  = (uint32_t) ggml_nrows(src0);
            return true;
        }

        kparams->kernel_type = HTP_COPY_KERNEL_RESHAPE;
        kparams->n_hvx       = (uint8_t) n_hvx;
        kparams->u.reshape.div_ne0            = init_fastdiv_values((uint32_t) dst->ne[0]);
        kparams->u.reshape.div_ne1_ne0        = init_fastdiv_values((uint32_t) (dst->ne[1] * dst->ne[0]));
        kparams->u.reshape.div_ne2_ne1_ne0    = init_fastdiv_values((uint32_t) (dst->ne[2] * dst->ne[1] * dst->ne[0]));
        kparams->u.reshape.div_ne00           = init_fastdiv_values((uint32_t) src0->ne[0]);
        kparams->u.reshape.div_ne01_ne00      = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[0]));
        kparams->u.reshape.div_ne02_ne01_ne00 = init_fastdiv_values((uint32_t) (src0->ne[2] * src0->ne[1] * src0->ne[0]));
        return true;
    }

    if (!sameshape) {
        return false;
    }

    const bool valid_conversion = (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
                                  (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) ||
                                  (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
                                  (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    if (!valid_conversion) {
        return false;
    }

    struct htp_copy_convert_vtcm_layout layout;
    htp_copy_convert_solve_layout(&layout, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], src_type_size, dst_type_size, n_hvx);

    if (layout.total_bytes > vtcm_size) {
        return false;
    }

    kparams->kernel_type             = HTP_COPY_KERNEL_SAMESHAPE_CONVERT;
    kparams->total_rows              = (uint32_t) ggml_nrows(src0);
    kparams->n_hvx                   = (uint8_t) n_hvx;
    kparams->vtcm_size               = (uint32_t) layout.total_bytes;
    kparams->u.convert.blk_rows      = layout.blk_rows;
    kparams->u.convert.div_ne01      = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->u.convert.div_ne02_ne01 = init_fastdiv_values((uint32_t) (src0->ne[2] * src0->ne[1]));

    return true;
}

static bool im2col_3d_calc_output_size(
    uint32_t input, uint32_t kernel, int32_t stride, int32_t padding, int32_t dilation, uint32_t * output
) {
    if (stride <= 0 || padding < 0 || dilation <= 0 || kernel == 0) {
        return false;
    }

    const int64_t numerator = (int64_t) input + 2LL * padding - (int64_t) dilation * (kernel - 1) - 1;
    if (numerator < 0) {
        return false;
    }

    const uint64_t size = (uint64_t) (numerator / stride) + 1;
    if (size == 0 || size > UINT32_MAX) {
        return false;
    }

    *output = (uint32_t) size;
    return true;
}

static bool htp_kparams_solve_im2col(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_im2col_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_IM2COL_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int32_t * op_params = (const int32_t *) op->op_params;
    const int32_t s0 = op_params[0];
    const int32_t s1 = op_params[1];
    const int32_t p0 = op_params[2];
    const int32_t p1 = op_params[3];
    const int32_t d0 = op_params[4];
    const int32_t d1 = op_params[5];
    const bool is_2D = (op_params[6] == 1);

    if (s0 <= 0 || d0 <= 0 || p0 < 0) {
        return false;
    }
    if (is_2D && (s1 <= 0 || d1 <= 0 || p1 < 0)) {
        return false;
    }

    const uint32_t N  = is_2D ? (uint32_t) src1->ne[3] : (uint32_t) src1->ne[2];
    const uint32_t IC = is_2D ? (uint32_t) src1->ne[2] : (uint32_t) src1->ne[1];
    const uint32_t IH = is_2D ? (uint32_t) src1->ne[1] : 1;
    const uint32_t IW = (uint32_t) src1->ne[0];
    const uint32_t KH = is_2D ? (uint32_t) src0->ne[1] : 1;
    const uint32_t KW = (uint32_t) src0->ne[0];
    const uint32_t OH = is_2D ? (uint32_t) dst->ne[2] : 1;
    const uint32_t OW = (uint32_t) dst->ne[1];

    if (KW == 0 || KH == 0 || IW == 0 || IH == 0 || IC == 0 || OW == 0 || OH == 0 || N == 0) {
        return false;
    }

    const uint64_t patch_stride_64 = (uint64_t) IC * KH * KW;
    const uint64_t total_rows_64   = (uint64_t) N * OH;
    if (patch_stride_64 > UINT32_MAX || total_rows_64 > UINT32_MAX) {
        return false;
    }
    const uint32_t patch_stride = (uint32_t) patch_stride_64;
    const uint32_t total_rows   = (uint32_t) total_rows_64;

    if (dst->ne[0] != patch_stride || dst->ne[1] != OW || (is_2D && dst->ne[2] != OH)) {
        return false;
    }

    const uint32_t dst_elem = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);

    bool is_patchembed = ggml_is_contiguous(src1) && (s0 == (int32_t) KW && p0 == 0 && d0 == 1);
    if (is_2D) {
        is_patchembed = is_patchembed && (s1 == (int32_t) KH && p1 == 0 && d1 == 1);
    }

    const uint32_t max_hvx        = htp_session_n_hvx(sess);
    const uint32_t n_hvx          = (total_rows < max_hvx) ? total_rows : max_hvx;
    const size_t   vtcm_size      = htp_session_vtcm_size(sess);

    if (is_patchembed) {
        const uint64_t src_row_bytes_raw = (uint64_t) IC * KH * IW * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) OW * patch_stride * dst_elem;
        if (src_row_bytes_raw <= UINT32_MAX && dst_row_bytes_raw <= UINT32_MAX) {
            const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
            const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

            struct htp_im2col_vtcm_layout layout;
            htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx,
                                         htp_im2col_scratch_bytes(HTP_IM2COL_KERNEL_PATCHEMBED_DMA, KH, patch_stride));

            if (layout.total_bytes <= vtcm_size) {
                kparams->kernel_type          = HTP_IM2COL_KERNEL_PATCHEMBED_DMA;
                kparams->n_hvx                = (uint8_t) n_hvx;
                kparams->vtcm_size            = (uint32_t) layout.total_bytes;
                kparams->src_row_bytes        = src_row_bytes;
                kparams->dst_row_bytes        = dst_row_bytes;
                kparams->owb                  = OW;
                kparams->wb                   = IW;
                kparams->nbpr                 = 1;
                kparams->IC                   = IC;
                kparams->ID                   = 1;
                kparams->IH                   = IH;
                kparams->IW                   = IW;
                kparams->KD                   = 1;
                kparams->KH                   = KH;
                kparams->KW                   = KW;
                kparams->OD                   = 1;
                kparams->OH                   = OH;
                kparams->OW                   = OW;
                kparams->patch_stride         = patch_stride;
                kparams->total_rows           = total_rows;
                kparams->div_OH               = init_fastdiv_values(OH);
                kparams->div_OD               = init_fastdiv_values(1);
                return true;
            }
        }
    }

    for (uint32_t owb = (OW < 256 ? OW : 256); owb >= 1; owb--) {
        const uint64_t Wb = (uint64_t) (owb - 1) * s0 + (uint64_t) (KW - 1) * d0 + 1;
        if (Wb > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint64_t src_row_bytes_raw = (uint64_t) IC * KH * Wb * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) owb * patch_stride * dst_elem;
        if (src_row_bytes_raw > UINT32_MAX || dst_row_bytes_raw > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
        const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

        // threads work on output-col blocks, so a single output row (1D) can use them all
        const uint32_t nbpr        = (OW + owb - 1) / owb;
        const uint64_t nblocks     = (uint64_t) total_rows * nbpr;
        const uint32_t blk_threads = (uint32_t) (nblocks < max_hvx ? nblocks : max_hvx);

        struct htp_im2col_vtcm_layout layout;
        htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, blk_threads,
                                     htp_im2col_scratch_bytes(HTP_IM2COL_KERNEL_BLOCKED_DMA, KH, patch_stride));

        if (layout.total_bytes <= vtcm_size) {
            kparams->kernel_type          = HTP_IM2COL_KERNEL_BLOCKED_DMA;
            kparams->n_hvx                = (uint8_t) blk_threads;
            kparams->vtcm_size            = (uint32_t) layout.total_bytes;
            kparams->src_row_bytes        = src_row_bytes;
            kparams->dst_row_bytes        = dst_row_bytes;
            kparams->owb                  = owb;
            kparams->wb                   = (uint32_t) Wb;
            kparams->nbpr                 = nbpr;
            kparams->IC                   = IC;
            kparams->ID                   = 1;
            kparams->IH                   = IH;
            kparams->IW                   = IW;
            kparams->KD                   = 1;
            kparams->KH                   = KH;
            kparams->KW                   = KW;
            kparams->OD                   = 1;
            kparams->OH                   = OH;
            kparams->OW                   = OW;
            kparams->patch_stride         = patch_stride;
            kparams->total_rows           = total_rows;
            kparams->div_OH               = init_fastdiv_values(OH);
            kparams->div_OD               = init_fastdiv_values(1);
            kparams->div_nbpr             = init_fastdiv_values(nbpr);
            return true;
        }
        if (owb == 1) break;
    }

    return false;
}

static bool htp_kparams_solve_im2col_3d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_im2col_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_IM2COL_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int32_t * params = (const int32_t *) op->op_params;
    const int32_t s0 = params[0], s1 = params[1], s2 = params[2];
    const int32_t p0 = params[3], p1 = params[4], p2 = params[5];
    const int32_t d0 = params[6], d1 = params[7], d2 = params[8];
    const int32_t ic = params[9];

    if (s0 <= 0 || s1 <= 0 || s2 <= 0 ||
        p0 < 0  || p1 < 0  || p2 < 0  ||
        d0 <= 0 || d1 <= 0 || d2 <= 0 || ic <= 0) {
        return false;
    }
    if (src1->ne[3] % ic != 0) {
        return false;
    }

    const uint32_t IC = (uint32_t) ic;
    const uint32_t N  = (uint32_t) (src1->ne[3] / IC);
    if (N == 0) {
        return false;
    }

    uint32_t OW, OH, OD;
    if (!im2col_3d_calc_output_size(src1->ne[0], src0->ne[0], s0, p0, d0, &OW) ||
        !im2col_3d_calc_output_size(src1->ne[1], src0->ne[1], s1, p1, d1, &OH) ||
        !im2col_3d_calc_output_size(src1->ne[2], src0->ne[2], s2, p2, d2, &OD)) {
        return false;
    }

    const uint32_t KD = (uint32_t) src0->ne[2];
    const uint32_t KH = (uint32_t) src0->ne[1];
    const uint32_t KW = (uint32_t) src0->ne[0];
    const uint32_t ID = (uint32_t) src1->ne[2];
    const uint32_t IH = (uint32_t) src1->ne[1];
    const uint32_t IW = (uint32_t) src1->ne[0];

    const uint64_t patch_stride_64 = (uint64_t) IC * KD * KH * KW;
    const uint64_t total_rows_64   = (uint64_t) N * OD * OH;
    const uint64_t dst_ne3_64      = (uint64_t) OD * N;

    if (patch_stride_64 > UINT32_MAX || total_rows_64 > UINT32_MAX || dst_ne3_64 > UINT32_MAX) {
        return false;
    }
    const uint32_t patch_stride = (uint32_t) patch_stride_64;
    const uint32_t total_rows   = (uint32_t) total_rows_64;
    const uint32_t dst_ne3      = (uint32_t) dst_ne3_64;

    if (dst->ne[0] != patch_stride || dst->ne[1] != OW || dst->ne[2] != OH || dst->ne[3] != dst_ne3) {
        return false;
    }

    const uint32_t dst_elem = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);

    const bool is_patchembed = ggml_is_contiguous(src1) &&
                               (s0 == (int32_t) KW && s1 == (int32_t) KH && s2 == (int32_t) KD &&
                                p0 == 0 && p1 == 0 && p2 == 0 &&
                                d0 == 1 && d1 == 1 && d2 == 1);

    const uint32_t max_hvx        = htp_session_n_hvx(sess);
    const uint32_t n_hvx          = (total_rows < max_hvx) ? total_rows : max_hvx;
    const size_t   vtcm_size      = htp_session_vtcm_size(sess);

    if (is_patchembed) {
        const uint64_t src_row_bytes_raw = (uint64_t) IC * KD * KH * IW * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) OW * patch_stride * dst_elem;
        if (src_row_bytes_raw <= UINT32_MAX && dst_row_bytes_raw <= UINT32_MAX) {
            const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
            const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

            struct htp_im2col_vtcm_layout layout;
            htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx, 256);

            if (layout.total_bytes <= vtcm_size) {
                kparams->kernel_type          = HTP_IM2COL_KERNEL_PATCHEMBED_DMA;
                kparams->n_hvx                = (uint8_t) n_hvx;
                kparams->vtcm_size            = (uint32_t) layout.total_bytes;
                kparams->src_row_bytes        = src_row_bytes;
                kparams->dst_row_bytes        = dst_row_bytes;
                kparams->owb                  = OW;
                kparams->wb                   = IW;
                kparams->nbpr                 = 1;
                kparams->IC                   = IC;
                kparams->ID                   = ID;
                kparams->IH                   = IH;
                kparams->IW                   = IW;
                kparams->KD                   = KD;
                kparams->KH                   = KH;
                kparams->KW                   = KW;
                kparams->OD                   = OD;
                kparams->OH                   = OH;
                kparams->OW                   = OW;
                kparams->patch_stride         = patch_stride;
                kparams->total_rows           = total_rows;
                kparams->div_OH               = init_fastdiv_values(OH);
                kparams->div_OD               = init_fastdiv_values(OD);
                return true;
            }
        }
    }

    for (uint32_t owb = (OW < 256 ? OW : 256); owb >= 1; owb--) {
        const uint64_t Wb = (uint64_t) (owb - 1) * s0 + (uint64_t) (KW - 1) * d0 + 1;
        if (Wb > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint64_t src_row_bytes_raw = (uint64_t) IC * KD * KH * Wb * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) owb * patch_stride * dst_elem;
        if (src_row_bytes_raw > UINT32_MAX || dst_row_bytes_raw > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
        const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

        struct htp_im2col_vtcm_layout layout;
        htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx, 256);

        if (layout.total_bytes <= vtcm_size) {
            kparams->kernel_type          = HTP_IM2COL_KERNEL_BLOCKED_DMA;
            kparams->n_hvx                = (uint8_t) n_hvx;
            kparams->vtcm_size            = (uint32_t) layout.total_bytes;
            kparams->src_row_bytes        = src_row_bytes;
            kparams->dst_row_bytes        = dst_row_bytes;
            kparams->owb                  = owb;
            kparams->wb                   = (uint32_t) Wb;
            kparams->nbpr                 = (OW + owb - 1) / owb;
            kparams->IC                   = IC;
            kparams->ID                   = ID;
            kparams->IH                   = IH;
            kparams->IW                   = IW;
            kparams->KD                   = KD;
            kparams->KH                   = KH;
            kparams->KW                   = KW;
            kparams->OD                   = OD;
            kparams->OH                   = OH;
            kparams->OW                   = OW;
            kparams->patch_stride         = patch_stride;
            kparams->total_rows           = total_rows;
            kparams->div_OH               = init_fastdiv_values(OH);
            kparams->div_OD               = init_fastdiv_values(OD);
            return true;
        }
        if (owb == 1) break;
    }

    return false;
}

static bool htp_kparams_solve_conv_transpose_1d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv_transpose_1d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src0->ne[1] != dst->ne[1] || src0->ne[2] != src1->ne[1]) {
        return false;
    }

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t p0 = ((const int32_t *) op->op_params)[1];
    const int32_t d0 = ((const int32_t *) op->op_params)[2];
    if (s0 < 1 || p0 != 0 || d0 != 1) {
        return false;
    }

    const uint32_t w_elem_size = (uint32_t) ggml_type_size(src0->type);
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src1->ne[0] <= 0 ||
        src0->ne[0] > INT32_MAX || src0->ne[1] > INT32_MAX || src0->ne[2] > INT32_MAX || src1->ne[0] > INT32_MAX) {
        return false;
    }
    const uint32_t K    = (uint32_t) src0->ne[0];
    const uint32_t Cout = (uint32_t) src0->ne[1];
    const uint32_t Cin  = (uint32_t) src0->ne[2];
    const uint32_t L_in = (uint32_t) src1->ne[0];
    if ((int64_t) dst->ne[0] != (int64_t) (L_in - 1) * (int64_t) s0 + (int64_t) K) {
        return false;
    }
    if (src0->nb[0] != w_elem_size || src0->nb[1] != (size_t) K * w_elem_size ||
        src0->nb[2] < (size_t) Cout * src0->nb[1] || src0->nb[2] > UINT32_MAX ||
        src1->nb[0] != sizeof(float) || src1->nb[1] < (size_t) L_in * sizeof(float) || src1->nb[1] > UINT32_MAX ||
        dst->nb[0] != sizeof(float) || dst->nb[1] < (size_t) dst->ne[0] * sizeof(float) || dst->nb[1] > UINT32_MAX) {
        return false;
    }

    const size_t   vtcm_size = htp_session_vtcm_size(sess);
    uint32_t       n_hvx     = (std::min)(htp_session_n_hvx(sess), Cout);
    const uint64_t min_t_u64 = hex_round_up(((uint64_t) K + (uint64_t) s0 - 1) / (uint64_t) s0, 32);
    if (min_t_u64 > UINT32_MAX) {
        return false;
    }
    const uint32_t min_t     = (uint32_t) min_t_u64;
    uint32_t       t_tile    = (L_in <= 128) ? (uint32_t) hex_round_up(L_in, 32) : 128u;
    if (t_tile < min_t) {
        t_tile = min_t;
    }
    uint32_t ic_blk = (std::min)(Cin, 32u);
    uint32_t oc_blk = (std::min)((Cout + n_hvx - 1) / n_hvx, 16u);

    struct htp_conv_transpose_1d_vtcm_layout layout;
    while (true) {
        if (htp_conv_transpose_1d_vtcm_layout_build(&layout, K, (uint32_t) s0, t_tile, ic_blk, oc_blk, w_elem_size, n_hvx, vtcm_size)) {
            break;
        }
        if (oc_blk > 1) {
            oc_blk = (std::max)(1u, oc_blk / 2);
        } else if (ic_blk > 8) {
            ic_blk /= 2;
        } else if (t_tile > min_t && t_tile > 32) {
            t_tile = (std::max)(min_t, t_tile / 2);
        } else if (n_hvx > 1) {
            n_hvx--;
        } else {
            return false;
        }
    }

    kparams->n_hvx       = n_hvx;
    kparams->t_tile      = t_tile;
    kparams->ic_blk      = ic_blk;
    kparams->oc_blk      = oc_blk;
    kparams->w_elem_size = w_elem_size;
    kparams->vtcm_size   = (uint32_t) layout.total_bytes;
    return true;
}

static bool htp_kparams_solve_pad(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_pad_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || dst->type != src0->type) {
        return false;
    }

    const bool    reflect_1d = (op->op == GGML_OP_PAD_REFLECT_1D);
    if (reflect_1d && (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32)) {
        return false;
    }

    const int32_t lp0      = ((const int32_t *) op->op_params)[0];
    const int32_t rp0      = ((const int32_t *) op->op_params)[1];
    const bool    circular = (!reflect_1d && ((const int32_t *) op->op_params)[8] != 0);

    if (reflect_1d && (lp0 < 0 || rp0 < 0 || src0->ne[0] <= 0 || lp0 >= src0->ne[0] || rp0 >= src0->ne[0] ||
                       dst->ne[0] != src0->ne[0] + lp0 + rp0 || dst->ne[0] > INT32_MAX ||
                       dst->ne[1] != src0->ne[1] || dst->ne[2] != src0->ne[2] || dst->ne[3] != src0->ne[3] ||
                       ggml_nrows(dst) > UINT32_MAX)) {
        return false;
    }
    if (circular) {
        if (src0->ne[0] == 0 || src0->ne[1] == 0 || src0->ne[2] == 0 || src0->ne[3] == 0) {
            return false;
        }
        if (lp0 > src0->ne[0] || rp0 > src0->ne[0]) {
            return false;
        }
    }

    const uint32_t type_size      = (uint32_t) ggml_type_size(src0->type);
    if (src0->nb[0] != type_size || dst->nb[0] != type_size) {
        return false;
    }

    const uint32_t total_dst_rows    = (uint32_t) ggml_nrows(dst);
    const uint32_t max_hvx           = (std::max)(1u, total_dst_rows);
    uint32_t       n_hvx             = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const size_t   vtcm_size         = htp_session_vtcm_size(sess);
    const uint32_t elems_per_vec     = 128u / type_size;
    const uint32_t row_elems_aligned = (uint32_t) hex_round_up((std::max)(1u, (uint32_t) dst->ne[0]), elems_per_vec);

    uint32_t chunk_elems = row_elems_aligned;
    struct htp_pad_vtcm_layout layout;
    while (true) {
        const size_t max_chunk_bytes = (vtcm_size / (4 * n_hvx)) & ~(size_t) 127;
        if (max_chunk_bytes >= 128) {
            chunk_elems = (std::min)(row_elems_aligned, (uint32_t) (max_chunk_bytes / type_size));
            htp_pad_vtcm_layout_build(&layout, (size_t) chunk_elems * type_size, n_hvx);
            if (layout.total_bytes <= vtcm_size) {
                break;
            }
        }
        if (n_hvx == 1) {
            return false;
        }
        n_hvx--;
    }

    if (reflect_1d && chunk_elems < (uint32_t) dst->ne[0]) {
        return false;
    }

    kparams->n_hvx       = n_hvx;
    kparams->total_rows  = total_dst_rows;
    kparams->chunk_elems = chunk_elems;
    kparams->elem_size   = type_size;
    kparams->vtcm_size   = (uint32_t) layout.total_bytes;
    kparams->kernel_type = reflect_1d ? HTP_PAD_KERNEL_HVX_REFLECT_1D
                         : circular   ? HTP_PAD_KERNEL_HVX_CIRCULAR
                                      : HTP_PAD_KERNEL_HVX;

    kparams->div_ne1     = init_fastdiv_values((uint32_t) dst->ne[1]);
    kparams->div_ne1_ne2 = init_fastdiv_values((uint32_t) (dst->ne[1] * dst->ne[2]));
    if (circular) {
        kparams->div_ne01 = init_fastdiv_values((uint32_t) src0->ne[1]);
        kparams->div_ne02 = init_fastdiv_values((uint32_t) src0->ne[2]);
        kparams->div_ne03 = init_fastdiv_values((uint32_t) src0->ne[3]);
    }

    return true;
}

static bool htp_kparams_solve_cumsum(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_cumsum_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_F16)) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const size_t   src_elem_size     = ggml_type_size(src0->type);
    const size_t   dst_elem_size     = ggml_type_size(dst->type);
    const uint32_t align_elems       = (src0->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F16) ? 64u : 32u;
    const uint32_t total_rows        = (uint32_t) ggml_nrows(src0);
    const uint32_t max_hvx           = (std::max)(1u, total_rows);
    uint32_t       n_hvx             = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const size_t   vtcm_size         = htp_session_vtcm_size(sess);
    const uint32_t row_elems_aligned = (uint32_t) hex_round_up((std::max)(1u, (uint32_t) src0->ne[0]), align_elems);

    uint32_t chunk_elems = row_elems_aligned;
    struct htp_cumsum_vtcm_layout layout;
    while (true) {
        const size_t max_elems = (vtcm_size / (2 * n_hvx * (src_elem_size + dst_elem_size))) & ~(size_t) (align_elems - 1);
        if (max_elems >= align_elems) {
            chunk_elems = (std::min)(row_elems_aligned, (uint32_t) max_elems);
            htp_cumsum_vtcm_layout_build(&layout, (size_t) chunk_elems * src_elem_size, (size_t) chunk_elems * dst_elem_size, n_hvx);
            if (layout.total_bytes <= vtcm_size) {
                break;
            }
        }
        if (n_hvx == 1) {
            return false;
        }
        n_hvx--;
    }

    kparams->n_hvx       = n_hvx;
    kparams->total_rows  = total_rows;
    kparams->chunk_elems = chunk_elems;
    kparams->vtcm_size   = (uint32_t) layout.total_bytes;

    return true;
}

// Shrink until the layout fits: halve tile_cols down to 1024 columns, then drop threads. False below the VTCM floor.
static bool htp_top_k_mask_search(struct htp_top_k_mask_vtcm_layout * L, const struct htp_top_k_mask_shape * S, uint32_t kernel_type,
                                  size_t vtcm_size, uint32_t * n_hvx, uint32_t * tile_cols) {
    const uint32_t min_cols = 1024;
    while (true) {
        htp_top_k_mask_vtcm_layout_build(L, S, kernel_type, *n_hvx, *tile_cols);
        if (L->total_bytes <= vtcm_size) {
            return true;
        }
        if (*tile_cols > min_cols) {
            *tile_cols = (std::max)(min_cols, (uint32_t) hex_round_up(*tile_cols / 2, 64));
        } else if (*n_hvx > 1) {
            (*n_hvx)--;
        } else {
            return false;
        }
    }
}

// Row r of t (same ne[1..3] as dst) is at r * nb[1]: the NPU needs one stride per input.
// A mask broadcasts by i mod ne: its rows are dense above nb[1], the divisors and dst ne[1..2] fit 16 bits.
static bool htp_top_k_mask_mask_ok(const struct ggml_tensor * m, const struct ggml_tensor * dst) {
    return m->ne[1] <= UINT16_MAX && m->ne[2] <= UINT16_MAX && m->ne[3] <= UINT16_MAX && dst->ne[1] <= UINT16_MAX && dst->ne[2] <= UINT16_MAX &&
           (m->ne[2] == 1 || m->nb[2] == m->nb[1] * m->ne[1]) &&
           (m->ne[3] == 1 || m->nb[3] == m->nb[1] * m->ne[1] * m->ne[2]);
}

static bool htp_top_k_mask_row_flat(const struct ggml_tensor * t, const struct ggml_tensor * dst) {
    return t->ne[1] == dst->ne[1] && t->ne[2] == dst->ne[2] && t->ne[3] == dst->ne[3] &&
           (t->ne[2] == 1 || t->nb[2] == t->nb[1] * t->ne[1]) &&
           (t->ne[3] == 1 || t->nb[3] == t->nb[1] * t->ne[1] * t->ne[2]);
}

static bool htp_kparams_solve_top_k_mask(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_top_k_mask_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * mask   = op->src[0];
    const struct ggml_tensor * top_k  = op->src[1];
    const struct ggml_tensor * score  = op->src[2];
    const struct ggml_tensor * blocks = op->src[3];
    const struct ggml_tensor * extra  = op->src[4];
    const struct ggml_tensor * dst    = op;

    if ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) || dst->type != mask->type) {
        return false;
    }
    const size_t elem_size = ggml_type_size(dst->type);
    if (mask->nb[0] != elem_size || dst->nb[0] != elem_size || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (top_k->type != GGML_TYPE_I32 || top_k->nb[0] != 4) {
        return false;
    }
    if (score && (score->type != GGML_TYPE_F32 || score->nb[0] != 4)) {
        return false;
    }
    if (extra && (extra->type != GGML_TYPE_I32 || extra->nb[0] != 4)) {
        return false;
    }
    // flat row addressing: inputs follow the dst rows, a mask with more than one row too
    if (!htp_top_k_mask_row_flat(top_k, dst) || (score && !htp_top_k_mask_row_flat(score, dst)) ||
        (extra && !htp_top_k_mask_row_flat(extra, dst)) || (ggml_nrows(mask) > 1 && !htp_top_k_mask_mask_ok(mask, dst))) {
        return false;
    }
    // the kernel scales block ids by blocks->nb[1] with a 16-bit vector multiply
    if (blocks && (blocks->type != GGML_TYPE_I32 || blocks->nb[0] != 4 || blocks->nb[1] != (size_t) blocks->ne[0] * 4 || blocks->nb[1] > INT16_MAX)) {
        return false;
    }

    struct htp_top_k_mask_shape S = {};
    S.n_kv          = (uint32_t) dst->ne[0];
    S.elem_size     = (uint32_t) elem_size;
    S.n_top         = (uint32_t) top_k->ne[0];
    S.n_blk         = blocks ? (uint32_t) blocks->ne[0] : 0;
    S.n_pick        = (uint32_t) (blocks ? blocks->ne[1] : score ? score->ne[0] : dst->ne[0]);
    S.n_extra       = extra ? (uint32_t) extra->ne[0] : 0;
    const uint32_t total_rows = (uint32_t) ggml_nrows(dst);
    S.has_score     = score  ? 1 : 0;
    S.has_blocks    = blocks ? 1 : 0;
    S.mask_resident = ggml_nrows(mask) == 1 ? 1 : 0;

    // empty inputs would give out-of-range gathers and zero-length DMA rows: leave them to the CPU
    if (S.n_kv == 0 || total_rows == 0 || S.n_pick == 0 || S.n_top == 0 || (blocks && S.n_blk == 0) || (extra && S.n_extra == 0)) {
        return false;
    }

    // PICKS for one row with a resident mask when its single row tile fits, ROWS otherwise
    const uint32_t sess_threads = (std::max)(1u, htp_session_n_hvx(sess));
    const size_t   vtcm_size    = htp_session_vtcm_size(sess);

    uint32_t kernel_type = HTP_TOP_K_MASK_KERNEL_ROWS;
    uint32_t n_hvx       = sess_threads;
    uint32_t tile_cols   = 0;

    struct htp_top_k_mask_vtcm_layout L;
    bool found = false;
    if (total_rows == 1 && S.mask_resident && sess_threads > 1) {
        kernel_type = HTP_TOP_K_MASK_KERNEL_PICKS;
        tile_cols   = hex_round_up(S.n_kv, 64);
        htp_top_k_mask_vtcm_layout_build(&L, &S, kernel_type, n_hvx, tile_cols);
        found       = L.total_bytes <= vtcm_size;
    }
    if (!found) {
        kernel_type = HTP_TOP_K_MASK_KERNEL_ROWS;
        n_hvx       = (std::max)(1u, (std::min)(sess_threads, total_rows));
        tile_cols   = hex_round_up(S.n_kv, 64);
        found       = htp_top_k_mask_search(&L, &S, kernel_type, vtcm_size, &n_hvx, &tile_cols);
    }
    if (!found) {
        return false;
    }

    // compact kernel_params fields: sizes and offsets in HTP_TOP_K_MASK_UNIT bytes as u16, all multiples of the unit
    const uint64_t off_extra = htp_top_k_mask_rowin_off_extra(S.n_top);
    const uint64_t off_score = htp_top_k_mask_rowin_off_score(S.n_top, S.n_extra);
    const uint64_t u16_max   = (uint64_t) UINT16_MAX * HTP_TOP_K_MASK_UNIT;
    if (L.rowin_bytes > u16_max || L.tile_bytes > u16_max || off_extra > u16_max || off_score > u16_max || L.off_scratch > u16_max) {
        return false;
    }
    const auto units = [](uint64_t bytes) { return (uint16_t) (bytes / HTP_TOP_K_MASK_UNIT); };

    kparams->n_hvx        = (uint8_t) n_hvx;
    kparams->kernel_type  = (uint8_t) kernel_type;
    kparams->flags        = (dst->type == GGML_TYPE_F16 ? HTP_TOP_K_MASK_F16 : 0) |
                            (score  ? HTP_TOP_K_MASK_HAS_SCORE  : 0) |
                            (blocks ? HTP_TOP_K_MASK_HAS_BLOCKS : 0) |
                            (extra  ? HTP_TOP_K_MASK_HAS_EXTRA  : 0) |
                            (S.mask_resident ? HTP_TOP_K_MASK_MASK_RESIDENT : 0);
    kparams->elem_size    = (uint8_t) elem_size;
    kparams->vtcm_size    = (uint32_t) L.total_bytes;
    kparams->n_kv         = S.n_kv;
    kparams->n_top        = S.n_top;
    kparams->n_pick       = S.n_pick;
    kparams->n_extra      = S.n_extra;
    kparams->ninf         = dst->type == GGML_TYPE_F16 ? 0xfc00fc00u : 0xff800000u;
    kparams->blocks_bytes = (uint32_t) L.blocks_bytes;
    kparams->score_bytes  = score ? S.n_pick * 4 : 0;
    kparams->tile_cols    = tile_cols;
    kparams->n_col_tiles  = (S.n_kv + tile_cols - 1) / tile_cols;
    kparams->n_blk        = (uint16_t) S.n_blk;
    kparams->blocks_nb1   = (uint16_t) (blocks ? blocks->nb[1] : 0);
    kparams->off_blocks_u  = units(L.off_blocks);
    kparams->off_mask_u    = units(L.off_mask);
    kparams->off_rowin_u   = units(L.off_rowin);
    kparams->off_tiles_u   = units(L.off_tiles);
    kparams->off_mtiles_u  = units(L.off_mtiles);
    kparams->off_scratch_u = units(L.off_scratch);
    kparams->rowin_units     = units(L.rowin_bytes);
    kparams->tile_units      = units(L.tile_bytes);
    kparams->off_extra_units = units(off_extra);
    kparams->off_score_units = units(off_score);

    if (kernel_type == HTP_TOP_K_MASK_KERNEL_PICKS) {
        // per thread slices of the static copies and of the flag clear, a multiple of the unit
        const auto slice = [&](uint64_t n) { return units(hex_round_up((n + n_hvx - 1) / n_hvx, HTP_TOP_K_MASK_UNIT)); };
        kparams->u.picks.picks_per_hvx    = (uint32_t) hex_round_up((S.n_top + n_hvx - 1) / n_hvx, 32);
        kparams->u.picks.blocks_slice_u   = slice(L.blocks_bytes);
        kparams->u.picks.top_slice_u      = slice((uint64_t) S.n_top * 4);
        kparams->u.picks.extra_slice_u    = slice((uint64_t) S.n_extra * 4);
        kparams->u.picks.score_slice_u    = slice(kparams->score_bytes);
        kparams->u.picks.flags_slice_u    = slice(L.tile_bytes);
    } else {
        kparams->u.rows.total_rows       = total_rows;
        kparams->u.rows.rs_top           = (uint32_t) top_k->nb[1];
        kparams->u.rows.rs_extra         = extra ? (uint32_t) extra->nb[1] : 0;
        kparams->u.rows.rs_score         = score ? (uint32_t) score->nb[1] : 0;
        kparams->u.rows.rs_dst           = (uint32_t) dst->nb[1];
        kparams->u.rows.mask_nb1         = (uint32_t) mask->nb[1];
        if (S.mask_resident) {
            kparams->u.rows.m.mask_bytes = (uint32_t) L.mask_bytes;
        } else {
            const int64_t d[5] = { dst->ne[1], dst->ne[2], mask->ne[1], mask->ne[2], mask->ne[3] };
            for (int k = 0; k < 5; k++) {
                const struct fastdiv_values fd = init_fastdiv_values((uint32_t) d[k]);
                kparams->u.rows.m.dec.mp[k] = fd.mp;
                kparams->u.rows.m.dec.l[k]  = (uint8_t) fd.l;
                kparams->u.rows.m.dec.ne[k] = (uint16_t) d[k];
            }
        }
    }

    return true;
}

static bool htp_kparams_solve_fill(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_fill_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * dst = op;

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous_rows(dst) || ggml_is_permuted(dst)) {
        return false;
    }

    const uint32_t ne1 = (uint32_t) dst->ne[1];
    const uint32_t ne2 = (uint32_t) dst->ne[2];
    const uint32_t ne3 = (uint32_t) dst->ne[3];

    const uint32_t total_rows     = ne1 * ne2 * ne3;
    const uint32_t max_hvx        = (std::max)(1u, total_rows);
    uint32_t       n_hvx          = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const uint32_t elem_size      = (uint32_t) ggml_type_size(dst->type);
    const size_t   vtcm_size      = htp_session_vtcm_size(sess);
    const bool     is_contig      = ggml_is_contiguous(dst);
    const size_t   row_bytes      = (size_t) dst->ne[0] * elem_size;
    const size_t   max_bytes      = is_contig ? ((size_t) ((total_rows + n_hvx - 1) / n_hvx) * row_bytes) : row_bytes;
    size_t         tile_bytes     = (std::min<size_t>)(16384u, hex_round_up((std::max<size_t>)(128u, max_bytes), 128));

    struct htp_fill_vtcm_layout L;
    htp_fill_vtcm_layout_build(&L, tile_bytes, n_hvx);
    while (L.total_bytes > vtcm_size && tile_bytes > 128) {
        tile_bytes = (std::max<size_t>)(128u, (tile_bytes / 2) & ~(size_t) 127);
        htp_fill_vtcm_layout_build(&L, tile_bytes, n_hvx);
    }
    while (L.total_bytes > vtcm_size && n_hvx > 1) {
        n_hvx--;
        htp_fill_vtcm_layout_build(&L, tile_bytes, n_hvx);
    }
    if (L.total_bytes > vtcm_size) {
        return false;
    }

    kparams->n_hvx          = n_hvx;
    kparams->total_rows     = total_rows;
    kparams->elem_size      = elem_size;
    kparams->kernel_type    = is_contig ? HTP_FILL_KERNEL_CONTIGUOUS : HTP_FILL_KERNEL_STRIDED;
    kparams->tile_bytes     = (uint32_t) L.tile_bytes;
    kparams->vtcm_size      = (uint32_t) L.total_bytes;
    kparams->div_ne1        = init_fastdiv_values(ne1);
    kparams->div_ne1_ne2    = init_fastdiv_values(ne1 * ne2);

    return true;
}

static bool htp_kparams_solve_timestep_embedding(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_timestep_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int32_t dim        = ggml_get_op_params_i32(op, 0);
    const int32_t max_period = ggml_get_op_params_i32(op, 1);

    if (dim <= 0 || max_period <= 0) {
        return false;
    }
    if (src0->ne[1] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1 ||
        dst->ne[0] != dim || dst->ne[1] != src0->ne[0] || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(dst)) {
        return false;
    }

    if (src0->ne[0] <= 0 || src0->ne[0] > INT32_MAX || dim < 2) {
        return false;
    }

    // below this many output elements threading costs more than it saves
    constexpr uint32_t min_split_elems = 1024;
    // target size of one VTCM output buffer per thread
    constexpr size_t out_buf_budget = 16 * 1024;

    const uint32_t n_rows   = (uint32_t) src0->ne[0];
    const uint32_t half     = (uint32_t) dim / 2;
    const uint32_t n_blocks = (half + HTP_TIMESTEP_BLOCK - 1) / HTP_TIMESTEP_BLOCK;

    // split rows or freq blocks, whichever keeps more threads busy
    const uint32_t max_hvx    = (uint64_t) n_rows * (uint32_t) dim < min_split_elems ? 1 : htp_session_n_hvx(sess);
    const uint32_t hvx_rows   = (std::min)(max_hvx, n_rows);
    const uint32_t hvx_cols   = (std::min)(max_hvx, n_blocks);
    const bool     split_cols = hvx_cols > hvx_rows;

    uint32_t rows_per_hvx   = n_rows;
    uint32_t blocks_per_hvx = n_blocks;
    uint32_t n_hvx          = 1;
    if (split_cols) {
        blocks_per_hvx = (n_blocks + hvx_cols - 1) / hvx_cols;
        n_hvx          = (n_blocks + blocks_per_hvx - 1) / blocks_per_hvx;
    } else {
        rows_per_hvx = (n_rows + hvx_rows - 1) / hvx_rows;
        n_hvx        = (n_rows + rows_per_hvx - 1) / rows_per_hvx;
    }

    struct htp_timestep_vtcm_layout layout;
    htp_timestep_vtcm_layout_build(&layout, (uint32_t) dim, blocks_per_hvx, 1, n_hvx);

    const size_t row_bytes  = layout.out_buf_size; // one [cos | sin] row
    uint32_t     chunk_rows = (uint32_t) (std::max)((size_t) 1, (std::min)((size_t) rows_per_hvx, out_buf_budget / row_bytes));

    htp_timestep_vtcm_layout_build(&layout, (uint32_t) dim, blocks_per_hvx, chunk_rows, n_hvx);
    while (layout.total_bytes > htp_session_vtcm_size(sess) && chunk_rows > 1) {
        chunk_rows /= 2;
        htp_timestep_vtcm_layout_build(&layout, (uint32_t) dim, blocks_per_hvx, chunk_rows, n_hvx);
    }
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->n_hvx          = n_hvx;
    kparams->n_rows         = n_rows;
    kparams->dim            = (uint32_t) dim;
    kparams->half           = half;
    kparams->n_blocks       = n_blocks;
    kparams->split_cols     = split_cols ? 1 : 0;
    kparams->rows_per_hvx   = rows_per_hvx;
    kparams->blocks_per_hvx = blocks_per_hvx;
    kparams->chunk_rows     = chunk_rows;
    kparams->vtcm_size      = (uint32_t) layout.total_bytes;
    kparams->freq_scale     = -logf((float) max_period) / (float) half;

    return true;
}

static bool htp_kparams_solve_roll(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_roll_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || dst->type != src0->type) {
        return false;
    }
    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const uint32_t elem_size = (uint32_t) ggml_type_size(src0->type);
    const uint32_t ne0 = (uint32_t) dst->ne[0];
    const uint32_t ne1 = (uint32_t) dst->ne[1];
    const uint32_t ne2 = (uint32_t) dst->ne[2];
    const uint32_t ne3 = (uint32_t) dst->ne[3];

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    uint32_t i0_src0 = 0;
    if (-s0 < 0) {
        i0_src0 = (uint32_t) (-s0 + (int32_t) ne0);
    } else if ((uint32_t) (-s0) >= ne0) {
        i0_src0 = (uint32_t) (-s0) - ne0;
    } else {
        i0_src0 = (uint32_t) (-s0);
    }

    const uint32_t total_rows  = ne1 * ne2 * ne3;
    const uint32_t max_hvx     = (std::max)(1u, total_rows);
    uint32_t       n_hvx       = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const size_t   vtcm_size   = htp_session_vtcm_size(sess);

    kparams->total_rows = total_rows;
    kparams->i0_src0    = i0_src0;
    kparams->n0         = ne0 - i0_src0;
    kparams->elem_size  = elem_size;

    if (htp_session_mdev_count(sess) <= 1) {
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
            kparams->kernel_type = HTP_ROLL_KERNEL_DMA_CONTIGUOUS;
        } else {
            kparams->kernel_type = HTP_ROLL_KERNEL_DMA_STRIDED;
        }
        kparams->vtcm_size = 0;
    } else {
        kparams->kernel_type = HTP_ROLL_KERNEL_HVX;
        struct htp_roll_vtcm_layout L;
        htp_roll_vtcm_layout_build(&L, (size_t) ne0 * elem_size, n_hvx);
        while (L.total_bytes > vtcm_size && n_hvx > 1) {
            n_hvx--;
            htp_roll_vtcm_layout_build(&L, (size_t) ne0 * elem_size, n_hvx);
        }
        kparams->vtcm_size = (L.total_bytes <= vtcm_size) ? (uint32_t) L.total_bytes : 0;
    }

    kparams->n_hvx       = n_hvx;

    kparams->div_ne1     = init_fastdiv_values(ne1);
    kparams->div_ne2_ne1 = init_fastdiv_values(ne2 * ne1);

    return true;
}

static bool htp_kparams_solve_diag(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_diag_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || dst->type != src0->type) {
        return false;
    }
    if (src0->ne[1] != 1 || dst->ne[0] != dst->ne[1] || dst->ne[0] != src0->ne[0]) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(dst) ||
        ggml_is_permuted(src0) || ggml_is_permuted(dst)) {
        return false;
    }

    const uint32_t elem_size      = (uint32_t) ggml_type_size(src0->type);
    const uint32_t elems_per_vec  = 128u / elem_size;
    const uint32_t total_batches  = (uint32_t) (src0->ne[2] * src0->ne[3]);
    const uint32_t max_hvx        = (std::max)(1u, total_batches);
    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), max_hvx);
    const size_t   vtcm_size         = htp_session_vtcm_size(sess);
    const uint32_t row_elems_aligned = (uint32_t) hex_round_up((std::max)(1u, (uint32_t) dst->ne[0]), elems_per_vec);

    uint32_t diag_n_hvx  = n_hvx;
    uint32_t chunk_elems = row_elems_aligned;
    struct htp_diag_vtcm_layout layout;
    while (true) {
        const size_t per_hvx = vtcm_size / diag_n_hvx;
        if (per_hvx >= 512) {
            const size_t max_chunk_bytes = ((per_hvx - 256) / 2) & ~(size_t) 127;
            chunk_elems = (std::min)(row_elems_aligned, (uint32_t) (max_chunk_bytes / elem_size));
            htp_diag_vtcm_layout_build(&layout, (size_t) chunk_elems * elem_size, diag_n_hvx);
            if (layout.total_bytes <= vtcm_size) {
                break;
            }
        }
        if (diag_n_hvx == 1) {
            return false;
        }
        diag_n_hvx--;
    }

    kparams->n_hvx             = diag_n_hvx;
    kparams->total_batches     = total_batches;
    kparams->chunk_elems       = chunk_elems;
    kparams->vtcm_size         = (uint32_t) layout.total_bytes;
    kparams->div_ne02          = init_fastdiv_values((uint32_t) src0->ne[2]);

    return true;
}

static bool htp_kparams_solve_solve_tri(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_solve_tri_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
        (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_F16)) {
        return false;
    }
    if (src0->ne[0] != src0->ne[1] || src0->ne[1] != src1->ne[1] ||
        src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3] ||
        !ggml_are_same_shape(src1, dst)) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        src1->nb[0] != ggml_type_size(src1->type) ||
        dst->nb[0]  != ggml_type_size(dst->type)) {
        return false;
    }

    const uint32_t max_hvx_sess      = htp_session_n_hvx(sess);
    const uint32_t n                 = (uint32_t) src0->ne[0];
    const uint32_t k                 = (uint32_t) src1->ne[0];
    const uint32_t col_block         = 32;
    const uint32_t k_chunks          = (k + col_block - 1) / col_block;
    const uint32_t total_batches     = (uint32_t) (src0->ne[2] * src0->ne[3]);
    const bool     batched           = total_batches >= max_hvx_sess;
    const uint32_t total_jobs        = batched ? total_batches : (total_batches * k_chunks);
    const uint32_t max_hvx           = (std::max)(1u, total_jobs);
    uint32_t       n_hvx             = (std::min)(max_hvx_sess, max_hvx);
    const size_t   vtcm_size         = htp_session_vtcm_size(sess);

    uint32_t a_full = 1;
    struct htp_solve_tri_vtcm_layout L;
    htp_solve_tri_vtcm_layout_build(&L, n, a_full, n_hvx);
    if (L.total_bytes > vtcm_size) {
        a_full = 0;
        htp_solve_tri_vtcm_layout_build(&L, n, a_full, n_hvx);
        while (L.total_bytes > vtcm_size && n_hvx > 1) {
            n_hvx--;
            htp_solve_tri_vtcm_layout_build(&L, n, a_full, n_hvx);
        }
    }
    if (L.total_bytes > vtcm_size) {
        return false;
    }

    kparams->n_hvx             = n_hvx;
    kparams->total_batches     = total_batches;
    kparams->total_jobs        = total_jobs;
    kparams->k_chunks          = k_chunks;
    kparams->col_block         = col_block;
    kparams->flags             = (batched ? HTP_SOLVE_TRI_FLAG_BATCHED : 0) |
                                 (a_full  ? HTP_SOLVE_TRI_FLAG_A_FULL  : 0);
    kparams->vtcm_size         = (uint32_t) L.total_bytes;
    kparams->div_ne02          = init_fastdiv_values((uint32_t) src0->ne[2]);
    kparams->div_k_chunks      = init_fastdiv_values(k_chunks > 0 ? k_chunks : 1);

    return true;
}

// Implicit GEMM over sliding windows of fp16 input croutons (HMX activation:single), no im2col
static bool htp_kparams_conv2d_win(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kp
) {
    if (htp_session_n_hmx(sess) == 0) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t s1 = ggml_get_op_params_i32(dst, 1);
    const int32_t p0 = ggml_get_op_params_i32(dst, 2);
    const int32_t p1 = ggml_get_op_params_i32(dst, 3);
    const int32_t d0 = ggml_get_op_params_i32(dst, 4);
    const int32_t d1 = ggml_get_op_params_i32(dst, 5);

    const uint32_t KW   = src0->ne[0];
    const uint32_t KH   = src0->ne[1];
    const uint32_t Cin  = src0->ne[2];
    const uint32_t Cout = src0->ne[3];
    const uint32_t IW   = src1->ne[0];
    const uint32_t IH   = src1->ne[1];
    const uint32_t OW   = dst->ne[0];
    const uint32_t OH   = dst->ne[1];
    const uint32_t N    = dst->ne[3];
    const size_t   es   = ggml_type_size(src0->type);
    const size_t   x_es = ggml_type_size(src1->type);
    const size_t   y_es = ggml_type_size(dst->type);

    if (s0 != 1 || s1 != 1 || p0 < 0 || p1 < 0 || dst->nb[0] != y_es) {
        return false;
    }
    if (dst->nb[1] < OW * y_es || (Cout > 1 && dst->nb[2] < OW * y_es)) {
        return false;
    }

    const bool whcn = src1->nb[0] == x_es && src1->nb[1] >= IW * x_es && (Cin == 1 || src1->nb[2] >= IH * src1->nb[1]);
    const bool cwhn = !whcn && src1->nb[2] == x_es && src1->nb[0] == Cin * x_es && src1->nb[1] >= IW * src1->nb[0];
    if (!whcn && !cwhn) {
        return false;
    }

    const bool w_rows = src0->nb[0] == es && (KH == 1 || src0->nb[1] == KW * es) && (Cin == 1 || src0->nb[2] == KW * KH * es);
    const bool co_c   = (Cout == 1 || src0->nb[3] == es) && (Cin == 1 || src0->nb[2] >= (std::min)(Cout, 32u) * es);
    if (!w_rows && !co_c) {
        return false;
    }

    // short output rows: fold the kw taps into channels so the virtual row is OW wide and output rows are contiguous
    const bool fold = (whcn || (cwhn && d0 == 1)) && KW > 1 && KW * Cin <= 32 && OW < 64 && KW * KH <= 16 && Cout >= 16;

    const uint32_t T     = KW * KH;
    const uint32_t n_ch  = fold ? KW * Cin : Cin;
    const uint32_t n_cc  = (n_ch + 31) / 32;
    const uint32_t rem   = n_ch - (n_cc - 1) * 32;
    const uint32_t stop  = (rem + 7) / 8 * 8 - 1;
    const uint32_t SR    = fold ? OW : IW + 2 * p0;
    const uint32_t IHS   = IH + 2 * p1;
    const uint32_t n_wt  = fold ? KH : T;
    const uint32_t moff  = (KH - 1) * d1 * SR + (fold ? 0 : (KW - 1) * d0);
    const uint32_t halo    = moff / 32 + 1;
    const uint32_t n_rt    = (Cout + 31) / 32;
    const uint64_t n_q     = (uint64_t) (N * IHS - (IHS - OH) - 1) * SR + OW;
    const uint32_t max_hvx = kp->n_hvx;
    const size_t   tile    = 2048;

    if ((uint64_t) N * IHS * SR + moff + 64 >= (1ull << 31)) {
        return false;
    }
    const uint32_t n_tiles = (uint32_t) ((n_q + 31) / 32);

    // weight packing scratch
    uint32_t w_cs  = 0;
    size_t   wraw  = 0;
    size_t   wscr  = 0;
    if (w_rows) {
        const uint32_t kpw = es == 2 ? 64 : 32;
        for (uint32_t cs = 32; cs >= 2; cs /= 2) {
            w_cs = cs;
            wraw = (size_t) 32 * ((cs * T + kpw - 1) / kpw) * 128;
            if (3 * wraw + 64 * 128 <= 256 * 1024 || (fold && cs == 32)) {
                break;
            }
        }
        // enough packing units for all threads
        const uint32_t kpw2 = es == 2 ? 64 : 32;
        while (!fold && w_cs > 2 && n_rt * ((Cin + 31) / 32) * (32 / w_cs) < kp->n_hvx) {
            w_cs /= 2;
        }
        wraw = (std::min)(wraw, (size_t) 32 * ((w_cs * T + kpw2 - 1) / kpw2) * 128);
        wscr = 3 * wraw + 64 * 128 + 128;
    } else {
        w_cs = fold ? KW : (std::min)(T, 16u);
        while (!fold && w_cs > 1 && n_rt * ((Cin + 31) / 32) * ((T + w_cs - 1) / w_cs) < kp->n_hvx) {
            w_cs = (w_cs + 1) / 2;
        }
        wscr = 2 * (size_t) w_cs * 32 * 128;
    }

    uint32_t rt_block = n_rt;
    uint32_t ct       = (std::max)(4 * halo, (n_tiles + 3) / 4);
    ct = (std::min)((std::max)(ct, 8u), 512u);
    ct = (std::min)(ct, n_tiles);
    uint32_t seg_b = 8;
    // longer output rows make the output DMA more efficient
    uint32_t seg_t = (std::min)(32u, (std::max)(8u, (OW + 31) / 32));

    while (rt_block > 1 && (size_t) rt_block * n_wt * n_cc * tile > htp_session_vtcm_size(sess) / 2) {
        rt_block = (rt_block + 1) / 2;
    }

    size_t stage = 0, spad_per_hvx = 0, act = 0, out = 0, w_size = 0, total = 0;
    uint32_t n_bc = 0;
    while (true) {
        n_bc   = ct + halo;
        stage  = cwhn ? (size_t) seg_b * 32 * Cin * sizeof(float) + 256 : (size_t) n_ch * seg_b * 32 * sizeof(float);
        if (fold) {
            // raw input rows of the staged pixels with 128 bytes of read slack on both sides
            stage = (size_t) Cin * ((seg_b * 32 + OW - 1) / OW + 1) * IW * sizeof(float) + 256;
        }
        stage  = hex_round_up(stage, 128);
        struct htp_conv2d_win_spad_layout sl;
        htp_conv2d_win_spad_layout_build(&sl, stage, seg_t, wscr);
        spad_per_hvx = sl.total_bytes;
        w_size = (size_t) rt_block * n_wt * n_cc * tile;
        act    = (size_t) n_cc * n_bc * tile;
        out    = (size_t) rt_block * ct * tile;
        struct htp_conv2d_vtcm_layout L;
        htp_conv2d_vtcm_layout_build(&L, rt_block, w_size, act, out, spad_per_hvx, max_hvx);
        total  = L.total_bytes;
        if (total <= htp_session_vtcm_size(sess)) {
            break;
        }
        if (ct > 64) {
            ct /= 2;
        } else if (rt_block > 1) {
            rt_block = (rt_block + 1) / 2;
        } else if (seg_b > 1 || seg_t > 1) {
            seg_b = (std::max)(seg_b / 2, 1u);
            seg_t = (std::max)(seg_t / 2, 1u);
        } else if (ct > 1) {
            ct /= 2;
        } else {
            return false;
        }
    }

    uint32_t n_hvx = max_hvx;
    // Keep the fold schedule, where output traffic can dominate input packing.
    if (!fold && rt_block < n_rt) {
        const uint32_t old_rt  = rt_block;
        const uint32_t ct_max  = (std::min)((std::min)((std::max)(4 * halo, (n_tiles + 3) / 4), 512u), n_tiles);
        const size_t   budget  = htp_session_vtcm_size(sess);
        // Approximate chunk overhead in input crouton work units.
        const size_t   c_chunk = 8;
        const uint32_t tail    = n_tiles % ct;
        const size_t   work =
            (size_t) (n_tiles / ct) * ((ct + halo + max_hvx - 1) / max_hvx) + (tail ? (tail + halo + max_hvx - 1) / max_hvx : 0);
        size_t best_cost =
            (size_t) ((n_rt + rt_block - 1) / rt_block) * (n_cc * work + c_chunk * (n_tiles / ct + (tail != 0)));
        bool found = false;

        // Keep output DMA segments. Try larger kernel blocks to avoid rebuilding input croutons.
        for (uint32_t rb = n_rt; rb > old_rt && !found; rb = (rb + 1) / 2) {
            for (uint32_t nh = max_hvx; nh > 0; nh /= 2) {
                for (uint32_t sb = 8; sb > 0; sb /= 2) {
                    const size_t input_stage = hex_round_up(cwhn ? (size_t) sb * 32 * Cin * sizeof(float) + 256 : (size_t) n_ch * sb * 32 * sizeof(float), 128);
                    struct htp_conv2d_win_spad_layout sl;
                    htp_conv2d_win_spad_layout_build(&sl, input_stage, seg_t, wscr);
                    const size_t spad = sl.total_bytes;
                    if (n_wt > budget / tile / n_cc / rb || halo > budget / tile / n_cc ||
                        spad > budget / nh) {
                        continue;
                    }
                    const size_t weights = (size_t) rb * n_wt * n_cc * tile;
                    htp_conv2d_vtcm_layout fixed;
                    htp_conv2d_vtcm_layout_build(&fixed, rb, weights, (size_t) n_cc * halo * tile, 0, spad, nh);
                    if (fixed.total_bytes >= budget) {
                        continue;
                    }
                    const size_t   per_ct        = 2 * ((size_t) n_cc + rb) * tile;
                    const uint32_t cap           = (uint32_t) (std::min)((size_t) ct_max, (budget - fixed.total_bytes) / per_ct);
                    const uint32_t aligned       = (cap + halo) / nh * nh;
                    const uint32_t candidates[2] = { cap, aligned > halo ? aligned - halo : 0 };
                    for (uint32_t i = 0; i < 2; i++) {
                        const uint32_t candidate = candidates[i];
                        if (candidate == 0 || (i > 0 && candidate == cap)) {
                            continue;
                        }
                        if (hex_round_up((size_t) T * sizeof(uint32_t), 128) + 2 * hex_round_up((size_t) candidate, 128) > HTP_DDR_SPAD_SIZE) {
                            continue;
                        }
                        const uint32_t rem        = n_tiles % candidate;
                        const size_t   input_work = (size_t) (n_tiles / candidate) * ((candidate + halo + nh - 1) / nh) + (rem ? (rem + halo + nh - 1) / nh : 0);
                        const size_t   chunks     = n_tiles / candidate + (rem != 0);
                        const size_t   cost       = (size_t) ((n_rt + rb - 1) / rb) * (n_cc * input_work + c_chunk * chunks);
                        if (cost < best_cost) {
                            const size_t input  = (size_t) n_cc * (candidate + halo) * tile;
                            const size_t output = (size_t) rb * candidate * tile;
                            htp_conv2d_vtcm_layout L;
                            htp_conv2d_vtcm_layout_build(&L, rb, weights, input, output, spad, nh);
                            if (L.total_bytes > budget) {
                                continue;
                            }
                            found        = true;
                            best_cost    = cost;
                            rt_block     = rb;
                            ct           = candidate;
                            seg_b        = sb;
                            n_hvx        = nh;
                            stage        = input_stage;
                            spad_per_hvx = spad;
                            act          = input;
                            out          = output;
                            w_size       = weights;
                            total        = L.total_bytes;
                            n_bc         = candidate + halo;
                        }
                    }
                }
            }
        }
    }

    if (hex_round_up((size_t) T * sizeof(uint32_t), 128) + 2 * hex_round_up((size_t) ct, 128) > HTP_DDR_SPAD_SIZE) {
        return false;
    }

    const uint32_t TG   = w_cs;
    const uint32_t CS   = w_cs;
    const uint32_t n_tg = (T + TG - 1) / TG;
    const uint32_t n_cs = (32 + CS - 1) / CS;

    kp->kernel_type        = (uint8_t) HTP_CONV2D_KERNEL_HMX_WINDOW;
    kp->flags              = (cwhn ? HTP_CONV2D_FLAG_CWHN : 0) | (!w_rows ? HTP_CONV2D_FLAG_W_KMAJOR : 0);
    kp->n_hvx              = (uint8_t) n_hvx;
    kp->n_row_tiles        = n_rt;
    kp->ct_chunk           = ct;
    kp->rt_block           = rt_block;
    kp->stage_size         = stage;
    kp->spad_per_hvx       = spad_per_hvx;
    kp->vtcm_size          = total;
    kp->window.fold        = fold;
    kp->window.n_cc        = n_cc;
    kp->window.act_rt_last = 0x780 | 0x2 | (stop << 2);
    kp->window.sr          = SR;
    kp->window.ihs         = IHS;
    kp->window.max_off     = moff;
    kp->window.n_bc        = n_bc;
    kp->window.seg_b       = (uint16_t) seg_b;
    kp->window.seg_t       = (uint16_t) seg_t;
    kp->window.w_cs        = (uint16_t) w_cs;
    kp->window.w_n_seg     = (uint16_t) (w_rows ? n_cs : n_tg);
    kp->window.div_sr      = init_fastdiv_values(SR);
    kp->window.div_ihs     = init_fastdiv_values(IHS);
    kp->window.div_kw      = init_fastdiv_values(KW);
    kp->window.div_tg      = init_fastdiv_values(n_tg);
    kp->window.div_cc      = init_fastdiv_values(n_cc);
    kp->window.div_cs      = init_fastdiv_values(n_cs);
    return true;
}

struct htp_conv_norm_geom {
    uint32_t KW, KH, Cin, Cout;
    uint32_t OW, OH, N;
    int32_t  s0, d0;
    size_t   es;
    bool     is3d;
};

static bool htp_conv_normalize_geom(const struct ggml_tensor * dst, struct htp_conv_norm_geom * g) {
    const struct ggml_tensor * src0 = dst->src[0];
    const bool is3d = dst->op == GGML_OP_CONV_3D;
    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t d0 = ggml_get_op_params_i32(dst, is3d ? 6 : 4);

    const int64_t kh_w  = is3d ? src0->ne[2] * src0->ne[1] : src0->ne[1];
    const int64_t cin_w = is3d ? ggml_get_op_params_i32(dst, 9) : src0->ne[2];
    const int64_t oh_w  = is3d ? dst->ne[2] * dst->ne[1] : dst->ne[1];
    const int64_t n_w   = is3d ? ggml_get_op_params_i32(dst, 10) : dst->ne[3];
    const int64_t k_w   = src0->ne[0] * kh_w * cin_w;
    const int64_t ct_w  = n_w * oh_w * ((dst->ne[0] + 31) / 32);

    if (kh_w < 1 || kh_w > 255 || k_w < 1 || k_w > (1 << 24) || ct_w < 1 || ct_w > UINT32_MAX) {
        return false;
    }
    if (s0 <= 0 || d0 <= 0 || dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }

    *g = {
        /* .KW   = */ (uint32_t) src0->ne[0],
        /* .KH   = */ (uint32_t) kh_w,
        /* .Cin  = */ (uint32_t) cin_w,
        /* .Cout = */ (uint32_t) (is3d ? ggml_get_op_params_i32(dst, 11) : src0->ne[3]),
        /* .OW   = */ (uint32_t) dst->ne[0],
        /* .OH   = */ (uint32_t) oh_w,
        /* .N    = */ (uint32_t) n_w,
        /* .s0   = */ s0,
        /* .d0   = */ d0,
        /* .es   = */ ggml_type_size(src0->type),
        /* .is3d = */ is3d,
    };
    return true;
}

// Tiled implicit GEMM, MMA on HMX if available, else HVX
static bool htp_kparams_conv2d_tiled(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kp
) {
    if (htp_session_n_hmx(sess) == 0) {
        return false;
    }

    struct htp_conv_norm_geom g;
    if (!htp_conv_normalize_geom(dst, &g)) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // kernel k order must match the staged input: (cin, kh, kw) for WHCN input, (kh, kw, cin) for CWHN input.
    // Kernel is either k-contiguous rows per cout (WHCN only) or cout-contiguous with a uniform k stride.
    const size_t x_es   = ggml_type_size(src1->type);
    const bool   whcn   = g.is3d || src1->nb[0] == x_es;
    const bool   cwhn   = !whcn && src1->nb[2] == x_es && src1->nb[0] == g.Cin * x_es;
    const bool   co_c   = g.Cout == 1 || src0->nb[3] == g.es;
    const bool   w_rows = g.is3d || (whcn && src0->nb[0] == g.es && (g.KH == 1 || src0->nb[1] == g.KW * g.es) && (g.Cin == 1 || src0->nb[2] == g.KW * g.KH * g.es));
    const size_t ks     = whcn ? src0->nb[0] : src0->nb[2];
    bool         kmajor = false;
    if (whcn) {
        kmajor = co_c && ks >= g.Cout * g.es && (g.KH == 1 || src0->nb[1] == g.KW * ks) && (g.Cin == 1 || src0->nb[2] == g.KW * g.KH * ks);
    } else if (cwhn) {
        kmajor = co_c && ks >= g.Cout * g.es && src0->nb[0] == g.Cin * ks && (g.KH == 1 || src0->nb[1] == g.KW * g.Cin * ks);
    }
    if (!w_rows && !kmajor) {
        return false;
    }
    kmajor = kmajor && !w_rows;
    if (kmajor && ks > UINT32_MAX) {
        return false;
    }

    const uint32_t K     = g.KW * g.KH * g.Cin;
    const uint32_t kg    = !cwhn ? K : g.d0 == 1 ? g.KW * g.Cin : g.Cin;
    const uint32_t n_grp = K / kg;
    const uint32_t kg_p  = hex_round_up(kg, 32);
    const uint32_t k_pad = hex_round_up(n_grp * kg_p, 64);
    const uint32_t n_kt  = k_pad / 32;
    const uint32_t n_rt  = (g.Cout + 31) / 32;
    const uint32_t n_owt = (g.OW + 31) / 32;
    const uint32_t n_ct  = g.N * g.OH * n_owt;
    const uint32_t KW = g.KW, KH = g.KH, Cin = g.Cin, s0 = g.s0, d0 = g.d0;
    // channel stride over the 24-bit 2D DMA limit: stage one DMA per (channel, kd) instead of the sync per-row fallback
    const uint32_t KD       = g.is3d ? src0->ne[2] : 1;
    const size_t   x_nb_c   = g.is3d ? src1->nb[3] : src1->nb[2];
    const bool     stage_pc = whcn && x_nb_c > 0x00FFFFFFu;
    const uint32_t cc_max   = stage_pc ? (std::max)(1u, 255 / KD) : 32768;
    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const size_t   tile    = 2048;
    const size_t   budget  = htp_session_vtcm_size(sess);
    // cost model constants in 0.1 ns, fitted to v81 measurements: pack per k tile, DMA per descriptor and per row, per chunk, unpack
    const uint64_t c_pack  = 710;
    const uint64_t c_desc  = 885;
    const uint64_t c_row   = 113;
    const uint64_t c_chunk = 75850;
    const uint64_t c_unp   = 2500;

    uint32_t rt_block = 0, ct = 0, seg = 0, cc = Cin, n_hvx = 0, wk = 0;
    uint32_t n_stage  = 1;
    uint32_t sr       = 0;
    size_t   stage = 0, spad_per_hvx = 0;
    uint64_t best_cost = UINT64_MAX;

    // pick the config with the lowest estimated time among all that fit VTCM
    for (uint32_t rb = n_rt; rb > 0; rb = rb > 1 ? (rb + 1) / 2 : 0) {
        const uint64_t n_rp = (n_rt + rb - 1) / rb;
        for (uint32_t nh = max_hvx; nh > 0; nh /= 2) {
            for (uint32_t sg = (std::min)(8u, n_owt); sg > 0; --sg) {
                // Keep the unused final stride lane for full-vector loads during packing.
                const uint64_t wb = (uint64_t) 32 * sg * s0 + (uint64_t) (KW - 1) * d0;
                if (wb > budget / sizeof(float) || wb > INT32_MAX) {
                    continue;
                }
                const uint64_t width = cwhn ? wb * Cin : wb;
                if (width > budget / sizeof(float) || width > UINT32_MAX - 63) {
                    continue;
                }
                const uint32_t row = hex_round_up((uint32_t) width, cwhn ? 64 : 32);
                const size_t   per = (size_t) KH * row * sizeof(float);
                if (per > budget) {
                    continue;
                }

                // channel chunk: all channels or the most that fit HTP_CONV2D_STAGE_MAX, step k range even unless whole K
                uint32_t cc_cap = (uint32_t) (std::max)((size_t) 1, (std::min)({ (size_t) Cin, HTP_CONV2D_STAGE_MAX / per, (size_t) cc_max }));
                if (cc_cap < Cin && (cc_cap * KW * KH) % 2) {
                    if (cc_cap > 1) {
                        cc_cap--;
                    } else if (cc_max >= 2) {
                        cc_cap = 2;
                    }
                }
                const uint32_t ccs[2] = { Cin, cwhn ? Cin : cc_cap };
                for (uint32_t j = 0; j < 2; j++) {
                    const uint32_t c = ccs[j];
                    if ((j > 0 && c == ccs[0]) || (!cwhn && c > cc_max) || (!cwhn && c < Cin && ((c * KW * KH) & 1))) {
                        continue;
                    }
                    if (!cwhn && c > budget / per) {
                        continue;
                    }
                    const uint32_t n_cc  = (Cin + c - 1) / c;
                    const uint32_t n_dma = stage_pc ? c * KD : KH;
                    const size_t   rows  = cwhn ? KH : (size_t) c * KH;

                    const size_t input_stage = cwhn ? per : (size_t) c * per;

                    // second stage buffer overlaps next DMA with this pack; skip it for large stages
                    for (uint32_t ns = 2; ns > 0; ns--) {
                        if (ns == 2 && (input_stage > HTP_CONV2D_STAGE_MAX || 2 * n_dma > 255)) {
                            continue;
                        }
                        // weight pack scratch shares the per-HVX spad region, take the largest k step that does not grow it
                        uint32_t w_k = (std::min)(k_pad, 512u);
                        struct htp_conv2d_tiled_spad_layout sl;
                        while (true) {
                            htp_conv2d_tiled_spad_layout_build(&sl, input_stage, ns, sg, cwhn, kmajor, w_k);
                            if (w_k <= 64 || sl.wpack_bytes <= sl.stages_bytes) {
                                break;
                            }
                            w_k = (std::max)(64u, w_k / 2 / 64 * 64);
                        }
                        const size_t spad = sl.total_bytes;
                        if (spad > budget / nh) {
                            continue;
                        }
                        htp_conv2d_vtcm_layout fixed;
                        htp_conv2d_vtcm_layout_build(&fixed, rb, (size_t) rb * n_kt * tile, 0, 0, spad, nh);
                        if (fixed.total_bytes >= budget) {
                            continue;
                        }

                        // Each col tile adds two activation tiles and two output tiles per rt
                        const size_t   per_ct        = 2 * ((size_t) n_kt + rb) * tile;
                        const uint32_t nc            = (uint32_t) (std::min)((size_t) (std::min)(n_ct, 64u), (budget - fixed.total_bytes) / per_ct);
                        const uint32_t candidates[2] = { nc, nc / nh * nh };
                        for (uint32_t i = 0; i < 2; i++) {
                            const uint32_t cand = candidates[i];
                            if (cand == 0 || (i > 0 && cand == candidates[0])) {
                                continue;
                            }
                            if (sg > (cand + nh - 1) / nh) {
                                continue;
                            }
                            // chunk of m col tiles: HVX lanes take tpt each, idle lanes split the channel chunks
                            const auto chunk_cost = [&](uint32_t m) -> uint64_t {
                                const uint32_t tpt   = (m + nh - 1) / nh;
                                const uint32_t n_tt  = (m + tpt - 1) / tpt;
                                const uint32_t n_cs  = (std::min)(n_cc, nh / n_tt);
                                const uint32_t cpt   = (n_cc + n_cs - 1) / n_cs;
                                const uint64_t steps = (uint64_t) ((tpt + sg - 1) / sg) * cpt;
                                const uint64_t pack  = (c_pack * tpt * cpt * n_kt + n_cc - 1) / n_cc;
                                const uint64_t dma   = c_desc * n_dma + c_row * rows;
                                const uint64_t pstep = (pack + steps - 1) / steps;
                                const uint64_t in    = steps * dma + pack;
                                const uint64_t full  = dma + (steps - 1) * (std::max)(dma, pstep) + pstep;
                                const uint64_t unp   = c_unp * rb * tpt;
                                return (ns == 2 ? (in + full) / 2 : in) + unp + c_chunk;
                            };
                            const uint64_t wwork = c_pack * (((uint64_t) rb * n_kt + nh - 1) / nh);
                            const uint64_t cost  = n_rp * (wwork + (uint64_t) (n_ct / cand) * chunk_cost(cand) + (n_ct % cand ? chunk_cost(n_ct % cand) : 0));
                            if (cost < best_cost) {
                                best_cost    = cost;
                                rt_block     = rb;
                                ct           = cand;
                                seg          = sg;
                                n_hvx        = nh;
                                cc           = c;
                                wk           = w_k;
                                n_stage      = ns;
                                sr           = row;
                                stage        = input_stage;
                                spad_per_hvx = spad;
                            }
                        }
                    }
                }
            }
        }
    }
    if (ct == 0) {
        return false;
    }

    const size_t w_size   = (size_t) rt_block * n_kt * tile;
    const size_t act_size = (size_t) ct * n_kt * tile;
    const size_t out_size = (size_t) rt_block * ct * tile;
    struct htp_conv2d_vtcm_layout L;
    htp_conv2d_vtcm_layout_build(&L, rt_block, w_size, act_size, out_size, spad_per_hvx, n_hvx);
    const size_t total = L.total_bytes;

    kp->kernel_type        = (uint8_t) HTP_CONV2D_KERNEL_HMX_TILED;
    kp->flags              = (cwhn ? HTP_CONV2D_FLAG_CWHN : 0) |
                             (kmajor ? HTP_CONV2D_FLAG_W_KMAJOR : 0) |
                             (stage_pc ? HTP_CONV2D_FLAG_STAGE_PC : 0);
    kp->n_hvx              = (uint8_t) n_hvx;
    kp->n_row_tiles        = n_rt;
    kp->ct_chunk           = ct;
    kp->rt_block           = rt_block;
    kp->stage_size         = stage;
    kp->spad_per_hvx       = spad_per_hvx;
    kp->vtcm_size          = total;
    kp->tiled.w_kstride    = ks;
    kp->tiled.k_size       = K;
    kp->tiled.k_group      = kg;
    kp->tiled.k_group_pad  = kg_p;
    kp->tiled.n_groups     = n_grp;
    kp->tiled.n_k_tiles    = n_kt;
    kp->tiled.n_ow_tiles   = n_owt;
    kp->tiled.seg_tiles    = (uint16_t) seg;
    kp->tiled.stage_row    = sr;
    kp->tiled.n_stage      = (uint16_t) n_stage;
    kp->tiled.cin_chunk    = cc;
    kp->tiled.n_cin_chunks = (Cin + cc - 1) / cc;
    kp->tiled.kd           = KD;
    kp->tiled.wk_chunk     = wk;
    kp->tiled.div_ow_tiles = init_fastdiv_values(n_owt);
    kp->tiled.div_oh       = init_fastdiv_values(g.OH);
    kp->tiled.div_khr      = init_fastdiv_values(src0->ne[1]);
    kp->tiled.div_ohr      = init_fastdiv_values(dst->ne[1]);
    kp->tiled.div_d1       = init_fastdiv_values(ggml_get_op_params_i32(dst, g.is3d ? 7 : 5));
    return true;
}

static bool htp_kparams_solve_conv2d_unchecked(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t total_rows = (uint32_t) ggml_nrows(dst);
    kparams->total_rows = total_rows;
    kparams->n_hvx      = total_rows == 0 ? 1 : (std::min)((uint32_t) htp_session_n_hvx(sess), total_rows);

    if (htp_kparams_conv2d_win(sess, dst, kparams)) {
        return true;
    }

    return htp_kparams_conv2d_tiled(sess, dst, kparams);
}

static bool htp_kparams_solve_conv2d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        (src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_F32) ||
        (dst->type  != GGML_TYPE_F16 && dst->type  != GGML_TYPE_F32)) {
        return false;
    }

    if (src0->ne[2] != src1->ne[2]) {
        return false;
    }

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t p0 = ggml_get_op_params_i32(op, 2);
    const int32_t p1 = ggml_get_op_params_i32(op, 3);
    const int32_t d0 = ggml_get_op_params_i32(op, 4);
    const int32_t d1 = ggml_get_op_params_i32(op, 5);

    if (s0 <= 0 || s1 <= 0 || d0 <= 0 || d1 <= 0) {
        return false;
    }

    const int64_t ow = (src1->ne[0] + 2 * p0 - d0 * (src0->ne[0] - 1) - 1) / s0 + 1;
    const int64_t oh = (src1->ne[1] + 2 * p1 - d1 * (src0->ne[1] - 1) - 1) / s1 + 1;
    if (ow != dst->ne[0] || oh != dst->ne[1] || src0->ne[3] != dst->ne[2] || src1->ne[3] != dst->ne[3]) {
        return false;
    }

    return htp_kparams_solve_conv2d_unchecked(sess, op, kparams);
}

static bool htp_kparams_solve_conv2d_dw(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_dw_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    // 5x5 s=1 p=2 d=1 depthwise: DMA/HVX kernel (supports f16/f32 weights, inputs, and outputs).
    if ((src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32) &&
        (src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32) &&
        (dst->type  == GGML_TYPE_F16 || dst->type  == GGML_TYPE_F32) &&
        src0->ne[0] == 5 && src0->ne[1] == 5 && src0->ne[2] == 1 && src0->ne[3] == src1->ne[2] &&
        ggml_are_same_shape(dst, src1) &&
        ggml_get_op_params_i32(op, 0) == 1 && ggml_get_op_params_i32(op, 1) == 1 &&
        ggml_get_op_params_i32(op, 2) == 2 && ggml_get_op_params_i32(op, 3) == 2 &&
        ggml_get_op_params_i32(op, 4) == 1 && ggml_get_op_params_i32(op, 5) == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        const uint32_t n_threads = htp_session_n_hvx(sess);
        const size_t   vtcm_sz   = htp_session_vtcm_size(sess);
        const size_t   src_es    = ggml_type_size(src1->type);
        const size_t   dst_es    = ggml_type_size(dst->type);
        const uint64_t planes    = (uint64_t) dst->ne[2] * dst->ne[3];
        if (planes <= UINT32_MAX && src1->ne[0] <= UINT32_MAX - 4 && src1->ne[1] <= UINT32_MAX - 4 &&
            (uint64_t) (src1->ne[0] + 4) * src_es <= vtcm_sz &&
            (uint64_t) (src1->ne[1] + 4) * (uint64_t) (src1->ne[0] + 4) * src_es <= vtcm_sz) {
            uint32_t nth = (uint32_t) (std::min)(planes, (uint64_t) (std::min)(n_threads, 255u));
            for (; nth > 0; --nth) {
                struct htp_conv2d_dw5_vtcm_layout layout;
                htp_conv2d_dw5_vtcm_layout_build(&layout, (uint32_t) src1->ne[0], (uint32_t) src1->ne[1],
                                                 src_es, dst_es, nth);
                if (layout.total_bytes <= UINT32_MAX && layout.total_bytes <= vtcm_sz) {
                    kparams->kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_5X5_DMA;
                    kparams->flags       = (src0->type == GGML_TYPE_F16 ? HTP_CONV2D_DW_FLAG_F16 : 0);
                    kparams->n_hvx       = (uint8_t) nth;
                    kparams->total_tasks = (uint32_t) planes;
                    kparams->vtcm_size   = (uint32_t) layout.total_bytes;
                    kparams->w           = (uint32_t) src1->ne[0];
                    kparams->h           = (uint32_t) src1->ne[1];
                    return true;
                }
            }
        }
    }

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        (src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_F32) ||
        (dst->type  != GGML_TYPE_F16 && dst->type  != GGML_TYPE_F32)) {
        return false;
    }

    if (src0->ne[2] != 1 || src0->ne[3] != src1->ne[2]) {
        return false;
    }

    if (src0->ne[0] * src0->ne[1] > 64) {
        return false;
    }

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t p0 = ggml_get_op_params_i32(op, 2);
    const int32_t p1 = ggml_get_op_params_i32(op, 3);
    const int32_t d0 = ggml_get_op_params_i32(op, 4);
    const int32_t d1 = ggml_get_op_params_i32(op, 5);

    if (s0 <= 0 || s1 <= 0 || d0 <= 0 || d1 <= 0) {
        return false;
    }

    const int64_t ow = (src1->ne[0] + 2 * p0 - d0 * (src0->ne[0] - 1) - 1) / s0 + 1;
    const int64_t oh = (src1->ne[1] + 2 * p1 - d1 * (src0->ne[1] - 1) - 1) / s1 + 1;
    if (ow != dst->ne[0] || oh != dst->ne[1] || dst->ne[2] != src1->ne[2] || dst->ne[3] != src1->ne[3]) {
        return false;
    }

    const bool cwhn = ggml_is_contiguous_channels(src1);
    if (!cwhn && !ggml_is_contiguous(src1)) {
        return false;
    }

    if (!cwhn && (d0 != 1 || (s0 != 1 && s0 != 2))) {
        return false;
    }

    const uint32_t c  = (uint32_t) src1->ne[2];
    const uint32_t n  = (uint32_t) src1->ne[3];
    const uint32_t w  = (uint32_t) src1->ne[0];
    const uint32_t h  = (uint32_t) src1->ne[1];
    const uint32_t kw = (uint32_t) src0->ne[0];
    const uint32_t kh = (uint32_t) src0->ne[1];
    const uint32_t ow_u = (uint32_t) ow;
    const uint32_t oh_u = (uint32_t) oh;

    const uint32_t row_src_bytes = (cwhn ? w * c : w) * (uint32_t) ggml_type_size(src1->type);
    const uint32_t row_dst_bytes = (cwhn ? ow_u * c : ow_u) * (uint32_t) ggml_type_size(dst->type);

    uint8_t kernel_type = HTP_CONV2D_DW_KERNEL_UNSUPPORTED;
    if (cwhn) {
        kernel_type = HTP_CONV2D_DW_KERNEL_CWHN;
    } else if ((w & 31) == 0 && kw == 3 && kh == 3 && p0 == 1 && p1 == 1 && d0 == 1 && d1 == 1 && s0 == 1 && s1 == 1) {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S1_K3X3;
    } else if ((w & 31) == 0 && kw == 3 && kh == 3 && p0 == 1 && p1 == 1 && d0 == 1 && d1 == 1 && s0 == 2 && s1 == 2) {
        if (w == 32 && ow_u == 16) {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3_W32;
        } else if (w == 64 && ow_u == 32) {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3_W64;
        } else {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3;
        }
    } else if (s0 == 1) {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S1;
    } else {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2;
    }

    const bool     fast_k3x3      = kernel_type >= HTP_CONV2D_DW_KERNEL_WHCN_S1_K3X3;
    const uint32_t pad_top_stride = fast_k3x3 ? w : 0;

    const size_t vtcm_budget = htp_session_vtcm_size(sess);

    const uint32_t w_size = (uint32_t) ggml_nbytes(src0);

    uint32_t max_hvx_sess = (uint32_t) htp_session_n_hvx(sess);
    uint32_t oh_chunk = oh_u;

    uint32_t n_hvx = max_hvx_sess;
    struct htp_conv2d_dw_vtcm_layout layout;

    while (true) {
        htp_conv2d_dw_vtcm_layout_build(&layout, w, h, c, kh, ow_u, oh_chunk, s1, d1, cwhn, fast_k3x3, w_size, n_hvx);

        if (layout.total_bytes <= vtcm_budget && layout.total_bytes > 0) {
            break;
        }

        if (oh_chunk > 1) {
            oh_chunk = (oh_chunk + 1) / 2;
        } else if (n_hvx > 1) {
            n_hvx--;
        } else {
            return false;
        }
    }

    const uint32_t n_chunks = (oh_u + oh_chunk - 1) / oh_chunk;
    const uint32_t total_tasks = cwhn ? (n * n_chunks) : (c * n * n_chunks);
    n_hvx = (std::min)(n_hvx, total_tasks);
    if (n_hvx == 0) {
        n_hvx = 1;
    }

    htp_conv2d_dw_vtcm_layout_build(&layout, w, h, c, kh, ow_u, oh_chunk, s1, d1, cwhn, fast_k3x3, w_size, n_hvx);

    kparams->kernel_type    = kernel_type;
    kparams->flags          = (cwhn ? HTP_CONV2D_DW_FLAG_CWHN : 0) | (src0->type == GGML_TYPE_F16 ? HTP_CONV2D_DW_FLAG_F16 : 0);
    kparams->n_hvx          = (uint8_t) n_hvx;
    kparams->total_tasks    = total_tasks;
    kparams->vtcm_size      = (uint32_t) layout.total_bytes;
    kparams->w              = w;
    kparams->h              = h;
    kparams->c              = c;
    kparams->kw             = kw;
    kparams->kh             = kh;
    kparams->ow             = ow_u;
    kparams->oh             = oh_u;
    kparams->s0             = s0;
    kparams->s1             = s1;
    kparams->p0             = p0;
    kparams->p1             = p1;
    kparams->d0             = d0;
    kparams->d1             = d1;
    kparams->oh_chunk       = oh_chunk;
    kparams->n_chunks       = n_chunks;
    kparams->row_src_bytes  = row_src_bytes;
    kparams->row_dst_bytes  = row_dst_bytes;
    kparams->pad_top_stride = pad_top_stride;
    kparams->div_c          = init_fastdiv_values(c);
    kparams->div_n_chunks   = init_fastdiv_values(n_chunks > 0 ? n_chunks : 1);

    return true;
}

static bool htp_kparams_solve_conv3d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        (src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_F32) ||
        (dst->type  != GGML_TYPE_F16 && dst->type  != GGML_TYPE_F32)) {
        return false;
    }

    const int32_t IC = ggml_get_op_params_i32(op, 9);
    const int32_t N  = ggml_get_op_params_i32(op, 10);
    const int32_t OC = ggml_get_op_params_i32(op, 11);
    if (IC <= 0 || N <= 0 || OC <= 0 || src0->ne[3] != (int64_t) IC * OC || src1->ne[3] != (int64_t) IC * N ||
        dst->ne[3] != (int64_t) OC * N) {
        return false;
    }

    for (int i = 0; i < 3; i++) {
        const int32_t s = ggml_get_op_params_i32(op, i);
        const int32_t p = ggml_get_op_params_i32(op, 3 + i);
        const int32_t d = ggml_get_op_params_i32(op, 6 + i);
        if (s <= 0 || d <= 0 || p < 0 || src0->ne[i] <= 0) {
            return false;
        }
        const int64_t o = (src1->ne[i] + 2 * p - d * (src0->ne[i] - 1) - 1) / s + 1;
        if (o != dst->ne[i]) {
            return false;
        }
    }

    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous_rows(src1) || dst->nb[2] != dst->ne[1] * dst->nb[1]) {
        return false;
    }

    const int64_t total_rows = ggml_nrows(dst);
    if (total_rows > UINT32_MAX) {
        return false;
    }
    kparams->total_rows = (uint32_t) total_rows;
    kparams->n_hvx      = total_rows == 0 ? 1 : (std::min)((uint32_t) htp_session_n_hvx(sess), (uint32_t) total_rows);

    return htp_kparams_conv2d_tiled(sess, op, kparams);
}

static bool htp_kparams_solve_dsv4_hc_pre_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * x,
    const struct ggml_tensor * weights,
    const struct ggml_tensor * dst,
    struct htp_dsv4_hc_pre_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const auto is_valid_type = [](const ggml_tensor * t) {
        return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && t->nb[0] == ggml_type_size(t->type);
    };
    if (!is_valid_type(x) || !is_valid_type(weights) || !is_valid_type(dst)) {
        return false;
    }
    if (x->ne[1] != 4 || x->ne[3] != 1) {
        return false;
    }
    if (x->ne[0] % HTP_DSV4_HC_CHUNK_ELEMS != 0) {
        return false;
    }
    if (dst->ne[0] != x->ne[0] || dst->ne[1] != x->ne[2] || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (ggml_is_permuted(x) || ggml_is_permuted(weights) || ggml_is_permuted(dst)) {
        return false;
    }

    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;
    if (gated) {
        if (weights->ne[0] != x->ne[0] || weights->ne[1] != x->ne[1] || weights->ne[2] != x->ne[2] || weights->ne[3] != 1) {
            return false;
        }
    } else {
        if (weights->ne[0] != x->ne[1] || weights->ne[1] != x->ne[2] || weights->ne[2] != 1 || weights->ne[3] != 1) {
            return false;
        }
    }

    const uint32_t n_tokens = (uint32_t) x->ne[2];
    kparams->kernel_type    = gated ? HTP_DSV4_HC_PRE_KERNEL_GATED : HTP_DSV4_HC_PRE_KERNEL_PLAIN;

    kparams->n_chunks   = ((uint32_t) x->ne[0] + HTP_DSV4_HC_CHUNK_ELEMS - 1) / HTP_DSV4_HC_CHUNK_ELEMS;
    kparams->total_jobs = n_tokens * kparams->n_chunks;
    if (kparams->total_jobs == 0) {
        return true;
    }
    kparams->n_hvx        = (std::min)(htp_session_n_hvx(sess), kparams->total_jobs);
    kparams->jobs_per_hvx = (kparams->total_jobs + kparams->n_hvx - 1) / kparams->n_hvx;

    const uint32_t x_es   = (uint32_t) ggml_type_size(x->type);
    const uint32_t w_es   = (uint32_t) ggml_type_size(weights->type);
    const uint32_t dst_es = (uint32_t) ggml_type_size(dst->type);
    const uint32_t max_es = gated ? std::max({ x_es, w_es, dst_es }) : std::max(x_es, dst_es);

    const size_t vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t n_rows    = gated ? HTP_DSV4_HC_PRE_GATED_ROWS : HTP_DSV4_HC_PRE_PLAIN_ROWS;
    uint32_t block_chunks    = (std::min)((uint32_t) HTP_DSV4_HC_MAX_CHUNKS, kparams->n_chunks);
    while (block_chunks > 16) {
        const uint32_t stride = std::max<uint32_t>(128, GGML_PAD(block_chunks * HTP_DSV4_HC_CHUNK_ELEMS * max_es, 128));
        const uint32_t buf_sz = n_rows * stride;
        if (2 * buf_sz * kparams->n_hvx <= vtcm_budget) {
            break;
        }
        block_chunks /= 2;
    }

    kparams->dma_block_chunks = block_chunks;
    kparams->dma_row_stride   = std::max<uint32_t>(128, GGML_PAD(block_chunks * HTP_DSV4_HC_CHUNK_ELEMS * max_es, 128));
    kparams->dma_buffer_size  = n_rows * kparams->dma_row_stride;
    kparams->vtcm_size        = 2 * kparams->dma_buffer_size * kparams->n_hvx;
    if (kparams->vtcm_size > vtcm_budget) {
        return false;
    }

    kparams->div_n_chunks  = init_fastdiv_values(kparams->n_chunks);
    kparams->div_n_hvx     = init_fastdiv_values(kparams->n_hvx);

    return true;
}

static inline bool htp_kparams_solve_dsv4_hc_pre(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_dsv4_hc_pre_kernel_params * kparams
) {
    if (htp_dsv4_hc_pre_can_collapse(op->src[0], op->src[1], op)) {
        struct ggml_tensor x_c, w_c, d_c;
        htp_dsv4_hc_pre_collapse_tensors(op->src[0], op->src[1], op, &x_c, &w_c, &d_c);
        return htp_kparams_solve_dsv4_hc_pre_impl(sess, &x_c, &w_c, &d_c, kparams);
    }
    return htp_kparams_solve_dsv4_hc_pre_impl(sess, op->src[0], op->src[1], op, kparams);
}

static bool htp_kparams_solve_dsv4_hc_post_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * x,
    const struct ggml_tensor * residual,
    const struct ggml_tensor * post,
    const struct ggml_tensor * comb,
    const struct ggml_tensor * dst,
    struct htp_dsv4_hc_post_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const auto is_valid_type = [](const ggml_tensor * t) {
        return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && t->nb[0] == ggml_type_size(t->type);
    };
    if (!is_valid_type(x) || !is_valid_type(residual) || !is_valid_type(post) || !is_valid_type(dst)) {
        return false;
    }
    if (comb && !is_valid_type(comb)) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (x->ne[0] % HTP_DSV4_HC_CHUNK_ELEMS != 0) {
        return false;
    }
    if (residual->ne[0] != x->ne[0] || residual->ne[1] != 4 || residual->ne[2] != x->ne[1] || residual->ne[3] != 1) {
        return false;
    }
    if (post->ne[0] != 4 || post->ne[1] != x->ne[1] || post->ne[2] != 1 || post->ne[3] != 1) {
        return false;
    }
    if (comb && (comb->ne[0] != 4 || comb->ne[1] != 4 || comb->ne[2] != x->ne[1] || comb->ne[3] != 1)) {
        return false;
    }
    if (dst->ne[0] != x->ne[0] || dst->ne[1] != 4 || dst->ne[2] != x->ne[1] || dst->ne[3] != 1) {
        return false;
    }
    if (ggml_is_permuted(x) || ggml_is_permuted(residual) || ggml_is_permuted(post) || ggml_is_permuted(dst) || (comb && ggml_is_permuted(comb))) {
        return false;
    }

    const uint32_t n_tokens = (uint32_t) x->ne[1];

    kparams->has_comb    = comb != nullptr;
    kparams->kernel_type = kparams->has_comb ? HTP_DSV4_HC_POST_KERNEL_COMB : HTP_DSV4_HC_POST_KERNEL_IDENTITY;
    kparams->n_chunks    = ((uint32_t) x->ne[0] + HTP_DSV4_HC_CHUNK_ELEMS - 1) / HTP_DSV4_HC_CHUNK_ELEMS;
    kparams->total_jobs  = n_tokens * kparams->n_chunks;
    if (kparams->total_jobs == 0) {
        return true;
    }
    kparams->n_hvx        = (std::min)(htp_session_n_hvx(sess), kparams->total_jobs);
    kparams->jobs_per_hvx = (kparams->total_jobs + kparams->n_hvx - 1) / kparams->n_hvx;

    const uint32_t x_es   = (uint32_t) ggml_type_size(x->type);
    const uint32_t r_es   = (uint32_t) ggml_type_size(residual->type);
    const uint32_t dst_es = (uint32_t) ggml_type_size(dst->type);
    const uint32_t max_es = std::max({ x_es, r_es, dst_es });

    const size_t vtcm_budget = htp_session_vtcm_size(sess);
    uint32_t block_chunks    = (std::min)((uint32_t) HTP_DSV4_HC_MAX_CHUNKS, kparams->n_chunks);
    while (block_chunks > 16) {
        const uint32_t stride = std::max<uint32_t>(256, GGML_PAD(block_chunks * HTP_DSV4_HC_CHUNK_ELEMS * max_es, 128));
        const uint32_t buf_sz = HTP_DSV4_HC_POST_ROWS * stride;
        if (2 * buf_sz * kparams->n_hvx <= vtcm_budget) {
            break;
        }
        block_chunks /= 2;
    }

    kparams->dma_block_chunks = block_chunks;
    kparams->dma_row_stride   = std::max<uint32_t>(256, GGML_PAD(block_chunks * HTP_DSV4_HC_CHUNK_ELEMS * max_es, 128));
    kparams->dma_buffer_size  = HTP_DSV4_HC_POST_ROWS * kparams->dma_row_stride;
    kparams->vtcm_size        = 2 * kparams->dma_buffer_size * kparams->n_hvx;
    if (kparams->vtcm_size > vtcm_budget) {
        return false;
    }

    kparams->div_n_chunks  = init_fastdiv_values(kparams->n_chunks);
    kparams->div_n_hvx     = init_fastdiv_values(kparams->n_hvx);

    return true;
}

static inline bool htp_kparams_solve_dsv4_hc_post(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_dsv4_hc_post_kernel_params * kparams
) {
    if (htp_dsv4_hc_post_can_collapse(op->src[0], op->src[1], op->src[2], op->src[3], op)) {
        struct ggml_tensor x_c, r_c, p_c, c_c, d_c;
        htp_dsv4_hc_post_collapse_tensors(op->src[0], op->src[1], op->src[2], op->src[3], op, &x_c, &r_c, &p_c, op->src[3] ? &c_c : nullptr, &d_c);
        return htp_kparams_solve_dsv4_hc_post_impl(sess, &x_c, &r_c, &p_c, op->src[3] ? &c_c : nullptr, &d_c, kparams);
    }
    return htp_kparams_solve_dsv4_hc_post_impl(sess, op->src[0], op->src[1], op->src[2], op->src[3], op, kparams);
}

static bool htp_kparams_solve_dsv4_hc_comb_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * mixes,
    const struct ggml_tensor * scale,
    const struct ggml_tensor * base,
    const struct ggml_tensor * dst,
    struct htp_dsv4_hc_comb_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const auto is_f32_or_f16 = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16;
    };
    if (!is_f32_or_f16(mixes) || !is_f32_or_f16(scale) || !is_f32_or_f16(base) || !is_f32_or_f16(dst)) {
        return false;
    }
    if (mixes->ne[0] != 24 || mixes->ne[1] < 0 || mixes->ne[1] > (int64_t) (UINT32_MAX - HTP_DSV4_HC_COMB_LANES) ||
        mixes->ne[2] != 1 || mixes->ne[3] != 1) {
        return false;
    }
    if (scale->ne[0] < 3 || ggml_nrows(scale) != 1) {
        return false;
    }
    if (base->ne[0] != 24 || ggml_nrows(base) != 1 || !ggml_is_contiguous(base)) {
        return false;
    }
    if (dst->ne[0] != 4 || dst->ne[1] != 4 || dst->ne[2] != mixes->ne[1] || dst->ne[3] != 1) {
        return false;
    }
    const size_t mix_es = ggml_type_size(mixes->type);
    const size_t dst_es = ggml_type_size(dst->type);
    if (!ggml_is_contiguous_to_2(dst)) {
        return false;
    }
    if (mixes->ne[1] > 1 && dst->nb[2] < 16 * dst_es) {
        return false;
    }

    if (ggml_get_op_params_i32(dst, 1) <= 0) {
        return false;
    }

    const uint32_t n_tokens = (uint32_t) mixes->ne[1];
    if (n_tokens == 0) {
        return true;
    }

    if (ggml_is_contiguous_rows(mixes)) {
        kparams->in_layout = HTP_DSV4_HC_COMB_IN_ROWS;
    } else if (mixes->nb[1] == mix_es) {
        kparams->in_layout = HTP_DSV4_HC_COMB_IN_LANES;
    } else {
        kparams->in_layout = HTP_DSV4_HC_COMB_IN_GATHER;
    }

    const uint32_t n_blocks = (n_tokens + HTP_DSV4_HC_COMB_LANES - 1) / HTP_DSV4_HC_COMB_LANES;
    const uint32_t vtcm_hvx = (uint32_t) (htp_session_vtcm_size(sess) / HTP_DSV4_HC_COMB_VTCM_PER_HVX);
    const uint32_t n_hvx    = (std::min)((std::min)(htp_session_n_hvx(sess), n_blocks), vtcm_hvx);
    if (n_hvx == 0) {
        return false;
    }

    kparams->n_hvx          = n_hvx;
    kparams->n_blocks       = n_blocks;
    kparams->blocks_per_hvx = (n_blocks + n_hvx - 1) / n_hvx;
    kparams->vtcm_size      = HTP_DSV4_HC_COMB_VTCM_PER_HVX * n_hvx;
    kparams->div_n_hvx      = init_fastdiv_values(n_hvx);

    return true;
}

static inline bool htp_kparams_solve_dsv4_hc_comb(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_dsv4_hc_comb_kernel_params * kparams
) {
    return htp_kparams_solve_dsv4_hc_comb_impl(sess, op->src[0], op->src[1], op->src[2], op, kparams);
}

static bool htp_kparams_solve_lightning_indexer_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * op,
    struct htp_lid_kernel_params * kparams
) {
    if (opt_li_select < 1) {
        return false;
    }

    if ((q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) ||
        (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_Q4_0) ||
        (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) ||
        m->type != GGML_TYPE_F16 ||
        op->type != GGML_TYPE_F32) {
        return false;
    }

    if (q->ne[0] % 32 != 0 ||
        !ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) ||
        !ggml_is_contiguous_rows(w) || !ggml_is_contiguous_rows(m) ||
        !ggml_is_contiguous_rows(op)) {
        return false;
    }

    const uint32_t n_kv_blocks = (k->ne[2] + HTP_LID_KV_BLOCK - 1) / HTP_LID_KV_BLOCK;
    if (n_kv_blocks == 0 || q->ne[2] == 0) {
        return false;
    }

    const uint32_t D          = q->ne[0];
    const uint32_t n_head     = q->ne[1];
    const uint32_t n_tokens   = q->ne[2];
    const size_t   k_row_size = ggml_row_size(k->type, D);

    kparams->k_row_size = (uint32_t) k_row_size;
    kparams->div_n_head = init_fastdiv_values(n_head);
    kparams->div_m_ne3  = init_fastdiv_values((uint32_t) m->ne[3]);

    if (opt_li_select >= 2 && htp_session_n_hmx(sess) > 0 && D % HMX_FP16_TILE_N_COLS == 0) {
        const uint32_t n_hvx     = htp_session_n_hvx(sess);
        const uint32_t n_stream  = q->ne[3];
        const uint32_t n_dot     = D / HMX_FP16_TILE_N_COLS;

        auto vtcm_usage = [&](uint32_t n_tok, uint32_t kv_block, uint32_t n_qsets) {
            return htp_lid_hmx_compute_vtcm_usage(D, n_head, n_tok, kv_block, n_qsets, n_hvx, k_row_size);
        };

        uint32_t n_tok = (std::min)(n_tokens, (uint32_t) HTP_LID_HMX_TOKENS_MAX);
        while (n_tok > 32 && vtcm_usage(n_tok, 64, 1) > htp_session_vtcm_size(sess)) {
            n_tok /= 2;
        }

        uint32_t n_qsets = n_tok == n_tokens ? (std::min)(n_stream, (uint32_t) HTP_LID_HMX_MAX_QSETS) : 1;
        while (n_qsets > 1 && vtcm_usage(n_tok, 64, n_qsets) > htp_session_vtcm_size(sess)) {
            n_qsets /= 2;
        }

        uint32_t n_qbuf = 1;
        if (n_qsets == 1 && n_head >= 16 && n_stream * ((n_tokens + n_tok - 1) / n_tok) > 1) {
            uint32_t nt2 = n_tok;
            while (nt2 > 32 && vtcm_usage(nt2, 64, 2) > htp_session_vtcm_size(sess)) {
                nt2 /= 2;
            }
            const size_t q_bytes = (size_t) nt2 * n_head * ggml_row_size(q->type, D);
            const size_t k_bytes = (size_t) k->ne[2] * ggml_row_size(k->type, D);
            if (vtcm_usage(nt2, 64, 2) <= htp_session_vtcm_size(sess) && q_bytes >= k_bytes) {
                n_tok  = nt2;
                n_qbuf = 2;
            }
        }

        const uint32_t n_ch   = (n_tok * n_head + 31) / 32;
        const uint32_t kv_seg = hex_round_up(k->ne[2], 64);
        const uint32_t n_rows = n_qsets * kv_seg;
        const uint32_t bc_max = n_rows <= 512 ? n_rows : (std::max)(256u, n_rows / 4);
        uint32_t kv_block = 64;
        while (kv_block < HTP_LID_HMX_KV_BLOCK_MAX && kv_block < bc_max && (kv_block / 32) * n_ch * (n_dot + 1) < 256 &&
               vtcm_usage(n_tok, kv_block * 2, n_qsets * n_qbuf) <= htp_session_vtcm_size(sess)) {
            kv_block *= 2;
        }

        const size_t vtcm_size = vtcm_usage(n_tok, kv_block, n_qsets * n_qbuf);
        if (vtcm_size <= htp_session_vtcm_size(sess)) {
            const uint32_t n_tt = (n_tokens + n_tok - 1) / n_tok;
            kparams->kernel_type       = HTP_LID_KERNEL_HMX;
            kparams->n_hvx             = n_hvx;
            kparams->n_tokens_tile     = n_tok;
            kparams->n_kv_blocks       = (n_rows + kv_block - 1) / kv_block;
            kparams->blocks_per_hvx    = 0;
            kparams->kv_block          = kv_block;
            kparams->n_qsets           = n_qsets;
            kparams->n_qbuf            = n_qbuf;
            kparams->kv_seg            = kv_seg;
            kparams->n_tt              = n_tt;
            kparams->vtcm_size         = (uint32_t) vtcm_size;
            kparams->div_kv_seg        = init_fastdiv_values(kv_seg);
            kparams->div_n_tt          = init_fastdiv_values(n_tt);
            kparams->div_n_ch          = init_fastdiv_values(n_ch);
            return true;
        }
    }

    const uint32_t n_hvx = (std::min)(htp_session_n_hvx(sess), n_kv_blocks);
    uint32_t n_tok = (std::min)((uint32_t) q->ne[2], (uint32_t) HTP_LID_TOKENS_MAX);
    while (n_tok > 1 && htp_lid_compute_vtcm_usage(D, n_head, n_tok, n_hvx, k_row_size) > htp_session_vtcm_size(sess)) {
        n_tok /= 2;
    }

    const size_t vtcm_size = htp_lid_compute_vtcm_usage(D, n_head, n_tok, n_hvx, k_row_size);
    if (vtcm_size > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->kernel_type       = HTP_LID_KERNEL_HVX;
    kparams->n_hvx             = n_hvx;
    kparams->n_tokens_tile     = n_tok;
    kparams->n_kv_blocks       = n_kv_blocks;
    kparams->blocks_per_hvx    = (n_kv_blocks + n_hvx - 1) / n_hvx;
    kparams->kv_block          = HTP_LID_KV_BLOCK;
    kparams->n_qsets           = 1;
    kparams->n_qbuf            = 1;
    kparams->kv_seg            = 0;
    kparams->n_tt              = 0;
    kparams->vtcm_size         = (uint32_t) vtcm_size;

    return true;
}

static bool htp_kparams_solve_lightning_indexer(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_lid_kernel_params * kparams
) {
    if (htp_lightning_indexer_can_collapse(op->src[0], op->src[1], op->src[2], op->src[3], op)) {
        struct ggml_tensor q_c, k_c, w_c, m_c, d_c;
        htp_lightning_indexer_collapse_tensors(op->src[0], op->src[1], op->src[2], op->src[3], op,
                                               &q_c, &k_c, &w_c, &m_c, &d_c);
        return htp_kparams_solve_lightning_indexer_impl(sess, &q_c, &k_c, &w_c, &m_c, &d_c, kparams);
    }
    return htp_kparams_solve_lightning_indexer_impl(sess, op->src[0], op->src[1], op->src[2], op->src[3], op, kparams);
}
template <auto SolveFn>
static inline bool htp_kparams_invoke(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    void * kparams
) {
    using KParams = decltype(htp_kparams_type(SolveFn));
    KParams tmp;
    return SolveFn(sess, op, kparams ? (KParams *) kparams : &tmp);
}

static bool htp_kparams_solve_unary_node(
    const struct ggml_hexagon_session * sess,
    htp_opnode & tmp
) {
    auto * kp = tmp.kparams<htp_unary_kernel_params>();
    const bool     has_scale_bias = (kp->flags & HTP_UNARY_FLAG_SCALE_BIAS) != 0;
    const float    in_scale       = kp->in_scale;
    const float    in_bias        = kp->in_bias;
    const float    out_scale      = kp->out_scale;
    const float    out_bias       = kp->out_bias;
    const uint32_t glu_op         = kp->glu_op;
    const ggml_tensor * src0 = tmp.inputs.empty() ? nullptr : tmp.inputs[0];
    const ggml_tensor * src1 = tmp.inputs.size() > 1 ? tmp.inputs[1] : nullptr;
    const ggml_tensor * src2 = tmp.inputs.size() > 2 ? tmp.inputs[2] : nullptr;
    const bool ok = htp_kparams_solve_unary_impl(sess, tmp.opcode, src0, src1, src2, tmp.dst(), kp);
    if (has_scale_bias) {
        kp->flags    |= HTP_UNARY_FLAG_SCALE_BIAS;
        kp->in_scale  = in_scale;
        kp->in_bias   = in_bias;
        kp->out_scale = out_scale;
        kp->out_bias  = out_bias;
    }
    if (tmp.opcode == HTP_OP_RMS_NORM_MUL_GLU) {
        kp->glu_op = glu_op;
    }
    return ok;
}

static bool htp_kparams_solve_mm_node(
    const struct ggml_hexagon_session * sess,
    htp_opnode & tmp
) {
    const ggml_tensor * src0 = tmp.inputs.empty() ? nullptr : tmp.inputs[0];
    const ggml_tensor * src1 = tmp.inputs.size() > 1 ? tmp.inputs[1] : nullptr;
    const ggml_tensor * dst  = tmp.dst();

    if (tmp.opcode == HTP_OP_MUL_MAT || tmp.opcode == HTP_OP_MUL_MAT_ID) {
        if (!htp_matmul_check_types(src0, src1, dst)) {
            return false;
        }
        auto * kp = tmp.kparams<htp_mm_kernel_params>();
        const bool     had_fused_scale = (kp->scale_mask != 0);
        const uint8_t  norm_w_idx      = kp->norm_w_idx;
        const uint8_t  norm_glu_op     = kp->norm_glu_op;
        const float    norm_eps        = kp->norm_eps;
        const uint32_t norm_len        = norm_w_idx ? (uint32_t) tmp.inputs[norm_w_idx]->ne[0] : 0;
        const size_t   gate_elem_size  = norm_glu_op ? ggml_type_size(tmp.inputs[norm_w_idx + 1]->type) : 0;
        const bool     try_fuse_scale  = (kp->kernel_type == HTP_MM_KERNEL_UNSUPPORTED) || had_fused_scale;
        const ggml_tensor * scale      = try_fuse_scale ? ggml_get_src_scale(tmp.node, 0) : nullptr;
        if (scale && htp_mm_can_fuse_scale(src0, scale)) {
            const enum htp_mm_scale_mode mode = htp_get_mm_scale_mode(tmp.node);
            if (htp_kparams_solve_matmul_impl(sess, src0, src1, nullptr, dst, kp, mode, 0, 0, norm_len, gate_elem_size)) {
                kp->norm_w_idx  = norm_w_idx;
                kp->norm_glu_op = norm_glu_op;
                kp->norm_eps    = norm_eps;
                return true;
            }
        }
        if (had_fused_scale) {
            return false;
        }
        if (!htp_kparams_solve_matmul_impl(sess, src0, src1, nullptr, dst, kp, HTP_MM_SCALE_NONE, 0, 0, norm_len, gate_elem_size)) {
            return false;
        }
        kp->norm_w_idx  = norm_w_idx;
        kp->norm_glu_op = norm_glu_op;
        kp->norm_eps    = norm_eps;
        return true;
    }

    if (tmp.opcode == HTP_OP_MUL_MAT_ADD) {
        auto * kp = tmp.kparams<htp_mm_kernel_params>();
        const uint8_t  norm_w_idx   = kp->norm_w_idx;
        const uint8_t  norm_glu_op  = kp->norm_glu_op;
        const float    norm_eps     = kp->norm_eps;
        const bool     has_norm     = (norm_w_idx != 0);
        const bool     has_norm_glu = (norm_glu_op != 0);
        const size_t   norm_extra   = has_norm ? (has_norm_glu ? 2 : 1) : 0;
        if (tmp.inputs.size() != 3 + norm_extra && tmp.inputs.size() != 4 + norm_extra) {
            return false;
        }
        const uint32_t norm_len = has_norm ? (uint32_t) tmp.inputs[norm_w_idx]->ne[0] : 0;
        const size_t   gate_elem_size = has_norm_glu ? ggml_type_size(tmp.inputs[norm_w_idx + 1]->type) : 0;
        const ggml_tensor * bias = tmp.inputs[2];
        if ((bias->type != GGML_TYPE_F32 && bias->type != GGML_TYPE_F16) ||
            bias->nb[0] != ggml_type_size(bias->type) ||
            !htp_matmul_check_types(src0, src1, dst)) {
            return false;
        }
        const bool has_scale = (kp->scale_mask != 0) || (!has_norm && tmp.inputs.size() == 4 && tmp.inputs[3] != nullptr);
        const enum htp_mm_scale_mode smode = has_scale ? htp_get_mm_scale_mode(tmp.node) : HTP_MM_SCALE_NONE;
        if (!htp_kparams_solve_matmul_impl(sess, src0, src1, bias, dst, kp, smode, 0, 0, norm_len, gate_elem_size)) {
            return false;
        }
        kp->norm_w_idx  = norm_w_idx;
        kp->norm_glu_op = norm_glu_op;
        kp->norm_eps    = norm_eps;
        return true;
    }

    if (tmp.opcode == HTP_OP_MUL_MAT_NX || tmp.opcode == HTP_OP_MUL_MAT_ID_NX) {
        const bool is_id = (tmp.opcode == HTP_OP_MUL_MAT_ID_NX);
        const size_t n_w = tmp.outputs.size();
        auto * kp = tmp.kparams<htp_mm_kernel_params>();
        const uint8_t  scale_mask   = kp->scale_mask;
        const uint16_t scale_mode   = kp->scale_mode;
        const uint8_t  norm_w_idx   = is_id ? 0 : kp->norm_w_idx;
        const uint8_t  norm_glu_op  = is_id ? 0 : kp->norm_glu_op;
        const float    norm_eps     = is_id ? 0.0f : kp->norm_eps;
        const bool     has_norm     = (norm_w_idx != 0);
        const bool     has_norm_glu = (norm_glu_op != 0);
        const size_t   base_extra   = (is_id ? 2 : 1) + (has_norm ? (has_norm_glu ? 2 : 1) : 0);
        if (n_w == 0 || (tmp.inputs.size() != n_w + base_extra && tmp.inputs.size() != 2 * n_w + base_extra)) {
            return false;
        }
        const uint32_t norm_len = has_norm ? (uint32_t) tmp.inputs[norm_w_idx]->ne[0] : 0;
        const size_t   gate_elem_size = has_norm_glu ? ggml_type_size(tmp.inputs[norm_w_idx + 1]->type) : 0;
        const ggml_tensor * act           = tmp.inputs[n_w];
        const ggml_tensor * w_for_solve   = tmp.inputs[0];
        const ggml_tensor * dst_for_solve = tmp.outputs[0];
        ggml_type           max_dst_type       = tmp.outputs[0]->type;
        const bool          is_tiled           = ggml_hexagon_tensor_will_tile(tmp.inputs[0]);
        const int           w0_eff_type        = is_tiled ? htp_mm_tiled_weight_type(tmp.inputs[0]->type) : (int) tmp.inputs[0]->type;
        const auto          w0_hvx_act_fmt     = htp_mm_get_hvx_act_format(tmp.inputs[0]->type);
        const size_t        w0_lut_bytes       = htp_mm_hmx_lut_bytes(tmp.inputs[0]->type);
        bool                has_mixed_wtypes   = false;
        bool                same_hvx_act_fmt   = true;
        bool                same_lut_bytes     = true;
        ggml_type           max_raw_wtype      = (ggml_type) w0_eff_type;
        size_t              max_raw_bytes      = is_tiled ? htp_mm_tiled_raw_bytes_per_col_tile(tmp.inputs[0]->type, (uint32_t) act->ne[0])
                                                          : ggml_row_size(tmp.inputs[0]->type, act->ne[0]);
        size_t              max_hvx_raw_bytes  = is_tiled ? htp_mm_hvx_tiled_raw_bytes_per_col_tile(tmp.inputs[0]->type, (uint32_t) act->ne[0])
                                                          : max_raw_bytes;
        size_t              max_nb1            = tmp.inputs[0]->nb[1];
        int64_t             fwht_cols          = 0;
        int64_t             no_fwht_cols       = 0;
        size_t              hmx_scale_sz       = 0;
        size_t              hvx_scale_sz       = 0;
        for (size_t i = 0; i < n_w; ++i) {
            const ggml_tensor * wi = tmp.inputs[i];
            if (!htp_matmul_check_types(wi, act, tmp.outputs[i]) ||
                ggml_hexagon_tensor_will_tile(wi) != is_tiled) {
                return false;
            }
            const int wi_eff_type = is_tiled ? htp_mm_tiled_weight_type(wi->type) : (int) wi->type;
            if (wi_eff_type != w0_eff_type) {
                has_mixed_wtypes = true;
            }
            if (htp_mm_get_hvx_act_format(wi->type) != w0_hvx_act_fmt) {
                same_hvx_act_fmt = false;
            }
            if (htp_mm_hmx_lut_bytes(wi->type) != w0_lut_bytes) {
                same_lut_bytes = false;
            }
            if (wi->ne[1] > w_for_solve->ne[1]) {
                w_for_solve = wi;
            }
            const size_t raw_bytes     = is_tiled ? htp_mm_tiled_raw_bytes_per_col_tile(wi->type, (uint32_t) act->ne[0])
                                                  : ggml_row_size(wi->type, act->ne[0]);
            const size_t hvx_raw_bytes = is_tiled ? htp_mm_hvx_tiled_raw_bytes_per_col_tile(wi->type, (uint32_t) act->ne[0])
                                                  : raw_bytes;
            if (raw_bytes > max_raw_bytes || (raw_bytes == max_raw_bytes && hvx_raw_bytes > max_hvx_raw_bytes)) {
                max_raw_bytes     = raw_bytes;
                max_hvx_raw_bytes = hvx_raw_bytes;
                max_raw_wtype     = (ggml_type) wi_eff_type;
            }
            if (wi->nb[1] > max_nb1) {
                max_nb1 = wi->nb[1];
            }
            if (htp_mm_use_fwht(wi->type, act)) {
                fwht_cols += wi->ne[1];
            } else {
                no_fwht_cols += wi->ne[1];
            }
            if (ggml_type_size(tmp.outputs[i]->type) > ggml_type_size(max_dst_type)) {
                max_dst_type = tmp.outputs[i]->type;
            }
            if ((scale_mask >> i) & 1u) {
                const uint32_t sm = htp_mm_scale_mode_get(scale_mode, (uint32_t) i);
                const size_t sb   = htp_mm_fused_scale_vtcm_bytes((uint32_t) wi->ne[1], (uint32_t) wi->ne[2], sm, true);
                if (sb > hmx_scale_sz) {
                    hmx_scale_sz = sb;
                }
                hvx_scale_sz += htp_mm_fused_scale_vtcm_bytes((uint32_t) wi->ne[1], (uint32_t) wi->ne[2], sm, false);
            }
        }
        if (has_mixed_wtypes && (is_id || !same_lut_bytes)) {
            return false;
        }
        ggml_tensor w_solve = *w_for_solve;
        w_solve.type        = max_raw_wtype;
        w_solve.nb[0]       = ggml_type_size(max_raw_wtype);
        w_solve.nb[1]       = is_tiled ? ggml_row_size(max_raw_wtype, w_solve.ne[0]) : max_nb1;
        w_solve.nb[2]       = w_solve.nb[1] * w_solve.ne[1];
        w_solve.nb[3]       = w_solve.nb[2] * w_solve.ne[2];
        ggml_tensor d_for_solve = *dst_for_solve;
        d_for_solve.type = max_dst_type;
        const bool solved = is_id
            ? htp_kparams_solve_mmidnx(sess, &w_solve, act, &d_for_solve, (int32_t) n_w, kp, hmx_scale_sz, hvx_scale_sz)
            : htp_kparams_solve_mmnx(sess, &w_solve, act, &d_for_solve, (int32_t) n_w, kp, hmx_scale_sz, hvx_scale_sz, norm_len, gate_elem_size);
        if (!solved) {
            return false;
        }
        if (kp->n_hmx > 0 && !htp_mm_kernel_is_hmx_w8a8(kp->kernel_type)) {
            for (size_t i = 0; i < n_w; ++i) {
                if (ggml_needs_scale(tmp.inputs[i]->type) && !((scale_mask >> i) & 1u)) {
                    return false;
                }
            }
        }
        if (has_mixed_wtypes) {
            if (kp->n_hmx > 0) {
                if (htp_mm_kernel_is_hmx_w8a8(kp->kernel_type)) {
                    const int k = (int) act->ne[0];
                    for (size_t i = 0; i < n_w; ++i) {
                        const int      wi_eff = htp_mm_tiled_weight_type(tmp.inputs[i]->type);
                        const uint32_t min_k  = htp_hmx_w8a8_min_k(wi_eff);
                        if (!htp_is_hmx_w8a8_weight_type(wi_eff) || k < (int) min_k || (k % (int) min_k) != 0) {
                            return false;
                        }
                    }
                }
            } else if (!same_hvx_act_fmt) {
                return false;
            }
        }
        if (!is_id && htp_mm_kernel_is_hmx_w8a8(kp->kernel_type)) {
            if (fwht_cols > no_fwht_cols) {
                kp->flags |= HTP_MM_FLAG_FWHT;
            } else {
                kp->flags &= ~HTP_MM_FLAG_FWHT;
            }
        }
        kp->scale_mask = scale_mask;
        kp->scale_mode = scale_mode;
        if (!is_id) {
            kp->norm_w_idx  = norm_w_idx;
            kp->norm_glu_op = norm_glu_op;
            kp->norm_eps    = norm_eps;
        }
        return kp->n_hmx ? htp_mm_kernel_is_hmx_2d(kp->kernel_type)
                         : (is_tiled &&
                            (kp->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kp->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK));
    }

    if (tmp.opcode == HTP_OP_MUL_MAT_NX_GLU) {
        auto * kp = tmp.kparams<htp_mm_kernel_params>();
        const uint8_t  glu_op       = kp->glu_op;
        const uint8_t  scale_mask   = kp->scale_mask;
        const uint16_t scale_mode   = kp->scale_mode;
        const uint8_t  norm_w_idx   = kp->norm_w_idx;
        const uint8_t  norm_glu_op  = kp->norm_glu_op;
        const float    norm_eps     = kp->norm_eps;
        const bool     has_norm     = (norm_w_idx != 0);
        const bool     has_norm_glu = (norm_glu_op != 0);
        const size_t   norm_extra   = has_norm ? (has_norm_glu ? 2 : 1) : 0;
        if ((tmp.inputs.size() != 3 + norm_extra && tmp.inputs.size() != 5 + norm_extra) || tmp.outputs.size() != 1) {
            return false;
        }
        const uint32_t norm_len = has_norm ? (uint32_t) tmp.inputs[norm_w_idx]->ne[0] : 0;
        size_t scale_size = 0;
        for (uint32_t i = 0; i < 2; ++i) {
            if ((scale_mask >> i) & 1u) {
                const uint32_t sm = htp_mm_scale_mode_get(scale_mode, i);
                scale_size += htp_mm_fused_scale_vtcm_bytes((uint32_t) tmp.inputs[i]->ne[1], (uint32_t) tmp.inputs[i]->ne[2], sm, true);
            }
        }
        if (!htp_kparams_solve_mmnx_glu(sess, tmp.inputs[0], tmp.inputs[1], tmp.inputs[2], tmp.outputs[0], glu_op, kp, scale_size, norm_len, has_norm_glu)) {
            return false;
        }
        kp->scale_mask  = scale_mask;
        kp->scale_mode  = scale_mode;
        kp->norm_w_idx  = norm_w_idx;
        kp->norm_glu_op = norm_glu_op;
        kp->norm_eps    = norm_eps;
        return true;
    }

    return false;
}

static bool htp_kparams_solve_ssm_gdn_node(
    const struct ggml_hexagon_session * sess,
    htp_opnode & tmp
) {
    if (tmp.opcode == HTP_OP_SSM_CONV) {
        auto * kp = tmp.kparams<htp_ssm_conv_kernel_params>();
        const uint32_t silu_flag     = kp->flags & HTP_SSM_CONV_FLAG_SILU;
        const bool     has_l2        = (kp->flags & HTP_SSM_CONV_FLAG_L2_NORM) != 0;
        const bool     has_dst_state = (kp->flags & HTP_SSM_CONV_FLAG_HAS_DST_STATE) != 0;
        const float    l2_rms_eps    = kp->l2_rms_eps;
        const float    l2_q_scale    = kp->l2_q_scale;
        const float    l2_k_scale    = kp->l2_k_scale;
        bool ok = false;
        if (tmp.inputs.size() == 3 && !tmp.outputs.empty()) {
            const ggml_tensor * dst_state = nullptr;
            const ggml_tensor * dst_q     = nullptr;
            const ggml_tensor * dst_k     = nullptr;
            if (has_l2) {
                if (has_dst_state && tmp.outputs.size() == 4) {
                    dst_state = tmp.outputs[1];
                    dst_q     = tmp.outputs[2];
                    dst_k     = tmp.outputs[3];
                } else if (!has_dst_state && tmp.outputs.size() == 3) {
                    dst_q = tmp.outputs[1];
                    dst_k = tmp.outputs[2];
                } else {
                    return false;
                }
            } else if (tmp.outputs.size() <= 2) {
                dst_state = (tmp.outputs.size() == 2) ? tmp.outputs[1] : nullptr;
            } else {
                return false;
            }
            ok = htp_kparams_solve_ssm_conv_token_major(
                sess, tmp.inputs[0], tmp.inputs[1], tmp.inputs[2], tmp.outputs[0],
                dst_state, dst_q, dst_k, l2_rms_eps, l2_q_scale, l2_k_scale, kp);
        } else if (tmp.inputs.size() == 2 && tmp.outputs.size() == 1 && !has_l2) {
            ok = htp_kparams_solve_ssm_conv(sess, tmp.inputs[0], tmp.inputs[1], tmp.dst(), kp);
        }
        kp->flags |= silu_flag;
        return ok;
    }

    if (tmp.opcode == HTP_OP_GATED_DELTA_NET) {
        if ((tmp.inputs.size() != 6 && tmp.inputs.size() != 7 && tmp.inputs.size() != 10) ||
            tmp.outputs.empty() || tmp.outputs.size() > 2) {
            return false;
        }
        ggml_tensor op_view = *tmp.outputs[0];
        op_view.op = tmp.node->op;
        op_view.flags = tmp.node->flags;
        memcpy(op_view.op_params, tmp.params, sizeof(op_view.op_params));
        for (size_t i = 6; i < GGML_MAX_SRC; ++i) {
            op_view.src[i] = nullptr;
        }
        for (size_t i = 0; i < tmp.inputs.size(); ++i) {
            op_view.src[i] = const_cast<ggml_tensor *>(tmp.inputs[i]);
        }
        const ggml_tensor * dst_cache = (tmp.outputs.size() == 2) ? tmp.outputs[1] : nullptr;
        return htp_kparams_solve_gated_delta_net(sess, &op_view, dst_cache, tmp.kparams<htp_gdn_kernel_params>());
    }

    return false;
}

static bool htp_kparams_solve_binary_node(
    const struct ggml_hexagon_session * sess,
    htp_opnode & tmp,
    bool * handled
) {
    *handled = true;
    if (tmp.opcode == HTP_OP_MUL_ID) {
        if (tmp.inputs.size() != 3 || tmp.outputs.size() != 1) {
            return false;
        }
        return htp_kparams_solve_binary_impl(
            sess, HTP_OP_MUL_ID, tmp.inputs[0], tmp.inputs[1], tmp.inputs[2], tmp.outputs[0],
            tmp.kparams<htp_binary_kernel_params>(), tmp.params[0] != 0);
    }
    if (!tmp.node && tmp.opcode == HTP_OP_MUL) {
        if (tmp.inputs.size() != 2 || tmp.outputs.size() != 1) {
            return false;
        }
        return htp_kparams_solve_binary_impl(
            sess, HTP_OP_MUL, tmp.inputs[0], tmp.inputs[1], nullptr, tmp.outputs[0],
            tmp.kparams<htp_binary_kernel_params>(), false);
    }

    if (!tmp.fused.empty() &&
        (tmp.opcode == HTP_OP_ADD || tmp.opcode == HTP_OP_SUB ||
         tmp.opcode == HTP_OP_MUL || tmp.opcode == HTP_OP_DIV)) {
        auto * kp = tmp.kparams<htp_binary_kernel_params>();
        if (kp->kernel_type != HTP_BINARY_KERNEL_SCALAR && kp->n_srcs > 2 &&
            tmp.inputs.size() == kp->n_srcs && tmp.outputs.size() == 1) {
            return htp_kparams_solve_binary_nx(sess, tmp, kp);
        }
        if (tmp.opcode == HTP_OP_MUL && kp->kernel_type == HTP_BINARY_KERNEL_SCALAR &&
            tmp.inputs.size() == 3 && tmp.outputs.size() == 1) {
            const ggml_tensor * s0 = tmp.inputs[0];
            const ggml_tensor * s1 = tmp.inputs[1];
            const ggml_tensor * s2 = tmp.inputs[2];
            const ggml_tensor * d  = tmp.outputs[0];
            if (s0->type != s1->type || s2->type != s1->type || d->type != s1->type) {
                return false;
            }
            struct htp_binary_kernel_params solved;
            if (!htp_kparams_solve_binary_impl(sess, HTP_OP_MUL, s0, s1, nullptr, d, &solved, false)) {
                return false;
            }
            if (solved.kernel_type != HTP_BINARY_KERNEL_SCALAR || (solved.flags & HTP_BINARY_FLAG_SRC1_STRIDED)) {
                return false;
            }
            const size_t vtcm_size = htp_session_vtcm_size(sess);
            solved.src2_size       = solved.src1_size;
            solved.rows_per_buffer = 0;
            if (solved.src1_size > 65536 || solved.src1_size + solved.src2_size > vtcm_size) {
                return false;
            }
            struct htp_binary_vtcm_layout L;
            htp_binary_vtcm_layout_build(&L, &solved, vtcm_size);
            if (L.rows_per_buffer == 0 || L.total_bytes > vtcm_size) {
                return false;
            }
            solved.rows_per_buffer = L.rows_per_buffer;
            solved.vtcm_size       = L.total_bytes;
            *kp = solved;
            return true;
        }
    }

    *handled = false;
    return false;
}

bool htp_kparams_solve(
    const struct ggml_hexagon_session * sess,
    htp_opnode & node
) {
    ggml_tensor scratch[HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS];
    htp_opnode tmp = node;
    htp_lower_opnode(sess, tmp, scratch);

    const ggml_tensor * src0 = tmp.inputs.empty() ? nullptr : tmp.inputs[0];
    const ggml_tensor * src1 = tmp.inputs.size() > 1 ? tmp.inputs[1] : nullptr;
    const ggml_tensor * src2 = tmp.inputs.size() > 2 ? tmp.inputs[2] : nullptr;
    const ggml_tensor * src3 = tmp.inputs.size() > 3 ? tmp.inputs[3] : nullptr;
    const ggml_tensor * dst  = tmp.dst();

    auto commit = [&](bool ok) {
        if (ok) {
            memcpy(node.kernel_params, tmp.kernel_params, sizeof(node.kernel_params));
        }
        return ok;
    };

    if (htp_op_is_unary(tmp.opcode)) {
        return commit(htp_kparams_solve_unary_node(sess, tmp));
    }
    if (htp_op_is_glu(tmp.opcode)) {
        return commit(htp_kparams_solve_unary_mul_glu(sess, tmp.opcode, src0, src1, dst, tmp.kparams<htp_glu_kernel_params>()));
    }

    switch (tmp.opcode) {
        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ID:
        case HTP_OP_MUL_MAT_ADD:
        case HTP_OP_MUL_MAT_NX:
        case HTP_OP_MUL_MAT_NX_GLU:
        case HTP_OP_MUL_MAT_ID_NX:
            return commit(htp_kparams_solve_mm_node(sess, tmp));
        case HTP_OP_SSM_CONV:
        case HTP_OP_GATED_DELTA_NET:
            return commit(htp_kparams_solve_ssm_gdn_node(sess, tmp));
        case HTP_OP_UPSCALE:
            return commit(htp_kparams_solve_upscale(sess, src0, dst, tmp.kparams<htp_upscale_kernel_params>()));
        case HTP_OP_DSV4_HC_PRE:
            return commit(htp_kparams_solve_dsv4_hc_pre_impl(sess, src0, src1, dst, tmp.kparams<htp_dsv4_hc_pre_kernel_params>()));
        case HTP_OP_DSV4_HC_POST:
            return commit(htp_kparams_solve_dsv4_hc_post_impl(sess, src0, src1, src2, src3, dst, tmp.kparams<htp_dsv4_hc_post_kernel_params>()));
        case HTP_OP_DSV4_HC_COMB:
            return commit(htp_kparams_solve_dsv4_hc_comb_impl(sess, src0, src1, src2, dst, tmp.kparams<htp_dsv4_hc_comb_kernel_params>()));
        case HTP_OP_LIGHTNING_INDEXER:
            return commit(htp_kparams_solve_lightning_indexer_impl(sess, src0, src1, src2, src3, dst, tmp.kparams<htp_lid_kernel_params>()));
        case HTP_OP_GET_ROWS:
            return commit(htp_kparams_solve_repeat_get_rows(sess, src0, src1, dst, tmp.kparams<htp_get_rows_kernel_params>()));
        default:
            break;
    }

    bool binary_handled = false;
    const bool binary_ok = htp_kparams_solve_binary_node(sess, tmp, &binary_handled);
    if (binary_handled) {
        return commit(binary_ok);
    }

    if (!tmp.fused.empty()) {
        return false;
    }

    ggml_tensor op_view = *tmp.dst();
    op_view.op = tmp.node->op;
    op_view.flags = tmp.node->flags;
    memcpy(op_view.op_params, tmp.params, sizeof(op_view.op_params));
    for (size_t i = 0; i < tmp.inputs.size(); ++i) {
        op_view.src[i] = const_cast<ggml_tensor *>(tmp.inputs[i]);
    }

    return commit(htp_kparams_solve(sess, &op_view, tmp.kernel_params));
}

bool htp_kparams_solve(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    void * kparams
) {
    const htp_op_code opcode = htp_op_remap(op);
    if (htp_op_is_unary(opcode) || htp_op_is_glu(opcode) || opcode == HTP_OP_UPSCALE) {
        htp_opnode tmp(opcode, op);
        if (!htp_kparams_solve(sess, tmp)) {
            return false;
        }
        if (kparams) {
            memcpy(kparams, tmp.kernel_params, sizeof(tmp.kernel_params));
        }
        return true;
    }

    switch (opcode) {
        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ID:
            return htp_kparams_invoke<htp_kparams_solve_matmul>(sess, op, kparams);

        case HTP_OP_MUL:
        case HTP_OP_ADD:
        case HTP_OP_ADD_ID:
        case HTP_OP_SUB:
        case HTP_OP_DIV:
            return htp_kparams_invoke<htp_kparams_solve_binary>(sess, op, kparams);

        case HTP_OP_FLASH_ATTN_EXT:
            return htp_kparams_invoke<htp_kparams_solve_flash_attn>(sess, op, kparams);

        case HTP_OP_GET_ROWS:
            return htp_kparams_invoke<htp_kparams_solve_get_rows>(sess, op, kparams);

        case HTP_OP_SET_ROWS:
            return htp_kparams_invoke<htp_kparams_solve_set_rows>(sess, op, kparams);

        case HTP_OP_ROPE:
            return htp_kparams_invoke<htp_kparams_solve_rope>(sess, op, kparams);

        case HTP_OP_SSM_CONV:
        {
            struct htp_ssm_conv_kernel_params tmp;
            return htp_kparams_solve_ssm_conv(sess, op->src[0], op->src[1], op,
                                              kparams ? (struct htp_ssm_conv_kernel_params *) kparams : &tmp);
        }

        case HTP_OP_SSM_SCAN:
            return htp_kparams_invoke<htp_kparams_solve_ssm_scan>(sess, op, kparams);

        case HTP_OP_SOFTMAX:
            return htp_kparams_invoke<htp_kparams_solve_softmax>(sess, op, kparams);

        case HTP_OP_GATED_DELTA_NET:
        {
            struct htp_gdn_kernel_params tmp;
            return htp_kparams_solve_gated_delta_net(sess, op, nullptr,
                                                     kparams ? (struct htp_gdn_kernel_params *) kparams : &tmp);
        }

        case HTP_OP_ARGSORT:
        case HTP_OP_TOP_K:
            return htp_kparams_invoke<htp_kparams_solve_sort>(sess, op, kparams);

        case HTP_OP_POOL_2D:
        case HTP_OP_POOL_1D:
            return htp_kparams_invoke<htp_kparams_solve_pool_2d>(sess, op, kparams);

        case HTP_OP_CONCAT:
            return htp_kparams_invoke<htp_kparams_solve_concat>(sess, op, kparams);

        case HTP_OP_CPY:
        case HTP_OP_CPY_FENCE:
            return htp_kparams_invoke<htp_kparams_solve_cpy>(sess, op, kparams);

        case HTP_OP_IM2COL:
            return htp_kparams_invoke<htp_kparams_solve_im2col>(sess, op, kparams);

        case HTP_OP_IM2COL_3D:
            return htp_kparams_invoke<htp_kparams_solve_im2col_3d>(sess, op, kparams);

        case HTP_OP_CONV_2D:
            return htp_kparams_invoke<htp_kparams_solve_conv2d>(sess, op, kparams);

        case HTP_OP_CONV_2D_DW:
            return htp_kparams_invoke<htp_kparams_solve_conv2d_dw>(sess, op, kparams);

        case HTP_OP_CONV_3D:
            return htp_kparams_invoke<htp_kparams_solve_conv3d>(sess, op, kparams);

        case HTP_OP_CONV_TRANSPOSE_1D:
            return htp_kparams_invoke<htp_kparams_solve_conv_transpose_1d>(sess, op, kparams);

        case HTP_OP_SUM_ROWS:
        case HTP_OP_SUM:
        case HTP_OP_ARGMAX:
            return htp_kparams_invoke<htp_kparams_solve_sum_rows>(sess, op, kparams);

        case HTP_OP_REPEAT:
            return htp_kparams_invoke<htp_kparams_solve_repeat>(sess, op, kparams);

        case HTP_OP_PAD:
        case HTP_OP_PAD_REFLECT_1D:
            return htp_kparams_invoke<htp_kparams_solve_pad>(sess, op, kparams);

        case HTP_OP_CUMSUM:
            return htp_kparams_invoke<htp_kparams_solve_cumsum>(sess, op, kparams);

        case HTP_OP_TOP_K_MASK:
            return htp_kparams_invoke<htp_kparams_solve_top_k_mask>(sess, op, kparams);

        case HTP_OP_FILL:
            return htp_kparams_invoke<htp_kparams_solve_fill>(sess, op, kparams);

        case HTP_OP_ROLL:
            return htp_kparams_invoke<htp_kparams_solve_roll>(sess, op, kparams);

        case HTP_OP_TIMESTEP_EMBEDDING:
            return htp_kparams_invoke<htp_kparams_solve_timestep_embedding>(sess, op, kparams);

        case HTP_OP_LIGHTNING_INDEXER:
            return htp_kparams_invoke<htp_kparams_solve_lightning_indexer>(sess, op, kparams);

        case HTP_OP_DIAG:
            return htp_kparams_invoke<htp_kparams_solve_diag>(sess, op, kparams);

        case HTP_OP_SOLVE_TRI:
            return htp_kparams_invoke<htp_kparams_solve_solve_tri>(sess, op, kparams);

        case HTP_OP_DSV4_HC_PRE:
            return htp_kparams_invoke<htp_kparams_solve_dsv4_hc_pre>(sess, op, kparams);

        case HTP_OP_DSV4_HC_POST:
            return htp_kparams_invoke<htp_kparams_solve_dsv4_hc_post>(sess, op, kparams);

        case HTP_OP_DSV4_HC_COMB:
            return htp_kparams_invoke<htp_kparams_solve_dsv4_hc_comb>(sess, op, kparams);

        default:
            return false;
    }
}
