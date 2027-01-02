#include "lfm3-kkk-gpu-ops.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace lfm3_kkk {

ggml_tensor * build_extract_nope64(
        ggml_context * ctx0,
        ggml_tensor  * x_3d,
        int64_t        n_h,
        int64_t        n_tokens) {
    ggml_tensor * lo  = ggml_view_3d(ctx0, x_3d, 32, n_h, n_tokens, x_3d->nb[1], x_3d->nb[2], 32 * x_3d->nb[0]);
    ggml_tensor * hi  = ggml_view_3d(ctx0, x_3d, 32, n_h, n_tokens, x_3d->nb[1], x_3d->nb[2], 96 * x_3d->nb[0]);
    ggml_tensor * cat = ggml_concat(ctx0, lo, hi, 0);
    return ggml_l2_norm(ctx0, cat, 1e-5f);
}

namespace {

ggml_tensor * build_tri_4656(
        ggml_context *          ctx0,
        const GpuLayerContext & lr,
        ggml_tensor  *          x_sub,
        int64_t                 poly_dim,
        int64_t                 n_h,
        int64_t                 n_tokens) {
    const int64_t q_dim = (poly_dim * (poly_dim + 1)) / 2; // 4656
    const int64_t cols  = n_h * n_tokens;
    // x_sub: [P, H, T] -> [P, H*T] -> transpose -> [H*T, P]
    ggml_tensor * x_p_ht = ggml_reshape_2d(ctx0, x_sub, poly_dim, cols);
    ggml_tensor * x_2d   = ggml_cont(ctx0, ggml_transpose(ctx0, x_p_ht)); // [H*T, P]
    ggml_tensor * xi     = ggml_get_rows(ctx0, x_2d, lr.tri_i);           // [H*T, 4656]
    ggml_tensor * xj     = ggml_get_rows(ctx0, x_2d, lr.tri_j);           // [H*T, 4656]
    ggml_tensor * prod   = ggml_mul(ctx0, xi, xj);
    ggml_tensor * sc_2d  = ggml_reshape_2d(ctx0, lr.tri_scale, 1, q_dim);
    ggml_tensor * tri    = ggml_mul(ctx0, prod, sc_2d);                   // broadcast [1, 4656] -> [H*T, 4656]
    ggml_tensor * tri_t  = ggml_cont(ctx0, ggml_transpose(ctx0, tri));    // [4656, H*T]
    return ggml_reshape_3d(ctx0, tri_t, q_dim, n_h, n_tokens);            // [4656, H, T]
}

void build_single_poly_update(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        GpuPolyState & st,
        ggml_tensor  * kn_t,
        ggml_tensor  * kq_t,
        ggml_tensor  * vn_t,
        ggml_tensor  * w_row_t,
        float          decay) {
    ggml_tensor * vn_w = ggml_mul(ctx0, vn_t, w_row_t);
    ggml_tensor * kn_w = ggml_mul(ctx0, kn_t, w_row_t);
    ggml_tensor * kq_w = ggml_mul(ctx0, kq_t, w_row_t);

    ggml_tensor * dM0 = ggml_sum_rows(ctx0, vn_w);
    ggml_tensor * dZ1 = ggml_sum_rows(ctx0, kn_w);
    ggml_tensor * dZ2 = ggml_sum_rows(ctx0, kq_w);
    ggml_tensor * dZ0 = ggml_sum_rows(ctx0, w_row_t);

    ggml_tensor * dM1 = ggml_mul_mat(ctx0, kn_t, vn_w);
    ggml_tensor * dM2 = ggml_mul_mat(ctx0, kq_t, vn_w);

    if (decay != 1.0f) {
        ggml_scale_inplace(ctx0, st.M0, decay);
        ggml_scale_inplace(ctx0, st.M1, decay);
        ggml_scale_inplace(ctx0, st.M2, decay);
        ggml_scale_inplace(ctx0, st.Z0, decay);
        ggml_scale_inplace(ctx0, st.Z1, decay);
        ggml_scale_inplace(ctx0, st.Z2, decay);
    }

    auto acc = [&](ggml_tensor * dst, ggml_tensor * src) {
        ggml_tensor * s_cast = (src->type == dst->type) ? src : ggml_cast(ctx0, src, dst->type);
        ggml_build_forward_expand(gf, ggml_add_inplace(ctx0, dst, s_cast));
    };
    acc(st.M0, dM0);
    acc(st.M1, dM1);
    acc(st.M2, dM2);
    acc(st.Z0, dZ0);
    acc(st.Z1, dZ1);
    acc(st.Z2, dZ2);
}

void run_unified_eviction_stream(
        ggml_context *    ctx0,
        ggml_cgraph  *    gf,
        GpuLayerContext & lr,
        ggml_tensor  *    k_flow_f32,
        ggml_tensor  *    v_flow_f32,
        ggml_tensor  *    ms_1d,
        ggml_tensor  *    mw_1d,
        int64_t           T_ev,
        int               n_rot,
        int               rope_type,
        int               n_ctx_orig,
        float             freq_base,
        float             freq_scale,
        ggml_tensor  *    rope_freqs) {
    const int64_t D    = lr.n_embd_head;
    const int64_t H_kv = lr.n_head_kv;
    const int64_t P    = lr.poly_dim;
    const int64_t M    = KKK_BEACON_QUEUE_SLOTS;
    const int64_t L    = KKK_BEACON_TOKEN_LEN;
    const int64_t C    = KKK_BEACON_CANDIDATES;
    const int64_t D64  = KKK_NOPE_DIM;

    ggml_tensor * kn64       = build_extract_nope64(ctx0, k_flow_f32, H_kv, T_ev);
    ggml_tensor * w_comp_f32 = (lr.w_compress->type == GGML_TYPE_F32) ? lr.w_compress : ggml_cast(ctx0, lr.w_compress, GGML_TYPE_F32);
    ggml_tensor * k_sub      = ggml_mul_mat(ctx0, w_comp_f32, kn64);
    ggml_tensor * k_quad     = build_tri_4656(ctx0, lr, k_sub, P, H_kv, T_ev);
    ggml_tensor * kn_full    = ggml_l2_norm(ctx0, k_flow_f32, 1e-5f);

    ggml_tensor * kn_g = ggml_cont(ctx0, ggml_permute(ctx0, kn_full, 0, 2, 1, 3));

    // Single permutation [D, H_kv, T_ev] -> [T_ev, D, H_kv] without intermediate copy
    ggml_tensor * kn_t = ggml_cont(ctx0, ggml_permute(ctx0, kn_full,    1, 2, 0, 3));
    ggml_tensor * kq_t = ggml_cont(ctx0, ggml_permute(ctx0, k_quad,     1, 2, 0, 3));
    ggml_tensor * vn_t = ggml_cont(ctx0, ggml_permute(ctx0, v_flow_f32, 1, 2, 0, 3));

    ggml_tensor * kn64_g  = ggml_cont(ctx0, ggml_permute(ctx0, kn64, 0, 2, 1, 3));
    ggml_tensor * kn64_t  = ggml_cont(ctx0, ggml_permute(ctx0, kn64, 1, 2, 0, 3));
    ggml_tensor * ms_3d   = ggml_reshape_3d(ctx0, ms_1d, T_ev, 1, 1);
    ggml_tensor * mu_3d   = ggml_scale_bias(ctx0, ms_3d, -1.0f, 1.0f);
    ggml_tensor * mw_3d   = ggml_reshape_3d(ctx0, mw_1d, T_ev, 1, 1);

    ggml_tensor * bg_in_t = ggml_mul(ctx0, ggml_mul(ctx0, kn64_t, mu_3d), mw_3d);
    ggml_tensor * dZ1_64  = ggml_sum_rows(ctx0, bg_in_t);
    ggml_scale_inplace(ctx0, lr.beacons.Z1_64, KKK_BG64_EMA_DECAY);
    ggml_tensor * dz_cast = (dZ1_64->type == lr.beacons.Z1_64->type) ? dZ1_64 : ggml_cast(ctx0, dZ1_64, lr.beacons.Z1_64->type);
    ggml_build_forward_expand(gf, ggml_add_inplace(ctx0, lr.beacons.Z1_64, dz_cast));

    ggml_tensor * z1_64_f = (lr.beacons.Z1_64->type == GGML_TYPE_F32) ? lr.beacons.Z1_64 : ggml_cast(ctx0, lr.beacons.Z1_64, GGML_TYPE_F32);
    ggml_tensor * bg_dir  = ggml_l2_norm(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, z1_64_f, 1, 0, 2, 3)), 1e-6f);
    ggml_tensor * cos_sim = ggml_mul_mat(ctx0, bg_dir, kn64_g);
    ggml_tensor * nov     = ggml_clamp(ctx0, ggml_scale_bias(ctx0, cos_sim, -1.0f, 1.0f), KKK_NOVELTY_MIN, KKK_NOVELTY_MAX);
    ggml_tensor * w_nov   = ggml_mul(ctx0, nov, nov);
    ggml_tensor * w_row_t = ggml_cont(ctx0, ggml_permute(ctx0, w_nov, 1, 0, 2, 3));

    ggml_tensor * w_hb = ggml_mul(ctx0, w_row_t, ms_3d);
    ggml_tensor * w_oc = ggml_mul(ctx0, w_row_t, mu_3d);

    (void) w_hb; // Harbor updates directly during prefill for system tokens (m_sys > 0)

    const double seen_eff = lr.ocean_seen + double(T_ev);
    const float  decay_oc = float(std::exp(-double(T_ev) / (double(KKK_OCEAN_TAU_BASE) + double(KKK_OCEAN_TAU_SLOPE) * seen_eff)));
    build_single_poly_update(ctx0, gf, lr.ocean,  kn_t, kq_t, vn_t, w_oc, decay_oc);
    lr.ocean_seen   = seen_eff;
    lr.m2_dirty     = !lr.pure_bf16;

    if (T_ev >= L) {
        ggml_tensor * nov_t  = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_2d(ctx0, w_nov, T_ev, H_kv), 1, 0, 2, 3));
        ggml_tensor * imp_1d = ggml_mul(ctx0, ggml_mul(ctx0, ggml_reshape_1d(ctx0, ggml_sum_rows(ctx0, nov_t), T_ev), ggml_scale_bias(ctx0, ms_1d, -1.0f, 1.0f)), mw_1d);

        const int64_t stride   = L / 2;
        const int64_t n_blocks = (T_ev - L) / stride + 1;
        const int64_t n_half   = T_ev / stride;
        ggml_tensor * half_2d  = ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, imp_1d, n_half * stride, 0), stride, n_half);
        ggml_tensor * half_sc  = ggml_reshape_1d(ctx0, ggml_sum_rows(ctx0, half_2d), n_half);
        ggml_tensor * blk_sc   = ggml_add(ctx0, ggml_view_1d(ctx0, half_sc, n_blocks, 0), ggml_view_1d(ctx0, half_sc, n_blocks, sizeof(float)));

        // Exact 1D NMS with 2 half-block stride (64 tokens) across T_ev using stride = 2*sizeof(float)
        const int64_t n_coarse = (n_blocks + 1) / 2;
        const int64_t k_take   = std::min<int64_t>(C, n_coarse);
        ggml_tensor * blk_even = ggml_reshape_1d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, blk_sc, 1, n_coarse, 2 * sizeof(float), 0)), n_coarse);
        ggml_tensor * top_c    = ggml_top_k(ctx0, blk_even, int(k_take));
        ggml_tensor * top_blk  = ggml_cast(ctx0, ggml_scale(ctx0, ggml_cast(ctx0, top_c, GGML_TYPE_F32), 2.0f), GGML_TYPE_I32);
        ggml_tensor * top_sc   = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, blk_sc, 1, n_blocks), top_blk), k_take);

        ggml_tensor * blk_off_f = ggml_scale(ctx0, ggml_cast(ctx0, top_blk, GGML_TYPE_F32), float(stride));
        ggml_tensor * idx_2d    = ggml_add(ctx0, ggml_repeat_4d(ctx0, ggml_cast(ctx0, lr.iota64, GGML_TYPE_F32), L, k_take, 1, 1), ggml_reshape_2d(ctx0, blk_off_f, 1, k_take));
        ggml_tensor * tok_idx   = ggml_cast(ctx0, ggml_reshape_1d(ctx0, idx_2d, k_take * L), GGML_TYPE_I32);

        ggml_tensor * ck_3d = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, k_flow_f32, D * H_kv, T_ev), tok_idx), D, H_kv, k_take * L);
        ggml_tensor * cv_3d = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, v_flow_f32, D * H_kv, T_ev), tok_idx), D, H_kv, k_take * L);

        ggml_tensor * ck_roped = ggml_rope_ext(ctx0, ck_3d, ggml_view_1d(ctx0, lr.anchor_pos, k_take * L, 0), rope_freqs,
            n_rot, rope_type, n_ctx_orig, freq_base, freq_scale, 0.0f, 1.0f, 0.0f, 0.0f);

        ggml_tensor * ck_f16 = ggml_cast(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, ck_roped, 0, 2, 1, 3)), GGML_TYPE_F16);
        ggml_tensor * cv_f16 = ggml_cast(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, cv_3d,    0, 2, 1, 3)), GGML_TYPE_F16);

        ggml_tensor * ckn_3d  = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, kn64, D64 * H_kv, T_ev), tok_idx), D64 * H_kv, L, k_take);
        ggml_tensor * ckn_sum = ggml_reshape_3d(ctx0, ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, ckn_3d, 1, 0, 2, 3))), D64, H_kv, k_take);
        ggml_tensor * crep_2d = ggml_reshape_2d(ctx0, ggml_l2_norm(ctx0, ckn_sum, 1e-6f), D64 * H_kv, k_take);

        const double tau   = double(KKK_OCEAN_TAU_BASE) + double(KKK_OCEAN_TAU_SLOPE) * (lr.stream_seen + double(T_ev));
        const float  decay = float(std::exp(-double(T_ev) / tau));

        ggml_tensor * prom_d = ggml_scale(ctx0, lr.beacons.beacon_prom, decay);
        ggml_tensor * sc_64  = ggml_add(ctx0, ggml_sub(ctx0, prom_d, ggml_scale(ctx0, lr.beacons.red_vec, KKK_BEACON_RED_WEIGHT / float(M))), lr.group_bias);

        const int64_t keep_a = M - k_take;
        ggml_tensor * top_a  = ggml_top_k(ctx0, sc_64, int(keep_a));

        ggml_tensor * bk_slot = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, lr.beacons.beacon_k, 0, 2, 1, 3)), D * H_kv * L, M);
        ggml_tensor * bv_slot = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, lr.beacons.beacon_v, 0, 2, 1, 3)), D * H_kv * L, M);
        ggml_tensor * ck_slot = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, ck_f16,           0, 2, 1, 3)), D * H_kv * L, k_take);
        ggml_tensor * cv_slot = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, cv_f16,           0, 2, 1, 3)), D * H_kv * L, k_take);

        ggml_tensor * next_bk_s = ggml_concat(ctx0, ggml_cast(ctx0, ggml_get_rows(ctx0, bk_slot, top_a), GGML_TYPE_F16), ck_slot, 1);
        ggml_tensor * next_bv_s = ggml_concat(ctx0, ggml_cast(ctx0, ggml_get_rows(ctx0, bv_slot, top_a), GGML_TYPE_F16), cv_slot, 1);

        ggml_tensor * next_bk = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, next_bk_s, D * H_kv, L, M), 0, 2, 1, 3)), D, M * L, H_kv);
        ggml_tensor * next_bv = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, next_bv_s, D * H_kv, L, M), 0, 2, 1, 3)), D, M * L, H_kv);

        ggml_tensor * next_rep  = ggml_concat(ctx0, ggml_get_rows(ctx0, lr.beacons.beacon_krep, top_a), crep_2d, 1);
        ggml_tensor * next_prom = ggml_concat(ctx0, ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, prom_d, 1, M), top_a), keep_a), top_sc, 0);
        ggml_tensor * c_pos     = ggml_scale_bias(ctx0, blk_off_f, 1.0f, float(lr.stream_seen));
        ggml_tensor * next_pos  = ggml_concat(ctx0, ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, lr.beacons.slot_pos, 1, M), top_a), keep_a), c_pos, 0);

        ggml_tensor * pos_ge0   = ggml_step(ctx0, ggml_scale_bias(ctx0, next_pos, 1.0f, 0.5f));
        ggml_tensor * tok_m_f32 = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, ggml_scale_bias(ctx0, pos_ge0, 1e9f, -1e9f), 1, M), L, M, 1, 1), M * L, 1, 1, 1);
        ggml_tensor * next_mask = tok_m_f32;
        ggml_tensor * next_red  = ggml_reshape_1d(ctx0, ggml_sum_rows(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, next_rep, next_rep), 1.0f / float(H_kv))), M);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, next_bk,   lr.beacons.beacon_k));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, next_bv,   lr.beacons.beacon_v));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, next_rep,  lr.beacons.beacon_krep));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, next_prom, lr.beacons.beacon_prom));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, next_pos,  lr.beacons.slot_pos));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, next_red,  lr.beacons.red_vec));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, next_mask, lr.beacons.attn_mask));
        lr.is_seeded = true;
    }
    lr.stream_seen += double(T_ev);
}

ggml_tensor * build_single_poly_read(
        ggml_context *       ctx0,
        const GpuPolyState & st,
        ggml_tensor  *       qn_gqa,
        ggml_tensor  *       qq_gqa,
        int64_t              d_head,
        int64_t              h_q,
        int64_t              h_kv,
        int64_t              n_tokens,
        bool                 pure_bf16) {
    const int64_t n_gqa = h_q / h_kv;
    ggml_tensor * qn_in = (qn_gqa->type == st.M1->type) ? qn_gqa : ggml_cast(ctx0, qn_gqa, st.M1->type);
    ggml_tensor * out1  = ggml_mul_mat(ctx0, st.M1, qn_in);
    ggml_tensor * m0_c  = ggml_cast(ctx0, ggml_reshape_3d(ctx0, st.M0, d_head, 1, h_kv), GGML_TYPE_F32);
    ggml_tensor * z1_r  = ggml_reshape_3d(ctx0, st.Z1, d_head, 1, h_kv);
    ggml_tensor * z1_q  = ggml_mul_mat(ctx0, z1_r, qn_in);
    ggml_tensor * z0_f  = ggml_cast(ctx0, st.Z0, GGML_TYPE_F32);

    ggml_tensor * num = nullptr;
    ggml_tensor * den = nullptr;
    if (!pure_bf16 && n_tokens == 1 && qq_gqa != nullptr && st.M2_f16 != nullptr) {
        ggml_tensor * qq_f16 = (qq_gqa->type == GGML_TYPE_F16) ? qq_gqa : ggml_cast(ctx0, qq_gqa, GGML_TYPE_F16);
        ggml_tensor * out2   = ggml_mul_mat(ctx0, st.M2_f16, qq_f16);
        num = ggml_add(ctx0, ggml_add(ctx0, out1, out2), m0_c);
        ggml_tensor * z2_r   = ggml_reshape_3d(ctx0, st.Z2_f16, st.Z2_f16->ne[1], 1, h_kv);
        ggml_tensor * z2_q   = ggml_mul_mat(ctx0, z2_r, qq_f16);
        den = ggml_clamp(ctx0, ggml_add(ctx0, ggml_add(ctx0, z1_q, z2_q), z0_f), 1e-4f, 1e9f);
    } else if (qq_gqa != nullptr) {
        ggml_tensor * qq_in = (qq_gqa->type == st.M2->type) ? qq_gqa : ggml_cast(ctx0, qq_gqa, st.M2->type);
        ggml_tensor * out2  = ggml_mul_mat(ctx0, st.M2, qq_in);
        num = ggml_add(ctx0, ggml_add(ctx0, out1, out2), m0_c);
        ggml_tensor * z2_r  = ggml_reshape_3d(ctx0, st.Z2, st.Z2->ne[1], 1, h_kv);
        ggml_tensor * z2_q  = ggml_mul_mat(ctx0, z2_r, qq_in);
        den = ggml_clamp(ctx0, ggml_add(ctx0, ggml_add(ctx0, z1_q, z2_q), z0_f), 1e-4f, 1e9f);
    } else {
        num = ggml_add(ctx0, out1, m0_c);
        den = ggml_clamp(ctx0, ggml_add(ctx0, z1_q, z0_f), 1e-4f, 1e9f);
    }

    ggml_tensor * y_3d = ggml_div(ctx0, num, den);
    if (n_tokens == 1) {
        return ggml_reshape_3d(ctx0, y_3d, d_head, h_q, 1);
    }
    ggml_tensor * y4 = ggml_reshape_4d(ctx0, y_3d, d_head, n_gqa, n_tokens, h_kv);
    return ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, y4, 0, 1, 3, 2)), d_head, h_q, n_tokens);
}

} // namespace

void build_eviction_single_pass(
        ggml_context *    ctx0,
        ggml_cgraph  *    gf,
        GpuLayerContext & lr,
        ggml_tensor  *    q_nope_raw,
        ggml_tensor  *    k_nope_raw,
        ggml_tensor  *    v_cur,
        ggml_tensor  *    m_sys_1d,
        ggml_tensor  *    m_ws_1d,
        int64_t           n_tokens,
        int64_t           n_ctx_win,
        int64_t           flush_min,
        bool              allow_state_update,
        int               n_rot,
        int               rope_type,
        int               n_ctx_orig,
        float             freq_base,
        float             freq_scale,
        ggml_tensor  *    rope_freqs,
        ggml_tensor  *&   out_harbor,
        ggml_tensor  *&   out_ocean,
        bool         &    has_beacons) {
    const int64_t D     = lr.n_embd_head;
    const int64_t H_q   = lr.n_head_il;
    const int64_t H_kv  = lr.n_head_kv;
    const int64_t P     = lr.poly_dim;
    const int64_t Q_dim = (P * (P + 1)) / 2;
    const int64_t n_gqa = H_q / H_kv;
    const int64_t R_len = KKK_EVICT_RING_LEN;

    // Write system prompt directly into Harbor during prefill without waiting for eviction past 4096.
    if (allow_state_update && n_tokens > 1 && m_sys_1d != nullptr && lr.harbor_seen > 0.0) {
        ggml_tensor * kn_f32_h  = (k_nope_raw->type == GGML_TYPE_F32) ? k_nope_raw : ggml_cast(ctx0, k_nope_raw, GGML_TYPE_F32);
        ggml_tensor * vc_f32_h  = (v_cur->type      == GGML_TYPE_F32) ? v_cur      : ggml_cast(ctx0, v_cur,      GGML_TYPE_F32);
        ggml_tensor * kn64_h    = build_extract_nope64(ctx0, kn_f32_h, H_kv, n_tokens);
        ggml_tensor * wc_h      = (lr.w_compress->type == GGML_TYPE_F32) ? lr.w_compress : ggml_cast(ctx0, lr.w_compress, GGML_TYPE_F32);
        ggml_tensor * k_sub_h   = ggml_mul_mat(ctx0, wc_h, kn64_h);
        ggml_tensor * k_quad_h  = build_tri_4656(ctx0, lr, k_sub_h, P, H_kv, n_tokens);
        ggml_tensor * kn_full_h = ggml_l2_norm(ctx0, kn_f32_h, 1e-5f);

        ggml_tensor * kn_t_h = ggml_cont(ctx0, ggml_permute(ctx0, kn_full_h, 1, 2, 0, 3));
        ggml_tensor * kq_t_h = ggml_cont(ctx0, ggml_permute(ctx0, k_quad_h,  1, 2, 0, 3));
        ggml_tensor * vn_t_h = ggml_cont(ctx0, ggml_permute(ctx0, vc_f32_h,  1, 2, 0, 3));
        ggml_tensor * w_hb_h = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, m_sys_1d, n_tokens, 1, 1), n_tokens, 1, H_kv, 1);

        build_single_poly_update(ctx0, gf, lr.harbor, kn_t_h, kq_t_h, vn_t_h, w_hb_h, 1.0f);
        lr.harbor_m2_dirty = !lr.pure_bf16;
    }

    if (allow_state_update && n_tokens >= 256) {
        ggml_tensor * k_f16 = (k_nope_raw->type == GGML_TYPE_F16) ? k_nope_raw : ggml_cast(ctx0, k_nope_raw, GGML_TYPE_F16);
        ggml_tensor * v_f16 = (v_cur->type      == GGML_TYPE_F16) ? v_cur      : ggml_cast(ctx0, v_cur,      GGML_TYPE_F16);

        int64_t rem = n_tokens;
        int64_t src_off = 0;
        while (rem > 0) {
            const int64_t w_pos  = (lr.fw_total_pos + src_off) % R_len;
            const int64_t chunk  = std::min<int64_t>(rem, R_len - w_pos);
            const size_t  kv_b   = size_t(D * H_kv) * sizeof(ggml_fp16_t);
            const size_t  m_b    = sizeof(float);

            ggml_tensor * sk = ggml_view_3d(ctx0, k_f16, D, H_kv, chunk, k_f16->nb[1], k_f16->nb[2], size_t(src_off) * k_f16->nb[2]);
            ggml_tensor * sv = ggml_view_3d(ctx0, v_f16, D, H_kv, chunk, v_f16->nb[1], v_f16->nb[2], size_t(src_off) * v_f16->nb[2]);
            ggml_tensor * dk = ggml_view_3d(ctx0, lr.evict_k, D, H_kv, chunk, lr.evict_k->nb[1], lr.evict_k->nb[2], size_t(w_pos) * kv_b);
            ggml_tensor * dv = ggml_view_3d(ctx0, lr.evict_v, D, H_kv, chunk, lr.evict_v->nb[1], lr.evict_v->nb[2], size_t(w_pos) * kv_b);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, sk, dk));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, sv, dv));

            if (m_sys_1d != nullptr && m_ws_1d != nullptr) {
                ggml_tensor * sms = ggml_view_1d(ctx0, m_sys_1d, chunk, size_t(src_off) * m_b);
                ggml_tensor * smw = ggml_view_1d(ctx0, m_ws_1d,  chunk, size_t(src_off) * m_b);
                ggml_tensor * dms = ggml_view_1d(ctx0, lr.evict_msys, chunk, size_t(w_pos) * m_b);
                ggml_tensor * dmw = ggml_view_1d(ctx0, lr.evict_mws,  chunk, size_t(w_pos) * m_b);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, sms, dms));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, smw, dmw));
            }
            src_off += chunk;
            rem     -= chunk;
        }

        const int64_t prev_pos = lr.fw_total_pos;
        const int64_t next_pos = prev_pos + n_tokens;
        lr.fw_total_pos = next_pos;

        const int64_t prev_evicted = std::max<int64_t>(0, prev_pos - n_ctx_win);
        const int64_t next_evicted = std::max<int64_t>(0, next_pos - n_ctx_win);
        lr.evict_count += (next_evicted - prev_evicted);
        if (lr.evict_count > R_len) {
            const int64_t drop = lr.evict_count - R_len;
            lr.evict_head  = (lr.evict_head + drop) % R_len;
            lr.evict_count = R_len;
        }

        // Precompute RoPE-rotated Fairway window keys in F16 [D, 4096, H_kv] once per prefill batch, so T = 1 decoding steps do not re-rotate 4096 keys on every token
        ggml_tensor * k_ev_f32  = ggml_cast(ctx0, lr.evict_k, GGML_TYPE_F32);
        ggml_tensor * k_ev_rope = ggml_rope_ext(ctx0, k_ev_f32, lr.fw_pos_ring, rope_freqs,
            n_rot, rope_type, n_ctx_orig, freq_base, freq_scale, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * k_fw_f16  = ggml_cast(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, k_ev_rope, 0, 2, 1, 3)), GGML_TYPE_F16);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, k_fw_f16, lr.evict_k_roped));
    }

    const bool do_flush = allow_state_update && (n_tokens >= 256) && (lr.evict_count >= flush_min);
    if (do_flush) {
        const int64_t T_ev   = lr.evict_count;
        const int64_t h_pos  = lr.evict_head;
        const size_t  kv_b   = size_t(D * H_kv) * sizeof(ggml_fp16_t);
        const size_t  m_b    = sizeof(float);

        ggml_tensor * k_ev_f16 = nullptr;
        ggml_tensor * v_ev_f16 = nullptr;
        ggml_tensor * ms_ev    = nullptr;
        ggml_tensor * mw_ev    = nullptr;

        if (h_pos + T_ev <= R_len) {
            k_ev_f16 = ggml_view_3d(ctx0, lr.evict_k, D, H_kv, T_ev, lr.evict_k->nb[1], lr.evict_k->nb[2], size_t(h_pos) * kv_b);
            v_ev_f16 = ggml_view_3d(ctx0, lr.evict_v, D, H_kv, T_ev, lr.evict_v->nb[1], lr.evict_v->nb[2], size_t(h_pos) * kv_b);
            ms_ev    = ggml_view_1d(ctx0, lr.evict_msys, T_ev, size_t(h_pos) * m_b);
            mw_ev    = ggml_view_1d(ctx0, lr.evict_mws,  T_ev, size_t(h_pos) * m_b);
        } else {
            const int64_t p1 = R_len - h_pos;
            const int64_t p2 = T_ev - p1;
            k_ev_f16 = ggml_concat(ctx0,
                ggml_view_3d(ctx0, lr.evict_k, D, H_kv, p1, lr.evict_k->nb[1], lr.evict_k->nb[2], size_t(h_pos) * kv_b),
                ggml_view_3d(ctx0, lr.evict_k, D, H_kv, p2, lr.evict_k->nb[1], lr.evict_k->nb[2], 0), 2);
            v_ev_f16 = ggml_concat(ctx0,
                ggml_view_3d(ctx0, lr.evict_v, D, H_kv, p1, lr.evict_v->nb[1], lr.evict_v->nb[2], size_t(h_pos) * kv_b),
                ggml_view_3d(ctx0, lr.evict_v, D, H_kv, p2, lr.evict_v->nb[1], lr.evict_v->nb[2], 0), 2);
            ms_ev = ggml_concat(ctx0,
                ggml_view_1d(ctx0, lr.evict_msys, p1, size_t(h_pos) * m_b),
                ggml_view_1d(ctx0, lr.evict_msys, p2, 0), 0);
            mw_ev = ggml_concat(ctx0,
                ggml_view_1d(ctx0, lr.evict_mws,  p1, size_t(h_pos) * m_b),
                ggml_view_1d(ctx0, lr.evict_mws,  p2, 0), 0);
        }

        ggml_tensor * k_flow_f32 = ggml_cast(ctx0, k_ev_f16, GGML_TYPE_F32);
        ggml_tensor * v_flow_f32 = ggml_cast(ctx0, v_ev_f16, GGML_TYPE_F32);
        run_unified_eviction_stream(
            ctx0, gf, lr, k_flow_f32, v_flow_f32, ms_ev, mw_ev, T_ev,
            n_rot, rope_type, n_ctx_orig, freq_base, freq_scale, rope_freqs);

        lr.evict_head  = (lr.evict_head + T_ev) % R_len;
        lr.evict_count = 0;
    }

    if (!lr.pure_bf16 && do_flush) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cast(ctx0, lr.ocean.M2, GGML_TYPE_F16), lr.ocean.M2_f16));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cast(ctx0, lr.ocean.Z2, GGML_TYPE_F16), lr.ocean.Z2_f16));
        lr.m2_dirty = false;
    }

    if (!lr.pure_bf16 && n_tokens == 1 && lr.m2_dirty && lr.ocean_seen > 0.0) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cast(ctx0, lr.ocean.M2, GGML_TYPE_F16), lr.ocean.M2_f16));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cast(ctx0, lr.ocean.Z2, GGML_TYPE_F16), lr.ocean.Z2_f16));
        lr.m2_dirty = false;
    }
    if (!lr.pure_bf16 && n_tokens == 1 && lr.harbor_m2_dirty && lr.harbor_seen > 0.0) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cast(ctx0, lr.harbor.M2, GGML_TYPE_F16), lr.harbor.M2_f16));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cast(ctx0, lr.harbor.Z2, GGML_TYPE_F16), lr.harbor.Z2_f16));
        lr.harbor_m2_dirty = false;
    }

    out_harbor = nullptr;
    out_ocean  = nullptr;
    if (lr.ocean_seen > 0.0 || lr.harbor_seen > 0.0) {
        ggml_tensor * qn_f32  = (q_nope_raw->type == GGML_TYPE_F32) ? q_nope_raw : ggml_cast(ctx0, q_nope_raw, GGML_TYPE_F32);
        ggml_tensor * qn_full = ggml_l2_norm(ctx0, qn_f32, 1e-5f);
        const float s1 = 1.0f / std::sqrt(float(D));
        const float s2 = 0.5f / float(P);

        auto to_gqa = [&](ggml_tensor * x_3d, int64_t dim0) -> ggml_tensor * {
            if (n_tokens == 1) return ggml_reshape_3d(ctx0, x_3d, dim0, n_gqa, H_kv);
            return ggml_reshape_3d(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, x_3d, dim0, n_gqa, H_kv, n_tokens), 0, 1, 3, 2)),
                dim0, n_gqa * n_tokens, H_kv);
        };

        ggml_tensor * qn_s   = ggml_scale(ctx0, to_gqa(qn_full, D), s1);
        ggml_tensor * qn64   = build_extract_nope64(ctx0, qn_f32, H_q, n_tokens);
        ggml_tensor * wc_f32 = (lr.w_compress->type == GGML_TYPE_F32) ? lr.w_compress : ggml_cast(ctx0, lr.w_compress, GGML_TYPE_F32);
        ggml_tensor * q_sub  = ggml_mul_mat(ctx0, wc_f32, qn64);
        ggml_tensor * q_quad = build_tri_4656(ctx0, lr, q_sub, P, H_q, n_tokens);
        ggml_tensor * qq_s   = ggml_scale(ctx0, to_gqa(q_quad, Q_dim), s2);

        if (lr.ocean_seen > 0.0) {
            out_ocean = build_single_poly_read(ctx0, lr.ocean, qn_s, qq_s, D, H_q, H_kv, n_tokens, lr.pure_bf16);
        }
        if (lr.harbor_seen > 0.0) {
            out_harbor = build_single_poly_read(ctx0, lr.harbor, qn_s, qq_s, D, H_q, H_kv, n_tokens, lr.pure_bf16);
        }
    }

    has_beacons = lr.is_seeded;
}

void build_beacon_topk_read(
        ggml_context *          ctx0,
        const GpuLayerContext & lr,
        ggml_tensor  *          q_nope_raw,
        ggml_tensor  *          q_roped_cur,
        int                     n_rot,
        int                     rope_type,
        int                     n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        ggml_tensor  *          rope_freqs,
        float                   kq_scale,
        int64_t                 k_top,
        ggml_tensor  *&         out_bcn_3d,
        ggml_tensor  *&         out_alpha_3d,
        ggml_tensor  *&         out_max_logit) {
    const int64_t D     = lr.n_embd_head;
    const int64_t H_q   = lr.n_head_il;
    const int64_t H_kv  = lr.n_head_kv;
    const int64_t n_gqa = H_q / H_kv;
    const int64_t N_bk  = lr.beacons.beacon_k->ne[1];
    const int64_t K_use = std::max<int64_t>(KKK_SDPA_TOP_K_MIN, std::min<int64_t>(k_top, N_bk));

    // Anchored query rotation at fixed window boundary (4096) to align with anchor_pos = 0..63
    ggml_tensor * q_roped = ggml_rope_ext(ctx0, q_nope_raw, lr.read_anchor_pos, rope_freqs,
        n_rot, rope_type, n_ctx_orig, freq_base, freq_scale, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * q_f16 = (q_roped->type == GGML_TYPE_F16) ? q_roped : ggml_cast(ctx0, q_roped, GGML_TYPE_F16);
    ggml_tensor * q_4d  = ggml_reshape_4d(ctx0, q_f16, D, 1, H_q, 1);
    ggml_tensor * k_4d  = ggml_reshape_4d(ctx0, lr.beacons.beacon_k, D, N_bk, H_kv, 1);

    ggml_tensor * logits = ggml_scale(ctx0, ggml_mul_mat(ctx0, k_4d, q_4d), kq_scale);
    if (lr.beacons.attn_mask != nullptr) {
        logits = ggml_add(ctx0, logits, lr.beacons.attn_mask);
    }
    ggml_tensor * logits_2d = ggml_reshape_2d(ctx0, logits, N_bk, H_q);

    ggml_tensor * top_idx   = ggml_top_k(ctx0, logits_2d, int(K_use));
    ggml_tensor * top_f32   = ggml_cast(ctx0, top_idx, GGML_TYPE_F32);
    ggml_tensor * flat_idx  = ggml_cast(ctx0, ggml_reshape_1d(ctx0, ggml_add(ctx0, top_f32, lr.off_bcn_2d), K_use * H_q), GGML_TYPE_I32);

    ggml_tensor * top_sc_2d = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, logits_2d, 1, N_bk * H_q), flat_idx), K_use, H_q);

    // Stabilized Log-Sum-Exp for system temperature kq_scale = 1 / (sqrt(D) * t_eff)
    ggml_tensor * max_idx_1 = ggml_top_k(ctx0, top_sc_2d, 1);
    ggml_tensor * off_k_2d  = ggml_reshape_2d(ctx0, ggml_scale(ctx0, lr.head_iota16, float(K_use)), 1, H_q);
    ggml_tensor * flat_max  = ggml_cast(ctx0, ggml_reshape_1d(ctx0, ggml_add(ctx0, ggml_cast(ctx0, max_idx_1, GGML_TYPE_F32), off_k_2d), H_q), GGML_TYPE_I32);
    ggml_tensor * max_sc    = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, top_sc_2d, 1, K_use * H_q), flat_max), 1, H_q);
    // Exact Fairway window denominator computed over actual keys in lr.evict_k [D, H_kv, 4096]
    // with the same kq_scale = 1 / (sqrt(D) * t_eff), without heuristic constants
    (void) q_roped_cur;
    ggml_tensor * k_fw_4d   = ggml_reshape_4d(ctx0, lr.evict_k_roped, D, KKK_EVICT_RING_LEN, H_kv, 1);
    ggml_tensor * fw_logits = ggml_reshape_2d(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, k_fw_4d, q_4d), kq_scale), KKK_EVICT_RING_LEN, H_q);

    ggml_tensor * fw_max_i  = ggml_top_k(ctx0, fw_logits, 1);
    ggml_tensor * off_fw_2d = ggml_reshape_2d(ctx0, ggml_scale(ctx0, lr.head_iota16, float(KKK_EVICT_RING_LEN)), 1, H_q);
    ggml_tensor * flat_fw_m = ggml_cast(ctx0, ggml_reshape_1d(ctx0, ggml_add(ctx0, ggml_cast(ctx0, fw_max_i, GGML_TYPE_F32), off_fw_2d), H_q), GGML_TYPE_I32);
    ggml_tensor * max_fw    = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, fw_logits, 1, KKK_EVICT_RING_LEN * H_q), flat_fw_m), 1, H_q);

    ggml_tensor * m_tot     = ggml_add(ctx0, max_fw, ggml_relu(ctx0, ggml_sub(ctx0, max_sc, max_fw)));
    ggml_tensor * exp_bcn   = ggml_exp(ctx0, ggml_sub(ctx0, top_sc_2d, m_tot));
    ggml_tensor * exp_fw    = ggml_exp(ctx0, ggml_sub(ctx0, fw_logits, m_tot));
    ggml_tensor * sum_bcn   = ggml_sum_rows(ctx0, exp_bcn);
    ggml_tensor * sum_fw    = ggml_sum_rows(ctx0, exp_fw);
    ggml_tensor * den_tot   = ggml_add(ctx0, sum_bcn, sum_fw);
    ggml_tensor * w_top     = ggml_div(ctx0, exp_bcn, den_tot);

    (void) n_gqa;
    ggml_tensor * flat_kv_idx = ggml_cast(ctx0, ggml_reshape_1d(ctx0, ggml_add(ctx0, top_f32, lr.off_kv_2d), K_use * H_q), GGML_TYPE_I32);
    ggml_tensor * v_top       = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, lr.beacons.beacon_v, D, N_bk * H_kv), flat_kv_idx), D, K_use, H_q);

    ggml_tensor * v_top_t  = ggml_cont(ctx0, ggml_transpose(ctx0, v_top));
    ggml_tensor * w_3d     = ggml_reshape_3d(ctx0, w_top, K_use, 1, H_q);
    ggml_tensor * out_3d   = ggml_mul_mat(ctx0, v_top_t, w_3d);
    ggml_tensor * alpha_2d = ggml_div(ctx0, sum_bcn, den_tot);
    out_bcn_3d    = ggml_reshape_3d(ctx0, out_3d,   D, H_q, 1);
    out_alpha_3d  = ggml_reshape_3d(ctx0, alpha_2d, 1, H_q, 1);
    out_max_logit = ggml_reshape_3d(ctx0, max_sc,   1, H_q, 1);
}

} // namespace lfm3_kkk
