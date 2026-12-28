#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "ggml.h"
#include "gated_delta_net.hpp"
#include <cmath>

#ifdef GGML_SYCL_SUPPORT_XMX
#    include "grouped-gemm-core.hpp"
#endif

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
#    include <sycl/ext/intel/esimd.hpp>

static void launch_gated_delta_net_esimd(const float *   q,
                                         const float *   k,
                                         const float *   v,
                                         const float *   g,
                                         const float *   beta,
                                         const float *   curr_state,
                                         float *         dst,
                                         float *         state,
                                         int64_t         H,
                                         int64_t         n_tokens,
                                         int64_t         n_seqs,
                                         int64_t         sq1,
                                         int64_t         sq2,
                                         int64_t         sq3,
                                         int64_t         sk1,
                                         int64_t         sk2,
                                         int64_t         sk3,
                                         int64_t         sv1,
                                         int64_t         sv2,
                                         int64_t         sv3,
                                         int64_t         sb1,
                                         int64_t         sb2,
                                         int64_t         sb3,
                                         int64_t         neqk1,
                                         int64_t         rq3,
                                         float           scale,
                                         int64_t         state_slot_stride,
                                         int             K,
                                         dpct::queue_ptr stream) {
    constexpr int S_v = 128;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, (size_t) H, S_v), sycl::range<3>(1, 1, 16)),
        [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            const int col      = it.get_global_id(2);
            const int h_idx    = it.get_group(1);
            const int sequence = it.get_group(0);
            const int iq1      = h_idx % (int) neqk1;
            const int iq3      = sequence / (int) rq3;

            const int64_t    head      = sequence * H + h_idx;
            simd<float, S_v> s         = block_load<float, S_v>(curr_state + head * S_v * S_v + col * S_v);
            float *          state_col = state + head * S_v * S_v + col * S_v;
            float *          attn      = dst + (sequence * n_tokens * H + h_idx) * S_v + col;

            for (int t = 0; t < n_tokens; ++t) {
                const simd<float, S_v> q_t      = block_load<float, S_v>(q + iq3 * sq3 + t * sq2 + iq1 * sq1);
                const simd<float, S_v> k_t      = block_load<float, S_v>(k + iq3 * sk3 + t * sk2 + iq1 * sk1);
                const float            v_val    = v[sequence * sv3 + t * sv2 + h_idx * sv1 + col];
                const int64_t          gb       = sequence * sb3 + t * sb2 + h_idx * sb1;
                const float            g_val    = exp(g[gb]);
                const float            beta_val = beta[gb];

                // kv = S^T k, delta = (v - g kv) beta, S = g S + k delta, attn = S^T q
                const float kv              = reduce<float>(s * k_t, std::plus<>());
                const float delta           = (v_val - g_val * kv) * beta_val;
                s                           = g_val * s + k_t * delta;
                attn[(int64_t) t * S_v * H] = reduce<float>(s * q_t, std::plus<>()) * scale;

                const int slot = (int) n_tokens - 1 - t;
                if (slot < K) {
                    block_store<float, S_v>(state_col + slot * state_slot_stride, s);
                }
            }
        });
}
#endif

// Warps per work-group. 2 is 13% faster than 4 at 4 columns per warp on Arc Pro B70.
static constexpr int gdn_warps = 2;
// State columns per warp when there are enough heads, see launch_gated_delta_net.
static constexpr int gdn_cols_wide = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional (not KDA): store the k, v, g, beta inputs of the new tokens as pending (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};

// C is the number of state columns per warp: a token's q/k shard is loaded once and shared by these columns.
template <int S_v, int C, bool KDA, bool keep_rs_t, bool replay>
void gated_delta_net_sycl(const float *     q,
                          const float *     k,
                          const float *     v,
                          const float *     g,
                          const float *     beta,
                          const float *     curr_state,
                          float *           dst,
                          float *           state,
                          int64_t           H,
                          int64_t           n_tokens,
                          int64_t           sq1,
                          int64_t           sq2,
                          int64_t           sq3,
                          int64_t           sk1,
                          int64_t           sk2,
                          int64_t           sk3,
                          int64_t           sv1,
                          int64_t           sv2,
                          int64_t           sv3,
                          int64_t           sb1,
                          int64_t           sb2,
                          int64_t           sb3,
                          const sycl::uint3 neqk1_magic,
                          const sycl::uint3 rq3_magic,
                          float             scale,
                          int64_t           state_slot_stride,
                          int               K,
                          const gdn_replay_args rep) {
    auto           item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const uint32_t h_idx    = item_ct1.get_group(2);
    const uint32_t sequence = item_ct1.get_group(1);
    // each warp owns C columns, using warp-level primitives to reduce across rows
    const int      lane     = item_ct1.get_local_id(2);
    const int      warp     = item_ct1.get_group(0) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    const int      col0     = warp * C;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_sycl_get_physical_warp_size() < S_v ? ggml_sycl_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    static_assert(S_v % (C * gdn_warps) == 0, "S_v must be a multiple of the columns per work-group");
    static_assert(C <= warp_size, "the attn store puts column c in lane c");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[C][rows_per_lane];
#pragma unroll
    for (int c = 0; c < C; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i   = r * warp_size + lane;
            s_shard[c][r] = curr_state[(col0 + c) * S_v + i];
        }
    }

    if constexpr (replay) {
        // the same state update as the main loop below, without the attention output
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1 + lane;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1 + col0;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = pk[t * rep.sk2 + r * warp_size];
            }

            if constexpr (!KDA) {
                const float g_val = sycl::native::exp(*g_t);
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        kv_shard += s_shard[c][r] * k_reg[r];
                    }
                    const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                    const float delta_col = (pv[t * rep.sv2 + c] - g_val * kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                    }
                }
            } else {
                float g_reg[rows_per_lane];
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    g_reg[r] = sycl::native::exp(g_t[r * warp_size + lane]);
                }
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        kv_shard += g_reg[r] * s_shard[c][r] * k_reg[r];
                    }
                    const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                    const float delta_col = (pv[t * rep.sv2 + c] - kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[c][r] = g_reg[r] * s_shard[c][r] + k_reg[r] * delta_col;
                    }
                }
            }
        }

        if (rep.keep) {
            float * out_col = state + col0 * S_v + lane;
#pragma unroll
            for (int c = 0; c < C; c++) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    out_col[c * S_v + r * warp_size] = s_shard[c][r];
                }
            }
        }
    }

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * qp = q + iq3 * sq3 + iq1 * sq1 + lane;
    const float * kp = k + iq3 * sk3 + iq1 * sk1 + lane;
    const float * vp = v + sequence * sv3 + h_idx * sv1 + col0;
    const float * bp = beta + sequence * sb3 + h_idx * sb1;
    const float * gp = g + (sequence * sb3 + h_idx * sb1) * (KDA ? S_v : 1);

    // q/k of the next token are loaded one iteration ahead to hide the load latency.
    float q_next[rows_per_lane];
    float k_next[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        q_next[r] = qp[r * warp_size];
        k_next[r] = kp[r * warp_size];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float   beta_val = *bp;
        const float * g_t      = gp;
        bp += sb2;
        gp += sb2 * (KDA ? S_v : 1);

        float q_reg[rows_per_lane];
        float k_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            q_reg[r] = q_next[r];
            k_reg[r] = k_next[r];
        }
        if (t + 1 < n_tokens) {
            qp += sq2;
            kp += sk2;
        }
        // Load outside the branch: the last token reads its own row again.
        // A guarded load is 20% slower at 32 heads on Arc Pro B70.
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            q_next[r] = qp[r * warp_size];
            k_next[r] = kp[r * warp_size];
        }

        float v_reg[C];
#pragma unroll
        for (int c = 0; c < C; c++) {
            v_reg[c] = vp[c];
        }
        vp += sv2;

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one work-group per k head writes k, each warp its v columns
                const bool first_wg = item_ct1.get_group(0) == 0 && item_ct1.get_local_id(1) == 0;
                if (first_wg && h_idx < neqk1_magic.z()) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v + lane;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * warp_size] = k_reg[r];
                    }
                }
                if (lane == 0) {
                    float * dv = rep.st[1] + sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col0;
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        dv[c] = v_reg[c];
                    }
                    if (first_wg) {
                        rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = *g_t;
                        rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                    }
                }
            }
        }

        // attn[col] = g * (S^T q)[col] + delta[col] * (k . q), so no reduction waits for delta
        float kq_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kq_shard += k_reg[r] * q_reg[r];
        }
        const float kq = warp_reduce_sum<warp_size>(kq_shard);

        float out_lane = 0.0f;
        if constexpr (!KDA) {
            const float g_val = sycl::native::exp(*g_t);

#pragma unroll
            for (int c = 0; c < C; c++) {
                // x: kv[col] = (S^T k)[col], y: (S^T q)[col]
                sycl::float2 acc(0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    acc.x() += s_shard[c][r] * k_reg[r];
                    acc.y() += s_shard[c][r] * q_reg[r];
                }
                acc = warp_reduce_sum<warp_size>(acc);

                // delta[col] = (v[col] - g * kv[col]) * beta
                const float delta_col = (v_reg[c] - g_val * acc.x()) * beta_val;

                // S[i][col] = g * S[i][col] + k[i] * delta[col]
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                }

                // the reductions broadcast, so lane c already holds column c's result
                out_lane = (lane == c) ? (g_val * acc.y() + delta_col * kq) * scale : out_lane;
            }
        } else {
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = sycl::native::exp(g_t[r * warp_size + lane]);
            }

#pragma unroll
            for (int c = 0; c < C; c++) {
                // x: kv[col] = sum_i g[i] * S[i][col] * k[i], y: sum_i g[i] * S[i][col] * q[i]
                sycl::float2 acc(0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const float gs = g_reg[r] * s_shard[c][r];
                    acc.x() += gs * k_reg[r];
                    acc.y() += gs * q_reg[r];
                }
                acc = warp_reduce_sum<warp_size>(acc);

                // delta[col] = (v[col] - kv[col]) * beta
                const float delta_col = (v_reg[c] - acc.x()) * beta_val;

                // S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = g_reg[r] * s_shard[c][r] + k_reg[r] * delta_col;
                }

                out_lane = (lane == c) ? (acc.y() + delta_col * kq) * scale : out_lane;
            }
        }

        if (lane < C) {
            attn_data[col0 + lane] = out_lane;
        }

        attn_data += S_v * H;


    // Write state back to global memory
        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * slot_col = state + target_slot * state_slot_stride + col0 * S_v + lane;
#pragma unroll
                for (int c = 0; c < C; c++) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        slot_col[c * S_v + r * warp_size] = s_shard[c][r];
                    }
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        float * out_col = state + col0 * S_v + lane;
#pragma unroll
        for (int c = 0; c < C; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                out_col[c * S_v + r * warp_size] = s_shard[c][r];
            }
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay>
static void launch_gated_delta_net(const float *   q_d,
                                   const float *   k_d,
                                   const float *   v_d,
                                   const float *   g_d,
                                   const float *   b_d,
                                   const float *   s_d,
                                   float *         dst_d,
                                   float *         state_d,
                                   int64_t         S_v,
                                   int64_t         H,
                                   int64_t         n_tokens,
                                   int64_t         n_seqs,
                                   int64_t         sq1,
                                   int64_t         sq2,
                                   int64_t         sq3,
                                   int64_t         sk1,
                                   int64_t         sk2,
                                   int64_t         sk3,
                                   int64_t         sv1,
                                   int64_t         sv2,
                                   int64_t         sv3,
                                   int64_t         sb1,
                                   int64_t         sb2,
                                   int64_t         sb3,
                                   int64_t         neqk1,
                                   int64_t         rq3,
                                   float           scale,
                                   int64_t         state_slot_stride,
                                   int             K,
                                   const gdn_replay_args & rep,
                                   dpct::queue_ptr stream) {
    const int warp_size = ggml_sycl_info().devices[ggml_sycl_get_device()].warp_size;

    const sycl::uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const sycl::uint3 rq3_magic   = init_fastdiv_values(rq3);

    auto launch = [&](auto sv_c, auto c_c) {
        constexpr int sv = decltype(sv_c)::value;
        constexpr int C  = decltype(c_c)::value;
        dpct::dim3 grid_dims(H, n_seqs, sv / (C * gdn_warps));
        dpct::dim3 block_dims(warp_size <= sv ? warp_size : sv, gdn_warps, 1);
        stream->parallel_for(sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                             [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 gated_delta_net_sycl<sv, C, KDA, keep_rs_t, replay>(
                                     q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2,
                                     sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                             });
    };
    // gdn_cols_wide columns per warp cut the q/k loads but launch fewer warps, so with few heads 1 column is faster.
    // The 1024-warp switch point is measured on Arc Pro B70.
    auto launch_sv = [&](auto sv_c) {
        if (H * n_seqs * S_v / gdn_cols_wide >= 1024) {
            launch(sv_c, std::integral_constant<int, gdn_cols_wide>{});
        } else {
            launch(sv_c, std::integral_constant<int, 1>{});
        }
    };

    switch (S_v) {
        case 16:  launch_sv(std::integral_constant<int, 16>{});  break;
        case 32:  launch_sv(std::integral_constant<int, 32>{});  break;
        case 64:  launch_sv(std::integral_constant<int, 64>{});  break;
        case 128: launch_sv(std::integral_constant<int, 128>{}); break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

int ggml_sycl_gdn_xmx_combo(const sycl::device & device) {
#ifndef GGML_SYCL_SUPPORT_XMX
    GGML_UNUSED(device);
    return -1;
#else
    if (!g_ggml_sycl_gdn_chunked || g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F16) {
        return -1;
    }
    // F16 8x16x16 (combination 0, Xe2 and newer) or 8x8x16 (combination 4, Xe-HPG)
    const int combos = xmx_device_combos(device);
    return combos & (1 << 0) ? 0 : combos & (1 << 4) ? 4 : -1;
#endif
}

#ifdef GGML_SYCL_SUPPORT_XMX
namespace {

namespace mx = ggml_sycl_xmx::matrix;

// The recurrence S_t = g_t S_{t-1} + k_t d_t^T, d_t = b_t (v_t - g_t S_{t-1}^T k_t), o_t = scale S_t^T q_t
// over a chunk of C tokens, with G_r the gate's log summed over the chunk up to row r and S0 the
// state before it, is (the WY form of the delta rule)
//   (I + A) D = diag(b) V - diag(b e^G) K S0,  A[r][s] = b_r e^(G_r - G_s) k_r.k_s  (s < r)
//   D = U - W S0,  U = (I + A)^-1 diag(b) V,  W = (I + A)^-1 diag(b e^G) K
//   O = scale (diag(e^G) Q S0 + P D),         P[r][s] = e^(G_r - G_s) q_r.k_s      (s <= r)
//   S_C = e^(G_C) S0 + sum_s e^(G_C - G_s) k_s d_s^T
// Build U, W and P for all chunks in parallel. Only the second kernel needs the incoming state.
// Keep the solve and the state in F32. Round the operands of the matrix products to F16. The state update adds
// Kd D in compensated F16 (hi Kd hi D + hi Kd lo D + lo Kd hi D), because its rounding error accumulates in the
// state over all chunks. T diag(b) V, with T = (I + A)^-1, reaches the state through D, so it is compensated the same
// way (hi T hi bV + lo T hi bV + hi T lo bV). W only gets the lo T product.

// Clamp b v, the state and D to the F16 range before they become F16 operands, so an overflow saturates and does
// not put inf or NaN into the recurrent state. The other operands are bounded by 1 (L2-normed q and k, beta <= 1,
// log gate <= 0). NaN stays NaN.
static inline sycl::half gdn_f16(float x) {
    x = x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x;
    return (sycl::half) x;
}

// The F16 rounding error of gdn_f16(x), so gdn_f16(x) + gdn_f16_lo(x) carries about 22 bits of x.
static inline sycl::half gdn_f16_lo(float x) {
    x = x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x;
    return (sycl::half) (x - (float) (sycl::half) x);
}

template <int D> constexpr int gdn_chunk = D / 2;
constexpr int GDN_BLOCK  = 16; // diagonal block size for the triangular solve
constexpr int GDN_XMX_TM = 8;
constexpr int GDN_XMX_TK = 16;
constexpr int GDN_LD     = 4; // rows loaded together
constexpr int GDN_PARTS  = 4; // work-items per state column

struct gdn_chunk_args {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
    int64_t       sq1, sq2, sq3;
    int64_t       sk1, sk2, sk3;
    int64_t       sv1, sv2, sv3;
    int64_t       sb1, sb2, sb3;  // g (scalar) and beta
    int64_t       neqk1;
    int64_t       rq3;
    int64_t       H;
    int64_t       n_tokens;
    int64_t       h0 = 0;  // first value head of this launch
    int64_t       HS = 0;  // value heads of this launch; scratch holds [n_seqs][HS]
    int64_t       TP = 0;  // n_tokens padded to whole chunks
    int64_t       NC = 0;
    float *       decay = nullptr;
    float *       U     = nullptr;
    sycl::half *  Wh    = nullptr;  // -W, [bh][TP][S_v]
    sycl::half *  QK    = nullptr;  // Qe and transposed decayed K, [bh][NC][2 * C * S_v]
    sycl::half *  Ph    = nullptr;  // P,  [bh][NC][C][C]
    sycl::half *  Kl    = nullptr;  // low part of the transposed decayed K, [bh][NC][S_v][C]

    // rows of one head, row t is at t * sq2, t * sk2 or t * sv2. Call once per work-group: the divisions are slow
    const float * qhead(int64_t seq, int64_t h) const { return q + (seq / rq3) * sq3 + (h % neqk1) * sq1; }
    const float * khead(int64_t seq, int64_t h) const { return k + (seq / rq3) * sk3 + (h % neqk1) * sk1; }
    const float * vhead(int64_t seq, int64_t h) const { return v + seq * sv3 + h * sv1; }
    int64_t       gb(int64_t seq, int64_t h, int64_t t) const { return seq * sb3 + t * sb2 + h * sb1; }
};

template <typename T> static auto gdn_lp(T * p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

template <typename T> static auto gdn_gp(T * p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

template <size_t TN> using gdn_acc = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, GDN_XMX_TM, TN>;

template <int K, int stride, size_t TN, typename Group, typename A, typename B>
static inline void gdn_mad(Group sg, gdn_acc<TN> & acc, A a, B b) {
    constexpr int TM = GDN_XMX_TM;
    constexpr int TK = GDN_XMX_TK;
#pragma unroll
    for (int k = 0; k < K; k += TK) {
        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> ma;
        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::ext_intel_packed> mb;
        mx::joint_matrix_load(sg, ma, a + k, stride);
        mx::joint_matrix_load(sg, mb, b + k * TN, TN * 2);
        mx::joint_matrix_mad(sg, acc, ma, mb, acc);
    }
}

// Each group prepares a single chunk of one value head.
template <int S_v, int parts, int SG>
static void gdn_chunk_wy(const gdn_chunk_args a, const sycl::nd_item<3> & it, float * A, float * X, float * sc) {
    constexpr int C    = gdn_chunk<S_v>;
    const int64_t seq  = it.get_group(0);
    const int64_t hl   = it.get_group(1);
    const int64_t h    = a.h0 + hl;
    const int64_t c    = it.get_group(2);
    const int     lid  = it.get_local_id(2);
    constexpr int NI   = parts * S_v;
    const int     col  = lid % S_v;
    const int     r_lo = (lid / S_v) * (C / parts);
    const int     r_hi = r_lo + C / parts;
    const float * q0   = a.qhead(seq, h);
    const float * k0   = a.khead(seq, h);
    const float * v0   = a.vhead(seq, h);
    const int64_t bh   = seq * a.HS + hl;
    const int64_t base = bh * a.TP + c * C;
    float *       G    = sc;          // [C]
    float *       BE   = sc + C;      // [C]

    // Pad the tail with beta = 0 and log gate = 0 to leave the state unchanged.
    if (lid < C) {
        const int64_t t = c * C + lid;
        const int64_t i = a.gb(seq, h, t);
        BE[lid] = t < a.n_tokens ? a.beta[i] : 0.0f;
        G[lid]  = t < a.n_tokens ? a.g[i] : 0.0f;
    }
    sycl::group_barrier(it.get_group());
    if (lid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < C; ++r) {
            sum += G[r];
            G[r] = sum;
        }
        a.decay[bh * a.NC + c] = sycl::exp(sum);
    }

    // Q K^T fits in U. The F32 W tile fits in the two F16 tiles for Qe and Kd.
    float *      Pc = a.U + base * S_v;
    sycl::half * qk = a.QK + 2 * base * S_v;
    float *      W  = (float *) qk;
    {
        constexpr int TM = GDN_XMX_TM;
        constexpr int TN = SG;
        constexpr int TK = GDN_XMX_TK;
        constexpr int NT = (C / TM) * (C / TN);
        static_assert(S_v % TK == 0 && S_v % SG == 0 && C % TN == 0, "whole tiles");
        const auto sg    = ggml_sycl_xmx::sub_group_of<SG>(it);
        const int  sg_id = sg.get_group_id()[0];
        const int  n_sg  = NI / SG;
        // X holds K or Q by row, then K transposed and packed for joint_matrix.
        sycl::half * Rh = (sycl::half *) X;
        sycl::half * Kb = Rh + C * S_v;
        for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
            float kv[GDN_LD];
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int64_t t = c * C + r0 + j;
                kv[j]           = t < a.n_tokens ? k0[t * a.sk2 + col] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int r = r0 + j;
                Rh[r * S_v + col] = (sycl::half) kv[j];
                Kb[(r / TN) * S_v * TN + ((col >> 1) * TN + r % TN) * 2 + (col & 1)] = (sycl::half) kv[j];
            }
        }
        sycl::group_barrier(it.get_group());
        // Reuse the packed K for both K K^T and Q K^T.
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                sycl::group_barrier(it.get_group());
                for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
                    float qv[GDN_LD];
#pragma unroll
                    for (int j = 0; j < GDN_LD; ++j) {
                        const int64_t t = c * C + r0 + j;
                        qv[j]           = t < a.n_tokens ? q0[t * a.sq2 + col] : 0.0f;
                    }
#pragma unroll
                    for (int j = 0; j < GDN_LD; ++j) {
                        Rh[(r0 + j) * S_v + col] = (sycl::half) qv[j];
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            for (int tile = sg_id; tile < NT; tile += n_sg) {
                const int mt = tile / (C / TN);
                const int nt = tile % (C / TN);
                gdn_acc<TN> acc;
                mx::joint_matrix_fill(sg, acc, 0.0f);
                gdn_mad<S_v, S_v>(sg, acc, gdn_lp(Rh + mt * TM * S_v), gdn_lp(Kb + nt * S_v * TN));
                if (pass == 0) {
                    mx::joint_matrix_store(sg, acc, gdn_lp(A + mt * TM * C + nt * TN), C, mx::layout::row_major);
                } else {
                    mx::joint_matrix_store(sg, acc, gdn_gp(Pc + mt * TM * C + nt * TN), C, mx::layout::row_major);
                }
            }
        }
        sycl::group_barrier(it.get_group());
        for (int idx = lid; idx < C * C; idx += NI) {
            const int     r  = idx / C;
            const int     s  = idx - r * C;
            const int64_t tr = c * C + r;
            float         av = 0.0f, pv = 0.0f;
            if (s <= r && tr < a.n_tokens) {
                const float dec = sycl::exp(G[r] - G[s]);
                if (s < r) {
                    av = BE[r] * dec * A[idx];
                }
                pv = dec * Pc[idx];
            }
            A[idx] = av;
            a.Ph[(bh * a.NC + c) * C * C + idx] = (sycl::half) pv;
        }
        sycl::group_barrier(it.get_group());
    }

    {
        // Invert I + A in 16 x 16 blocks to limit serial forward substitution to 15 steps.
        constexpr int TM = GDN_XMX_TM;
        constexpr int TN = SG;
        constexpr int TK = GDN_XMX_TK;
        constexpr int B  = GDN_BLOCK;
        constexpr int NB = C / B;
        constexpr int NR = 2 * S_v / TN;  // column tiles of [U | W]
        static_assert(C % B == 0 && C % TK == 0, "whole blocks");
        const auto sg    = ggml_sycl_xmx::sub_group_of<SG>(it);
        const int  sg_id = sg.get_group_id()[0];
        const int  n_sg  = NI / SG;

        float * T = X;          // [C][C]
        float * M = X + C * C;  // [NB - 1][B][B], A_ik T_kj summed over k
        for (int idx = lid; idx < C * C; idx += NI) {
            T[idx] = 0.0f;
        }
        sycl::group_barrier(it.get_group());
        // One work-item per column, independent of the matrix sub-group size.
        if (lid < C) {
            const int o = (lid / B) * B;
            const int j = lid % B;
            for (int r = j; r < B; ++r) {
                float v = r == j ? 1.0f : 0.0f;
                for (int q = j; q < r; ++q) {
                    v -= A[(o + r) * C + o + q] * T[(o + q) * C + o + j];
                }
                T[(o + r) * C + o + j] = v;
            }
        }
        sycl::group_barrier(it.get_group());
        // T_ij = -T_ii sum_{k = j}^{i - 1} A_ik T_kj. Process blocks in order of increasing i - j.
        for (int d = 1; d < NB; ++d) {
            const int n_el = (NB - d) * B * B;
            for (int idx = lid; idx < n_el; idx += NI) {
                const int bj = idx / (B * B);
                const int bi = bj + d;
                const int r  = (idx % (B * B)) / B;
                const int cc = idx % B;
                float     m  = 0.0f;
                for (int q = bj * B; q < bi * B; ++q) {
                    m += A[(bi * B + r) * C + q] * T[q * C + bj * B + cc];
                }
                M[idx] = m;
            }
            sycl::group_barrier(it.get_group());
            for (int idx = lid; idx < n_el; idx += NI) {
                const int bj = idx / (B * B);
                const int bi = bj + d;
                const int r  = (idx % (B * B)) / B;
                const int cc = idx % B;
                float     v  = 0.0f;
                for (int q = 0; q <= r; ++q) {
                    v -= T[(bi * B + r) * C + bi * B + q] * M[bj * B * B + q * B + cc];
                }
                T[(bi * B + r) * C + bj * B + cc] = v;
            }
            sycl::group_barrier(it.get_group());
        }
        // Reuse A for the F16 inverse and its rounding error.
        sycl::half * Th = (sycl::half *) A;
        sycl::half * Tl = Th + C * C;
        for (int idx = lid; idx < C * C; idx += NI) {
            Th[idx] = (sycl::half) T[idx];
            Tl[idx] = (sycl::half) (T[idx] - (float) Th[idx]);
        }
        sycl::group_barrier(it.get_group());
        // [b v | b e^G k] as the packed B operand, [NR][C / 2][TN][2]
        sycl::half * Rb = (sycl::half *) X;
        // The F16 rounding error of b v, packed the same way. It uses the space of Kl, which is written last.
        sycl::half * Vl = a.Kl + base * S_v;
        for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
            float bv[GDN_LD], bk[GDN_LD];
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int64_t t = c * C + r0 + j;
                const bool    in = t < a.n_tokens;
                bv[j] = in ? v0[t * a.sv2 + col] : 0.0f;
                bk[j] = in ? k0[t * a.sk2 + col] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int   r  = r0 + j;
                const int   n1 = S_v + col;
                const int   iv = (col / TN) * C * TN + ((r >> 1) * TN + col % TN) * 2 + (r & 1);
                const float x  = BE[r] * bv[j];
                Rb[iv] = gdn_f16(x);
                Vl[iv] = gdn_f16_lo(x);
                Rb[(n1 / TN) * C * TN + ((r >> 1) * TN + n1 % TN) * 2 + (r & 1)] =
                    (sycl::half) (BE[r] * sycl::exp(G[r]) * bk[j]);
            }
        }
        sycl::group_barrier(it.get_group());
        for (int tile = sg_id; tile < (C / TM) * NR; tile += n_sg) {
            const int mt = tile / NR;
            const int nt = tile % NR;
            gdn_acc<TN> acc;
            mx::joint_matrix_fill(sg, acc, 0.0f);
            gdn_mad<C, C>(sg, acc, gdn_lp(Th + mt * TM * C), gdn_lp(Rb + nt * C * TN));
            gdn_mad<C, C>(sg, acc, gdn_lp(Tl + mt * TM * C), gdn_lp(Rb + nt * C * TN));
            if (nt < S_v / TN) {
                gdn_mad<C, C>(sg, acc, gdn_lp(Th + mt * TM * C), gdn_gp(Vl + nt * C * TN));
            }
            float * out = (nt < S_v / TN ? a.U + base * S_v + nt * TN : W + (nt - S_v / TN) * TN) + mt * TM * S_v;
            mx::joint_matrix_store(sg, acc, gdn_gp(out), S_v, mx::layout::row_major);
        }
        sycl::group_barrier(it.get_group());
        for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
            float w[GDN_LD];
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                w[j] = W[(r0 + j) * S_v + col];
            }
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                a.Wh[(base + r0 + j) * S_v + col] = (sycl::half) -w[j];
            }
        }
        sycl::group_barrier(it.get_group());
    }

    {
        // All reads of W are complete. Store Qe and the transposed decayed keys.
        sycl::half * kd = qk + C * S_v + col * C;
        sycl::half * kl = a.Kl + base * S_v + col * C;
        for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
            float qv[GDN_LD], kv[GDN_LD];
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int64_t t  = c * C + r0 + j;
                const bool    in = t < a.n_tokens;
                qv[j] = in ? q0[t * a.sq2 + col] : 0.0f;
                kv[j] = in ? k0[t * a.sk2 + col] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int r = r0 + j;
                const float      kdv = sycl::exp(G[C - 1] - G[r]) * kv[j];
                const sycl::half kdh = kdv;
                qk[r * S_v + col]    = (sycl::half) (sycl::exp(G[r]) * qv[j]);
                kd[r]                = kdh;
                kl[r]                = (sycl::half) (kdv - (float) kdh);
            }
        }
    }
}

// Each ESIMD work-item owns MR rows of a 16-column state tile. The two packed
// right operands live in SLM so all four products can use the fused GEMM K loop.
template <int MR> struct gdn_plain {
    using elem = sycl::half;
    static constexpr int qk = GROUPED_GEMM_QK;
    static constexpr bool plain = true;
    struct raw { grouped_gemm_esimd::simd<uint32_t, MR * 16> q; };
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & sl, int kb, int) {
        r.q = sl.template rows<16>({0, 64, 0}, kb, 0);
    }
};

template <int MR> using gdn_core = grouped_gemm_core<gdn_plain<MR>, sycl::half, grouped_gemm_arch<ggml_sycl_xmx::xe2, MR>, 1, 1, false>;

template <int K, int MR>
static ESIMD_INLINE void gdn_product(gdn_core<MR> & core, const sycl::half * a, uint32_t b) {
    constexpr int steps = K / GROUPED_GEMM_QK;
    grouped_gemm_esimd::slice<MR, ggml_sycl_xmx::xe2> sl = { (const uint8_t *) a, MR, steps, MR * steps, 0, false, 64 };
#pragma unroll
    for (int kb = 0; kb < steps; ++kb) {
        core.step(sl, grouped_gemm_slm_b{ b }, 16, K, 0, kb);
    }
}

static ESIMD_INLINE void gdn_pack(uint32_t offset, grouped_gemm_esimd::simd<float, 8 * 16> values) {
    using namespace sycl::ext::intel::esimd;
    // saturate like gdn_f16
    values.merge(simd<float, 8 * 16>(65504.0f), values > 65504.0f);
    values.merge(simd<float, 8 * 16>(-65504.0f), values < -65504.0f);
    simd<sycl::half, 128> packed;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        packed.select<16, 2>((r / 2) * 32 + r % 2) = values.select<16, 1>(r * 16);
    }
    slm_block_store<uint32_t, 64>(offset, packed.bit_cast_view<uint32_t>());
}

// The F16 rounding error of the values gdn_pack stores, packed the same way.
static ESIMD_INLINE void gdn_pack_lo(uint32_t offset, grouped_gemm_esimd::simd<float, 8 * 16> values) {
    using namespace sycl::ext::intel::esimd;
    values.merge(simd<float, 8 * 16>(65504.0f), values > 65504.0f);
    values.merge(simd<float, 8 * 16>(-65504.0f), values < -65504.0f);
    simd<float, 8 * 16> hi = simd<sycl::half, 8 * 16>(values);
    gdn_pack(offset, values - hi);
}

template <int D, int MR>
static void gdn_advance_core(dpct::queue_ptr stream, gdn_chunk_args a, int64_t n_seqs, const float * curr_state,
                             float * dst, float * state, float scale) {
    constexpr int C = gdn_chunk<D>;
    constexpr int N = 16;
    constexpr int threads = D / MR;
    static_assert(D % MR == 0 && C % MR == 0 && D >= C && MR % 8 == 0, "whole state and residual tiles");
    stream->parallel_for(sycl::nd_range<1>(n_seqs * a.HS * (D / N) * threads, threads),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            if constexpr (!grouped_gemm_built<grouped_gemm_xe2>()) {
                return;
            }
            constexpr uint32_t delta    = D * N * sizeof(sycl::half);
            constexpr uint32_t delta_lo = (D + C) * N * sizeof(sycl::half);
            slm_init<(D + 2 * C) * N * sizeof(sycl::half)>();
            const int row = it.get_local_id(0) * MR;
            const int col = (it.get_group(0) % (D / N)) * N;
            const int64_t bh = it.get_group(0) / (D / N);
            const int64_t seq = bh / a.HS;
            const int64_t h = a.h0 + bh % a.HS;
            const int64_t start = ((seq * a.H + h) * D + col) * D + row;

            // Keep the recurrent state in registers, transposed from the cache.
            gdn_core<MR> s;
            s.init(C / GROUPED_GEMM_QK);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                simd<float, MR> column = block_load<float, MR>(curr_state + start + j * D, element_aligned_tag{});
#pragma unroll
                for (int g = 0; g < MR / 8; ++g) {
                    s.acc[g][0].template select<8, N>(j) = column.template select<8, 1>(g * 8);
                }
            }
            for (int64_t c = 0; c < a.NC; ++c) {
                const int64_t base = bh * a.TP + c * C;
                const sycl::half * qk = a.QK + 2 * base * D;
#pragma unroll
                for (int g = 0; g < MR / 8; ++g) {
                    gdn_pack((row + g * 8) * N * sizeof(sycl::half), s.acc[g][0]);
                }
                barrier();
                if (row < C) {
                    // D = U - W S
                    gdn_core<MR> d;
                    d.init(D / GROUPED_GEMM_QK);
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        d.acc[r / 8][0].template select<N, 1>((r % 8) * N) =
                            block_load<float, N>(a.U + (base + row + r) * D + col);
                    }
                    gdn_product<D, MR>(d, a.Wh + (base + row) * D, 0);
#pragma unroll
                    for (int g = 0; g < MR / 8; ++g) {
                        gdn_pack(delta + (row + g * 8) * N * sizeof(sycl::half), d.acc[g][0]);
                        gdn_pack_lo(delta_lo + (row + g * 8) * N * sizeof(sycl::half), d.acc[g][0]);
                    }
                }
                barrier();
                if (row < C) {
                    // O = Qe S + P D
                    gdn_core<MR> o;
                    o.init((D + C) / GROUPED_GEMM_QK);
                    gdn_product<D, MR>(o, qk + row * D, 0);
                    gdn_product<C, MR>(o, a.Ph + ((bh * a.NC + c) * C + row) * C, delta);
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        const int64_t t = c * C + row + r;
                        if (t < a.n_tokens) {
                            simd<float, N> y = o.acc[r / 8][0].template select<N, 1>((r % 8) * N);
                            block_store<float, N>(dst + ((seq * a.n_tokens + t) * a.H + h) * D + col, y * scale);
                        }
                    }
                }
                // S = exp(G) S + Kd D, compensated
                const float decay = a.decay[bh * a.NC + c];
#pragma unroll
                for (int g = 0; g < MR / 8; ++g) {
                    s.acc[g][0] *= decay;
                }
                gdn_product<C, MR>(s, qk + C * D + row * C, delta);
                gdn_product<C, MR>(s, qk + C * D + row * C, delta_lo);
                gdn_product<C, MR>(s, a.Kl + base * D + row * C, delta);
                barrier();
            }
#pragma unroll
            for (int j = 0; j < N; ++j) {
                block_store<float, MR>(state + start + j * D, s.column(j), element_aligned_tag{});
            }
        });
}

// Each group advances one column tile of a head through all chunks.
template <int S_v, int SG>
static void gdn_advance(dpct::queue_ptr stream, gdn_chunk_args a, int64_t n_seqs, const float * curr_state,
                        float * dst, float * state, float scale) {
    constexpr int C    = gdn_chunk<S_v>;
    constexpr int TN   = SG;
    constexpr int TM   = GDN_XMX_TM;
    constexpr int TK   = GDN_XMX_TK;
    constexpr int n_sg = 16;
    constexpr int NI   = n_sg * SG;
    static_assert(S_v % TK == 0 && C % TK == 0 && C % TM == 0 && S_v % TM == 0, "whole tiles");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1>      Sf(S_v * TN, cgh);  // the state columns, f32, [S_v][TN]
        sycl::local_accessor<sycl::half, 1> Sh(S_v * TN, cgh);  // the same, f16 packed B operand
        sycl::local_accessor<float, 1>      Df(C * TN, cgh);    // d of the chunk, [C][TN]
        sycl::local_accessor<sycl::half, 1> Dh(C * TN, cgh);    // the same, f16 packed B operand
        sycl::local_accessor<sycl::half, 1> Dl(C * TN, cgh);    // its f16 rounding error, packed the same way
        sycl::local_accessor<float, 1>      Of(C * TN, cgh);    // outputs of the chunk, [C][TN]
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(n_seqs, a.HS, (size_t) (S_v / TN) * NI), sycl::range<3>(1, 1, NI)),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(ggml_sycl_xmx::hw_sub_group_size(SG))]] {
                if constexpr (!xmx_built<SG>()) {
                    return;
                }
                const auto    sg    = ggml_sycl_xmx::sub_group_of<SG>(it);
                const int     sg_id = sg.get_group_id()[0];
                const int     lid   = it.get_local_linear_id();
                const int64_t seq   = it.get_group(0);
                const int64_t h     = a.h0 + it.get_group(1);
                const int     j0    = it.get_group(2) * TN;
                const int64_t bh    = seq * a.HS + it.get_group(1);
                const int64_t gbh   = seq * a.H + h;
                const auto    wg    = it.get_group();

                const auto sf_p = Sf.get_multi_ptr<sycl::access::decorated::no>();
                const auto sh_p = Sh.get_multi_ptr<sycl::access::decorated::no>();
                const auto df_p = Df.get_multi_ptr<sycl::access::decorated::no>();
                const auto dh_p = Dh.get_multi_ptr<sycl::access::decorated::no>();
                const auto dl_p = Dl.get_multi_ptr<sycl::access::decorated::no>();
                const auto of_p = Of.get_multi_ptr<sycl::access::decorated::no>();

                // state column j of s0 is S0[:, j]: element i at col * S_v + i
                const int64_t in_base = gbh * S_v * S_v;
                for (int idx = lid; idx < S_v * TN; idx += NI) {
                    const int i = idx / TN;
                    const int n = idx % TN;
                    Sf[idx]     = curr_state[in_base + (int64_t) (j0 + n) * S_v + i];
                }
                sycl::group_barrier(wg);

                for (int64_t c = 0; c < a.NC; ++c) {
                    const int64_t base = bh * a.TP + c * C;

                    // Pack adjacent rows in pairs for the B operand.
                    for (int idx = lid; idx < S_v * TN; idx += NI) {
                        const int i = idx / TN;
                        const int n = idx % TN;
                        Sh[((i >> 1) * TN + n) * 2 + (i & 1)] = gdn_f16(Sf[idx]);
                    }
                    sycl::group_barrier(wg);

                    // D = U + (-W) S0
                    for (int mt = sg_id; mt < C / TM; mt += n_sg) {
                        gdn_acc<TN> acc;
                        mx::joint_matrix_load(sg, acc, gdn_gp(a.U + (base + mt * TM) * S_v + j0), S_v, mx::layout::row_major);
                        gdn_mad<S_v, S_v>(sg, acc, gdn_gp(a.Wh + (base + mt * TM) * S_v), sh_p);
                        mx::joint_matrix_store(sg, acc, df_p + mt * TM * TN, TN, mx::layout::row_major);
                    }
                    sycl::group_barrier(wg);

                    for (int idx = lid; idx < C * TN; idx += NI) {
                        const int r = idx / TN;
                        const int n = idx % TN;
                        Dh[((r >> 1) * TN + n) * 2 + (r & 1)] = gdn_f16(Df[idx]);
                        Dl[((r >> 1) * TN + n) * 2 + (r & 1)] = gdn_f16_lo(Df[idx]);
                    }
                    sycl::group_barrier(wg);

                    // O = Qe S0 + P D
                    for (int mt = sg_id; mt < C / TM; mt += n_sg) {
                        gdn_acc<TN> acc;
                        mx::joint_matrix_fill(sg, acc, 0.0f);
                        gdn_mad<S_v, S_v>(sg, acc, gdn_gp(a.QK + (2 * base + mt * TM) * S_v), sh_p);
                        gdn_mad<C, C>(sg, acc, gdn_gp(a.Ph + (bh * a.NC + c) * C * C + mt * TM * C), dh_p);
                        mx::joint_matrix_store(sg, acc, of_p + mt * TM * TN, TN, mx::layout::row_major);
                    }
                    sycl::group_barrier(wg);

                    const float eg = a.decay[bh * a.NC + c];
                    for (int idx = lid; idx < C * TN; idx += NI) {
                        const int     r = idx / TN;
                        const int     n = idx % TN;
                        const int64_t t = c * C + r;
                        if (t < a.n_tokens) {
                            dst[((seq * a.n_tokens + t) * a.H + h) * S_v + j0 + n] = Of[idx] * scale;
                        }
                    }
                    for (int idx = lid; idx < S_v * TN; idx += NI) {
                        Sf[idx] *= eg;
                    }
                    sycl::group_barrier(wg);

                    // S_C = e^(G_C) S0 + Kd D, compensated
                    for (int mt = sg_id; mt < S_v / TM; mt += n_sg) {
                        gdn_acc<TN> acc;
                        mx::joint_matrix_load(sg, acc, sf_p + mt * TM * TN, TN, mx::layout::row_major);
                        gdn_mad<C, C>(sg, acc, gdn_gp(a.QK + (2 * base + C) * S_v + mt * TM * C), dh_p);
                        gdn_mad<C, C>(sg, acc, gdn_gp(a.QK + (2 * base + C) * S_v + mt * TM * C), dl_p);
                        gdn_mad<C, C>(sg, acc, gdn_gp(a.Kl + base * S_v + mt * TM * C), dh_p);
                        mx::joint_matrix_store(sg, acc, sf_p + mt * TM * TN, TN, mx::layout::row_major);
                    }
                    sycl::group_barrier(wg);
                }

                for (int idx = lid; idx < S_v * TN; idx += NI) {
                    const int i = idx / TN;
                    const int n = idx % TN;
                    state[gbh * S_v * S_v + (int64_t) (j0 + n) * S_v + i] = Sf[idx];
                }
            });
    });
}

template <int S_v, int parts, int SG>
static void gdn_prepare(dpct::queue_ptr stream, gdn_chunk_args a, int64_t n_seqs) {
    constexpr int C  = gdn_chunk<S_v>;
    constexpr int NI = S_v * parts;
    static_assert(C * C + (C - GDN_BLOCK) * GDN_BLOCK <= C * S_v, "inverse and block sums fit in X");
    static_assert(C % (parts * GDN_LD) == 0, "whole row groups");
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> A(C * C, cgh);
        sycl::local_accessor<float, 1> X(C * S_v, cgh);
        sycl::local_accessor<float, 1> sc(2 * C, cgh);
        const sycl::nd_range<3> range(sycl::range<3>(n_seqs, a.HS, a.NC * NI), sycl::range<3>(1, 1, NI));
        cgh.parallel_for(range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(ggml_sycl_xmx::hw_sub_group_size(SG))]] {
            if constexpr (xmx_built<SG>()) {
                gdn_chunk_wy<S_v, parts, SG>(a, it, A.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             X.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             sc.get_multi_ptr<sycl::access::decorated::no>().get());
            }
        });
    });
}

template <int S_v>
static bool gdn_chunked(ggml_backend_sycl_context & ctx, gdn_chunk_args a, int64_t n_seqs, const float * s_d,
                        float * dst_d, float * state_d, float scale) {
    constexpr int C   = gdn_chunk<S_v>;
    const int64_t bh  = n_seqs * a.H;

    // Both kernels distribute work over value heads and sequences. Short prompts favor the recurrent kernel.
    // On B60 the recurrent kernel stays competitive longest at 6-11 independent heads.
    const int min_tokens = bh <= 5 || bh >= 24 ? 320 : bh >= 12 ? 448 : 1024;
    if (a.n_tokens < min_tokens) {
        return false;
    }

    const auto stream = ctx.stream();
    const auto & info = ggml_sycl_info();
    if (info.devices[ctx.device].smpbo < (C * C + C * S_v + 2 * C) * sizeof(float) ||
        info.max_work_group_sizes[ctx.device] < S_v * GDN_PARTS) {
        return false;
    }

    const sycl_device_info & dev = info.devices[ctx.device];
    if (dev.gdn_xmx_combo < 0) {
        return false;
    }

    a.NC = (a.n_tokens + C - 1) / C;
    a.TP = a.NC * C;

    // Limit pool scratch to 176 MiB plus one float per chunk. Process the heads in equal slices that fit.
    constexpr int64_t token_bytes = S_v * sizeof(float) + (4 * S_v + C) * sizeof(sycl::half);
    const int64_t     max_heads   = (int64_t(176) << 20) / (token_bytes * n_seqs * a.TP);
    if (max_heads < 1) {
        return false;
    }
    const int64_t n_slices = (a.H + max_heads - 1) / max_heads;
    const int64_t HS       = (a.H + n_slices - 1) / n_slices;

    const int64_t rows = n_seqs * HS * a.TP;
    ggml_sycl_pool_alloc<float> u(ctx.pool(), rows * S_v + n_seqs * HS * a.NC);
    ggml_sycl_pool_alloc<sycl::half> hs(ctx.pool(), rows * (4 * S_v + C));
    a.U     = u.get();
    a.decay = a.U + rows * S_v;
    a.Wh    = hs.get();
    a.QK    = a.Wh + rows * S_v;
    a.Ph    = a.QK + 2 * rows * S_v;
    a.Kl    = a.Ph + rows * C;

    for (a.h0 = 0; a.h0 < a.H; a.h0 += HS) {
        a.HS = std::min(HS, a.H - a.h0);
        const int64_t sbh = n_seqs * a.HS;
        xmx_visit_combo(dev.gdn_xmx_combo, [&](auto tile) {
            constexpr int SG = decltype(tile)::SG;
            gdn_prepare<S_v, GDN_PARTS, SG>(stream, a, n_seqs);
            if constexpr (SG == 16 && grouped_gemm_built<grouped_gemm_xe2>()) {
                if (dev.gdn_fused_core) {
                    // More independent heads allow a thread to process more rows per load of B.
                    const int mr = S_v == 128 ? (sbh >= 32 ? 32 : sbh >= 16 ? 16 : 8) : (sbh >= 48 ? 16 : 8);
                    if (S_v == 128 && mr == 32) {
                        gdn_advance_core<S_v, 32>(stream, a, n_seqs, s_d, dst_d, state_d, scale);
                    } else if (mr == 16) {
                        gdn_advance_core<S_v, 16>(stream, a, n_seqs, s_d, dst_d, state_d, scale);
                    } else {
                        gdn_advance_core<S_v, 8>(stream, a, n_seqs, s_d, dst_d, state_d, scale);
                    }
                    return;
                }
            }
            gdn_advance<S_v, SG>(stream, a, n_seqs, s_d, dst_d, state_d, scale);
        });
    }
    return true;
}
} // namespace
#endif

static void ggml_sycl_op_gated_delta_net_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              const ggml_sycl_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    // k can have its own layout (a permuted or padded view), only its rows must be contiguous
    const int64_t sk1 = nbk1 / sizeof(float);
    const int64_t sk2 = nbk2 / sizeof(float);
    const int64_t sk3 = nbk3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    dpct::queue_ptr stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> dst tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pk = dst->src[6];
    gdn_replay_args     rep    = {};
    if (src_pk != nullptr) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];
        const ggml_tensor * src_nr  = dst->src[9];

        GGML_ASSERT(K == 1);
        GGML_ASSERT(src_pv != nullptr && src_pgb != nullptr && src_nr != nullptr);
        GGML_ASSERT(src_pk->type == GGML_TYPE_F32 && src_pv->type == GGML_TYPE_F32 && src_pgb->type == GGML_TYPE_F32);
        GGML_ASSERT(src_nr->type == GGML_TYPE_I32 && ggml_is_contiguous(src_nr) && ggml_nelements(src_nr) == n_seqs);
        GGML_ASSERT(src_pk->nb[0] == sizeof(float) && src_pv->nb[0] == sizeof(float) && src_pgb->nb[0] == sizeof(float));

        rep.pk     = (const float *) src_pk->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) src_nr->data;
        rep.sk1    = src_pk->nb[1] / sizeof(float);
        rep.sk2    = src_pk->nb[2] / sizeof(float);
        rep.sk3    = src_pk->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        for (int i = 0; i < 4; ++i) {
            rep.st[i]  = cache != nullptr ? cache->in_dst[i] : nullptr;
            rep.st2[i] = cache != nullptr ? cache->in_nb2[i] : 0;
            rep.st3[i] = cache != nullptr ? cache->in_nb3[i] : 0;
        }
    }

#ifdef GGML_SYCL_SUPPORT_XMX
    if (src_pk == nullptr && !keep_rs && !kda && (S_v == 128 || S_v == 64) && n_tokens > 1) {
        gdn_chunk_args a = { q_d, k_d, v_d, g_d, b_d, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3,
                             sb1, sb2, sb3, neqk1, rq3, H, n_tokens };
        if (S_v == 128 ? gdn_chunked<128>(ctx, a, n_seqs, s_d, dst_d, state_d, scale) :
                         gdn_chunked<64>(ctx, a, n_seqs, s_d, dst_d, state_d, scale)) {
            return;
        }
    }
#endif

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if (src_pk == nullptr && !kda && S_v == 128 && g_ggml_sycl_enable_esimd && state_slot_stride % 4 == 0 && (uintptr_t) state_d % 16 == 0) {
        launch_gated_delta_net_esimd(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs, sq1, sq2, sq3,
                                     sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        return;
    }
#endif

#define GDN_LAUNCH(KDA, KEEP, REPLAY)                                                                  \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, S_v, H, n_tokens, \
                                              n_seqs, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3,  \
                                              scale, state_slot_stride, K, rep, stream)

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pk != nullptr) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pk != nullptr) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
}

void ggml_sycl_op_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_sycl_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/dst->src[6] != nullptr ? 10 : 6);
    ggml_sycl_op_gated_delta_net(ctx, dst);
}

void ggml_sycl_op_gated_delta_net_fused_cache(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              ggml_sycl_gated_delta_net_fused_cache cache) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/dst->src[6] != nullptr ? 10 : 6);
    ggml_sycl_op_gated_delta_net_impl(ctx, dst, &cache);
}
