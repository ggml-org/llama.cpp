#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/norm.cuh"

#include <cstdint>
#include <cstring>

constexpr int gdn_cols_per_warp = 4;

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

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<T, 32, 1, true> for a row of 128 values, with the same order of the sums
template <typename T>
static __device__ __forceinline__ float gdn_rms_norm_scale(const T * row, const int lane, const float eps) {
    const float4 x = rms_norm_load4(row, lane % 32);
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

template <typename T>
static __device__ __forceinline__ float4 gdn_load_f4_aligned(const T * ptr, const int i4) {
    if constexpr (std::is_same_v<T, float>) {
        return ((const float4 *) ptr)[i4];
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const uint2 raw = ((const uint2 *) ptr)[i4];
        nv_bfloat162 lo, hi;
        memcpy(&lo, &raw.x, sizeof(lo));
        memcpy(&hi, &raw.y, sizeof(hi));
        const float2 f0 = ggml_cuda_cast<float2>(lo);
        const float2 f1 = ggml_cuda_cast<float2>(hi);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        const int i = i4 * 4;
        return make_float4(
            ggml_cuda_cast<float>(ptr[i]),
            ggml_cuda_cast<float>(ptr[i + 1]),
            ggml_cuda_cast<float>(ptr[i + 2]),
            ggml_cuda_cast<float>(ptr[i + 3]));
    }
}

template <typename T>
static __device__ __forceinline__ float4 gdn_load_f4_scalar(const T * ptr, const int i4) {
    const int i = i4 * 4;
    return make_float4(
        ggml_cuda_cast<float>(ptr[i]),
        ggml_cuda_cast<float>(ptr[i + 1]),
        ggml_cuda_cast<float>(ptr[i + 2]),
        ggml_cuda_cast<float>(ptr[i + 3]));
}

template <typename T, int vec4_per_lane, int lanes_per_col, bool aligned4>
static __device__ __forceinline__ void gdn_load_row_f4(
        const T * ptr, const int lane_in_col, float4 (&out)[vec4_per_lane]) {
    if constexpr (aligned4) {
#pragma unroll
        for (int r = 0; r < vec4_per_lane; r++) {
            out[r] = gdn_load_f4_aligned(ptr, r * lanes_per_col + lane_in_col);
        }
    } else {
#pragma unroll
        for (int r = 0; r < vec4_per_lane; r++) {
            out[r] = gdn_load_f4_scalar(ptr, r * lanes_per_col + lane_in_col);
        }
    }
}

template <int vec4_per_lane, int lanes_per_col>
static __device__ __forceinline__ void gdn_store_row_f4(
        float * ptr, const int lane_in_col, const bool aligned4, const float4 (&val)[vec4_per_lane]) {
    if (aligned4) {
#pragma unroll
        for (int r = 0; r < vec4_per_lane; r++) {
            ((float4 *) ptr)[r * lanes_per_col + lane_in_col] = val[r];
        }
    } else {
#pragma unroll
        for (int r = 0; r < vec4_per_lane; r++) {
            const int i = (r * lanes_per_col + lane_in_col) * 4;
            ptr[i]     = val[r].x;
            ptr[i + 1] = val[r].y;
            ptr[i + 2] = val[r].z;
            ptr[i + 3] = val[r].w;
        }
    }
}

template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay, int cols_per_warp, bool prologue, bool aligned_qk, int vec4_per_lane, int lanes_per_col>
static __device__ __forceinline__ void gdn_token_loop(
        const T * q, const T * k, const T * v, const float * g, const float * beta,
        float * attn_data, float * state, float4 (&s_shard)[vec4_per_lane],
        int64_t H, int64_t n_tokens,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        uint32_t h_idx, uint32_t sequence, uint32_t iq1, uint32_t iq3,
        int lane, int col_in_warp, int lane_in_col, int col,
        const uint3 neqk1_magic, float scale, int64_t state_slot_stride, int K,
        const gdn_replay_args & rep) {
    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k in registers; q is loaded in the update pass to keep register pressure <= 80
        float4 k_reg[vec4_per_lane];
        gdn_load_row_f4<T, vec4_per_lane, lanes_per_col, aligned_qk>(k_t, lane_in_col, k_reg);

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        [[maybe_unused]] float scale_q = 1.0f;
        if constexpr (prologue) {
            // each step rounds as the op it stands for, to T
            const auto round_t = [](const float x) { return ggml_cuda_cast<float>(ggml_cuda_cast<T>(x)); };
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < vec4_per_lane; r++) {
                k_reg[r].x  = round_t(scale_k * k_reg[r].x);
                k_reg[r].x  = round_t(k_reg[r].x * rep.qk_scale);
                k_reg[r].y  = round_t(scale_k * k_reg[r].y);
                k_reg[r].y  = round_t(k_reg[r].y * rep.qk_scale);
                k_reg[r].z  = round_t(scale_k * k_reg[r].z);
                k_reg[r].z  = round_t(k_reg[r].z * rep.qk_scale);
                k_reg[r].w  = round_t(scale_k * k_reg[r].w);
                k_reg[r].w  = round_t(k_reg[r].w * rep.qk_scale);
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
                    const bool dk_aligned4 = ((rep.st2[0] | rep.st3[0]) & 3) == 0 && ((uintptr_t) rep.st[0] & 15) == 0;
                    gdn_store_row_f4<vec4_per_lane, lanes_per_col>(dk, lane_in_col, dk_aligned4, k_reg);
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < vec4_per_lane; r++) {
                kv_shard += s_shard[r].x * k_reg[r].x + s_shard[r].y * k_reg[r].y
                          + s_shard[r].z * k_reg[r].z + s_shard[r].w * k_reg[r].w;
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float4 q_reg[vec4_per_lane];
            gdn_load_row_f4<T, vec4_per_lane, lanes_per_col, aligned_qk>(q_t, lane_in_col, q_reg);

            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < vec4_per_lane; r++) {
                if constexpr (prologue) {
                    const auto round_t = [](const float x) { return ggml_cuda_cast<float>(ggml_cuda_cast<T>(x)); };
                    q_reg[r].x  = round_t(scale_q * q_reg[r].x);
                    q_reg[r].x  = round_t(q_reg[r].x * rep.qk_scale);
                    q_reg[r].y  = round_t(scale_q * q_reg[r].y);
                    q_reg[r].y  = round_t(q_reg[r].y * rep.qk_scale);
                    q_reg[r].z  = round_t(scale_q * q_reg[r].z);
                    q_reg[r].z  = round_t(q_reg[r].z * rep.qk_scale);
                    q_reg[r].w  = round_t(scale_q * q_reg[r].w);
                    q_reg[r].w  = round_t(q_reg[r].w * rep.qk_scale);
                }
                s_shard[r].x = g_val * s_shard[r].x + k_reg[r].x * delta_col;
                s_shard[r].y = g_val * s_shard[r].y + k_reg[r].y * delta_col;
                s_shard[r].z = g_val * s_shard[r].z + k_reg[r].z * delta_col;
                s_shard[r].w = g_val * s_shard[r].w + k_reg[r].w * delta_col;
                attn_partial += s_shard[r].x * q_reg[r].x + s_shard[r].y * q_reg[r].y
                              + s_shard[r].z * q_reg[r].z + s_shard[r].w * q_reg[r].w;
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            const float4 * g_t4 = (const float4 *) g_t;
            float4 g_reg[vec4_per_lane];
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < vec4_per_lane; r++) {
                const float4 gv = g_t4[r * lanes_per_col + lane_in_col];
                g_reg[r] = make_float4(expf(gv.x), expf(gv.y), expf(gv.z), expf(gv.w));
                kv_shard += g_reg[r].x * s_shard[r].x * k_reg[r].x
                          + g_reg[r].y * s_shard[r].y * k_reg[r].y
                          + g_reg[r].z * s_shard[r].z * k_reg[r].z
                          + g_reg[r].w * s_shard[r].w * k_reg[r].w;
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float4 q_reg[vec4_per_lane];
            gdn_load_row_f4<T, vec4_per_lane, lanes_per_col, aligned_qk>(q_t, lane_in_col, q_reg);

            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < vec4_per_lane; r++) {
                s_shard[r].x = g_reg[r].x * s_shard[r].x + k_reg[r].x * delta_col;
                s_shard[r].y = g_reg[r].y * s_shard[r].y + k_reg[r].y * delta_col;
                s_shard[r].z = g_reg[r].z * s_shard[r].z + k_reg[r].z * delta_col;
                s_shard[r].w = g_reg[r].w * s_shard[r].w + k_reg[r].w * delta_col;
                attn_partial += s_shard[r].x * q_reg[r].x + s_shard[r].y * q_reg[r].y
                              + s_shard[r].z * q_reg[r].z + s_shard[r].w * q_reg[r].w;
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float4 * curr_state4 = (float4 *) (state + target_slot * state_slot_stride + col * S_v);
#pragma unroll
                for (int r = 0; r < vec4_per_lane; r++) {
                    curr_state4[r * lanes_per_col + lane_in_col] = s_shard[r];
                }
            }
        }
    }
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    constexpr int vec4_per_lane = rows_per_lane / 4;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");
    static_assert(rows_per_lane % 4 == 0, "rows_per_lane must be a multiple of 4");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] - seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) - same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    // state tensors and contiguous KDA g rows are 16-byte aligned in ggml-cuda (S_v is a multiple of 16);
    // q, k, and replay buffers may have non-multiple-of-4 strides (e.g. padded views)
    const bool qk_aligned4 = ((sq1 | sq2 | sq3) & 3) == 0
        && (((uintptr_t) q | (uintptr_t) k) & (sizeof(T) * 4 - 1)) == 0;

    float4        s_shard[vec4_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < vec4_per_lane; r++) {
        s_shard[r] = ((const float4 *) curr_state)[r * lanes_per_col + lane_in_col];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;
        const bool pk_aligned4  = ((rep.sk1 | rep.sk2 | rep.sk3) & 3) == 0 && ((uintptr_t) rep.pk & 15) == 0;
        const bool pgb_aligned4 = !KDA || (((rep.sg1 | rep.sg2 | rep.sg3) & 3) == 0 && ((uintptr_t) rep.pgb & 15) == 0);
        const bool rep_aligned4 = pk_aligned4 && pgb_aligned4;

        auto run_replay = [&](auto aligned_tag) {
            constexpr bool rep_vec = decltype(aligned_tag)::value;
            for (int t = 0; t < n_r; t++) {
                const float * k_t      = pk + t * rep.sk2;
                const float   v_col    = pv[t * rep.sv2 + col];
                const float * g_t      = pgb + t * rep.sg2;
                const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

                float4 k_reg[vec4_per_lane];
                gdn_load_row_f4<float, vec4_per_lane, lanes_per_col, rep_vec>(k_t, lane_in_col, k_reg);

                if constexpr (!KDA) {
                    const float g_val = expf(g_t[0]);
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < vec4_per_lane; r++) {
                        kv_shard += s_shard[r].x * k_reg[r].x + s_shard[r].y * k_reg[r].y
                                  + s_shard[r].z * k_reg[r].z + s_shard[r].w * k_reg[r].w;
                    }
                    const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
                    const float delta_col = (v_col - g_val * kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < vec4_per_lane; r++) {
                        s_shard[r].x = g_val * s_shard[r].x + k_reg[r].x * delta_col;
                        s_shard[r].y = g_val * s_shard[r].y + k_reg[r].y * delta_col;
                        s_shard[r].z = g_val * s_shard[r].z + k_reg[r].z * delta_col;
                        s_shard[r].w = g_val * s_shard[r].w + k_reg[r].w * delta_col;
                    }
                } else {
                    float4 g_raw[vec4_per_lane];
                    gdn_load_row_f4<float, vec4_per_lane, lanes_per_col, rep_vec>(g_t, lane_in_col, g_raw);
                    float4 g_reg[vec4_per_lane];
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < vec4_per_lane; r++) {
                        g_reg[r] = make_float4(expf(g_raw[r].x), expf(g_raw[r].y), expf(g_raw[r].z), expf(g_raw[r].w));
                        kv_shard += g_reg[r].x * s_shard[r].x * k_reg[r].x
                                  + g_reg[r].y * s_shard[r].y * k_reg[r].y
                                  + g_reg[r].z * s_shard[r].z * k_reg[r].z
                                  + g_reg[r].w * s_shard[r].w * k_reg[r].w;
                    }
                    const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
                    const float delta_col = (v_col - kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < vec4_per_lane; r++) {
                        s_shard[r].x = g_reg[r].x * s_shard[r].x + k_reg[r].x * delta_col;
                        s_shard[r].y = g_reg[r].y * s_shard[r].y + k_reg[r].y * delta_col;
                        s_shard[r].z = g_reg[r].z * s_shard[r].z + k_reg[r].z * delta_col;
                        s_shard[r].w = g_reg[r].w * s_shard[r].w + k_reg[r].w * delta_col;
                    }
                }
            }
        };

        if (rep_aligned4) {
            run_replay(std::true_type{});
        } else {
            run_replay(std::false_type{});
        }

        if (rep.keep) {
            float4 * state_col4 = (float4 *) (state + col * S_v);
#pragma unroll
            for (int r = 0; r < vec4_per_lane; r++) {
                state_col4[r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    if (qk_aligned4) {
        gdn_token_loop<T, S_v, KDA, keep_rs_t, replay, cols_per_warp, prologue, true, vec4_per_lane, lanes_per_col>(
            q, k, v, g, beta, attn_data, state, s_shard, H, n_tokens,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            h_idx, sequence, iq1, iq3, lane, col_in_warp, lane_in_col, col,
            neqk1_magic, scale, state_slot_stride, K, rep);
    } else {
        gdn_token_loop<T, S_v, KDA, keep_rs_t, replay, cols_per_warp, prologue, false, vec4_per_lane, lanes_per_col>(
            q, k, v, g, beta, attn_data, state, s_shard, H, n_tokens,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            h_idx, sequence, iq1, iq3, lane, col_in_warp, lane_in_col, col,
            neqk1_magic, scale, state_slot_stride, K, rep);
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        float4 * state_col4 = (float4 *) (state + col * S_v);
#pragma unroll
        for (int r = 0; r < vec4_per_lane; r++) {
            state_col4[r * lanes_per_col + lane_in_col] = s_shard[r];
        }
    }
}

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    const auto mma_runs = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = cache.data;
        return ggml_cuda_gdn_mma_supported(device, args);
    };
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  return !mma_runs(float{});
        case GGML_TYPE_BF16: return !mma_runs(nv_bfloat16{});
        default:             return false;
    }
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro) {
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

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const ggml_tensor * q_rows = pro ? pro->q : src_q;
    const ggml_tensor * k_rows = pro ? pro->k : src_k;
    GGML_ASSERT(q_rows->type == src_q->type && k_rows->type == src_q->type);
    const T *     q_d = (const T *) q_rows->data;
    const T *     k_d = (const T *) k_rows->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(q_rows));
    GGML_ASSERT(ggml_is_contiguous_rows(k_rows));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(q_rows, k_rows));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = q_rows->nb[1] / sizeof(T);
    const int64_t sq2 = q_rows->nb[2] / sizeof(T);
    const int64_t sq3 = q_rows->nb[3] / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
