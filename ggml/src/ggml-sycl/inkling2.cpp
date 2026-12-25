#include <initializer_list>

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "inkling2.hpp"
#include "topk-moe.hpp"

// SYCL port of the fused Inkling 2 op chains of ggml-cuda (inkling2.cu, l2_clip in norm.cu, the matchers in fusion.cu).
// The kernels keep the operation order of the unfused graph where it is cheap to do so.

// the situ activation: one work-item per element of a row

static void situ_f32_sycl(const float * gate, const float * up, float * dst, const int ne0, const int ne1, const int ne2,
                          const int nrows, const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1,
                          const int64_t u_s2, const int64_t u_s3, const float * s, const float * b, queue_ptr stream) {
    const float s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
    const float b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];

    const int wg    = 256;
    const int n_col = (ne0 + wg - 1) / wg * wg;

    stream->parallel_for(sycl::nd_range<2>(sycl::range<2>(nrows, n_col), sycl::range<2>(1, wg)), [=](sycl::nd_item<2> it) {
        const int i0 = it.get_global_id(1);
        if (i0 >= ne0) {
            return;
        }
        const int row = it.get_global_id(0);
        const int i1  = row % ne1;
        const int i2  = (row / ne1) % ne2;
        const int i3  = row / (ne1 * ne2);

        const float g = gate[i3 * g_s3 + i2 * g_s2 + i1 * g_s1 + i0];
        const float u = up[i3 * u_s3 + i2 * u_s2 + i1 * u_s1 + i0];

        const float act = s1 * sycl::tanh(s0 * g + b0) + b1;
        const float sig = 1.0f / (1.0f + sycl::exp(-g));
        const float lin = s3 * sycl::tanh(s2 * u + b2) + b3;

        dst[(int64_t) row * ne0 + i0] = (act * sig) * lin;
    });
}

// the L2 clip: one work-group per row, [x*w ->] scale*(x/max(|x|, eps)) + bias [-> *f]

template <bool has_w, bool has_f>
static void l2_clip_f32_sycl(const float * x, const float * w, const float * f, float * dst, const int ncols,
                             const int nrows, const int nchannels, const int nsamples, const int64_t s1, const int64_t s2,
                             const int64_t s3, const int64_t ws1, const int64_t ws2, const int64_t ws3, const int64_t fs2,
                             const int64_t fs3, const float eps, const float scale, const float bias, queue_ptr stream) {
    const int wg = ncols < 1024 ? 2 * WARP_SIZE : 256;

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(nsamples, nchannels, (size_t) nrows * wg), sycl::range<3>(1, 1, wg)),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int sample  = it.get_group(0);
            const int channel = it.get_group(1);
            const int row     = it.get_group(2);
            const int tid     = it.get_local_id(2);

            const float * xc   = x + sample * s3 + channel * s2 + row * s1;
            const float * wc   = has_w ? w + sample * ws3 + channel * ws2 + row * ws1 : nullptr;
            float *       dstc = dst + (((int64_t) sample * nchannels + channel) * nrows + row) * ncols;

            float tmp = 0.0f;
            for (int col = tid; col < ncols; col += wg) {
                const float xi = has_w ? xc[col] * wc[col] : xc[col];
                tmp += xi * xi;
            }
            // a barrier: every read of the row is done before the first write, so dst may be x itself
            tmp = sycl::reduce_over_group(it.get_group(), tmp, sycl::plus<float>());

            const float l2 = sycl::rsqrt(sycl::fmax(tmp, eps * eps));
            const float fc = has_f ? f[sample * fs3 + channel * fs2] : 1.0f;

            for (int col = tid; col < ncols; col += wg) {
                const float xi = has_w ? xc[col] * wc[col] : xc[col];
                const float yi = scale * (l2 * xi) + bias;
                dstc[col]      = has_f ? yi * fc : yi;
            }
        });
}

static void ggml_sycl_op_l2_clip(ggml_backend_sycl_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
                                 const ggml_tensor * l2_norm, const ggml_tensor * scale, const ggml_tensor * f,
                                 ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim] / sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float *       d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int     ne0 = x->ne[0], ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
    const int64_t s1 = x->nb[1] / sizeof(float), s2 = x->nb[2] / sizeof(float), s3 = x->nb[3] / sizeof(float);

    queue_ptr stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_sycl<true, true>(x_d, w_d, f_d, d_d, ne0, ne1, ne2, ne3, s1, s2, s3, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_sycl<true, false>(x_d, w_d, f_d, d_d, ne0, ne1, ne2, ne3, s1, s2, s3, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_sycl<false, true>(x_d, w_d, f_d, d_d, ne0, ne1, ne2, ne3, s1, s2, s3, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_sycl<false, false>(x_d, w_d, f_d, d_d, ne0, ne1, ne2, ne3, s1, s2, s3, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

// the causal short conv: x = [past; cur^T], y = conv(x, w) (+ input-dependent taps per head), dst = s*(cur + y) + b (+ res).
// the K - 1 columns of x that end at token Ts - 1 - slot are the conv state of slot, for the last kw slots.
// a work-item does `run` tokens of a sequence in order, run == Ts lets dst be cur
struct ggml_sycl_short_conv_args {
    const float * past;  // [K - 1, C, S], strides in elements
    int64_t       past_s1;
    int64_t       past_s2;
    const float * cur;   // [C, Ts*S], contiguous
    const float * w;     // [K, C], contiguous
    const float * dyn;   // [K*H, Ts*S] taps or nullptr
    int64_t       dyn_s1;
    int           n_heads;
    const float * res;   // [C, Ts*S], contiguous, or nullptr
    float *       dst;   // [C, Ts*S], contiguous
    float *       state; // [K - 1, slot, C, S], strides in elements
    int64_t       state_slot_s;
    int64_t       state_ch_s;
    int64_t       state_seq_s;
    int           kw;
    int           run;
    int           C;
    int           K;
    int           Ts;
    int           S;
    float         scale;
    float         bias;
};

// one work-item per (channel, run of tokens of one sequence)
// the last K columns of x stay in registers, right-aligned in M = GGML_SYCL_SHORT_CONV_MAX_K slots with zero weights in front, so K needs no template and the sums keep their order
// a work-item reads cur at a token before it writes dst there and never again
template <bool has_dyn, bool has_res>
static void short_conv_f32_sycl(const ggml_sycl_short_conv_args a, queue_ptr stream) {
    constexpr int M = GGML_SYCL_SHORT_CONV_MAX_K;

    const int wg     = 128;
    const int n_runs = (a.Ts + a.run - 1) / a.run;
    const int c_pad  = (a.C + wg - 1) / wg * wg;

    stream->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) a.S * n_runs, c_pad), sycl::range<2>(1, wg)),
                         [=](sycl::nd_item<2> it) {
        const int c = it.get_global_id(1);
        if (c >= a.C) {
            return;
        }
        const int K  = a.K;
        const int K1 = K - 1;

        float wv[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            wv[m] = m >= M - K ? a.w[c * K + m - (M - K)] : 0.0f;
        }

        const int r  = it.get_global_id(0);
        const int s  = r / n_runs;
        const int t0 = (r - s * n_runs) * a.run;
        const int t1 = sycl::min(t0 + a.run, a.Ts);

        const float * pc = a.past + c * a.past_s1 + s * a.past_s2;
        const float * xc = a.cur + (int64_t) s * a.Ts * a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m]        = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1) * a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s * a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts * a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m] * wv[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t * a.dyn_s1 + (c / (a.C / a.n_heads)) * K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y += x[M - 1 - lag] * d[lag];
                    }
                }
            }

            float o = a.scale * (x[M - 1] + y) + a.bias;
            if constexpr (has_res) {
                o = a.res[t * a.C + c] + o;
            }
            a.dst[t * a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts: the conv state of slot Ts - 1 - ts, if it is kept
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts) * a.state_slot_s + c * a.state_ch_s + s * a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    });
}

static void ggml_sycl_op_short_conv(ggml_backend_sycl_context & ctx, const ggml_sycl_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_SYCL_SHORT_CONV_MAX_K);

    queue_ptr stream = ctx.stream();
    if (a.dyn) {
        if (a.res) {
            short_conv_f32_sycl<true, true>(a, stream);
        } else {
            short_conv_f32_sycl<true, false>(a, stream);
        }
    } else {
        if (a.res) {
            short_conv_f32_sycl<false, true>(a, stream);
        } else {
            short_conv_f32_sycl<false, false>(a, stream);
        }
    }
}

// the depth mix: one work-group per (query, token) does the dot products of the B stack rows and of cur with the query, the softmax over the B + 1 rows and the weighted sum, written as [n, Q, T]
// the norm of cur is a scale of its dot product

static void ggml_sycl_op_depth_mix(ggml_backend_sycl_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
                                   bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    constexpr int MAX = GGML_SYCL_DEPTH_MIX_MAX_ROWS;
    constexpr int R   = MAX + 2;  // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur

    const int n = cur->ne[0];
    const int B = stack->ne[1];
    const int T = stack->ne[2];
    const int Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= MAX);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == n && dst->ne[1] == Q && dst->ne[2] == T);

    const float * st_d = (const float *) stack->data;
    const float * cu_d = (const float *) cur->data;
    const float * qu_d = (const float *) query->data;
    float *       ds_d = (float *) dst->data;

    const int64_t stack_s1 = stack->nb[1] / sizeof(float);
    const int64_t stack_s2 = stack->nb[2] / sizeof(float);
    const int64_t cur_s1   = cur->nb[2] / sizeof(float);
    const int64_t query_s1 = query->nb[1] / sizeof(float);

    // decode has few work-groups, so they get 1024 work-items to shorten the two dependent loops over the hidden size
    auto launch = [&](auto wg_c) {
        constexpr int WG = decltype(wg_c)::value;
        constexpr int NW = WG / WARP_SIZE;
        ctx.stream()->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> s_acc(sycl::range<1>(NW * R), cgh);
            cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(T, (size_t) Q * WG), sycl::range<2>(1, WG)),
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int  q    = it.get_group(1);
                const int  t    = it.get_group(0);
                const int  tid  = it.get_local_id(1);
                const auto sg   = it.get_sub_group();
                const int  lane = sg.get_local_linear_id();
                const int  warp = sg.get_group_linear_id();

                const float * qv = qu_d + q * query_s1;
                const float * st = st_d + t * stack_s2;
                const float * xc = cu_d + t * cur_s1;

                float acc[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r] = 0.0f;
                }

                for (int i = tid; i < n; i += WG) {
                    const float qi = qv[i];
#pragma unroll
                    for (int r = 0; r < MAX; ++r) {
                        if (r < B) {
                            acc[r] += st[r * stack_s1 + i] * qi;
                        }
                    }
                    const float xi = xc[i];
                    acc[MAX] += xi * qi;
                    acc[MAX + 1] += xi * xi;
                }

                // B is uniform over the work-group, so the sub-group reductions are not divergent
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < B || r >= MAX) {
                        acc[r] = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (lane == 0) {
                            s_acc[warp * R + r] = acc[r];
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < B || r >= MAX) {
                        acc[r] = 0.0f;
#pragma unroll
                        for (int wi = 0; wi < NW; ++wi) {
                            acc[r] += s_acc[wi * R + r];
                        }
                    }
                }

                const float sc = norm_cur ? sycl::rsqrt(acc[MAX + 1] / n + eps) : 1.0f;

                float mx = scale * (sc * acc[MAX]);
#pragma unroll
                for (int r = 0; r < MAX; ++r) {
                    if (r < B) {
                        acc[r] = scale * acc[r];
                        mx     = sycl::fmax(mx, acc[r]);
                    }
                }

                float p_cur = sycl::exp(scale * (sc * acc[MAX]) - mx);
                float sum   = 0.0f;
#pragma unroll
                for (int r = 0; r < MAX; ++r) {
                    if (r < B) {
                        acc[r] = sycl::exp(acc[r] - mx);
                        sum += acc[r];
                    }
                }
                sum += p_cur;

                const float inv = 1.0f / sum;
#pragma unroll
                for (int r = 0; r < MAX; ++r) {
                    acc[r] *= inv;
                }
                p_cur *= inv * sc;

                for (int i = tid; i < n; i += WG) {
                    float o = 0.0f;
#pragma unroll
                    for (int r = 0; r < MAX; ++r) {
                        if (r < B) {
                            o += acc[r] * st[r * stack_s1 + i];
                        }
                    }
                    o += p_cur * xc[i];
                    ds_d[((int64_t) t * Q + q) * n + i] = o;
                }
            });
        });
    };
    if ((int64_t) T * Q <= 8 && ggml_sycl_info().max_work_group_sizes[ctx.device] >= 1024) {
        launch(std::integral_constant<int, 1024>{});
    } else {
        launch(std::integral_constant<int, 256>{});
    }
}

// the loop controller: gate = w_down . [rms_norm(cur); rms_norm(msg)], dst = cur - tanh(w_forget . gate)*cur + tanh(w_gain . gate)*msg.
// the first kernel has one work-group per (rank row, token), the second one sub-group per (output channel, token)

static void ggml_sycl_op_loop_ctrl(ggml_backend_sycl_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg,
                                   float eps, const ggml_tensor * w_down, const ggml_tensor * w_gain,
                                   const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int n    = cur->ne[0];
    const int T    = cur->ne[1];
    const int rank = w_down->ne[1];

    GGML_ASSERT(cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && gate->nb[0] == sizeof(float) &&
                dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2 * n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n &&
                w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_SYCL_LOOP_CTRL_MAX_TOKENS);

    const float * cur_d = (const float *) cur->data;
    const float * msg_d = (const float *) msg->data;
    const float * wd_d  = (const float *) w_down->data;
    const float * wg_d  = (const float *) w_gain->data;
    const float * wf_d  = (const float *) w_forget->data;
    float *       g_d   = (float *) gate->data;
    float *       dst_d = (float *) dst->data;

    const int64_t cur_s1  = cur->nb[1] / sizeof(float);
    const int64_t msg_s1  = msg->nb[1] / sizeof(float);
    const int64_t wd_s1   = w_down->nb[1] / sizeof(float);
    const int64_t gate_s1 = gate->nb[1] / sizeof(float);
    const int64_t wg_s1   = w_gain->nb[1] / sizeof(float);
    const int64_t wf_s1   = w_forget->nb[1] / sizeof(float);
    const int64_t dst_s1  = dst->nb[1] / sizeof(float);

    queue_ptr stream = ctx.stream();

    {
        constexpr int WG = 256;
        constexpr int NW = WG / WARP_SIZE;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> s_red(sycl::range<1>(NW * 4), cgh);
            cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(T, (size_t) rank * WG), sycl::range<2>(1, WG)),
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int  r    = it.get_group(1);
                const int  t    = it.get_group(0);
                const int  tid  = it.get_local_id(1);
                const auto sg   = it.get_sub_group();
                const int  lane = sg.get_local_linear_id();
                const int  warp = sg.get_group_linear_id();

                const float * xc = cur_d + t * cur_s1;
                const float * xm = msg_d + t * msg_s1;
                const float * wr = wd_d + r * wd_s1;

                float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };  // sum of squares of cur, msg, dot of cur, msg
                for (int i = tid; i < n; i += WG) {
                    const float c = xc[i];
                    const float m = xm[i];
                    v[0] += c * c;
                    v[1] += m * m;
                    v[2] += wr[i] * c;
                    v[3] += wr[n + i] * m;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v[k] = sycl::reduce_over_group(sg, v[k], sycl::plus<float>());
                    if (lane == 0) {
                        s_red[warp * 4 + k] = v[k];
                    }
                }
                sycl::group_barrier(it.get_group());
                if (tid == 0) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[k] = 0.0f;
                        for (int wi = 0; wi < NW; ++wi) {
                            v[k] += s_red[wi * 4 + k];
                        }
                    }
                    g_d[t * gate_s1 + r] = sycl::rsqrt(v[0] / n + eps) * v[2] + sycl::rsqrt(v[1] / n + eps) * v[3];
                }
            });
        });
    }
    {
        constexpr int ROWS = 8;
        const int     n_wg = (n + ROWS - 1) / ROWS;
        stream->parallel_for(sycl::nd_range<2>(sycl::range<2>(T, (size_t) n_wg * ROWS * WARP_SIZE),
                                               sycl::range<2>(1, ROWS * WARP_SIZE)),
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const auto sg   = it.get_sub_group();
            const int  i    = it.get_group(1) * ROWS + sg.get_group_linear_id();
            const int  t    = it.get_group(0);
            const int  lane = sg.get_local_linear_id();
            if (i >= n) {
                return;  // uniform over the sub-group
            }

            const float * gt = g_d + t * gate_s1;

            float g = 0.0f;
            float f = 0.0f;
            for (int k = lane; k < rank; k += WARP_SIZE) {
                const float x = gt[k];
                g += wg_d[i * wg_s1 + k] * x;
                f += wf_d[i * wf_s1 + k] * x;
            }
            g = sycl::reduce_over_group(sg, g, sycl::plus<float>());
            f = sycl::reduce_over_group(sg, f, sycl::plus<float>());

            if (lane == 0) {
                const float c = cur_d[t * cur_s1 + i];
                const float m = msg_d[t * msg_s1 + i];
                const float a = c - sycl::tanh(f) * c;
                dst_d[t * dst_s1 + i] = a + sycl::tanh(g) * m;
            }
        });
    }
}

// the matchers

static bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int try_fuse_l2_clip(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 ||
            (has_w && l2->src[0] != node) || !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 ||
                !can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a work-group reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && tensors_overlap(x, dst)) || (w && tensors_overlap(w, dst)) ||
            (f && tensors_overlap(f, dst))) {
            continue;
        }

        GGML_SYCL_DEBUG("[SYCL] inkling2 fused l2_clip (w %d, f %d) %s\n", has_w, has_f, dst->name);
        ggml_sycl_op_l2_clip(ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int try_fuse_situ(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_VIEW,  GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops) / sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH || nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] ||
        nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) || nd[6]->src[0] != up || nd[7]->src[0] != nd[6] ||
        nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) ||
        up->nb[0] != sizeof(float) || !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) ||
        !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]    = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) ||
        !ggml_sycl_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0),
        ggml_get_op_params_f32(nd[2], 0),
        ggml_get_op_params_f32(nd[6], 0),
        ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1),
        ggml_get_op_params_f32(nd[2], 1),
        ggml_get_op_params_f32(nd[6], 1),
        ggml_get_op_params_f32(nd[8], 1),
    };

    GGML_SYCL_DEBUG("[SYCL] inkling2 fused situ %s\n", nd[9]->name);
    situ_f32_sycl((const float *) gate->data, (const float *) up->data, (float *) nd[9]->data, gate->ne[0], gate->ne[1],
                  gate->ne[2], ggml_nrows(gate), gate->nb[1] / sizeof(float), gate->nb[2] / sizeof(float),
                  gate->nb[3] / sizeof(float), up->nb[1] / sizeof(float), up->nb[2] / sizeof(float),
                  up->nb[3] / sizeof(float), s, b, ctx.stream());
    return n - 1;
}

// the nodes of a fused depth mix
struct ggml_sycl_depth_mix_match {
    const ggml_tensor * stack;
    const ggml_tensor * cur;
    const ggml_tensor * query;
    ggml_tensor *       dst;
    bool                norm_cur;
    float               eps;
    float               scale;
};

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX -> TRANSPOSE -> OUT_PROD
// returns the number of nodes of the chain that starts at node i, 0 if it does not match
static int match_depth_mix(const ggml_cgraph * cgraph, int i, ggml_sycl_depth_mix_match & match) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_OUT_PROD;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 3];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 2];
    ggml_tensor *       op  = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm->src[1];

    if (mm->src[0] != cc || mm->src[1] != (has_rep ? rep : query) || sm->src[0] != mm || sm->src[1] || sm->src[2] ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != sm || op->src[0] != cc || op->src[1] != tr) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm, sm, op }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_SYCL_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 ||
        (!has_rep && T != 1) || op->ne[0] != ne || op->ne[1] != Q || op->ne[2] != T || op->ne[3] != 1 || !ggml_is_contiguous(op)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) ||
        !ggml_sycl_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    match.stack    = stack;
    match.cur      = cur;
    match.query    = query;
    match.dst      = op;
    match.norm_cur = has_norm;
    match.eps      = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    match.scale    = ggml_get_op_params_f32(sm, 0);
    return n;
}

int ggml_sycl_inkling2_depth_mix_nodes(const ggml_cgraph * cgraph, int i) {
    ggml_sycl_depth_mix_match match;
    return match_depth_mix(cgraph, i, match);
}

static int try_fuse_depth_mix(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_sycl_depth_mix_match match;
    const int n = match_depth_mix(cgraph, i, match);
    if (n == 0) {
        return 0;
    }

    GGML_SYCL_DEBUG("[SYCL] inkling2 fused depth_mix (B %d, Q %d, T %d, norm %d) %s\n", (int) match.stack->ne[1],
                    (int) match.query->ne[1], (int) match.cur->ne[2], match.norm_cur, match.dst->name);
    ggml_sycl_op_depth_mix(ctx, match.stack, match.cur, match.norm_cur, match.eps, match.query, match.scale, match.dst);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur), MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD
// the CONCAT inputs are [n, 1, T] views of cur and msg, which may have a row stride
static int try_fuse_loop_ctrl(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT,  GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY,
        GGML_OP_MUL,     GGML_OP_SUB,      GGML_OP_MUL_MAT, GGML_OP_UNARY,   GGML_OP_MUL,     GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops) / sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_VIEW || cc->src[1]->op != GGML_OP_VIEW) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    ggml_tensor *       down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] ||
        nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] || nd[8]->src[1] != down ||
        ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] || nd[10]->src[0] != nd[9] ||
        nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_SYCL_LOOP_CTRL_MAX_TOKENS || cur->nb[0] != sizeof(float) || msg->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(cur, msg) || cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) ||
        !ggml_is_contiguous(dst) || !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    // the kernels read cur and msg, so the views must hold the same elements
    for (const ggml_tensor * v : { cc->src[0], cc->src[1] }) {
        const ggml_tensor * x = v->src[0];
        if (v->data != x->data || v->ne[0] != ne || v->ne[1] != 1 || v->ne[2] != T || v->nb[0] != x->nb[0] ||
            v->nb[2] != x->nb[1]) {
            return 0;
        }
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2 * ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // dst may be cur when both are contiguous: both kernels read each element of cur before it is overwritten
    const bool in_place = ggml_is_contiguous(cur) && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { i + 3, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) ||
        !ggml_sycl_check_fusion_memory_ranges(cgraph, i, n, &outs[0], 1) ||
        !ggml_sycl_check_fusion_memory_ranges(cgraph, i, n, &outs[1], 1, false, in_place ? cur : nullptr) ||
        tensors_overlap(dst, down)) {
        return 0;
    }

    GGML_SYCL_DEBUG("[SYCL] inkling2 fused loop_ctrl (T %d%s) %s\n", (int) T, in_place ? ", in place" : "", dst->name);
    ggml_sycl_op_loop_ctrl(ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, down, dst);
    return n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int try_fuse_short_conv(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7 * GGML_SYCL_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_SYCL_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C * Ts * S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub    = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell   = nullptr;
    int                 st_idx = -1;
    int64_t             kw     = 1;
    int64_t             slot_s = 0;
    int64_t             ch_s   = K1;
    int64_t             seq_s  = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw                    = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS || ggml_get_op_params_f32(ar, 0) != 0.0f ||
            ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar || ggml_get_op_params_f32(sb, 0) != -1.0f ||
            ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) || cs->src[0] != sb || cs->type != GGML_TYPE_I32 ||
            ord->view_src != cs || ord->view_offs != (size_t) (n_slots - kw) * sizeof(int32_t) || kw < 1 ||
            kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] ||
            win->nb[3] != cc->nb[2] || win->view_offs != (size_t) (Ts - (kw - 1)) * sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 ||
            sl->nb[0] != sizeof(float) || sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) ||
            ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1] / sizeof(float);
        ch_s   = sl->nb[2] / sizeof(float);
        seq_s  = sl->nb[3] / sizeof(float);
        add_node(k);      // windows
        add_node(k + 6);  // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell                     = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY || tail->view_src != cc ||
            tail->view_offs != (size_t) Ts * sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail ||
            cpy->src[1] != cell || cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
            cell->ne[0] != K1 * C || ggml_nrows(cell) != S || ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1] / sizeof(float);
        add_node(k);      // tail
        add_node(k + 2);  // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C ||
        out->ne[1] != Ts * S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT ||
                wr->op != GGML_OP_RESHAPE || win->view_src != cc || win->view_offs != (size_t) (K1 - lag) * sizeof(float) ||
                win->ne[0] != Ts || win->ne[1] != C || win->ne[2] != S || win->nb[1] != cc->nb[1] ||
                win->nb[2] != cc->nb[2] || tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts * S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K * n_heads ||
                    n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1;  // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE ||
                add->op != GGML_OP_ADD || tap->view_src != dyn ||
                tap->view_offs != dyn->view_offs + (size_t) lag * sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0] * K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C / n_heads || wr->ne[1] != n_heads || mul->src[0] != wr || mul->src[1] != tap ||
                term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // a work-item reads the residual and cur at a token right before it writes dst there, so dst may be either of them in place when one work-item has the whole sequence
    const bool cur_in_place = cur->data == dst->data;
    // one work-item runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a work-item loads its K - 1 past values into registers before it stores the new ones at the same addresses
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
                              past->nb[1] == (size_t) ch_s * sizeof(float) &&
                              past->nb[2] == (size_t) seq_s * sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && tensors_overlap(resid, dst)) || tensors_overlap(cell, dst) ||
        (resid && tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_sycl_short_conv_args args = {};
    args.past                      = (const float *) past->data;
    args.past_s1                   = past->nb[1] / sizeof(float);
    args.past_s2                   = past->nb[2] / sizeof(float);
    args.cur                       = (const float *) cur->data;
    args.w                         = (const float *) w->data;
    args.dyn                       = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1                    = dyn ? dyn->nb[1] / sizeof(float) : 0;
    args.n_heads                   = n_heads;
    args.res                       = resid ? (const float *) resid->data : nullptr;
    args.dst                       = (float *) dst->data;
    args.state                     = (float *) cell->data;
    args.state_slot_s              = slot_s;
    args.state_ch_s                = ch_s;
    args.state_seq_s               = seq_s;
    args.kw                        = kw;
    args.run                       = one_run ? Ts : 1;
    args.C                         = C;
    args.K                         = K;
    args.Ts                        = Ts;
    args.S                         = S;
    args.scale                     = ggml_get_op_params_f32(sc, 0);
    args.bias                      = ggml_get_op_params_f32(sc, 1);

    GGML_SYCL_DEBUG("[SYCL] inkling2 fused short_conv (K %d, Ts %d, S %d, H %d, kw %d, res %d) %s\n", (int) K, (int) Ts,
                    (int) S, (int) n_heads, (int) kw, resid != nullptr, dst->name);
    ggml_sycl_op_short_conv(ctx, args);
    return n - 1;
}

int ggml_sycl_try_fuse_inkling2(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = try_fuse_short_conv(ctx, cgraph, i)) {
                return n;
            }
            if (int n = try_fuse_loop_ctrl(ctx, cgraph, i)) {
                return n;
            }
            return try_fuse_depth_mix(ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return try_fuse_depth_mix(ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return try_fuse_l2_clip(ctx, cgraph, i);
        case GGML_OP_SCALE:
            return try_fuse_situ(ctx, cgraph, i);
        default:
            return 0;
    }
}
