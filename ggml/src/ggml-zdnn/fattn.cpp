#include "ggml.h"
#include "fattn.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

// DLFLOAT16 has no infinity, so masked scores use the lowest FP16 value, exp of which is still 0
static inline float ggml_zdnn_fattn_mask_value(ggml_fp16_t m) {
    return std::max(GGML_FP16_TO_FP32(m), -65504.0f);
}

// K or V values too large for FP16 are infinity in the KV cache, which zDNN fails to convert
static void ggml_zdnn_fattn_load_kv(zdnn_ztensor & ztensor, ggml_fp16_t * host, int64_t n) {
    if (zdnn_transform_ztensor(&ztensor, host) == ZDNN_OK) {
        return;
    }

    for (int64_t i = 0; i < n; i++) {
        if ((host[i] & 0x7fff) == 0x7c00) {
            host[i]--; // +-infinity to +-65504
        }
    }
    ZDNN_CHECK(zdnn_transform_ztensor(&ztensor, host));
}

bool ggml_zdnn_supports_flash_attn_ext(const ggml_backend_zdnn_device_context * ctx_dev, const ggml_tensor * op) {
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const ggml_tensor * mask = op->src[3];

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) op->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) op->op_params + 2, sizeof(float));

    // sinks, alibi, softcap, sparse k/v sets and k/v row lists are not implemented
    if (op->src[4] != nullptr || op->src[5] != nullptr || ggml_flash_attn_ext_has_bias(op) || max_bias != 0.0f || logit_softcap != 0.0f || ggml_get_op_params_i32(op, 4) != 0) {
        return false;
    }

    if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) {
        return false;
    }

    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) {
        return false;
    }

    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || k->ne[2] != v->ne[2] || q->ne[2] % k->ne[2] != 0) {
        return false;
    }

    // rows are gathered with their strides, but each row has to be contiguous
    if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(ggml_fp16_t) || v->nb[0] != sizeof(ggml_fp16_t)) {
        return false;
    }

    const int64_t max_dim = ctx_dev->max_size;
    const int64_t group   = q->ne[2] / k->ne[2];

    // longer kv runs in tiles, merged with zdnn_reduce which needs NNPA_PARMBLKFORMAT_1
    if (k->ne[1] > max_dim && !ctx_dev->has_parmblkformat_1) {
        return false;
    }

    return q->ne[0] <= max_dim && v->ne[0] <= max_dim && q->ne[2] <= max_dim && group * q->ne[1] <= max_dim;
}

// runs the kv rows [k0, k0 + n_kv) into o_host, with the max score and the max probability of each row if m_host is set
static void ggml_zdnn_fattn_tile(ggml_backend_zdnn_context * ctx, const ggml_tensor * dst, const zdnn_ztensor & q_ztensor, int64_t k0, int64_t n_kv, float * o_host, float * m_host, float * p_host) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t d_k       = q->ne[0];
    const int64_t n_q       = q->ne[1];
    const int64_t n_head    = q->ne[2];
    const int64_t n_head_kv = k->ne[2];
    const int64_t d_v       = v->ne[0];
    const int64_t group     = n_head / n_head_kv;

    const int32_t n_threads = n_q*n_kv >= 65536 ? ctx->n_threads : 1;

    const bool single = n_q == 1;

    const int64_t n_mask = mask ? (single ? n_head_kv*n_kv : n_q*n_kv) : 0;

    ggml_zdnn_pool_alloc<float>       mask_host_alloc(ctx->pool, n_mask);
    ggml_zdnn_pool_alloc<ggml_fp16_t> k_host_alloc(ctx->pool, n_head_kv*n_kv*d_k);
    ggml_zdnn_pool_alloc<ggml_fp16_t> v_host_alloc(ctx->pool, n_head_kv*n_kv*d_v);

    float       * mask_host = mask_host_alloc.get();
    ggml_fp16_t * k_host    = k_host_alloc.get();
    ggml_fp16_t * v_host    = v_host_alloc.get();

    // k and v are [n_head_kv][n_kv][d]
    ggml_zdnn_parallel_for(n_threads, n_head_kv*n_kv, [&](int64_t r_start, int64_t r_end) {
        for (int64_t r = r_start; r < r_end; r++) {
            const int64_t hk = r / n_kv;
            const int64_t ik = r % n_kv + k0;
            memcpy(k_host + r*d_k, (const char *) k->data + ik*k->nb[1] + hk*k->nb[2], d_k*sizeof(ggml_fp16_t));
            memcpy(v_host + r*d_v, (const char *) v->data + ik*v->nb[1] + hk*v->nb[2], d_v*sizeof(ggml_fp16_t));
        }
    });

    zdnn_tensor_desc k_pre_tfm_desc, k_tfm_desc;
    zdnn_tensor_desc v_pre_tfm_desc, v_tfm_desc;
    zdnn_tensor_desc o_pre_tfm_desc, o_tfm_desc;
    zdnn_ztensor     k_ztensor, v_ztensor, o_ztensor;

    ggml_zdnn_pool_alloc<uint8_t> k_ztensor_alloc, v_ztensor_alloc, o_ztensor_alloc;

    if (single) {
        zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &o_pre_tfm_desc, n_head_kv, group, d_v);
    } else {
        zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &o_pre_tfm_desc, n_head, n_q, d_v);
    }
    zdnn_init_pre_transformed_desc(ZDNN_3DS, FP16, &k_pre_tfm_desc, n_head_kv, n_kv, d_k);
    zdnn_init_pre_transformed_desc(ZDNN_3DS, FP16, &v_pre_tfm_desc, n_head_kv, n_kv, d_v);

    ZDNN_CHECK(zdnn_generate_transformed_desc(&k_pre_tfm_desc, &k_tfm_desc));
    ZDNN_CHECK(zdnn_generate_transformed_desc(&v_pre_tfm_desc, &v_tfm_desc));
    ZDNN_CHECK(zdnn_generate_transformed_desc(&o_pre_tfm_desc, &o_tfm_desc));

    ggml_zdnn_init_scratch_ztensor_dlf16(&k_pre_tfm_desc, &k_tfm_desc, &k_ztensor, k_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&k_tfm_desc)));
    ggml_zdnn_init_scratch_ztensor_dlf16(&v_pre_tfm_desc, &v_tfm_desc, &v_ztensor, v_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&v_tfm_desc)));
    ggml_zdnn_init_scratch_ztensor_dlf16(&o_pre_tfm_desc, &o_tfm_desc, &o_ztensor, o_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&o_tfm_desc)));

    ggml_zdnn_fattn_load_kv(k_ztensor, k_host, n_head_kv*n_kv*d_k);
    ggml_zdnn_fattn_load_kv(v_ztensor, v_host, n_head_kv*n_kv*d_v);

    ggml_zdnn_pool_alloc<uint8_t> softmax_save_area(ctx->pool, ZDNN_SOFTMAX_SAVEAREA_SIZE);

    // the max of each row has the same shape as o with one column
    zdnn_tensor_desc r_pre_tfm_desc, r_tfm_desc;
    zdnn_ztensor     m_ztensor, p_ztensor;

    ggml_zdnn_pool_alloc<uint8_t> m_ztensor_alloc, p_ztensor_alloc;

    if (m_host != nullptr) {
        if (single) {
            zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &r_pre_tfm_desc, n_head_kv, group, 1);
        } else {
            zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &r_pre_tfm_desc, n_head, n_q, 1);
        }
        ZDNN_CHECK(zdnn_generate_transformed_desc(&r_pre_tfm_desc, &r_tfm_desc));
        ggml_zdnn_init_scratch_ztensor_dlf16(&r_pre_tfm_desc, &r_tfm_desc, &m_ztensor, m_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&r_tfm_desc)));
        ggml_zdnn_init_scratch_ztensor_dlf16(&r_pre_tfm_desc, &r_tfm_desc, &p_ztensor, p_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&r_tfm_desc)));
    }

    zdnn_tensor_desc s_pre_tfm_desc, s_tfm_desc;
    zdnn_ztensor     s_ztensor, s2_ztensor;

    ggml_zdnn_pool_alloc<uint8_t> s_ztensor_alloc, s2_ztensor_alloc;

    if (single) {
        // the bias of K*Q is the mask row of the query, repeated for every kv head
        zdnn_tensor_desc bias_pre_tfm_desc, bias_tfm_desc;
        zdnn_ztensor     bias_ztensor;

        ggml_zdnn_pool_alloc<uint8_t> bias_ztensor_alloc;

        const zdnn_ztensor * bias = &ggml_zdnn_zero_bias(ctx, n_head_kv, n_kv);
        if (mask != nullptr) {
            const ggml_fp16_t * mask_row = (const ggml_fp16_t *) mask->data;
            for (int64_t hk = 0; hk < n_head_kv; hk++) {
                for (int64_t ik = 0; ik < n_kv; ik++) {
                    mask_host[hk*n_kv + ik] = ggml_zdnn_fattn_mask_value(mask_row[k0 + ik]);
                }
            }

            zdnn_init_pre_transformed_desc(ZDNN_2DS, FP32, &bias_pre_tfm_desc, n_head_kv, n_kv);
            ZDNN_CHECK(zdnn_generate_transformed_desc(&bias_pre_tfm_desc, &bias_tfm_desc));
            ggml_zdnn_init_scratch_ztensor_dlf16(&bias_pre_tfm_desc, &bias_tfm_desc, &bias_ztensor, bias_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&bias_tfm_desc)));
            ZDNN_CHECK(zdnn_transform_ztensor(&bias_ztensor, mask_host));
            bias = &bias_ztensor;
        }

        zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &s_pre_tfm_desc, n_head_kv, group, n_kv);
        ZDNN_CHECK(zdnn_generate_transformed_desc(&s_pre_tfm_desc, &s_tfm_desc));
        ggml_zdnn_init_scratch_ztensor_dlf16(&s_pre_tfm_desc, &s_tfm_desc, &s_ztensor, s_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&s_tfm_desc)));
        ggml_zdnn_init_scratch_ztensor_dlf16(&s_pre_tfm_desc, &s_tfm_desc, &s2_ztensor, s2_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&s_tfm_desc)));

        ZDNN_CHECK(zdnn_matmul_transpose_op(&q_ztensor, &k_ztensor, bias, false, true, MATMUL_OP_ADDITION, &s_ztensor));
        ZDNN_CHECK(zdnn_softmax(&s_ztensor, softmax_save_area.get(), SOFTMAX_ACT_NONE, &s2_ztensor));
        ZDNN_CHECK(zdnn_matmul_op(&s2_ztensor, &v_ztensor, &ggml_zdnn_zero_bias(ctx, n_head_kv, d_v), MATMUL_OP_ADDITION, &o_ztensor));

        if (m_host != nullptr) {
            ZDNN_CHECK(zdnn_reduce(&s_ztensor,  softmax_save_area.get(), REDUCE_OP_MAXIMUM, &m_ztensor));
            ZDNN_CHECK(zdnn_reduce(&s2_ztensor, softmax_save_area.get(), REDUCE_OP_MAXIMUM, &p_ztensor));
        }
    } else {
        zdnn_tensor_desc mask_pre_tfm_desc, mask_tfm_desc;
        zdnn_ztensor     mask_ztensor;

        ggml_zdnn_pool_alloc<uint8_t> mask_ztensor_alloc;

        if (mask != nullptr) {
            ggml_zdnn_parallel_for(n_threads, n_q, [&](int64_t iq_start, int64_t iq_end) {
                for (int64_t iq = iq_start; iq < iq_end; iq++) {
                    const ggml_fp16_t * mask_row = (const ggml_fp16_t *)((const char *) mask->data + iq*mask->nb[1]);
                    for (int64_t ik = 0; ik < n_kv; ik++) {
                        mask_host[iq*n_kv + ik] = ggml_zdnn_fattn_mask_value(mask_row[k0 + ik]);
                    }
                }
            });

            zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &mask_pre_tfm_desc, 1, n_q, n_kv);
            ZDNN_CHECK(zdnn_generate_transformed_desc(&mask_pre_tfm_desc, &mask_tfm_desc));
            ggml_zdnn_init_scratch_ztensor_dlf16(&mask_pre_tfm_desc, &mask_tfm_desc, &mask_ztensor, mask_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&mask_tfm_desc)));
            ZDNN_CHECK(zdnn_transform_ztensor(&mask_ztensor, mask_host));
        }

        zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &s_pre_tfm_desc, 1, n_q, n_kv);
        ZDNN_CHECK(zdnn_generate_transformed_desc(&s_pre_tfm_desc, &s_tfm_desc));
        ggml_zdnn_init_scratch_ztensor_dlf16(&s_pre_tfm_desc, &s_tfm_desc, &s_ztensor, s_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&s_tfm_desc)));
        ggml_zdnn_init_scratch_ztensor_dlf16(&s_pre_tfm_desc, &s_tfm_desc, &s2_ztensor, s2_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&s_tfm_desc)));

        const zdnn_ztensor & k_bias = ggml_zdnn_zero_bias(ctx, 1, n_kv);
        const zdnn_ztensor & v_bias = ggml_zdnn_zero_bias(ctx, 1, d_v);

        zdnn_tensor_desc view_pre_tfm_desc[6];
        zdnn_tensor_desc view_tfm_desc[6];

        for (int64_t h = 0; h < n_head; h++) {
            const zdnn_ztensor q_view = ggml_zdnn_stack_view(&view_pre_tfm_desc[0], &view_tfm_desc[0], q_ztensor, n_head,    h,         1);
            const zdnn_ztensor k_view = ggml_zdnn_stack_view(&view_pre_tfm_desc[1], &view_tfm_desc[1], k_ztensor, n_head_kv, h / group, 1);
            const zdnn_ztensor v_view = ggml_zdnn_stack_view(&view_pre_tfm_desc[2], &view_tfm_desc[2], v_ztensor, n_head_kv, h / group, 1);
            zdnn_ztensor       o_view = ggml_zdnn_stack_view(&view_pre_tfm_desc[3], &view_tfm_desc[3], o_ztensor, n_head,    h,         1);

            s_ztensor.is_transformed  = false;
            s2_ztensor.is_transformed = false;

            ZDNN_CHECK(zdnn_matmul_transpose_op(&q_view, &k_view, &k_bias, false, true, MATMUL_OP_ADDITION, &s_ztensor));

            zdnn_ztensor * scores = &s_ztensor;
            zdnn_ztensor * probs  = &s2_ztensor;
            if (mask != nullptr) {
                ZDNN_CHECK(zdnn_add(&s_ztensor, &mask_ztensor, &s2_ztensor));
                scores = &s2_ztensor;
                probs  = &s_ztensor;
                probs->is_transformed = false;
            }

            ZDNN_CHECK(zdnn_softmax(scores, softmax_save_area.get(), SOFTMAX_ACT_NONE, probs));
            ZDNN_CHECK(zdnn_matmul_op(probs, &v_view, &v_bias, MATMUL_OP_ADDITION, &o_view));

            if (m_host != nullptr) {
                zdnn_ztensor m_view = ggml_zdnn_stack_view(&view_pre_tfm_desc[4], &view_tfm_desc[4], m_ztensor, n_head, h, 1);
                zdnn_ztensor p_view = ggml_zdnn_stack_view(&view_pre_tfm_desc[5], &view_tfm_desc[5], p_ztensor, n_head, h, 1);
                ZDNN_CHECK(zdnn_reduce(scores, softmax_save_area.get(), REDUCE_OP_MAXIMUM, &m_view));
                ZDNN_CHECK(zdnn_reduce(probs,  softmax_save_area.get(), REDUCE_OP_MAXIMUM, &p_view));
            }
        }

        o_ztensor.is_transformed = true;
        m_ztensor.is_transformed = m_host != nullptr;
        p_ztensor.is_transformed = m_host != nullptr;
    }

    ZDNN_CHECK(zdnn_transform_origtensor(&o_ztensor, o_host));

    if (m_host != nullptr) {
        ZDNN_CHECK(zdnn_transform_origtensor(&m_ztensor, m_host));
        ZDNN_CHECK(zdnn_transform_origtensor(&p_ztensor, p_host));
    }
}

void ggml_zdnn_flash_attn_ext(ggml_backend_zdnn_context * ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t d_k       = q->ne[0];
    const int64_t n_q       = q->ne[1];
    const int64_t n_head    = q->ne[2];
    const int64_t n_kv      = k->ne[1];
    const int64_t n_head_kv = k->ne[2];
    const int64_t d_v       = v->ne[0];
    const int64_t group     = n_head / n_head_kv;

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    // kv longer than the max dim runs in tiles of equal size
    const int64_t max_dim   = zdnn_get_nnpa_max_dim_idx_size();
    const int64_t n_tiles   = (n_kv + max_dim - 1) / max_dim;
    const int64_t n_kv_tile = (n_kv + n_tiles - 1) / n_tiles;

    const int32_t n_threads = n_q*n_kv_tile >= 65536 ? ctx->n_threads : 1;

    // one query runs all heads in one call with the mask row as the K*Q bias, more queries run per head and add the mask
    const bool single = n_q == 1;

    const int64_t n_rows = n_head*n_q;

    ggml_zdnn_pool_alloc<float> q_host_alloc(ctx->pool, n_rows*d_k);
    ggml_zdnn_pool_alloc<float> o_host_alloc(ctx->pool, n_rows*d_v);

    float * q_host = q_host_alloc.get();
    float * o_host = o_host_alloc.get();

    // q is [n_head][n_q][d_k] with the scale folded in
    ggml_zdnn_parallel_for(n_threads, n_head, [&](int64_t h_start, int64_t h_end) {
        for (int64_t h = h_start; h < h_end; h++) {
            for (int64_t iq = 0; iq < n_q; iq++) {
                const float * src = (const float *)((const char *) q->data + iq*q->nb[1] + h*q->nb[2]);
                float       * row = q_host + (h*n_q + iq)*d_k;
                for (int64_t i0 = 0; i0 < d_k; i0++) {
                    row[i0] = src[i0] * scale;
                }
            }
        }
    });

    zdnn_tensor_desc q_pre_tfm_desc, q_tfm_desc;
    zdnn_ztensor     q_ztensor;

    ggml_zdnn_pool_alloc<uint8_t> q_ztensor_alloc;

    // a single query keeps the heads of a kv head in one stack, which is the same memory order as one head per stack
    if (single) {
        zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &q_pre_tfm_desc, n_head_kv, group, d_k);
    } else {
        zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &q_pre_tfm_desc, n_head, n_q, d_k);
    }
    ZDNN_CHECK(zdnn_generate_transformed_desc(&q_pre_tfm_desc, &q_tfm_desc));
    ggml_zdnn_init_scratch_ztensor_dlf16(&q_pre_tfm_desc, &q_tfm_desc, &q_ztensor, q_ztensor_alloc.alloc(ctx->pool, zdnn_getsize_ztensor(&q_tfm_desc)));
    ZDNN_CHECK(zdnn_transform_ztensor(&q_ztensor, q_host));

    if (n_tiles == 1) {
        ggml_zdnn_fattn_tile(ctx, dst, q_ztensor, 0, n_kv, o_host, nullptr, nullptr);
    } else {
        // the log-sum-exp of a row is m - log(p), as the max probability of a row is 1/sum(exp(s - m))
        ggml_zdnn_pool_alloc<float> t_host_alloc(ctx->pool, n_rows*d_v);
        ggml_zdnn_pool_alloc<float> m_host_alloc(ctx->pool, n_rows);
        ggml_zdnn_pool_alloc<float> p_host_alloc(ctx->pool, n_rows);
        ggml_zdnn_pool_alloc<float> l_host_alloc(ctx->pool, n_rows);

        float * t_host = t_host_alloc.get();
        float * m_host = m_host_alloc.get();
        float * p_host = p_host_alloc.get();
        float * l_host = l_host_alloc.get();

        for (int64_t it = 0; it < n_tiles; it++) {
            const int64_t k0 = it*n_kv_tile;
            const int64_t nk = std::min(n_kv_tile, n_kv - k0);

            float * out = it == 0 ? o_host : t_host;
            ggml_zdnn_fattn_tile(ctx, dst, q_ztensor, k0, nk, out, m_host, p_host);

            for (int64_t r = 0; r < n_rows; r++) {
                const float l = m_host[r] - logf(p_host[r]);
                if (it == 0) {
                    l_host[r] = l;
                    continue;
                }

                const float l_new = std::max(l_host[r], l) + log1pf(expf(-fabsf(l_host[r] - l)));
                const float s_old = expf(l_host[r] - l_new);
                const float s_new = expf(l - l_new);

                float       * o_row = o_host + r*d_v;
                const float * t_row = t_host + r*d_v;
                for (int64_t i0 = 0; i0 < d_v; i0++) {
                    o_row[i0] = s_old*o_row[i0] + s_new*t_row[i0];
                }
                l_host[r] = l_new;
            }
        }
    }

    // the result is [d_v][n_head][n_q]
    for (int64_t iq = 0; iq < n_q; iq++) {
        for (int64_t h = 0; h < n_head; h++) {
            memcpy((char *) dst->data + h*dst->nb[1] + iq*dst->nb[2], o_host + (h*n_q + iq)*d_v, d_v*sizeof(float));
        }
    }
}
