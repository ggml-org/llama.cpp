#include "htp-lower.h"

#include "htp-common.h"
#include "htp-kparams.h"
#include "htp-opnode.h"

#include <algorithm>
#include <cstring>
#include <vector>

bool htp_rows_stride(const int64_t * ne, const size_t * nb, size_t * stride) {
    size_t s = 0, next = 0;
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (ne[i] == 1) continue;
        if (s == 0) { s = nb[i]; next = s * ne[i]; continue; }
        if (nb[i] != next) return false;
        next *= ne[i];
    }
    *stride = s ? s : nb[1];
    return true;
}

bool htp_matmul_can_collapse(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    size_t s1, sd;
    return (dst->op == GGML_OP_MUL_MAT || dst->op == GGML_OP_ADD ||
            dst->op == GGML_OP_GLU || dst->op == GGML_OP_MUL) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] * src1->ne[3] > 1 &&
           src1->nb[0] == ggml_type_size(src1->type) && htp_rows_stride(src1->ne, src1->nb, &s1) &&
           dst->nb[0] == ggml_type_size(dst->type) && htp_rows_stride(dst->ne, dst->nb, &sd);
}

bool htp_matmul_add_can_collapse(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst
) {
    if (!htp_matmul_can_collapse(src0, src1, dst)) {
        return false;
    }
    const int64_t src2_nrows = src2->ne[1] * src2->ne[2] * src2->ne[3];
    if (src2_nrows == 1) {
        return true;
    }
    size_t s2;
    return src2->nb[0] == ggml_type_size(src2->type) &&
           ggml_are_same_shape(src2, dst) &&
           htp_rows_stride(src2->ne, src2->nb, &s2);
}

ggml_tensor htp_tensor_collapse_rows(const struct ggml_tensor * t) {
    size_t stride = 0;
    htp_rows_stride(t->ne, t->nb, &stride);
    ggml_tensor c = *t;
    c.ne[1] = t->ne[1] * t->ne[2] * t->ne[3];
    c.ne[2] = 1;
    c.ne[3] = 1;
    c.nb[1] = stride;
    c.nb[2] = c.nb[1] * c.ne[1];
    c.nb[3] = c.nb[2];
    return c;
}

// Collapse contiguous dims of elementwise ops so that rows fill at least one HVX vector
static void htp_collapse_dims(struct ggml_tensor ** tensors, size_t n_tensors, size_t elem_size, uint32_t n_hvx) {
    for (size_t t = 0; t < n_tensors; t++) {
        if (tensors[t]->nb[0] != elem_size) {
            return;
        }
        if (t > 0 && !ggml_are_same_shape(tensors[0], tensors[t])) {
            return;
        }
    }

    struct ggml_tensor * t0 = tensors[0];

    while (t0->ne[1] > 1 || t0->ne[2] > 1 || t0->ne[3] > 1) {
        const size_t row_size = (size_t) t0->ne[0] * elem_size;
        bool rows_contig = true;
        for (size_t t = 0; t < n_tensors; t++) {
            if (tensors[t]->nb[1] != (size_t) tensors[t]->ne[0] * elem_size) {
                rows_contig = false;
                break;
            }
        }
        bool all_ne1_one = true;
        for (size_t t = 0; t < n_tensors; t++) {
            if (tensors[t]->ne[1] != 1) {
                all_ne1_one = false;
                break;
            }
        }
        const bool can_merge = all_ne1_one ||
                               (rows_contig && (t0->ne[0] == 1 || (row_size < 128 && row_size * t0->ne[1] <= 2048)));
        if (!can_merge) {
            break;
        }
        for (size_t t = 0; t < n_tensors; t++) {
            tensors[t]->ne[0] *= tensors[t]->ne[1];
            tensors[t]->ne[1]  = tensors[t]->ne[2];
            tensors[t]->ne[2]  = tensors[t]->ne[3];
            tensors[t]->ne[3]  = 1;
            tensors[t]->nb[1]  = tensors[t]->nb[2];
            tensors[t]->nb[2]  = tensors[t]->nb[3];
            tensors[t]->nb[3]  = tensors[t]->nb[2] * tensors[t]->ne[2];
        }
    }

    // ne1 too big to merge in full: merge it in chunks of k rows (k divides ne1)
    const size_t row_size = (size_t) t0->ne[0] * elem_size;
    bool rows_contig = true;
    for (size_t t = 0; t < n_tensors; t++) {
        if (tensors[t]->nb[1] != row_size) {
            rows_contig = false;
            break;
        }
    }
    if (t0->ne[1] > 1 && row_size < 128 && rows_contig) {
        int64_t k = 2048 / row_size;
        while (k > 1 && t0->ne[1] % k != 0) {
            k--;
        }
        if (k > 1) {
            for (size_t t = 0; t < n_tensors; t++) {
                tensors[t]->ne[0] *= k;
                tensors[t]->ne[1] /= k;
                tensors[t]->nb[1] *= k;
            }
        }
    }

    // nrows too small to saturate HVX units: split ne0 into k rows (k divides ne0)
    const size_t   row_size_curr = (size_t) t0->ne[0] * elem_size;
    const uint32_t nrows         = (uint32_t) (t0->ne[1] * t0->ne[2] * t0->ne[3]);
    rows_contig = true;
    for (size_t t = 0; t < n_tensors; t++) {
        if (tensors[t]->ne[1] != 1 && tensors[t]->nb[1] != row_size_curr) {
            rows_contig = false;
            break;
        }
    }
    if (nrows < n_hvx && rows_contig && row_size_curr >= 4096) {
        const size_t vec_elems = 128 / elem_size;
        int64_t k = std::max<int64_t>(row_size_curr / 16384, (n_hvx * 4 + nrows - 1) / nrows);
        k = std::min<int64_t>(k, row_size_curr / 2048);
        while (k > 1 && t0->ne[0] % (k * vec_elems) != 0) {
            k--;
        }
        if (k > 1) {
            for (size_t t = 0; t < n_tensors; t++) {
                tensors[t]->ne[0] /= k;
                tensors[t]->ne[1] *= k;
                tensors[t]->nb[1]  = tensors[t]->ne[0] * elem_size;
            }
        }
    }
}

bool htp_dsv4_hc_pre_can_collapse(
    const struct ggml_tensor * x,
    const struct ggml_tensor * weights,
    const struct ggml_tensor * dst
) {
    const auto is_valid_type = [](const ggml_tensor * t) {
        return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && t->nb[0] == ggml_type_size(t->type);
    };
    if (!is_valid_type(x) || !is_valid_type(weights) || !is_valid_type(dst)) {
        return false;
    }
    if (x->ne[1] != 4 || dst->ne[0] != x->ne[0]) {
        return false;
    }

    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;
    const int64_t x_tokens = x->ne[2] * x->ne[3];
    const int64_t d_tokens = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int64_t w_tokens = gated ? (weights->ne[2] * weights->ne[3]) : (weights->ne[1] * weights->ne[2] * weights->ne[3]);

    if (x_tokens != d_tokens || x_tokens != w_tokens) {
        return false;
    }

    if (x->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        (gated ? (weights->ne[3] == 1) : (weights->ne[2] == 1 && weights->ne[3] == 1))) {
        return false;
    }

    if (x->ne[3] > 1 && x->nb[3] != x->ne[2] * x->nb[2]) return false;

    if (dst->ne[2] > 1 && dst->nb[2] != dst->ne[1] * dst->nb[1]) return false;
    if (dst->ne[3] > 1 && dst->nb[3] != dst->ne[2] * dst->nb[2]) return false;

    if (gated) {
        if (weights->ne[3] > 1 && weights->nb[3] != weights->ne[2] * weights->nb[2]) return false;
    } else {
        if (weights->ne[2] > 1 && weights->nb[2] != weights->ne[1] * weights->nb[1]) return false;
        if (weights->ne[3] > 1 && weights->nb[3] != weights->ne[2] * weights->nb[2]) return false;
    }

    return true;
}

void htp_dsv4_hc_pre_collapse_tensors(
    const struct ggml_tensor * x,
    const struct ggml_tensor * weights,
    const struct ggml_tensor * dst,
    struct ggml_tensor * x_c,
    struct ggml_tensor * w_c,
    struct ggml_tensor * d_c
) {
    const int64_t n_tokens = x->ne[2] * x->ne[3];
    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;

    *x_c = *x;
    x_c->ne[2] = n_tokens;
    x_c->ne[3] = 1;
    x_c->nb[3] = x_c->ne[2] * x_c->nb[2];

    *d_c = *dst;
    d_c->ne[1] = n_tokens;
    d_c->ne[2] = 1;
    d_c->ne[3] = 1;
    d_c->nb[2] = d_c->ne[1] * d_c->nb[1];
    d_c->nb[3] = d_c->nb[2];

    *w_c = *weights;
    if (gated) {
        w_c->ne[2] = n_tokens;
        w_c->ne[3] = 1;
        w_c->nb[3] = w_c->ne[2] * w_c->nb[2];
    } else {
        w_c->ne[1] = n_tokens;
        w_c->ne[2] = 1;
        w_c->ne[3] = 1;
        w_c->nb[2] = w_c->ne[1] * w_c->nb[1];
        w_c->nb[3] = w_c->nb[2];
    }
}

bool htp_dsv4_hc_post_can_collapse(
    const struct ggml_tensor * x,
    const struct ggml_tensor * residual,
    const struct ggml_tensor * post,
    const struct ggml_tensor * comb,
    const struct ggml_tensor * dst
) {
    const auto is_valid_type = [](const ggml_tensor * t) {
        return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && t->nb[0] == ggml_type_size(t->type);
    };
    if (!is_valid_type(x) || !is_valid_type(residual) || !is_valid_type(post) || !is_valid_type(dst)) {
        return false;
    }
    if (comb && !is_valid_type(comb)) {
        return false;
    }
    if (residual->ne[0] != x->ne[0] || residual->ne[1] != 4 || dst->ne[0] != x->ne[0] || dst->ne[1] != 4 || post->ne[0] != 4) {
        return false;
    }
    if (comb && (comb->ne[0] != 4 || comb->ne[1] != 4)) {
        return false;
    }

    const int64_t x_tokens = x->ne[1] * x->ne[2] * x->ne[3];
    const int64_t r_tokens = residual->ne[2] * residual->ne[3];
    const int64_t p_tokens = post->ne[1] * post->ne[2] * post->ne[3];
    const int64_t d_tokens = dst->ne[2] * dst->ne[3];
    if (x_tokens != r_tokens || x_tokens != p_tokens || x_tokens != d_tokens) {
        return false;
    }
    if (comb && (comb->ne[2] * comb->ne[3] != x_tokens)) {
        return false;
    }

    if (x->ne[2] == 1 && x->ne[3] == 1 &&
        residual->ne[3] == 1 &&
        post->ne[2] == 1 && post->ne[3] == 1 &&
        dst->ne[3] == 1 &&
        (!comb || comb->ne[3] == 1)) {
        return false;
    }

    if (x->ne[2] > 1 && x->nb[2] != x->ne[1] * x->nb[1]) return false;
    if (x->ne[3] > 1 && x->nb[3] != x->ne[2] * x->nb[2]) return false;

    if (residual->ne[3] > 1 && residual->nb[3] != residual->ne[2] * residual->nb[2]) return false;
    if (dst->ne[3] > 1 && dst->nb[3] != dst->ne[2] * dst->nb[2]) return false;

    if (post->ne[2] > 1 && post->nb[2] != post->ne[1] * post->nb[1]) return false;
    if (post->ne[3] > 1 && post->nb[3] != post->ne[2] * post->nb[2]) return false;

    if (comb && comb->ne[3] > 1 && comb->nb[3] != comb->ne[2] * comb->nb[2]) return false;

    return true;
}

void htp_dsv4_hc_post_collapse_tensors(
    const struct ggml_tensor * x,
    const struct ggml_tensor * residual,
    const struct ggml_tensor * post,
    const struct ggml_tensor * comb,
    const struct ggml_tensor * dst,
    struct ggml_tensor * x_c,
    struct ggml_tensor * r_c,
    struct ggml_tensor * p_c,
    struct ggml_tensor * c_c,
    struct ggml_tensor * d_c
) {
    const int64_t n_tokens = x->ne[1] * x->ne[2] * x->ne[3];

    *x_c = *x;
    x_c->ne[1] = n_tokens;
    x_c->ne[2] = 1;
    x_c->ne[3] = 1;
    x_c->nb[2] = x_c->ne[1] * x_c->nb[1];
    x_c->nb[3] = x_c->nb[2];

    *r_c = *residual;
    r_c->ne[2] = n_tokens;
    r_c->ne[3] = 1;
    r_c->nb[3] = r_c->ne[2] * r_c->nb[2];

    *d_c = *dst;
    d_c->ne[2] = n_tokens;
    d_c->ne[3] = 1;
    d_c->nb[3] = d_c->ne[2] * d_c->nb[2];

    *p_c = *post;
    p_c->ne[1] = n_tokens;
    p_c->ne[2] = 1;
    p_c->ne[3] = 1;
    p_c->nb[2] = p_c->ne[1] * p_c->nb[1];
    p_c->nb[3] = p_c->nb[2];

    if (comb && c_c) {
        *c_c = *comb;
        c_c->ne[2] = n_tokens;
        c_c->ne[3] = 1;
        c_c->nb[3] = c_c->ne[2] * c_c->nb[2];
    }
}

static bool htp_lightning_indexer_can_collapse_stream(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst
) {
    if (q->ne[3] <= 1 || k->ne[3] != 1) {
        return false;
    }
    const bool q_ok   = (q->nb[3] == (size_t) q->ne[2] * q->nb[2]);
    const bool dst_ok = (dst->ne[3] == q->ne[3] && dst->ne[2] == 1 && dst->ne[1] == q->ne[2] &&
                         dst->nb[3] == (size_t) dst->ne[1] * dst->nb[1]);
    const bool w_ok   = (w->ne[3] == q->ne[3] && w->ne[2] == 1 && w->ne[1] == q->ne[2] &&
                         w->nb[3] == (size_t) w->ne[1] * w->nb[1]) ||
                        (w->ne[3] == 1 && w->ne[1] == q->ne[2] * q->ne[3]);
    const bool m_ok   = (m->ne[3] == q->ne[3] && m->ne[2] == 1 && m->ne[1] == q->ne[2] &&
                         m->nb[3] == (size_t) m->ne[1] * m->nb[1]) ||
                        (m->ne[3] == 1 && m->ne[1] == q->ne[2] * q->ne[3]);
    return q_ok && dst_ok && w_ok && m_ok;
}

bool htp_lightning_indexer_can_collapse(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst
) {
    const bool can_collapse_k = (k->ne[1] > 1 && k->ne[2] == 1);
    return can_collapse_k || htp_lightning_indexer_can_collapse_stream(q, k, w, m, dst);
}

void htp_lightning_indexer_collapse_tensors(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst,
    struct ggml_tensor * q_c,
    struct ggml_tensor * k_c,
    struct ggml_tensor * w_c,
    struct ggml_tensor * m_c,
    struct ggml_tensor * dst_c
) {
    *q_c   = *q;
    *k_c   = *k;
    *w_c   = *w;
    *m_c   = *m;
    *dst_c = *dst;

    if (k->ne[1] > 1 && k->ne[2] == 1) {
        k_c->ne[2] = k->ne[1];
        k_c->ne[1] = 1;
        k_c->nb[1] = k->nb[1];
        k_c->nb[2] = k->nb[1];
        k_c->nb[3] = k->nb[2];
    }

    if (htp_lightning_indexer_can_collapse_stream(q, k, w, m, dst)) {
        const int64_t n_tokens_collapsed = (int64_t) q->ne[2] * q->ne[3];

        q_c->ne[2] = n_tokens_collapsed;
        q_c->ne[3] = 1;
        q_c->nb[3] = (size_t) q_c->ne[2] * q_c->nb[2];

        if (w->ne[3] == q->ne[3]) {
            w_c->ne[1] = n_tokens_collapsed;
            w_c->ne[3] = 1;
            w_c->nb[2] = (size_t) w_c->ne[1] * w_c->nb[1];
            w_c->nb[3] = w_c->nb[2];
        }

        dst_c->ne[1] = n_tokens_collapsed;
        dst_c->ne[3] = 1;
        dst_c->nb[2] = (size_t) dst_c->ne[1] * dst_c->nb[1];
        dst_c->nb[3] = dst_c->nb[2];

        if (m->ne[3] == q->ne[3] && m->ne[1] == q->ne[2]) {
            m_c->ne[1] = n_tokens_collapsed;
            m_c->ne[3] = 1;
            m_c->nb[2] = (size_t) m_c->ne[1] * m_c->nb[1];
            m_c->nb[3] = m_c->nb[2];
        }
    }
}

static void htp_collapse_opnode_tensors(
    uint32_t n_hvx,
    const htp_opnode & node,
    ggml_tensor (& in_mat)[HTP_OP_MAX_INPUTS],
    ggml_tensor (& out_mat)[HTP_OP_MAX_OUTPUTS],
    bool (& in_dirty)[HTP_OP_MAX_INPUTS],
    bool (& out_dirty)[HTP_OP_MAX_OUTPUTS]
) {
    const size_t n_in  = node.inputs.size();
    const size_t n_out = node.outputs.size();

    auto collapse_elemwise = [&](struct ggml_tensor ** tensors, size_t n_t) -> bool {
        const int64_t old_ne0 = tensors[0]->ne[0];
        const int64_t old_ne1 = tensors[0]->ne[1];
        htp_collapse_dims(tensors, n_t, ggml_type_size(tensors[0]->type), n_hvx);
        return tensors[0]->ne[0] != old_ne0 || tensors[0]->ne[1] != old_ne1;
    };

    if (htp_op_is_unary(node.opcode) && htp_unary_is_elementwise(node.opcode)) {
        struct ggml_tensor * tensors[2] = { &in_mat[0], &out_mat[0] };
        if (ggml_are_same_shape(&in_mat[0], &out_mat[0]) && collapse_elemwise(tensors, 2)) {
            in_dirty[0]  = true;
            out_dirty[0] = true;
        }
        return;
    }
    if (htp_op_is_glu(node.opcode)) {
        struct ggml_tensor * tensors[3] = { &in_mat[0], &in_mat[1], &out_mat[0] };
        if (ggml_are_same_shape(&in_mat[0], &out_mat[0]) &&
            ggml_are_same_shape(&in_mat[1], &out_mat[0]) &&
            collapse_elemwise(tensors, 3)) {
            in_dirty[0]  = true;
            in_dirty[1]  = true;
            out_dirty[0] = true;
        }
        return;
    }

    switch (node.opcode) {
        case HTP_OP_MUL_MAT: {
            const auto * kp = node.kparams<htp_mm_kernel_params>();
            const size_t g_idx = kp->norm_glu_op ? (size_t) kp->norm_w_idx + 1 : 0;
            if (htp_matmul_can_collapse(&in_mat[0], &in_mat[1], &out_mat[0]) &&
                (!g_idx || ggml_is_contiguous_2(&in_mat[g_idx]))) {
                in_mat[1]    = htp_tensor_collapse_rows(&in_mat[1]);
                out_mat[0]   = htp_tensor_collapse_rows(&out_mat[0]);
                in_dirty[1]  = true;
                out_dirty[0] = true;
                if (g_idx) {
                    in_mat[g_idx]   = htp_tensor_collapse_rows(&in_mat[g_idx]);
                    in_dirty[g_idx] = true;
                }
            }
            break;
        }
        case HTP_OP_MUL_MAT_ADD: {
            const auto * kp = node.kparams<htp_mm_kernel_params>();
            const size_t g_idx = kp->norm_glu_op ? (size_t) kp->norm_w_idx + 1 : 0;
            if (htp_matmul_add_can_collapse(&in_mat[0], &in_mat[1], &in_mat[2], &out_mat[0]) &&
                (!g_idx || ggml_is_contiguous_2(&in_mat[g_idx]))) {
                in_mat[1]    = htp_tensor_collapse_rows(&in_mat[1]);
                out_mat[0]   = htp_tensor_collapse_rows(&out_mat[0]);
                in_dirty[1]  = true;
                out_dirty[0] = true;
                if (in_mat[2].ne[1] * in_mat[2].ne[2] * in_mat[2].ne[3] > 1) {
                    in_mat[2]   = htp_tensor_collapse_rows(&in_mat[2]);
                    in_dirty[2] = true;
                }
                if (g_idx) {
                    in_mat[g_idx]   = htp_tensor_collapse_rows(&in_mat[g_idx]);
                    in_dirty[g_idx] = true;
                }
            }
            break;
        }
        case HTP_OP_MUL_MAT_NX: {
            const auto * kp = node.kparams<htp_mm_kernel_params>();
            const size_t g_idx = kp->norm_glu_op ? (size_t) kp->norm_w_idx + 1 : 0;
            const size_t n_w = n_out;
            bool can_collapse = !g_idx || ggml_is_contiguous_2(&in_mat[g_idx]);
            for (size_t i = 0; i < n_w && can_collapse; ++i) {
                if (!htp_matmul_can_collapse(&in_mat[i], &in_mat[n_w], &out_mat[i])) {
                    can_collapse = false;
                    break;
                }
            }
            if (can_collapse) {
                in_mat[n_w]   = htp_tensor_collapse_rows(&in_mat[n_w]);
                in_dirty[n_w] = true;
                for (size_t i = 0; i < n_w; ++i) {
                    out_mat[i]   = htp_tensor_collapse_rows(&out_mat[i]);
                    out_dirty[i] = true;
                }
                if (g_idx) {
                    in_mat[g_idx]   = htp_tensor_collapse_rows(&in_mat[g_idx]);
                    in_dirty[g_idx] = true;
                }
            }
            break;
        }
        case HTP_OP_MUL_MAT_NX_GLU: {
            const auto * kp = node.kparams<htp_mm_kernel_params>();
            const size_t g_idx = kp->norm_glu_op ? (size_t) kp->norm_w_idx + 1 : 0;
            if (htp_matmul_can_collapse(&in_mat[0], &in_mat[2], &out_mat[0]) &&
                htp_matmul_can_collapse(&in_mat[1], &in_mat[2], &out_mat[0]) &&
                (!g_idx || ggml_is_contiguous_2(&in_mat[g_idx]))) {
                in_mat[2]    = htp_tensor_collapse_rows(&in_mat[2]);
                out_mat[0]   = htp_tensor_collapse_rows(&out_mat[0]);
                in_dirty[2]  = true;
                out_dirty[0] = true;
                if (g_idx) {
                    in_mat[g_idx]   = htp_tensor_collapse_rows(&in_mat[g_idx]);
                    in_dirty[g_idx] = true;
                }
            }
            break;
        }
        case HTP_OP_UPSCALE:
            if ((in_mat[0].ne[3] > 1 || out_mat[0].ne[3] > 1) &&
                in_mat[0].ne[2] == out_mat[0].ne[2] && in_mat[0].ne[3] == out_mat[0].ne[3] &&
                in_mat[0].nb[3] == (size_t) in_mat[0].ne[2] * in_mat[0].nb[2] &&
                out_mat[0].nb[3] == (size_t) out_mat[0].ne[2] * out_mat[0].nb[2]) {
                in_mat[0].ne[2]  *= in_mat[0].ne[3];
                in_mat[0].ne[3]   = 1;
                in_mat[0].nb[3]   = (size_t) in_mat[0].ne[2] * in_mat[0].nb[2];
                out_mat[0].ne[2] *= out_mat[0].ne[3];
                out_mat[0].ne[3]  = 1;
                out_mat[0].nb[3]  = (size_t) out_mat[0].ne[2] * out_mat[0].nb[2];
                in_dirty[0]       = true;
                out_dirty[0]      = true;
            }
            break;
        case HTP_OP_DSV4_HC_PRE:
            if (htp_dsv4_hc_pre_can_collapse(&in_mat[0], &in_mat[1], &out_mat[0])) {
                struct ggml_tensor x_c, w_c, d_c;
                htp_dsv4_hc_pre_collapse_tensors(&in_mat[0], &in_mat[1], &out_mat[0], &x_c, &w_c, &d_c);
                in_mat[0]    = x_c;
                in_mat[1]    = w_c;
                out_mat[0]   = d_c;
                in_dirty[0]  = true;
                in_dirty[1]  = true;
                out_dirty[0] = true;
            }
            break;
        case HTP_OP_DSV4_HC_POST: {
            const struct ggml_tensor * comb = (n_in > 3 && node.inputs[3]) ? &in_mat[3] : nullptr;
            if (htp_dsv4_hc_post_can_collapse(&in_mat[0], &in_mat[1], &in_mat[2], comb, &out_mat[0])) {
                struct ggml_tensor x_c, r_c, p_c, c_c, d_c;
                htp_dsv4_hc_post_collapse_tensors(&in_mat[0], &in_mat[1], &in_mat[2], comb, &out_mat[0],
                                                  &x_c, &r_c, &p_c, comb ? &c_c : nullptr, &d_c);
                in_mat[0]    = x_c;
                in_mat[1]    = r_c;
                in_mat[2]    = p_c;
                out_mat[0]   = d_c;
                in_dirty[0]  = true;
                in_dirty[1]  = true;
                in_dirty[2]  = true;
                out_dirty[0] = true;
                if (comb) {
                    in_mat[3]   = c_c;
                    in_dirty[3] = true;
                }
            }
            break;
        }
        case HTP_OP_LIGHTNING_INDEXER:
            if (htp_lightning_indexer_can_collapse(&in_mat[0], &in_mat[1], &in_mat[2], &in_mat[3], &out_mat[0])) {
                struct ggml_tensor q_c, k_c, w_c, m_c, d_c;
                htp_lightning_indexer_collapse_tensors(&in_mat[0], &in_mat[1], &in_mat[2], &in_mat[3], &out_mat[0],
                                                       &q_c, &k_c, &w_c, &m_c, &d_c);
                in_mat[0]    = q_c;
                in_mat[1]    = k_c;
                in_mat[2]    = w_c;
                in_mat[3]    = m_c;
                out_mat[0]   = d_c;
                in_dirty[0]  = true;
                in_dirty[1]  = true;
                in_dirty[2]  = true;
                in_dirty[3]  = true;
                out_dirty[0] = true;
            }
            break;
        default:
            break;
    }
}

static bool htp_op_may_collapse(uint32_t opcode) {
    if ((htp_op_is_unary(opcode) && htp_unary_is_elementwise(opcode)) || htp_op_is_glu(opcode)) {
        return true;
    }
    switch (opcode) {
        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ADD:
        case HTP_OP_MUL_MAT_NX:
        case HTP_OP_MUL_MAT_NX_GLU:
        case HTP_OP_UPSCALE:
        case HTP_OP_DSV4_HC_PRE:
        case HTP_OP_DSV4_HC_POST:
        case HTP_OP_LIGHTNING_INDEXER:
            return true;
        default:
            return false;
    }
}

void htp_lower_opnode(const struct ggml_hexagon_session * sess, htp_opnode & node, struct ggml_tensor * scratch) {
    const size_t n_in  = node.inputs.size();
    const size_t n_out = node.outputs.size();

    bool any_f16 = false;
    for (size_t i = 0; i < n_in; ++i) {
        if (node.inputs[i] && htp_tensor_is_stored_f16(node.inputs[i])) {
            any_f16 = true;
            break;
        }
    }
    if (!any_f16) {
        for (size_t i = 0; i < n_out; ++i) {
            if (htp_tensor_is_stored_f16(node.outputs[i])) {
                any_f16 = true;
                break;
            }
        }
    }

    const bool may_collapse = htp_op_may_collapse(node.opcode);
    if (!any_f16 && !may_collapse) {
        return;
    }

    size_t n_scratch = 0;
    auto commit_tensor = [&](const ggml_tensor & m) -> const ggml_tensor * {
        if (scratch) {
            scratch[n_scratch] = m;
            return &scratch[n_scratch++];
        }
        return node.add_dummy(m);
    };

    if (!may_collapse) {
        const ggml_tensor * orig_in[HTP_OP_MAX_INPUTS];
        bool                in_dirty[HTP_OP_MAX_INPUTS];
        for (size_t i = 0; i < n_in; ++i) {
            orig_in[i]  = node.inputs[i];
            in_dirty[i] = orig_in[i] && htp_tensor_is_stored_f16(orig_in[i]);
            if (in_dirty[i]) {
                node.inputs[i] = commit_tensor(htp_tensor_lower_f16(orig_in[i]));
            }
        }
        for (size_t j = 0; j < n_out; ++j) {
            if (!htp_tensor_is_stored_f16(node.outputs[j])) {
                continue;
            }
            const ggml_tensor * reused = nullptr;
            for (size_t i = 0; i < n_in; ++i) {
                if (orig_in[i] == node.outputs[j] && in_dirty[i]) {
                    reused = node.inputs[i];
                    break;
                }
            }
            node.outputs[j] = reused ? reused : commit_tensor(htp_tensor_lower_f16(node.outputs[j]));
        }
        return;
    }

    const uint32_t n_hvx = htp_session_n_hvx(sess);

    ggml_tensor in_mat[HTP_OP_MAX_INPUTS];
    ggml_tensor out_mat[HTP_OP_MAX_OUTPUTS];
    bool        in_dirty[HTP_OP_MAX_INPUTS]   = {};
    bool        out_dirty[HTP_OP_MAX_OUTPUTS] = {};

    for (size_t i = 0; i < n_in; ++i) {
        if (node.inputs[i]) {
            in_dirty[i] = htp_tensor_is_stored_f16(node.inputs[i]);
            in_mat[i]   = htp_tensor_lower_f16(node.inputs[i]);
        }
    }
    for (size_t i = 0; i < n_out; ++i) {
        out_dirty[i] = htp_tensor_is_stored_f16(node.outputs[i]);
        out_mat[i]   = htp_tensor_lower_f16(node.outputs[i]);
    }

    htp_collapse_opnode_tensors(n_hvx, node, in_mat, out_mat, in_dirty, out_dirty);

    const ggml_tensor * orig_in[HTP_OP_MAX_INPUTS];
    for (size_t i = 0; i < n_in; ++i) {
        orig_in[i] = node.inputs[i];
        if (in_dirty[i]) {
            node.inputs[i] = commit_tensor(in_mat[i]);
        }
    }
    for (size_t j = 0; j < n_out; ++j) {
        if (!out_dirty[j]) {
            continue;
        }
        const ggml_tensor * reused = nullptr;
        for (size_t i = 0; i < n_in; ++i) {
            if (orig_in[i] == node.outputs[j] && in_dirty[i] &&
                in_mat[i].type == out_mat[j].type &&
                ggml_are_same_shape(&in_mat[i], &out_mat[j]) &&
                ggml_are_same_stride(&in_mat[i], &out_mat[j])) {
                reused = node.inputs[i];
                break;
            }
        }
        node.outputs[j] = reused ? reused : commit_tensor(out_mat[j]);
    }
}

static bool htp_lower_is_view(const ggml_tensor * tensor) {
    return tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_PERMUTE || tensor->op == GGML_OP_TRANSPOSE;
}

static bool htp_lower_is_root_candidate(const ggml_tensor * root, bool is_produced) {
    return is_produced && root->type == GGML_TYPE_F32 && root->buffer &&
           !ggml_backend_buffer_is_host(root->buffer) &&
           ggml_backend_buffer_get_usage(root->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           (root->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_PARAM)) == 0;
}

static bool htp_lower_is_partial_write(const ggml_tensor * tensor) {
    if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_SET_ROWS) {
        return true;
    }
    return tensor->op == GGML_OP_CPY && !ggml_is_contiguous(tensor);
}

struct htp_lower_tensor_info {
    int node_idx      = -1;
    int internal_uses = 0;
};

struct htp_lower_class_link {
    const ggml_tensor * tensor;
    int                 next;
};

struct htp_lower_user_link {
    uint32_t node_idx;
    int      next;
};

static bool htp_lower_safe_class(
    const ggml_cgraph * graph,
    const ggml_tensor * root,
    int class_head,
    const std::vector<htp_lower_class_link> & class_links,
    const htp_ptr_map & tensor_map,
    const std::vector<htp_lower_tensor_info> & tinfos
) {
    int total_internal_uses = 0;
    for (int link = class_head; link >= 0; link = class_links[link].next) {
        const ggml_tensor * tensor = class_links[link].tensor;
        if (tensor->type != GGML_TYPE_F32) {
            return false;
        }
        if (tensor != root && !htp_lower_is_view(tensor)) {
            return false;
        }
        const ptrdiff_t offset = (const uint8_t *) tensor->data - (const uint8_t *) root->data;
        if (offset % 4 != 0 || (tensor->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (tensor->nb[d] % 4 != 0) {
                return false;
            }
        }
        const int tid = tensor_map.find(tensor);
        if (tid < 0 || tinfos[tid].node_idx < 0 || htp_lower_is_partial_write(tensor)) {
            return false;
        }
        const int total_uses = ggml_node_get_use_count(graph, tinfos[tid].node_idx);
        const int uses       = tinfos[tid].internal_uses;
        if (uses != total_uses) {
            return false;
        }
        total_internal_uses += uses;
    }
    return total_internal_uses >= 1;
}

// ops that only move values: an integer in the source is still an integer in the output
static bool htp_lower_moves_int_cast(const ggml_tensor * t, const htp_ptr_map & int_roots) {
    auto is_int = [&](const ggml_tensor * src) {
        return int_roots.find(htp_tensor_root(src)) >= 0;
    };
    switch (t->op) {
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            return t->src[0]->type == GGML_TYPE_I32 || is_int(t->src[0]);
        case GGML_OP_CONCAT:
            return is_int(t->src[0]) || is_int(t->src[1]);
        case GGML_OP_PAD:
        case GGML_OP_REPEAT:
        case GGML_OP_GET_ROWS:
            return is_int(t->src[0]);
        default:
            return false;
    }
}

static bool htp_lower_inplace_types_ok(const htp_opnode & node) {
    for (const ggml_tensor * inp : node.inputs) {
        if (!inp) {
            continue;
        }
        const ggml_type inp_type = htp_effective_type(inp);
        if (inp_type != GGML_TYPE_F32 && inp_type != GGML_TYPE_F16) {
            continue;
        }
        for (const ggml_tensor * out : node.outputs) {
            const ggml_type out_type = htp_effective_type(out);
            if (out_type != GGML_TYPE_F32 && out_type != GGML_TYPE_F16) {
                continue;
            }
            if (!htp_tensors_overlap(inp, out)) {
                continue;
            }
            if (inp_type != out_type) {
                return false;
            }
            // Reject exact in-place pairs whose lowered view offsets diverged
            if (inp->data == out->data && htp_tensor_data_ptr(inp) != htp_tensor_data_ptr(out)) {
                return false;
            }
        }
    }
    return true;
}

static bool htp_lower_is_mm_opcode(uint32_t opcode) {
    return opcode == HTP_OP_MUL_MAT || opcode == HTP_OP_MUL_MAT_ADD ||
           opcode == HTP_OP_MUL_MAT_ID || opcode == HTP_OP_MUL_MAT_NX ||
           opcode == HTP_OP_MUL_MAT_NX_GLU || opcode == HTP_OP_MUL_MAT_ID_NX;
}

static size_t htp_lower_mm_act_idx(const htp_opnode & node) {
    if (node.opcode == HTP_OP_MUL_MAT_NX || node.opcode == HTP_OP_MUL_MAT_ID_NX) {
        return node.outputs.size();
    }
    return (node.opcode == HTP_OP_MUL_MAT_NX_GLU) ? 2 : 1;
}

static const ggml_tensor * htp_lower_orig_mm_for_output(const htp_opnode & node, const ggml_tensor * tensor, uint32_t * out_w_idx) {
    *out_w_idx = 0;
    if (!htp_lower_is_mm_opcode(node.opcode)) {
        return nullptr;
    }
    if (node.opcode == HTP_OP_MUL_MAT_NX || node.opcode == HTP_OP_MUL_MAT_ID_NX) {
        for (size_t p = 0; p < node.outputs.size(); ++p) {
            if (node.outputs[p] == tensor) {
                *out_w_idx = (uint32_t) p;
                if (p == 0) {
                    return node.node;
                }
                return (p - 1 < node.fused.size()) ? node.fused[p - 1] : nullptr;
            }
        }
        return nullptr;
    }
    return node.node;
}

static bool htp_lower_mm_blocks_output_f16(const htp_opnode & owner, const ggml_tensor * orig_mm, uint32_t w_idx) {
    if (!orig_mm) {
        return false;
    }
    const auto * kp = owner.kparams<htp_mm_kernel_params>();
    if (((kp->scale_mask >> w_idx) & 1u) == 0 && ggml_get_src_scale(orig_mm, 0) != nullptr) {
        return true;
    }
    if (ggml_prec_get_acc(orig_mm) == GGML_PREC_F32) {
        return true;
    }
    const ggml_prec src1_prec = ggml_prec_get_src(orig_mm, 1);
    return src1_prec == GGML_PREC_BF16 || src1_prec == GGML_PREC_F32;
}

static bool htp_lower_is_seed_owner(const htp_opnode & owner, const ggml_tensor * root) {
    switch (owner.opcode) {
        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ADD:
        case HTP_OP_MUL_MAT_ID:
        case HTP_OP_MUL_MAT_NX:
        case HTP_OP_MUL_MAT_NX_GLU:
        case HTP_OP_MUL_MAT_ID_NX:
        case HTP_OP_FLASH_ATTN_EXT:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_RMS_NORM_MUL_GLU:
        case HTP_OP_REPEAT:
            return true;
        case HTP_OP_SSM_CONV: {
            const auto * kp = owner.kparams<htp_ssm_conv_kernel_params>();
            const bool is_state = (kp->flags & HTP_SSM_CONV_FLAG_HAS_DST_STATE) &&
                                  owner.outputs.size() > 1 && owner.outputs[1] == root;
            return !is_state;
        }
        case HTP_OP_GET_ROWS:
            return owner.inputs[0]->type != GGML_TYPE_F32 || ggml_hexagon_tensor_is_tiled(owner.inputs[0]);
        default:
            return false;
    }
}

struct htp_lower_ctx {
    std::vector<htp_opnode> &              nodes;
    htp_ptr_map                            root_map;
    std::vector<const ggml_tensor *>       roots;
    std::vector<int>                       class_head;
    std::vector<htp_lower_class_link>      class_links;
    std::vector<int>                       owner_idx;
    std::vector<int>                       user_head;
    std::vector<int>                       user_tail;
    std::vector<htp_lower_user_link>       user_links;
    std::vector<uint8_t>                   root_safe_class;

    uint32_t get_or_add_root(const ggml_tensor * root) {
        bool inserted = false;
        const uint32_t rid = root_map.find_or_insert(root, (uint32_t) roots.size(), inserted);
        if (inserted) {
            roots.push_back(root);
            class_head.push_back(-1);
            owner_idx.push_back(-1);
            user_head.push_back(-1);
            user_tail.push_back(-1);
            root_safe_class.push_back(0);
        }
        return rid;
    }

    const htp_opnode * find_owner_rid(int rid) const {
        if (rid < 0 || owner_idx[rid] < 0) {
            return nullptr;
        }
        return &nodes[owner_idx[rid]];
    }

    const htp_opnode * find_owner(const ggml_tensor * r) const {
        return find_owner_rid(root_map.find(r));
    }

    bool respect_prec_hints(const htp_opnode & owner, uint32_t rid, const ggml_tensor * r) const {
        if (htp_lower_is_mm_opcode(owner.opcode)) {
            uint32_t w_idx = 0;
            const ggml_tensor * orig_mm = htp_lower_orig_mm_for_output(owner, r, &w_idx);
            if (owner.opcode == HTP_OP_MUL_MAT_NX_GLU && orig_mm && orig_mm->src[0] == owner.inputs[1]) {
                w_idx = 1;
            }
            if (htp_lower_mm_blocks_output_f16(owner, orig_mm, w_idx)) {
                return false;
            }
            if (owner.opcode == HTP_OP_MUL_MAT_NX_GLU) {
                for (const ggml_tensor * f : owner.fused) {
                    if (f->op == GGML_OP_MUL_MAT) {
                        const uint32_t f_idx = (f->src[0] == owner.inputs[1]) ? 1u : 0u;
                        if (htp_lower_mm_blocks_output_f16(owner, f, f_idx)) {
                            return false;
                        }
                    }
                }
            }
        }
        if (owner.opcode == HTP_OP_SOFTMAX) {
            const ggml_tensor * in_root = htp_tensor_root(owner.inputs[0]);
            if (const htp_opnode * src_owner = find_owner(in_root)) {
                if (htp_lower_is_mm_opcode(src_owner->opcode)) {
                    uint32_t w_idx = 0;
                    const ggml_tensor * orig_mm = htp_lower_orig_mm_for_output(*src_owner, in_root, &w_idx);
                    if (htp_lower_mm_blocks_output_f16(*src_owner, orig_mm, w_idx)) {
                        return false;
                    }
                }
            }
        }
        int ulink = user_head[rid];
        if (ulink < 0) {
            return true;
        }
        auto blocks_src1 = [](const ggml_tensor * orig_mm) -> bool {
            const ggml_prec src1_prec = ggml_prec_get_src(orig_mm, 1);
            return src1_prec == GGML_PREC_BF16 || src1_prec == GGML_PREC_F32;
        };
        for (; ulink >= 0; ulink = user_links[ulink].next) {
            const htp_opnode & node = nodes[user_links[ulink].node_idx];
            if (!htp_lower_is_mm_opcode(node.opcode)) {
                continue;
            }
            const ggml_tensor * act = node.inputs[htp_lower_mm_act_idx(node)];
            if (htp_tensor_root(act) != r) {
                continue;
            }
            if (node.node && blocks_src1(node.node)) {
                return false;
            }
            if (node.opcode == HTP_OP_MUL_MAT_NX || node.opcode == HTP_OP_MUL_MAT_NX_GLU || node.opcode == HTP_OP_MUL_MAT_ID_NX) {
                for (const ggml_tensor * f : node.fused) {
                    if ((f->op == GGML_OP_MUL_MAT || f->op == GGML_OP_MUL_MAT_ID) && blocks_src1(f)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool safe_gdn_output(const htp_opnode & owner, uint32_t rid, const ggml_tensor * root) const {
        if (owner.outputs.size() != 2 || root != owner.outputs[0]) {
            return false;
        }
        int ulink = user_head[rid];
        if (ulink < 0) {
            return false;
        }
        const ggml_tensor * v = owner.inputs[2];
        const size_t tail_off = (size_t) v->ne[0] * v->ne[1] * v->ne[2] * v->ne[3] * sizeof(float);
        bool has_consumer = false;
        for (; ulink >= 0; ulink = user_links[ulink].next) {
            for (const ggml_tensor * input : nodes[user_links[ulink].node_idx].inputs) {
                if (!input || htp_tensor_root(input) != root) {
                    continue;
                }
                const ptrdiff_t offset = (const uint8_t *) input->data - (const uint8_t *) root->data;
                if (offset < 0 || (size_t) offset + ggml_nbytes(input) > tail_off) {
                    return false;
                }
                has_consumer = true;
            }
        }
        return has_consumer;
    }

    bool can_lower_rid(int rid, const htp_opnode ** out_owner = nullptr) const {
        if (rid < 0 || !root_safe_class[rid]) {
            return false;
        }
        const ggml_tensor * r = roots[rid];
        if (ggml_hexagon_tensor_is_lowered_f16(r)) {
            return false;
        }
        const htp_opnode * owner = find_owner_rid(rid);
        if (!owner) {
            return false;
        }
        if (!respect_prec_hints(*owner, (uint32_t) rid, r)) {
            return false;
        }
        if (owner->opcode == HTP_OP_GATED_DELTA_NET && !safe_gdn_output(*owner, (uint32_t) rid, r)) {
            return false;
        }
        if (owner->opcode == HTP_OP_SSM_CONV) {
            const auto * kp = owner->kparams<htp_ssm_conv_kernel_params>();
            const bool is_state = (kp->flags & HTP_SSM_CONV_FLAG_HAS_DST_STATE) &&
                                  owner->outputs.size() > 1 && r == owner->outputs[1];
            if (is_state) {
                return false;
            }
        }
        if (out_owner) {
            *out_owner = owner;
        }
        return true;
    }
};

void htp_lower_reset_graph(const struct ggml_cgraph * graph) {
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_hexagon_tensor_clear_lowered(node->src[j]);
        }
        ggml_hexagon_tensor_clear_lowered(node);
    }
}

void htp_pack_tensor_lowered_f16(struct ggml_tensor * t, const void * src, size_t offset, size_t size) {
    if (size == 0) {
        return;
    }
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    GGML_ASSERT(offset % sizeof(float) == 0 && size % sizeof(float) == 0);
    const struct ggml_tensor * root = htp_tensor_root(t);
    uint8_t * base = (uint8_t *) root->data + ((const uint8_t *) t->data - (const uint8_t *) root->data) / 2;
    ggml_fp16_t * dst = (ggml_fp16_t *) (base + offset / 2);
    const int64_t n = (int64_t) (size / sizeof(float));
    if ((uintptr_t) src % alignof(float) == 0) {
        ggml_fp32_to_fp16_row((const float *) src, dst, n);
    } else {
        std::vector<float> tmp((size_t) n);
        memcpy(tmp.data(), src, size);
        ggml_fp32_to_fp16_row(tmp.data(), dst, n);
    }
}

void htp_unpack_tensor_lowered_f16(void * dst, const struct ggml_tensor * t, size_t offset, size_t size) {
    if (size == 0) {
        return;
    }
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    GGML_ASSERT(offset % sizeof(float) == 0 && size % sizeof(float) == 0);
    const struct ggml_tensor * root = htp_tensor_root(t);
    const uint8_t * base = (const uint8_t *) root->data + ((const uint8_t *) t->data - (const uint8_t *) root->data) / 2;
    const ggml_fp16_t * src = (const ggml_fp16_t *) (base + offset / 2);
    const int64_t n = (int64_t) (size / sizeof(float));
    if ((uintptr_t) dst % alignof(float) == 0) {
        ggml_fp16_to_fp32_row(src, (float *) dst, n);
    } else {
        std::vector<float> tmp((size_t) n);
        ggml_fp16_to_fp32_row(src, tmp.data(), n);
        memcpy(dst, tmp.data(), size);
    }
}

void htp_lower_graph(const struct ggml_hexagon_session * sess, const struct ggml_cgraph * graph, std::vector<htp_opnode> & nodes) {
    if (opt_oplower <= 0) {
        for (htp_opnode & node : nodes) {
            htp_lower_opnode(sess, node);
        }
        return;
    }

    const size_t n_graph = (size_t) std::max(graph->n_nodes, 0);

    htp_lower_ctx ctx{ nodes, {}, {}, {}, {}, {}, {}, {}, {}, {} };
    ctx.root_map.init(std::max<size_t>(n_graph, 64));
    ctx.roots.reserve(n_graph);
    ctx.class_head.reserve(n_graph);
    ctx.class_links.reserve(n_graph * 2);
    ctx.owner_idx.reserve(n_graph);
    ctx.user_head.reserve(n_graph);
    ctx.user_tail.reserve(n_graph);
    ctx.user_links.reserve(nodes.size() * 4);
    ctx.root_safe_class.reserve(n_graph);

    htp_ptr_map tensor_map;
    tensor_map.init(std::max<size_t>(n_graph * 2, 64));
    std::vector<htp_lower_tensor_info> tinfos;
    tinfos.reserve(n_graph * 2);

    auto register_tensor = [&](const ggml_tensor * tensor) -> uint32_t {
        bool inserted = false;
        const uint32_t tid = tensor_map.find_or_insert(tensor, (uint32_t) tinfos.size(), inserted);
        if (inserted) {
            tinfos.push_back({});
            ggml_hexagon_tensor_clear_flags(const_cast<ggml_tensor *>(tensor), HTP_TENSOR_LOWERED_F16);
            const ggml_tensor * root = htp_tensor_root(tensor);
            const uint32_t rid = ctx.get_or_add_root(root);
            ctx.class_links.push_back({ tensor, ctx.class_head[rid] });
            ctx.class_head[rid] = (int) ctx.class_links.size() - 1;
        }
        return tid;
    };

    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * tensor = graph->nodes[i];
        const uint32_t tid = register_tensor(tensor);
        tinfos[tid].node_idx = i;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (tensor->src[j]) {
                const uint32_t sid = register_tensor(tensor->src[j]);
                ++tinfos[sid].internal_uses;
            }
        }
    }

    // F32 roots that hold integers cast from I32 (e.g. token ids): F16 is not exact above 2048
    htp_ptr_map int_roots;
    int_roots.init(64);
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * tensor = graph->nodes[i];
        if (tensor->type == GGML_TYPE_F32 && htp_lower_moves_int_cast(tensor, int_roots)) {
            bool inserted = false;
            int_roots.find_or_insert(htp_tensor_root(tensor), 1, inserted);
        }
    }

    for (size_t idx = 0; idx < nodes.size(); ++idx) {
        const htp_opnode & node = nodes[idx];
        auto add_user = [&](const ggml_tensor * t) {
            if (!t) {
                return;
            }
            const int rid = ctx.root_map.find(htp_tensor_root(t));
            if (rid < 0) {
                return;
            }
            const int tail = ctx.user_tail[rid];
            if (tail < 0 || ctx.user_links[tail].node_idx != (uint32_t) idx) {
                const int link = (int) ctx.user_links.size();
                ctx.user_links.push_back({ (uint32_t) idx, -1 });
                if (tail < 0) {
                    ctx.user_head[rid] = link;
                } else {
                    ctx.user_links[tail].next = link;
                }
                ctx.user_tail[rid] = link;
            }
        };
        for (const ggml_tensor * inp : node.inputs) {
            add_user(inp);
        }
        for (const ggml_tensor * out : node.outputs) {
            if (!out->view_src) {
                const int rid = ctx.root_map.find(out);
                if (rid >= 0 && ctx.owner_idx[rid] < 0) {
                    ctx.owner_idx[rid] = (int) idx;
                }
            }
            add_user(out);
        }
    }

    size_t n_candidates    = 0;
    size_t n_lowered_roots = 0;
    size_t n_lowered_mm    = 0;
    size_t bytes_saved     = 0;

    const size_t n_roots = ctx.roots.size();
    for (size_t rid = 0; rid < n_roots; ++rid) {
        const ggml_tensor * root = ctx.roots[rid];
        const int tid = tensor_map.find(root);
        const bool is_produced = tid >= 0 && tinfos[tid].node_idx >= 0;
        const bool safe = htp_lower_is_root_candidate(root, is_produced) &&
                          int_roots.find(root) < 0 &&
                          htp_lower_safe_class(graph, root, ctx.class_head[rid], ctx.class_links, tensor_map, tinfos);
        ctx.root_safe_class[rid] = safe ? 1 : 0;
        if (opt_verbose && safe && ctx.owner_idx[rid] >= 0) {
            ++n_candidates;
        }
    }

    auto is_f16_tensor = [&](const ggml_tensor * t) -> bool {
        return t && (htp_effective_type(t) == GGML_TYPE_F16 || ggml_hexagon_tensor_is_lowered_f16(htp_tensor_root(t)));
    };

    auto is_selected_root = [&](const ggml_tensor * r, const htp_opnode & owner) -> bool {
        if (htp_lower_is_seed_owner(owner, r)) {
            return true;
        }
        for (const ggml_tensor * input : owner.inputs) {
            if (is_f16_tensor(input)) {
                return true;
            }
        }
        return false;
    };

    auto has_real_inputs = [](const htp_opnode & node) -> bool {
        for (const ggml_tensor * inp : node.inputs) {
            if (inp && inp->type != GGML_TYPE_I32 && inp->type != GGML_TYPE_I64) {
                return true;
            }
        }
        return false;
    };

    auto is_f16_consumer_seed = [&](uint32_t rid, const htp_opnode & owner) -> bool {
        if (has_real_inputs(owner)) {
            return false;
        }
        for (int ulink = ctx.user_head[rid]; ulink >= 0; ulink = ctx.user_links[ulink].next) {
            const htp_opnode & user = nodes[ctx.user_links[ulink].node_idx];
            if (&user == &owner) {
                continue;
            }
            for (const ggml_tensor * out : user.outputs) {
                if (is_f16_tensor(out)) {
                    return true;
                }
            }
        }
        return false;
    };

    struct saved_node {
        size_t       idx;
        htp_opnode * node;
        bool         dirty;
        int32_t      kernel_params[HTP_OP_MAX_KERN_PARAMS];
    };

    std::vector<int>        touched_pos(nodes.size(), -1);
    std::vector<uint32_t>   tx_roots;
    std::vector<saved_node> touched;

    auto try_lower_root = [&](uint32_t root_rid) {
        tx_roots.clear();
        touched.clear();

        auto apply_root = [&](uint32_t rid) -> bool {
            const ggml_tensor * r = ctx.roots[rid];
            if (ggml_hexagon_tensor_is_lowered_f16(r)) {
                return false;
            }
            tx_roots.push_back(rid);
            for (int link = ctx.class_head[rid]; link >= 0; link = ctx.class_links[link].next) {
                ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(ctx.class_links[link].tensor), HTP_TENSOR_LOWERED_F16);
            }

            for (int ulink = ctx.user_head[rid]; ulink >= 0; ulink = ctx.user_links[ulink].next) {
                const size_t idx = ctx.user_links[ulink].node_idx;
                const int pos = touched_pos[idx];
                if (pos < 0) {
                    touched_pos[idx] = (int) touched.size();
                    saved_node s;
                    s.idx   = idx;
                    s.node  = &nodes[idx];
                    s.dirty = true;
                    memcpy(s.kernel_params, nodes[idx].kernel_params, sizeof(s.kernel_params));
                    touched.push_back(s);
                } else {
                    touched[pos].dirty = true;
                }
            }
            return true;
        };

        apply_root(root_rid);

        bool solved = false;
        while (true) {
            solved = true;
            bool expanded = false;
            for (size_t i = 0; i < touched.size(); ++i) {
                if (!touched[i].dirty) {
                    continue;
                }
                htp_opnode * tnode = touched[i].node;
                if (htp_lower_inplace_types_ok(*tnode) && htp_kparams_solve(sess, *tnode)) {
                    touched[i].dirty = false;
                    continue;
                }
                solved = false;
                for (const ggml_tensor * out : tnode->outputs) {
                    const int out_rid = ctx.root_map.find(htp_tensor_root(out));
                    if (ctx.can_lower_rid(out_rid) && apply_root((uint32_t) out_rid)) {
                        expanded = true;
                    }
                }
                if (expanded) {
                    break;
                }
                for (const ggml_tensor * inp : tnode->inputs) {
                    const int inp_rid = inp ? ctx.root_map.find(htp_tensor_root(inp)) : -1;
                    if (ctx.can_lower_rid(inp_rid) && apply_root((uint32_t) inp_rid)) {
                        expanded = true;
                    }
                }
                if (expanded) {
                    break;
                }
            }
            if (solved || !expanded) {
                break;
            }
        }

        for (const saved_node & s : touched) {
            touched_pos[s.idx] = -1;
        }

        if (!solved) {
            for (uint32_t rid : tx_roots) {
                for (int link = ctx.class_head[rid]; link >= 0; link = ctx.class_links[link].next) {
                    ggml_hexagon_tensor_clear_flags(const_cast<ggml_tensor *>(ctx.class_links[link].tensor), HTP_TENSOR_LOWERED_F16);
                }
            }
            for (saved_node & s : touched) {
                memcpy(s.node->kernel_params, s.kernel_params, sizeof(s.kernel_params));
            }
            return;
        }

        if (opt_verbose) {
            for (uint32_t rid : tx_roots) {
                ++n_lowered_roots;
                bytes_saved += ggml_nbytes(ctx.roots[rid]) / 2;
                const htp_opnode * owner = ctx.find_owner_rid((int) rid);
                if (owner && htp_lower_is_mm_opcode(owner->opcode)) {
                    ++n_lowered_mm;
                }
            }
        }
    };

    for (size_t rid = 0; rid < n_roots; ++rid) {
        const htp_opnode * owner = nullptr;
        if (ctx.can_lower_rid((int) rid, &owner) && is_selected_root(ctx.roots[rid], *owner)) {
            try_lower_root((uint32_t) rid);
        }
    }

    for (size_t rid = 0; rid < n_roots; ++rid) {
        const htp_opnode * owner = nullptr;
        if (ctx.can_lower_rid((int) rid, &owner) && is_f16_consumer_seed((uint32_t) rid, *owner)) {
            try_lower_root((uint32_t) rid);
        }
    }

    for (htp_opnode & node : nodes) {
        htp_lower_opnode(sess, node);
    }

    HEX_VERBOSE("ggml-hex: %s lower oplower=%d roots=%zu/%zu mm_out=%zu saved=%zuB\n",
                htp_session_name(sess), opt_oplower, n_lowered_roots, n_candidates, n_lowered_mm, bytes_saved);
}
