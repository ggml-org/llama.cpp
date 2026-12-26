#include "cross_entropy_loss.hpp"

#include <cstdint>
#include <cmath>

// strides in elements
struct cross_entropy_strides {
    int64_t s0;
    int64_t s1;
    int64_t s2;
    int64_t s3;

    cross_entropy_strides(const ggml_tensor * t) :
        s0(t->nb[0] / sizeof(float)),
        s1(t->nb[1] / sizeof(float)),
        s2(t->nb[2] / sizeof(float)),
        s3(t->nb[3] / sizeof(float)) {}

    int64_t row_offset(const int64_t row, const int64_t ne1, const int64_t ne2) const {
        return (row % ne1) * s1 + ((row / ne1) % ne2) * s2 + (row / (ne1 * ne2)) * s3;
    }
};

template <bool has_shared>
static __dpct_inline__ void cross_entropy_loss_f32_kernel(
        const float * __restrict__ logits,
        const float * __restrict__ labels,
        float * __restrict__ row_loss,
        const int nclasses,
        const int nrows,
        const int64_t ne1,
        const int64_t ne2,
        const cross_entropy_strides & st_logits,
        const cross_entropy_strides & st_labels,
        float * __restrict__ smem,
        const sycl::nd_item<3> & item) {

    const int row = item.get_group(2);
    const int tid = item.get_local_id(2);

    logits += st_logits.row_offset(row, ne1, ne2) + tid * st_logits.s0;
    labels += st_labels.row_offset(row, ne1, ne2) + tid * st_labels.s0;

    const int64_t step_logits = WARP_SIZE * st_logits.s0;
    const int64_t step_labels = WARP_SIZE * st_labels.s0;

    float max_logit = -INFINITY;
    const float * x = logits;
    for (int i = tid; i < nclasses; i += WARP_SIZE, x += step_logits) {
        const float v = *x;
        max_logit = sycl::fmax(max_logit, v);
        if (has_shared) {
            smem[i] = v;
        }
    }
    max_logit = warp_reduce_max<WARP_SIZE>(max_logit);

    float sum_exp = 0.0f;
    x = logits;
    for (int i = tid; i < nclasses; i += WARP_SIZE, x += step_logits) {
        const float v = has_shared ? smem[i] : *x;
        sum_exp += sycl::exp(v - max_logit);
    }
    sum_exp = warp_reduce_sum<WARP_SIZE>(sum_exp);
    const float log_sum = sycl::log(sum_exp);

    float loss = 0.0f;
    x = logits;
    for (int i = tid; i < nclasses; i += WARP_SIZE, x += step_logits, labels += step_labels) {
        const float v = has_shared ? smem[i] : *x;
        loss += (v - max_logit - log_sum) * labels[0];
    }
    loss = -warp_reduce_sum<WARP_SIZE>(loss) / (float) nrows;

    if (tid == 0) {
        row_loss[row] = loss;
    }
}

template <bool has_shared>
static __dpct_inline__ void cross_entropy_loss_back_f32_kernel(
        const float * __restrict__ grad,
        const float * __restrict__ logits,
        const float * __restrict__ labels,
        float * __restrict__ dst,
        const int nclasses,
        const int nrows,
        const int64_t ne1,
        const int64_t ne2,
        const cross_entropy_strides & st_logits,
        const cross_entropy_strides & st_labels,
        const cross_entropy_strides & st_dst,
        float * __restrict__ smem,
        const sycl::nd_item<3> & item) {

    const int row = item.get_group(2);
    const int tid = item.get_local_id(2);

    logits += st_logits.row_offset(row, ne1, ne2) + tid * st_logits.s0;
    labels += st_labels.row_offset(row, ne1, ne2) + tid * st_labels.s0;
    dst    += st_dst.row_offset(row, ne1, ne2) + tid * st_dst.s0;

    const int64_t step_logits = WARP_SIZE * st_logits.s0;
    const int64_t step_labels = WARP_SIZE * st_labels.s0;
    const int64_t step_dst    = WARP_SIZE * st_dst.s0;

    float max_logit = -INFINITY;
    const float * x = logits;
    for (int i = tid; i < nclasses; i += WARP_SIZE, x += step_logits) {
        const float v = *x;
        max_logit = sycl::fmax(max_logit, v);
        if (has_shared) {
            smem[i] = v;
        }
    }
    max_logit = warp_reduce_max<WARP_SIZE>(max_logit);

    float sum_exp = 0.0f;
    float * y = dst;
    x = logits;
    for (int i = tid; i < nclasses; i += WARP_SIZE, x += step_logits, y += step_dst) {
        const float v = sycl::exp((has_shared ? smem[i] : *x) - max_logit);
        sum_exp += v;
        if (has_shared) {
            smem[i] = v;
        } else {
            *y = v;
        }
    }
    sum_exp = warp_reduce_sum<WARP_SIZE>(sum_exp);
    const float inv_sum = 1.0f / sum_exp;

    const float d_by_nrows = grad[0] / (float) nrows;
    y = dst;
    for (int i = tid; i < nclasses; i += WARP_SIZE, labels += step_labels, y += step_dst) {
        const float sm_num = has_shared ? smem[i] : *y;
        *y = (sm_num * inv_sum - labels[0]) * d_by_nrows;
    }
}

void ggml_sycl_cross_entropy_loss(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const int64_t nclasses = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const int64_t ne1 = src0->ne[1];
    const int64_t ne2 = src0->ne[2];

    const cross_entropy_strides st_logits(src0);
    const cross_entropy_strides st_labels(src1);

    const float * logits_d = (const float *) src0->data;
    const float * labels_d = (const float *) src1->data;
    float * dst_d = (float *) dst->data;

    ggml_sycl_pool_alloc<float> row_loss_alloc(ctx.pool(), nrows);
    float * row_loss = row_loss_alloc.get();

    const sycl::range<3> block(1, 1, WARP_SIZE);
    const sycl::range<3> grid(1, 1, nrows);
    const size_t nbytes_shared = (size_t) nclasses * sizeof(float);
    const size_t smpbo = ggml_sycl_info().devices[ctx.device].smpbo;

    if (nbytes_shared <= smpbo) {
        ctx.stream()->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(nclasses), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(grid * block, block),
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    cross_entropy_loss_f32_kernel<true>(
                        logits_d, labels_d, row_loss,
                        (int) nclasses, (int) nrows,
                        ne1, ne2, st_logits, st_labels,
                        get_pointer(smem), item);
                });
        });
    } else {
        ctx.stream()->parallel_for(
            sycl::nd_range<3>(grid * block, block),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                cross_entropy_loss_f32_kernel<false>(
                    logits_d, labels_d, row_loss,
                    (int) nclasses, (int) nrows,
                    ne1, ne2, st_logits, st_labels,
                    nullptr, item);
            });
    }

    // combine the results of the individual rows
    sum_rows_f32_sycl(row_loss, dst_d, (int) nrows, 1, ctx.stream());
}

void ggml_sycl_cross_entropy_loss_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    const ggml_tensor * grad  = dst->src[0];
    const ggml_tensor * src0f = dst->src[1];
    const ggml_tensor * src1f = dst->src[2];

    GGML_ASSERT(grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(src1f->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_scalar(grad));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f));
    GGML_ASSERT(ggml_are_same_shape(src0f, dst));

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const int64_t nclasses = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);
    const int64_t ne1 = src0f->ne[1];
    const int64_t ne2 = src0f->ne[2];

    const cross_entropy_strides st_logits(src0f);
    const cross_entropy_strides st_labels(src1f);
    const cross_entropy_strides st_dst(dst);

    const float * grad_d  = (const float *) grad->data;
    const float * logits_d = (const float *) src0f->data;
    const float * labels_d = (const float *) src1f->data;
    float * dst_d = (float *) dst->data;

    const sycl::range<3> block(1, 1, WARP_SIZE);
    const sycl::range<3> grid(1, 1, nrows);
    const size_t nbytes_shared = (size_t) nclasses * sizeof(float);
    const size_t smpbo = ggml_sycl_info().devices[ctx.device].smpbo;

    if (nbytes_shared <= smpbo) {
        ctx.stream()->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(nclasses), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(grid * block, block),
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    cross_entropy_loss_back_f32_kernel<true>(
                        grad_d, logits_d, labels_d, dst_d,
                        (int) nclasses, (int) nrows,
                        ne1, ne2, st_logits, st_labels, st_dst,
                        get_pointer(smem), item);
                });
        });
    } else {
        ctx.stream()->parallel_for(
            sycl::nd_range<3>(grid * block, block),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                cross_entropy_loss_back_f32_kernel<false>(
                    grad_d, logits_d, labels_d, dst_d,
                    (int) nclasses, (int) nrows,
                    ne1, ne2, st_logits, st_labels, st_dst,
                    nullptr, item);
            });
    }
}
