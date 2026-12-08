//
// MIT license
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include "im2col.hpp"

template <typename F>
static void im2col_launch(dpct::queue_ptr stream, int64_t total, F kernel) {
    if (total == 0) {
        return;
    }
    constexpr size_t block = SYCL_IM2COL_BLOCK_SIZE;
    auto launch = [&](auto count) {
        // Keep each launch within the device's 32-bit global ID range.
        for (int64_t base = 0; base < total;) {
            const size_t n = std::min<int64_t>(total - base, 1 << 30);
            stream->parallel_for(sycl::nd_range<1>(GGML_PAD(n, block), block), [=](sycl::nd_item<1> item) {
                const size_t id = item.get_global_linear_id();
                if (id < n) {
                    kernel(static_cast<decltype(count)>(base + id));
                }
            });
            base += n;
        }
    };
    if (total <= UINT32_MAX) {
        launch(uint32_t(total));
    } else {
        launch(total);
    }
}

// im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
template <typename T>
static void im2col_sycl(const float *   x,
                        T *             dst,
                        int64_t         IW,
                        int64_t         IH,
                        int64_t         OW,
                        int64_t         OH,
                        int64_t         KW,
                        int64_t         KH,
                        int64_t         IC,
                        int64_t         N,
                        int64_t         IC_IH_IW,
                        int64_t         IH_IW,
                        int             s0,
                        int             s1,
                        int             p0,
                        int             p1,
                        int             d0,
                        int             d1,
                        dpct::queue_ptr stream) {
    const int64_t patch = IC * KH * KW;
    const int64_t total = N * OH * OW * patch;
    if (IC == 1 && KH == 1 && OH == 1 && IH > 0 && p1 == 0) {
        im2col_launch(stream, total, [=](auto idx) {
            using I = decltype(idx);
            const I pos = idx / I(KW);
            const I kw  = idx % I(KW);
            const I n   = pos / I(OW);
            const I ow  = pos % I(OW);
            const int64_t iw = int64_t(ow) * s0 + int64_t(kw) * d0 - p0;
            dst[idx] = iw >= 0 && iw < IW ? x[n * IH_IW + iw] : 0.0f;
        });
        return;
    }
    im2col_launch(stream, total, [=](auto idx) {
        using I = decltype(idx);
        const I pos = idx / I(patch);
        const I k   = idx % I(patch);
        const I ow  = pos % I(OW);
        const I row = pos / I(OW);
        const I oh  = row % I(OH);
        const I n   = row / I(OH);
        const I kw  = k % I(KW);
        const I kh  = (k / I(KW)) % I(KH);
        const I ic  = k / I(KW * KH);

        const int64_t iw = int64_t(ow) * s0 + int64_t(kw) * d0 - p0;
        const int64_t ih = int64_t(oh) * s1 + int64_t(kh) * d1 - p1;
        dst[idx] = iw >= 0 && iw < IW && ih >= 0 && ih < IH ? x[n * IH_IW + ic * IC_IH_IW + ih * IW + iw] : 0.0f;
    });
}

static void im2col_sycl_f16(const float *   x,
                            sycl::half *    dst,
                            int64_t         IW,
                            int64_t         IH,
                            int64_t         OW,
                            int64_t         OH,
                            int64_t         KW,
                            int64_t         KH,
                            int64_t         IC,
                            int64_t         N,
                            int64_t         IC_IH_IW,
                            int64_t         IH_IW,
                            int             s0,
                            int             s1,
                            int             p0,
                            int             p1,
                            int             d0,
                            int             d1,
                            dpct::queue_ptr stream) {
    im2col_sycl<sycl::half>(x, dst, IW, IH, OW, OH, KW, KH, IC, N, IC_IH_IW, IH_IW, s0, s1, p0, p1, d0, d1, stream);
}

static void im2col_sycl_f32(const float *   x,
                            float *         dst,
                            int64_t         IW,
                            int64_t         IH,
                            int64_t         OW,
                            int64_t         OH,
                            int64_t         KW,
                            int64_t         KH,
                            int64_t         IC,
                            int64_t         N,
                            int64_t         IC_IH_IW,
                            int64_t         IH_IW,
                            int             s0,
                            int             s1,
                            int             p0,
                            int             p1,
                            int             d0,
                            int             d1,
                            dpct::queue_ptr stream) {
    im2col_sycl<float>(x, dst, IW, IH, OW, OH, KW, KH, IC, N, IC_IH_IW, IH_IW, s0, s1, p0, p1, d0, d1, stream);
}

void ggml_sycl_op_im2col(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const float * src1_d = (const float *)src1->data;
    float * dst_d = (float *)dst->data;
    dpct::queue_ptr     stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t*)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t*)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t*)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t*)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t*)(dst->op_params))[5];

    const bool is_2D = ((const int32_t*)(dst->op_params))[6] == 1;

    const int64_t IC = src1->ne[is_2D ? 2 : 1];
    const int64_t IH = is_2D ? src1->ne[1] : 1;
    const int64_t IW =         src1->ne[0];

    const int64_t KH = is_2D ? src0->ne[1] : 1;
    const int64_t KW =         src0->ne[0];

    const int64_t OH = is_2D ? dst->ne[2] : 1;
    const int64_t OW =         dst->ne[1];

    const int64_t IC_IH_IW = src1->nb[is_2D ? 2 : 1] / 4; // nb is byte offset, src is type float32
    const int64_t N        = src1->ne[is_2D ? 3 : 2];
    const int64_t IH_IW    = src1->nb[is_2D ? 3 : 2] / 4; // nb is byte offset, src is type float32

    if(dst->type == GGML_TYPE_F16) {
        im2col_sycl_f16(src1_d, (sycl::half *) dst_d, IW, IH, OW, OH, KW, KH, IC, N, IC_IH_IW, IH_IW, s0, s1, p0, p1,
                        d0, d1, stream);
    } else {
        im2col_sycl_f32(src1_d, (float *) dst_d, IW, IH, OW, OH, KW, KH, IC, N, IC_IH_IW, IH_IW, s0, s1, p0, p1, d0, d1, stream);
    }
}

// [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
template <typename T>
static void im2col_3d_sycl(const float *   src,
                           T *             dst,
                           int64_t         N,
                           int64_t         IC,
                           int64_t         ID,
                           int64_t         IH,
                           int64_t         IW,
                           int64_t         KD,
                           int64_t         KH,
                           int64_t         KW,
                           int64_t         OD,
                           int64_t         OH,
                           int64_t         OW,
                           int64_t         stride_q,
                           int64_t         stride_z,
                           int64_t         stride_y,
                           int64_t         stride_x,
                           int             s0,
                           int             s1,
                           int             s2,
                           int             p0,
                           int             p1,
                           int             p2,
                           int             d0,
                           int             d1,
                           int             d2,
                           dpct::queue_ptr stream) {
    const int64_t patch = IC * KD * KH * KW;
    im2col_launch(stream, N * OD * OH * OW * patch, [=](auto idx) {
        using I = decltype(idx);
        const I pos = idx / I(patch);
        const I k   = idx % I(patch);
        const I ow  = pos % I(OW);
        const I row = pos / I(OW);
        const I oh  = row % I(OH);
        const I z   = row / I(OH);
        const I od  = z % I(OD);
        const I n   = z / I(OD);
        const I kw  = k % I(KW);
        const I kh  = (k / I(KW)) % I(KH);
        const I kd  = (k / I(KW * KH)) % I(KD);
        const I ic  = k / I(KW * KH * KD);

        const int64_t iw = int64_t(ow) * s0 + int64_t(kw) * d0 - p0;
        const int64_t ih = int64_t(oh) * s1 + int64_t(kh) * d1 - p1;
        const int64_t id = int64_t(od) * s2 + int64_t(kd) * d2 - p2;
        if (iw >= 0 && iw < IW && ih >= 0 && ih < IH && id >= 0 && id < ID) {
            dst[idx] = src[(n * IC + ic) * stride_q + id * stride_z + ih * stride_y + iw * stride_x];
        } else {
            dst[idx] = 0.0f;
        }
    });
}

static void im2col_3d_sycl_f16(const float *   src,
                               sycl::half *    dst,
                               int64_t         N,
                               int64_t         IC,
                               int64_t         ID,
                               int64_t         IH,
                               int64_t         IW,
                               int64_t         KD,
                               int64_t         KH,
                               int64_t         KW,
                               int64_t         OD,
                               int64_t         OH,
                               int64_t         OW,
                               int64_t         stride_q,
                               int64_t         stride_z,
                               int64_t         stride_y,
                               int64_t         stride_x,
                               int             s0,
                               int             s1,
                               int             s2,
                               int             p0,
                               int             p1,
                               int             p2,
                               int             d0,
                               int             d1,
                               int             d2,
                               dpct::queue_ptr stream) {
    im2col_3d_sycl<sycl::half>(src, dst, N, IC, ID, IH, IW, KD, KH, KW, OD, OH, OW, stride_q, stride_z, stride_y,
                               stride_x, s0, s1, s2, p0, p1, p2, d0, d1, d2, stream);
}

static void im2col_3d_sycl_f32(const float *   src,
                               float *         dst,
                               int64_t         N,
                               int64_t         IC,
                               int64_t         ID,
                               int64_t         IH,
                               int64_t         IW,
                               int64_t         KD,
                               int64_t         KH,
                               int64_t         KW,
                               int64_t         OD,
                               int64_t         OH,
                               int64_t         OW,
                               int64_t         stride_q,
                               int64_t         stride_z,
                               int64_t         stride_y,
                               int64_t         stride_x,
                               int             s0,
                               int             s1,
                               int             s2,
                               int             p0,
                               int             p1,
                               int             p2,
                               int             d0,
                               int             d1,
                               int             d2,
                               dpct::queue_ptr stream) {
    im2col_3d_sycl<float>(src, dst, N, IC, ID, IH, IW, KD, KH, KW, OD, OH, OW,
                          stride_q, stride_z, stride_y, stride_x,
                          s0, s1, s2, p0, p1, p2, d0, d1, d2, stream);
}

void ggml_sycl_op_im2col_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const float * src1_d = (const float *)src1->data;
    float * dst_d = (float *)dst->data;
    dpct::queue_ptr     stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];

    if (ggml_is_empty(dst)) {
        return;
    }
    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;

    const size_t  es       = ggml_element_size(src1);
    const int64_t stride_x = src1->nb[0] / es;
    const int64_t stride_y = src1->nb[1] / es;
    const int64_t stride_z = src1->nb[2] / es;
    const int64_t stride_q = src1->nb[3] / es;

    if(dst->type == GGML_TYPE_F16) {
        im2col_3d_sycl_f16(src1_d, (sycl::half *) dst_d, N, IC, ID, IH, IW, KD, KH, KW, OD, OH, OW,
                           stride_q, stride_z, stride_y, stride_x,
                           s0, s1, s2, p0, p1, p2, d0, d1, d2, stream);
    } else {
        im2col_3d_sycl_f32(src1_d, (float *) dst_d, N, IC, ID, IH, IW, KD, KH, KW, OD, OH, OW,
                           stride_q, stride_z, stride_y, stride_x,
                           s0, s1, s2, p0, p1, p2, d0, d1, d2, stream);
    }
}
