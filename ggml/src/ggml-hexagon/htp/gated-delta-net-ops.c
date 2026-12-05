#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <HAP_farf.h>

#include "hvx-base.h"
#include "hvx-copy.h"
#include "hvx-reduce.h"
#include "hvx-exp.h"
#include "hvx-repl.h"
#include "dma-queue.h"
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hmx-utils.h"
#include "hmx-fa-fp16-kernels.h"
#include "hmx-queue.h"
#include "gated-delta-net-ops.h"

struct htp_gdn_context;

typedef void (*gdn_load_vec_fn_t)(HVX_Vector * restrict dst, const void * restrict src, uint32_t n);
typedef void (*gdn_store_vec_fn_t)(void * restrict dst, const HVX_Vector * restrict src, uint32_t n);
typedef void (*gdn_step_fn_t)(
    const struct htp_gdn_context * gctx,
    float * restrict s_work,
    void * restrict attn_out,
    const void * restrict q_t,
    const void * restrict k_t,
    const void * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    float scale,
    uint32_t S_v,
    const void * restrict k_next,
    bool has_memory
);

struct htp_gdn_context {
    struct htp_ops_context * octx;
    const struct htp_gdn_kernel_params * kparams;
    struct htp_gdn_vtcm_layout layout;
    uint8_t * vtcm_base;
    const void * ids_data;
    const int32_t * n_rep_data;
    uint32_t ids_type;
    uint32_t n_pend;
    bool replay;
    bool keep;
    uint32_t row_start;
    uint32_t nrows;
    gdn_load_vec_fn_t     load_q;
    gdn_load_vec_fn_t     load_k;
    gdn_load_vec_fn_t     load_v;
    gdn_store_vec_fn_t    store_out;
    gdn_step_fn_t         step_fn;
};

static __attribute__((noinline)) HVX_Vector gdn_mul_dot_f32(float * restrict dst, const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_mul_f32_f32(vd, vm);
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vm);
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_mul_scalar_dot_f32(float * restrict dst, HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_mul_f32_f32(vd, vmul);
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vmul);
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_add_scaled_dot_f32(float * restrict dst, const HVX_Vector * restrict src,
        HVX_Vector vscale, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(vs, vscale));
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_add_f32_f32(hvx_vmemu(dst + off), hvx_vec_mul_f32_f32(vs, vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_mul_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vm);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vm);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_mul_scalar_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vmul);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vmul);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_add_scaled_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_mul_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vm);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + i * epv), vm);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + i * epv), vm);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + i * epv), vm);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + i * epv), vm);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vm);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + off), vm);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + off), vm);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + off), vm);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + off), vm);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static __attribute__((noinline)) HVX_Vector gdn_mul_scalar_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vmul);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + i * epv), vmul);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + i * epv), vmul);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + i * epv), vmul);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + i * epv), vmul);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vmul);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + off), vmul);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + off), vmul);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + off), vmul);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + off), vmul);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static __attribute__((noinline)) HVX_Vector gdn_add_scaled_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));
    const HVX_Vector scale4 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 4 * sizeof(float)));
    const HVX_Vector scale5 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 5 * sizeof(float)));
    const HVX_Vector scale6 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 6 * sizeof(float)));
    const HVX_Vector scale7 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 7 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));
        HVX_Vector out4 = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + i * epv), hvx_vec_mul_f32_f32(vs, scale4));
        HVX_Vector out5 = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + i * epv), hvx_vec_mul_f32_f32(vs, scale5));
        HVX_Vector out6 = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + i * epv), hvx_vec_mul_f32_f32(vs, scale6));
        HVX_Vector out7 = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + i * epv), hvx_vec_mul_f32_f32(vs, scale7));

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3));
        HVX_Vector out4 = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + off), hvx_vec_mul_f32_f32(vs, scale4));
        HVX_Vector out5 = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + off), hvx_vec_mul_f32_f32(vs, scale5));
        HVX_Vector out6 = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + off), hvx_vec_mul_f32_f32(vs, scale6));
        HVX_Vector out7 = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + off), hvx_vec_mul_f32_f32(vs, scale7));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static __attribute__((noinline)) void gdn_add_scaled_f32(float * restrict dst,
        const HVX_Vector * restrict src, HVX_Vector vscale, uint32_t n) {
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd  = hvx_vmemu(dst + i * epv);
        HVX_Vector out = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[i], vscale));
        hvx_vmemu(dst + i * epv) = out;
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector out = hvx_vec_add_f32_f32(hvx_vmemu(dst + off), hvx_vec_mul_f32_f32(src[nvec], vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
    }
}

static __attribute__((noinline)) void gdn_add_scaled4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict src, HVX_Vector vscale, uint32_t n) {
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs = src[i];
        hvx_vmemu(dst0 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        hvx_vmemu(dst1 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        hvx_vmemu(dst2 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        hvx_vmemu(dst3 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs = src[nvec];
        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0)));
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1)));
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2)));
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3)));
    }
}

static __attribute__((noinline)) void gdn_add_scaled8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict src, HVX_Vector vscale, uint32_t n) {
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));
    const HVX_Vector scale4 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 4 * sizeof(float)));
    const HVX_Vector scale5 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 5 * sizeof(float)));
    const HVX_Vector scale6 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 6 * sizeof(float)));
    const HVX_Vector scale7 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 7 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs = src[i];
        hvx_vmemu(dst0 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        hvx_vmemu(dst1 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        hvx_vmemu(dst2 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        hvx_vmemu(dst3 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));
        hvx_vmemu(dst4 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + i * epv), hvx_vec_mul_f32_f32(vs, scale4));
        hvx_vmemu(dst5 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + i * epv), hvx_vec_mul_f32_f32(vs, scale5));
        hvx_vmemu(dst6 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + i * epv), hvx_vec_mul_f32_f32(vs, scale6));
        hvx_vmemu(dst7 + i * epv) = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + i * epv), hvx_vec_mul_f32_f32(vs, scale7));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs = src[nvec];
        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0)));
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1)));
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2)));
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3)));
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst4 + off), hvx_vec_mul_f32_f32(vs, scale4)));
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst5 + off), hvx_vec_mul_f32_f32(vs, scale5)));
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst6 + off), hvx_vec_mul_f32_f32(vs, scale6)));
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), hvx_vec_add_f32_f32(hvx_vmemu(dst7 + off), hvx_vec_mul_f32_f32(vs, scale7)));
    }
}

static __attribute__((noinline)) HVX_Vector gdn_dot_f32(const float * restrict src,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(hvx_vmemu(src + i * epv), dot[i]));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src + off), dot[nvec]), zero));
    }
    return hvx_vec_reduce_sum_f32(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_dot4_f32(const float * restrict src0, const float * restrict src1,
        const float * restrict src2, const float * restrict src3,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];
        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(hvx_vmemu(src0 + i * epv), vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(hvx_vmemu(src1 + i * epv), vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(hvx_vmemu(src2 + i * epv), vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(hvx_vmemu(src3 + i * epv), vdot));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src0 + off), vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src1 + off), vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src2 + off), vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src3 + off), vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_dot8_f32(const float * restrict src0, const float * restrict src1,
        const float * restrict src2, const float * restrict src3, const float * restrict src4,
        const float * restrict src5, const float * restrict src6, const float * restrict src7,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];
        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(hvx_vmemu(src0 + i * epv), vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(hvx_vmemu(src1 + i * epv), vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(hvx_vmemu(src2 + i * epv), vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(hvx_vmemu(src3 + i * epv), vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(hvx_vmemu(src4 + i * epv), vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(hvx_vmemu(src5 + i * epv), vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(hvx_vmemu(src6 + i * epv), vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(hvx_vmemu(src7 + i * epv), vdot));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src0 + off), vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src1 + off), vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src2 + off), vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src3 + off), vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src4 + off), vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src5 + off), vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src6 + off), vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src7 + off), vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static __attribute__((noinline)) HVX_Vector gdn_scale_add_dot_f32(float * restrict dst, HVX_Vector vgate,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vec_mul_f32_f32(hvx_vmemu(dst + i * epv), vgate);
        HVX_Vector out  = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[i], vscale));
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, dot[i]));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        HVX_Vector vd   = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vgate);
        HVX_Vector out  = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[nvec], vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, dot[nvec]), zero));
    }
    return hvx_vec_reduce_sum_f32(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_scale_add_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, HVX_Vector vgate,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vgate), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vgate), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vgate), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vgate), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_VectorPair gdn_scale_add_dual_dot_f32(float * restrict dst, HVX_Vector vgate,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot_q, const HVX_Vector * restrict dot_k, uint32_t n) {
    HVX_Vector acc_q = Q6_V_vzero();
    HVX_Vector acc_k = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd  = hvx_vec_mul_f32_f32(hvx_vmemu(dst + i * epv), vgate);
        HVX_Vector out = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[i], vscale));
        hvx_vmemu(dst + i * epv) = out;
        acc_q = hvx_vec_add_f32_f32(acc_q, hvx_vec_mul_f32_f32(out, dot_q[i]));
        acc_k = hvx_vec_add_f32_f32(acc_k, hvx_vec_mul_f32_f32(out, dot_k[i]));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        HVX_Vector vd  = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vgate);
        HVX_Vector out = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[nvec], vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc_q = hvx_vec_add_f32_f32(acc_q, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, dot_q[nvec]), zero));
        acc_k = hvx_vec_add_f32_f32(acc_k, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, dot_k[nvec]), zero));
    }
    return Q6_W_vcombine_VV(hvx_vec_reduce_sum_f32(acc_k), hvx_vec_reduce_sum_f32(acc_q));
}

static __attribute__((noinline)) HVX_VectorPair gdn_scale_add_dual_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, HVX_Vector vgate,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot_q, const HVX_Vector * restrict dot_k, uint32_t n) {
    HVX_Vector aq0 = Q6_V_vzero();
    HVX_Vector aq1 = Q6_V_vzero();
    HVX_Vector aq2 = Q6_V_vzero();
    HVX_Vector aq3 = Q6_V_vzero();
    HVX_Vector ak0 = Q6_V_vzero();
    HVX_Vector ak1 = Q6_V_vzero();
    HVX_Vector ak2 = Q6_V_vzero();
    HVX_Vector ak3 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs = src[i];
        HVX_Vector vq = dot_q[i];
        HVX_Vector vk = dot_k[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        aq0 = hvx_vec_add_f32_f32(aq0, hvx_vec_mul_f32_f32(out0, vq));
        aq1 = hvx_vec_add_f32_f32(aq1, hvx_vec_mul_f32_f32(out1, vq));
        aq2 = hvx_vec_add_f32_f32(aq2, hvx_vec_mul_f32_f32(out2, vq));
        aq3 = hvx_vec_add_f32_f32(aq3, hvx_vec_mul_f32_f32(out3, vq));

        ak0 = hvx_vec_add_f32_f32(ak0, hvx_vec_mul_f32_f32(out0, vk));
        ak1 = hvx_vec_add_f32_f32(ak1, hvx_vec_mul_f32_f32(out1, vk));
        ak2 = hvx_vec_add_f32_f32(ak2, hvx_vec_mul_f32_f32(out2, vk));
        ak3 = hvx_vec_add_f32_f32(ak3, hvx_vec_mul_f32_f32(out3, vk));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs = src[nvec];
        HVX_Vector vq = dot_q[nvec];
        HVX_Vector vk = dot_k[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vgate), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vgate), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vgate), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vgate), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        aq0 = hvx_vec_add_f32_f32(aq0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vq), zero));
        aq1 = hvx_vec_add_f32_f32(aq1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vq), zero));
        aq2 = hvx_vec_add_f32_f32(aq2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vq), zero));
        aq3 = hvx_vec_add_f32_f32(aq3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vq), zero));

        ak0 = hvx_vec_add_f32_f32(ak0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vk), zero));
        ak1 = hvx_vec_add_f32_f32(ak1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vk), zero));
        ak2 = hvx_vec_add_f32_f32(ak2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vk), zero));
        ak3 = hvx_vec_add_f32_f32(ak3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vk), zero));
    }

    HVX_Vector_x4 acc_q = { .v = { aq0, aq1, aq2, aq3 } };
    HVX_Vector_x4 acc_k = { .v = { ak0, ak1, ak2, ak3 } };
    return Q6_W_vcombine_VV(hvx_vec_reduce_sum_f32x4(acc_k), hvx_vec_reduce_sum_f32x4(acc_q));
}

static inline HVX_Vector gdn_clamp_f16_range_f32(HVX_Vector v, HVX_Vector v_min, HVX_Vector v_max) {
    HVX_VectorPred p_gt = Q6_Q_vcmp_gt_VsfVsf(v, v_max);
    v = Q6_V_vmux_QVV(p_gt, v_max, v);
    HVX_VectorPred p_lt = Q6_Q_vcmp_gt_VsfVsf(v_min, v);
    return Q6_V_vmux_QVV(p_lt, v_min, v);
}

static inline HVX_Vector hvx_vec_load_u(const void * restrict src, uint32_t n) {
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) ((uintptr_t) src & ~(uintptr_t) 127);
    const uint32_t left_off  = (uint32_t) ((uintptr_t) src & 127);
    const uint32_t right_off = left_off + n;
    HVX_Vector v = (right_off > 128) ? Q6_V_valign_VVR(vsrc[1], vsrc[0], left_off) : Q6_V_vror_VR(vsrc[0], left_off);
    return Q6_V_vand_QV(Q6_Q_vsetq2_R(n), v);
}

static __attribute__((noinline)) void gdn_load_vec_f16_to_f32(HVX_Vector * restrict dst, const void * restrict src, uint32_t n) {
    const __fp16 * restrict s16 = (const __fp16 *) src;
    const uint32_t n64 = n / 64;
    const uint32_t rem = n % 64;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n64; ++i) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(hvx_vmemu(s16 + i * 64));
        dst[2 * i + 0] = Q6_V_lo_W(p);
        dst[2 * i + 1] = Q6_V_hi_W(p);
    }
    if (rem) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(hvx_vec_load_u(s16 + n64 * 64, rem * sizeof(__fp16)));
        dst[2 * n64 + 0] = Q6_V_lo_W(p);
        dst[2 * n64 + 1] = Q6_V_hi_W(p);
    }
}

static __attribute__((noinline)) void gdn_load_vec_f32(HVX_Vector * restrict dst, const void * restrict src, uint32_t n) {
    const float * restrict s32 = (const float *) src;
    const uint32_t n32 = n / 32;
    const uint32_t rem = n % 32;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n32; ++i) {
        dst[i] = hvx_vmemu(s32 + i * 32);
    }
    if (rem) {
        dst[n32] = hvx_vec_load_u(s32 + n32 * 32, rem * sizeof(float));
    }
}

static __attribute__((noinline)) void gdn_store_vec_f16(void * restrict dst, const HVX_Vector * restrict src, uint32_t n) {
    __fp16 * restrict d16 = (__fp16 *) dst;
    const HVX_Vector v_min = hvx_vec_splat_f32(-65504.0f);
    const HVX_Vector v_max = hvx_vec_splat_f32(65504.0f);
    const uint32_t n64 = n / 64;
    const uint32_t rem = n % 64;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n64; ++i) {
        HVX_Vector v0 = gdn_clamp_f16_range_f32(src[2 * i + 0], v_min, v_max);
        HVX_Vector v1 = gdn_clamp_f16_range_f32(src[2 * i + 1], v_min, v_max);
        hvx_vmemu(d16 + i * 64) = hvx_vec_f32_to_f16(v0, v1);
    }
    if (rem) {
        HVX_Vector v0 = gdn_clamp_f16_range_f32(src[2 * n64 + 0], v_min, v_max);
        HVX_Vector v1 = (rem > 32) ? gdn_clamp_f16_range_f32(src[2 * n64 + 1], v_min, v_max) : Q6_V_vzero();
        hvx_vec_store_u(d16 + n64 * 64, rem * sizeof(__fp16), hvx_vec_f32_to_f16(v0, v1));
    }
}

static __attribute__((noinline)) void gdn_store_vec_f32(void * restrict dst, const HVX_Vector * restrict src, uint32_t n) {
    float * restrict d32 = (float *) dst;
    const uint32_t n32 = n / 32;
    const uint32_t rem = n % 32;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n32; ++i) {
        hvx_vmemu(d32 + i * 32) = src[i];
    }
    if (rem) {
        hvx_vec_store_u(d32 + n32 * 32, rem * sizeof(float), src[n32]);
    }
}

static __attribute__((noinline)) HVX_Vector gdn_vec_exp_f32(HVX_Vector v) {
    return hvx_vec_exp_f32(v);
}

static __attribute__((noinline)) void gdn_step_kda_f32(
    const struct htp_gdn_context * gctx,
    float * restrict s_work,
    void * restrict attn_out,
    const void * restrict q_t,
    const void * restrict k_t,
    const void * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    float scale,
    uint32_t S_v,
    const void * restrict k_next,
    bool has_memory
) {
    (void) k_next;
    (void) has_memory;
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = S_v / epv;
    const uint32_t nloe = S_v % epv;

    HVX_Vector * restrict vq  = vtcm_scratch + 0;
    HVX_Vector * restrict vk  = vtcm_scratch + 4;
    HVX_Vector * restrict vg  = vtcm_scratch + 8;
    float * restrict v_buf    = (float *) (vtcm_scratch + 12);
    float * restrict out_buf  = (float *) (vtcm_scratch + 16);

    gctx->load_q(vq, q_t, S_v);
    gctx->load_k(vk, k_t, S_v);
    gctx->load_v((HVX_Vector *) v_buf, v_t, S_v);

    for (uint32_t i = 0; i < nvec; ++i) {
        vg[i] = gdn_vec_exp_f32(hvx_vmemu(g_t + i * epv));
    }
    if (nloe) {
        vg[nvec] = gdn_vec_exp_f32(hvx_vec_load_u(g_t + nvec * epv, nloe * sizeof(float)));
    }

    const HVX_Vector vbeta  = hvx_vec_repl_f32(hvx_vmemu(beta_t));
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    uint32_t j = 0;
    for (; j + 8 <= S_v; j += 8) {
        float * row0 = s_work + (j + 0) * S_v;
        float * row1 = s_work + (j + 1) * S_v;
        float * row2 = s_work + (j + 2) * S_v;
        float * row3 = s_work + (j + 3) * S_v;
        float * row4 = s_work + (j + 4) * S_v;
        float * row5 = s_work + (j + 5) * S_v;
        float * row6 = s_work + (j + 6) * S_v;
        float * row7 = s_work + (j + 7) * S_v;

        HVX_Vector vsums = gdn_mul_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                            vg, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);

        HVX_Vector vattn = gdn_add_scaled_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                                   vk, vdelta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(out_buf + j, 8 * sizeof(float), res_attn);
    }
    for (; j + 4 <= S_v; j += 4) {
        float * row0 = s_work + (j + 0) * S_v;
        float * row1 = s_work + (j + 1) * S_v;
        float * row2 = s_work + (j + 2) * S_v;
        float * row3 = s_work + (j + 3) * S_v;

        HVX_Vector vsums = gdn_mul_dot4_f32(row0, row1, row2, row3, vg, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);

        HVX_Vector vattn = gdn_add_scaled_dot4_f32(row0, row1, row2, row3, vk, vdelta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(out_buf + j, 4 * sizeof(float), res_attn);
    }
    for (; j < S_v; ++j) {
        float * row = s_work + j * S_v;
        HVX_Vector vsum = gdn_mul_dot_f32(row, vg, vk, S_v);
        HVX_Vector vv_t = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
        HVX_Vector vdj  = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsum), vbeta);
        HVX_Vector vres = gdn_add_scaled_dot_f32(row, vk, vdj, vq, S_v);
        hvx_vec_store_u(out_buf + j, sizeof(float), hvx_vec_mul_f32_f32(vres, vscale));
    }

    gctx->store_out(attn_out, (const HVX_Vector *) out_buf, S_v);
}

static __attribute__((noinline)) void gdn_step_scalar_f32(
    const struct htp_gdn_context * gctx,
    float * restrict s_work,
    void * restrict attn_out,
    const void * restrict q_t,
    const void * restrict k_t,
    const void * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    float scale,
    uint32_t S_v,
    const void * restrict k_next,
    bool has_memory
) {
    HVX_Vector * restrict vq      = vtcm_scratch + 0;
    HVX_Vector * restrict vk      = vtcm_scratch + 4;
    HVX_Vector * restrict vk_next = vtcm_scratch + 8;
    float * restrict v_buf        = (float *) (vtcm_scratch + 12);
    float * restrict out_buf      = (float *) (vtcm_scratch + 16);
    float * restrict mem_buf      = (float *) (vtcm_scratch + 20);

    gctx->load_q(vq, q_t, S_v);
    gctx->load_k(vk, k_t, S_v);
    gctx->load_v((HVX_Vector *) v_buf, v_t, S_v);

    const HVX_Vector vgate  = gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t)));
    const HVX_Vector vbeta  = hvx_vec_repl_f32(hvx_vmemu(beta_t));
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    if (!has_memory) {
        if (!k_next) {
            uint32_t j = 0;
            for (; j + 8 <= S_v; j += 8) {
                float * row0 = s_work + (j + 0) * S_v;
                float * row1 = s_work + (j + 1) * S_v;
                float * row2 = s_work + (j + 2) * S_v;
                float * row3 = s_work + (j + 3) * S_v;
                float * row4 = s_work + (j + 4) * S_v;
                float * row5 = s_work + (j + 5) * S_v;
                float * row6 = s_work + (j + 6) * S_v;
                float * row7 = s_work + (j + 7) * S_v;

                HVX_Vector vmem   = gdn_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vk, S_v);
                HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
                HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), vbeta);

                HVX_Vector vattn0 = gdn_scale_add_dot4_f32(row0, row1, row2, row3, vgate, vk, vdelta, vq, S_v);
                HVX_Vector vattn1 = gdn_scale_add_dot4_f32(row4, row5, row6, row7, vgate, vk,
                                                           Q6_V_vror_VR(vdelta, 4 * sizeof(float)), vq, S_v);
                hvx_vec_store_u(out_buf + j + 0, 4 * sizeof(float), hvx_vec_mul_f32_f32(vattn0, vscale));
                hvx_vec_store_u(out_buf + j + 4, 4 * sizeof(float), hvx_vec_mul_f32_f32(vattn1, vscale));
            }
            for (; j + 4 <= S_v; j += 4) {
                float * row0 = s_work + (j + 0) * S_v;
                float * row1 = s_work + (j + 1) * S_v;
                float * row2 = s_work + (j + 2) * S_v;
                float * row3 = s_work + (j + 3) * S_v;

                HVX_Vector vmem   = gdn_dot4_f32(row0, row1, row2, row3, vk, S_v);
                HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
                HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), vbeta);

                HVX_Vector vattn = gdn_scale_add_dot4_f32(row0, row1, row2, row3, vgate, vk, vdelta, vq, S_v);
                hvx_vec_store_u(out_buf + j, 4 * sizeof(float), hvx_vec_mul_f32_f32(vattn, vscale));
            }
            for (; j < S_v; ++j) {
                float * row     = s_work + j * S_v;
                HVX_Vector vmem = gdn_dot_f32(row, vk, S_v);
                HVX_Vector vv_t = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
                HVX_Vector vdj  = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), vbeta);
                HVX_Vector vres = gdn_scale_add_dot_f32(row, vgate, vk, vdj, vq, S_v);
                hvx_vec_store_u(out_buf + j, sizeof(float), hvx_vec_mul_f32_f32(vres, vscale));
            }
            gctx->store_out(attn_out, (const HVX_Vector *) out_buf, S_v);
            return;
        }

        // Token 0 of multi-token tile: read-only Pass 1 to seed mem_buf
        uint32_t j = 0;
        for (; j + 8 <= S_v; j += 8) {
            float * row0 = s_work + (j + 0) * S_v;
            float * row1 = s_work + (j + 1) * S_v;
            float * row2 = s_work + (j + 2) * S_v;
            float * row3 = s_work + (j + 3) * S_v;
            float * row4 = s_work + (j + 4) * S_v;
            float * row5 = s_work + (j + 5) * S_v;
            float * row6 = s_work + (j + 6) * S_v;
            float * row7 = s_work + (j + 7) * S_v;

            HVX_Vector vmem = gdn_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vk, S_v);
            hvx_vec_store_u(mem_buf + j, 8 * sizeof(float), vmem);
        }
        for (; j + 4 <= S_v; j += 4) {
            float * row0 = s_work + (j + 0) * S_v;
            float * row1 = s_work + (j + 1) * S_v;
            float * row2 = s_work + (j + 2) * S_v;
            float * row3 = s_work + (j + 3) * S_v;

            HVX_Vector vmem = gdn_dot4_f32(row0, row1, row2, row3, vk, S_v);
            hvx_vec_store_u(mem_buf + j, 4 * sizeof(float), vmem);
        }
        for (; j < S_v; ++j) {
            HVX_Vector vmem = gdn_dot_f32(s_work + j * S_v, vk, S_v);
            hvx_vec_store_u(mem_buf + j, sizeof(float), vmem);
        }
    }

    if (k_next) {
        gctx->load_k(vk_next, k_next, S_v);

        uint32_t j = 0;
        for (; j + 4 <= S_v; j += 4) {
            float * row0 = s_work + (j + 0) * S_v;
            float * row1 = s_work + (j + 1) * S_v;
            float * row2 = s_work + (j + 2) * S_v;
            float * row3 = s_work + (j + 3) * S_v;

            HVX_Vector vmem   = hvx_vmemu(mem_buf + j);
            HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
            HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), vbeta);

            HVX_VectorPair vp = gdn_scale_add_dual_dot4_f32(row0, row1, row2, row3,
                                                            vgate, vk, vdelta, vq, vk_next, S_v);
            hvx_vec_store_u(out_buf + j, 4 * sizeof(float), hvx_vec_mul_f32_f32(Q6_V_lo_W(vp), vscale));
            hvx_vec_store_u(mem_buf + j, 4 * sizeof(float), Q6_V_hi_W(vp));
        }
        for (; j < S_v; ++j) {
            float * row       = s_work + j * S_v;
            HVX_Vector vmem   = hvx_vec_repl_f32(hvx_vmemu(mem_buf + j));
            HVX_Vector vv_t   = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
            HVX_Vector vdj    = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), vbeta);
            HVX_VectorPair vp = gdn_scale_add_dual_dot_f32(row, vgate, vk, vdj, vq, vk_next, S_v);
            hvx_vec_store_u(out_buf + j, sizeof(float), hvx_vec_mul_f32_f32(Q6_V_lo_W(vp), vscale));
            hvx_vec_store_u(mem_buf + j, sizeof(float), Q6_V_hi_W(vp));
        }
    } else {
        uint32_t j = 0;
        for (; j + 4 <= S_v; j += 4) {
            float * row0 = s_work + (j + 0) * S_v;
            float * row1 = s_work + (j + 1) * S_v;
            float * row2 = s_work + (j + 2) * S_v;
            float * row3 = s_work + (j + 3) * S_v;

            HVX_Vector vmem   = hvx_vmemu(mem_buf + j);
            HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
            HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), vbeta);

            HVX_Vector vattn = gdn_scale_add_dot4_f32(row0, row1, row2, row3, vgate, vk, vdelta, vq, S_v);
            hvx_vec_store_u(out_buf + j, 4 * sizeof(float), hvx_vec_mul_f32_f32(vattn, vscale));
        }
        for (; j < S_v; ++j) {
            float * row     = s_work + j * S_v;
            HVX_Vector vmem = hvx_vec_repl_f32(hvx_vmemu(mem_buf + j));
            HVX_Vector vv_t = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
            HVX_Vector vdj  = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), vbeta);
            HVX_Vector vres = gdn_scale_add_dot_f32(row, vgate, vk, vdj, vq, S_v);
            hvx_vec_store_u(out_buf + j, sizeof(float), hvx_vec_mul_f32_f32(vres, vscale));
        }
    }

    gctx->store_out(attn_out, (const HVX_Vector *) out_buf, S_v);
}

static inline uint32_t gdn_read_seq_idx(const void * ids_data, uint32_t ids_type, uint32_t iv3) {
    if (!ids_data) {
        return iv3;
    }
    return (ids_type == HTP_TYPE_I64)
        ? (uint32_t) (((const int64_t *) ids_data)[iv3])
        : (uint32_t) (((const int32_t *) ids_data)[iv3]);
}

static inline bool gdn_has_replay(const struct htp_ops_context * octx) {
    return octx->src[6] != NULL && octx->src[7] != NULL;
}

static inline int gdn_prepare_aux_data(
    struct htp_ops_context * octx,
    const struct htp_tensor * t,
    void ** out_buf
) {
    if (!t) {
        *out_buf = NULL;
        return HTP_STATUS_OK;
    }
    const size_t nbytes = hex_round_up(htp_tensor_nbytes(t), 128);
    void * buf = (nbytes <= octx->ctx->ddr_spad_size) ? octx->ctx->ddr_spad_base : memalign(128, nbytes);
    if (!buf) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    if (htp_tensor_read(&octx->ctx->main_th, buf, nbytes, t) == 0) {
        if (buf != octx->ctx->ddr_spad_base) {
            free(buf);
        }
        return HTP_STATUS_INTERNAL_ERR;
    }
    *out_buf = buf;
    return HTP_STATUS_OK;
}

static inline void gdn_dma_push_tile_inputs(
    dma_queue * dma_q,
    void * vtcm_q,
    void * vtcm_k,
    void * vtcm_v,
    void * vtcm_g,
    void * vtcm_b,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    const struct htp_tensor * g,
    const struct htp_tensor * beta,
    uint32_t iq3, uint32_t iq1,
    uint32_t ik3, uint32_t ik1,
    uint32_t iv3, uint32_t iv1,
    uint32_t t_base,
    uint32_t tile_tokens,
    uint32_t q_row_bytes,
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    uint32_t g_row_bytes
) {
    const dma_addr_t q_dma = q->data + ((size_t) iq3 * q->nb[3] + (size_t) t_base * q->nb[2] + (size_t) iq1 * q->nb[1]);
    const dma_addr_t k_dma = k->data + ((size_t) ik3 * k->nb[3] + (size_t) t_base * k->nb[2] + (size_t) ik1 * k->nb[1]);
    const dma_addr_t v_dma = v->data + ((size_t) iv3 * v->nb[3] + (size_t) t_base * v->nb[2] + (size_t) iv1 * v->nb[1]);
    const dma_addr_t g_dma = g->data + ((size_t) iv3 * g->nb[3] + (size_t) t_base * g->nb[2] + (size_t) iv1 * g->nb[1]);
    const dma_addr_t b_dma = beta->data + ((size_t) iv3 * beta->nb[3] + (size_t) t_base * beta->nb[2] + (size_t) iv1 * beta->nb[1]);

    dma_queue_push(dma_q, dma_make_data(vtcm_q, q_dma), q_row_bytes, q->nb[2], q_row_bytes, tile_tokens);
    dma_queue_push(dma_q, dma_make_data(vtcm_k, k_dma), k_row_bytes, k->nb[2], k_row_bytes, tile_tokens);
    dma_queue_push(dma_q, dma_make_data(vtcm_v, v_dma), v_row_bytes, v->nb[2], v_row_bytes, tile_tokens);
    dma_queue_push(dma_q, dma_make_data(vtcm_g, g_dma), g_row_bytes, g->nb[2], g_row_bytes, tile_tokens);
    dma_queue_push(dma_q, dma_make_data(vtcm_b, b_dma), sizeof(float), beta->nb[2], sizeof(float), tile_tokens);
}

static __attribute__((noinline)) void gdn_replay_step_f32(
    float * restrict s_work,
    const float * restrict k_t,
    const float * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    bool kda,
    uint32_t S_v
) {
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = S_v / epv;
    const uint32_t nloe = S_v % epv;

    HVX_Vector * restrict vk = vtcm_scratch + 0;
    HVX_Vector * restrict vg = vtcm_scratch + 4;
    float * restrict v_buf   = (float *) (vtcm_scratch + 8);

    gdn_load_vec_f32(vk, k_t, S_v);
    gdn_load_vec_f32((HVX_Vector *) v_buf, v_t, S_v);

    HVX_Vector vgate = Q6_V_vzero();
    if (kda) {
        for (uint32_t i = 0; i < nvec; ++i) {
            vg[i] = gdn_vec_exp_f32(hvx_vmemu(g_t + i * epv));
        }
        if (nloe) {
            vg[nvec] = gdn_vec_exp_f32(hvx_vec_load_u(g_t + nvec * epv, nloe * sizeof(float)));
        }
    } else {
        vgate = gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t)));
    }

    const HVX_Vector vbeta = hvx_vec_repl_f32(hvx_vmemu(beta_t));

    uint32_t j = 0;
    for (; j + 8 <= S_v; j += 8) {
        float * row0 = s_work + (j + 0) * S_v;
        float * row1 = s_work + (j + 1) * S_v;
        float * row2 = s_work + (j + 2) * S_v;
        float * row3 = s_work + (j + 3) * S_v;
        float * row4 = s_work + (j + 4) * S_v;
        float * row5 = s_work + (j + 5) * S_v;
        float * row6 = s_work + (j + 6) * S_v;
        float * row7 = s_work + (j + 7) * S_v;

        HVX_Vector vsums = kda
            ? gdn_mul_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vg, vk, S_v)
            : gdn_mul_scalar_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vgate, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsums), vbeta);

        gdn_add_scaled8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vk, vdelta, S_v);
    }
    for (; j + 4 <= S_v; j += 4) {
        float * row0 = s_work + (j + 0) * S_v;
        float * row1 = s_work + (j + 1) * S_v;
        float * row2 = s_work + (j + 2) * S_v;
        float * row3 = s_work + (j + 3) * S_v;

        HVX_Vector vsums = kda
            ? gdn_mul_dot4_f32(row0, row1, row2, row3, vg, vk, S_v)
            : gdn_mul_scalar_dot4_f32(row0, row1, row2, row3, vgate, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsums), vbeta);

        gdn_add_scaled4_f32(row0, row1, row2, row3, vk, vdelta, S_v);
    }
    for (; j < S_v; ++j) {
        float * row = s_work + j * S_v;
        HVX_Vector vsum = kda
            ? gdn_mul_dot_f32(row, vg, vk, S_v)
            : gdn_mul_scalar_dot_f32(row, vgate, vk, S_v);
        HVX_Vector vv_t = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
        HVX_Vector vdj  = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsum), vbeta);
        gdn_add_scaled_f32(row, vk, vdj, S_v);
    }
}

static void gdn_replay_f32(
    const struct htp_ops_context * octx,
    dma_queue * dma_q,
    float * restrict s_work,
    float * restrict k_buf,
    float * restrict v_buf,
    float * restrict g_buf,
    float * restrict b_buf,
    HVX_Vector * restrict vtcm_scratch,
    uint32_t tile_cap,
    uint32_t ik1,
    uint32_t iv1,
    uint32_t iv3,
    uint32_t n_steps,
    uint32_t n_pend,
    bool kda,
    uint32_t S_v
) {
    const struct htp_tensor * pend_k  = octx->src[6];
    const struct htp_tensor * pend_v  = octx->src[7];
    const struct htp_tensor * pend_gb = octx->src[8];

    const uint32_t vec_bytes = S_v * sizeof(float);
    const uint32_t g_elems   = kda ? S_v : 1;
    const uint32_t g_bytes   = g_elems * sizeof(float);

    const dma_addr_t pk_base  = pend_k->data  + (size_t) iv3 * pend_k->nb[3]  + (size_t) ik1 * pend_k->nb[1];
    const dma_addr_t pv_base  = pend_v->data  + (size_t) iv3 * pend_v->nb[3]  + (size_t) iv1 * pend_v->nb[1];
    const dma_addr_t pgb_base = pend_gb->data + (size_t) iv3 * pend_gb->nb[3] + (size_t) iv1 * pend_gb->nb[1];

    for (uint32_t t_base = 0; t_base < n_steps; t_base += tile_cap) {
        const uint32_t tile_tokens = hex_smin(tile_cap, n_steps - t_base);

        const dma_addr_t pk_dma = pk_base  + (size_t) t_base * pend_k->nb[2];
        const dma_addr_t pv_dma = pv_base  + (size_t) t_base * pend_v->nb[2];
        const dma_addr_t pg_dma = pgb_base + (size_t) t_base * pend_gb->nb[2];
        const dma_addr_t pb_dma = pgb_base + (size_t) (n_pend + t_base) * pend_gb->nb[2];

        dma_queue_push(dma_q, dma_make_data(k_buf, pk_dma), vec_bytes, pend_k->nb[2], vec_bytes, tile_tokens);
        dma_queue_push(dma_q, dma_make_data(v_buf, pv_dma), vec_bytes, pend_v->nb[2], vec_bytes, tile_tokens);
        dma_queue_push(dma_q, dma_make_data(g_buf, pg_dma), g_bytes, pend_gb->nb[2], g_bytes, tile_tokens);
        dma_queue_push(dma_q, dma_make_data(b_buf, pb_dma), sizeof(float), pend_gb->nb[2], sizeof(float), tile_tokens);
        for (int d = 0; d < 4; ++d) {
            dma_queue_pop(dma_q);
        }

        for (uint32_t t_local = 0; t_local < tile_tokens; ++t_local) {
            gdn_replay_step_f32(
                s_work,
                k_buf + (size_t) t_local * S_v,
                v_buf + (size_t) t_local * S_v,
                g_buf + (size_t) t_local * g_elems,
                b_buf + t_local,
                vtcm_scratch, kda, S_v);
        }
    }
}

static void gated_delta_net_f32_pp_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * state = octx->src[5];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_v      = kparams->S_v;
    const uint32_t H        = kparams->H;
    const uint32_t n_tokens = kparams->n_tokens;
    const uint32_t n_seqs   = kparams->n_seqs;
    const uint32_t K        = kparams->K;
    const uint32_t row_end  = gctx->row_start + gctx->nrows;

    if (ith >= gctx->nrows) {
        return;
    }

    const struct htp_tensor * dst_cache = octx->dsts[1];
    const float scale = kparams->scale;

    const uint32_t q_row_bytes    = S_v * ((q->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t k_row_bytes    = S_v * ((k->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t v_row_bytes    = S_v * ((v->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t g_row_bytes    = (kparams->kda ? S_v : 1) * sizeof(float);
    const uint32_t out_row_bytes  = S_v * ((dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t dst_row_stride = H * out_row_bytes;

    dma_queue * dma_q = th->dma_q;
    const struct htp_gdn_vtcm_layout * layout = &gctx->layout;
    uint8_t * th_vtcm = gctx->vtcm_base + layout->bytes_per_hvx * ith;
    float * s_work_curr = (float *) th_vtcm;
    HVX_Vector * vtcm_scratch = (HVX_Vector *) (th_vtcm + layout->off_scratch);

    uint8_t * q_spad[2];
    uint8_t * k_spad[2];
    uint8_t * v_spad[2];
    uint8_t * g_spad[2];
    uint8_t * o_spad[2];
    float *   beta_spad[2];
    for (int b = 0; b < 2; ++b) {
        uint8_t * spad = th_vtcm + layout->off_spad + (size_t) b * layout->spad_stride;
        q_spad[b]    = spad + 0 * layout->tile_vec_bytes;
        k_spad[b]    = spad + 1 * layout->tile_vec_bytes;
        v_spad[b]    = spad + 2 * layout->tile_vec_bytes;
        g_spad[b]    = spad + 3 * layout->tile_vec_bytes;
        o_spad[b]    = spad + 4 * layout->tile_vec_bytes;
        beta_spad[b] = (float *) (spad + 5 * layout->tile_vec_bytes);
    }

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const uint32_t state_seq_stride    = kparams->state_seq_stride;
    const uint32_t state_size_per_snap = kparams->state_size_per_snap;
    const dma_addr_t state_out_dma_base = dst_cache ? dst_cache->data : (dst->data + (size_t) S_v * H * n_tokens * n_seqs * sizeof(float));
    const bool replay = gctx->replay;
    const bool keep   = gctx->keep;

    struct htp_thread_trace * tr = th->trace;
    const gdn_step_fn_t step_fn  = gctx->step_fn;
    const uint32_t n_tiles       = (n_tokens + HTP_GDN_TOKEN_TILE - 1) / HTP_GDN_TOKEN_TILE;

    for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth) {
        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);

        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);
        const uint32_t is3 = gdn_read_seq_idx(gctx->ids_data, gctx->ids_type, iv3);

        const dma_addr_t s_in  = state->data + ((size_t) is3 * state_seq_stride + (size_t) iv1 * S_v * S_v) * sizeof(float);
        const dma_addr_t s_out = state_out_dma_base + ((size_t) iv3 * H + iv1) * S_v * S_v * sizeof(float);

        dma_queue_push(dma_q, dma_make_data(s_work_curr, s_in),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), S_v);
        dma_queue_pop(dma_q);

        if (replay) {
            const int32_t raw_n_rep = gctx->n_rep_data[iv3];
            const uint32_t n_steps = raw_n_rep <= 0 ? 0 : hex_smin((uint32_t) raw_n_rep, gctx->n_pend);
            if (n_steps > 0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
                gdn_replay_f32(octx, dma_q, s_work_curr,
                               (float *) k_spad[0], (float *) v_spad[0], (float *) g_spad[0], beta_spad[0],
                               vtcm_scratch, HTP_GDN_TOKEN_TILE,
                               ik1, iv1, iv3, n_steps, gctx->n_pend,
                               kparams->kda != 0, S_v);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
            }
            if (keep) {
                dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                               S_v * sizeof(float), S_v * sizeof(float),
                               S_v * sizeof(float), S_v);
                dma_queue_pop(dma_q);
            }
        }

        const uint32_t first_tokens = hex_smin(HTP_GDN_TOKEN_TILE, n_tokens);
        gdn_dma_push_tile_inputs(dma_q, q_spad[0], k_spad[0], v_spad[0], g_spad[0], beta_spad[0],
                                 q, k, v, g, beta, iq3, iq1, ik3, ik1, iv3, iv1,
                                 0, first_tokens, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);

        for (uint32_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            const uint32_t curr_buf    = tile_idx & 1;
            const uint32_t next_buf    = curr_buf ^ 1;
            const uint32_t t_base      = tile_idx * HTP_GDN_TOKEN_TILE;
            const uint32_t tile_tokens = hex_smin(HTP_GDN_TOKEN_TILE, n_tokens - t_base);

            for (int d = 0; d < 5; ++d) {
                dma_queue_pop(dma_q);
            }
            if (tile_idx > 0) {
                dma_queue_pop(dma_q);
            }

            if (K <= 1 && tile_idx + 1 < n_tiles) {
                const uint32_t next_t_base = (tile_idx + 1) * HTP_GDN_TOKEN_TILE;
                const uint32_t next_tokens = hex_smin(HTP_GDN_TOKEN_TILE, n_tokens - next_t_base);
                gdn_dma_push_tile_inputs(dma_q, q_spad[next_buf], k_spad[next_buf], v_spad[next_buf], g_spad[next_buf], beta_spad[next_buf],
                                         q, k, v, g, beta, iq3, iq1, ik3, ik1, iv3, iv1,
                                         next_t_base, next_tokens, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);
            }

            const uint8_t * q_curr = q_spad[curr_buf];
            const uint8_t * k_curr = k_spad[curr_buf];
            const uint8_t * v_curr = v_spad[curr_buf];
            const uint8_t * g_curr = g_spad[curr_buf];
            const float *   b_curr = beta_spad[curr_buf];
            uint8_t *       o_curr = o_spad[curr_buf];

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
            for (uint32_t t_local = 0; t_local < tile_tokens; ++t_local) {
                const void * k_next = (t_local + 1 < tile_tokens) ? (k_curr + (t_local + 1) * k_row_bytes) : NULL;
                step_fn(gctx, s_work_curr,
                        o_curr + t_local * out_row_bytes,
                        q_curr + t_local * q_row_bytes,
                        k_curr + t_local * k_row_bytes,
                        v_curr + t_local * v_row_bytes,
                        (const float *) (g_curr + t_local * g_row_bytes),
                        b_curr + t_local,
                        vtcm_scratch, scale, S_v, k_next, t_local > 0);

                if (K > 1) {
                    const uint32_t t = t_base + t_local;
                    const int32_t target_slot = (int32_t) n_tokens - 1 - (int32_t) t;
                    if (target_slot > 0 && target_slot < (int32_t) K) {
                        const dma_addr_t snap_dma = state_out_dma_base +
                            ((size_t) target_slot * state_size_per_snap + ((size_t) iv3 * H + iv1) * S_v * S_v) * sizeof(float);
                        dma_queue_push(dma_q, dma_make_data(snap_dma, s_work_curr),
                                       S_v * sizeof(float), S_v * sizeof(float),
                                       S_v * sizeof(float), S_v);
                        dma_queue_pop(dma_q);
                    }
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

            if (K > 1 && tile_idx + 1 < n_tiles) {
                const uint32_t next_t_base = (tile_idx + 1) * HTP_GDN_TOKEN_TILE;
                const uint32_t next_tokens = hex_smin(HTP_GDN_TOKEN_TILE, n_tokens - next_t_base);
                gdn_dma_push_tile_inputs(dma_q, q_spad[next_buf], k_spad[next_buf], v_spad[next_buf], g_spad[next_buf], beta_spad[next_buf],
                                         q, k, v, g, beta, iq3, iq1, ik3, ik1, iv3, iv1,
                                         next_t_base, next_tokens, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);
            }

            const dma_addr_t attn_out_dma = dst->data +
                ((size_t) (iv3 * n_tokens + t_base) * H + iv1) * out_row_bytes;
            dma_queue_push(dma_q, dma_make_data(attn_out_dma, o_curr),
                           dst_row_stride, out_row_bytes, out_row_bytes, tile_tokens);
        }

        dma_queue_pop(dma_q);

        if (!keep) {
            dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                           S_v * sizeof(float), S_v * sizeof(float),
                           S_v * sizeof(float), S_v);
            dma_queue_pop(dma_q);
        }
    }
    dma_queue_flush(dma_q);
}

static void gated_delta_net_f32_tg_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * state = octx->src[5];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_v      = kparams->S_v;
    const uint32_t H        = kparams->H;
    const uint32_t n_seqs   = kparams->n_seqs;
    const uint32_t row_end  = gctx->row_start + gctx->nrows;

    if (ith >= gctx->nrows) {
        return;
    }

    const struct htp_tensor * dst_cache = octx->dsts[1];
    const float scale = kparams->scale;

    const uint32_t q_row_bytes   = S_v * ((q->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t k_row_bytes   = S_v * ((k->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t v_row_bytes   = S_v * ((v->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t g_row_bytes   = (kparams->kda ? S_v : 1) * sizeof(float);
    const uint32_t out_row_bytes = S_v * ((dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));

    dma_queue * dma_q = th->dma_q;
    const struct htp_gdn_vtcm_layout * layout = &gctx->layout;
    uint8_t * th_vtcm = gctx->vtcm_base + layout->bytes_per_hvx * ith;
    float * s_work[2];
    s_work[0] = (float *) th_vtcm;
    s_work[1] = (float *) (th_vtcm + layout->state_aligned);
    HVX_Vector * vtcm_scratch = (HVX_Vector *) (th_vtcm + layout->off_scratch);

    uint8_t * q_spad[2];
    uint8_t * k_spad[2];
    uint8_t * v_spad[2];
    uint8_t * g_spad[2];
    uint8_t * o_spad[2];
    float *   beta_spad[2];
    for (int b = 0; b < 2; ++b) {
        uint8_t * spad = th_vtcm + layout->off_spad + (size_t) b * layout->spad_stride;
        q_spad[b]    = spad + 0 * layout->tile_vec_bytes;
        k_spad[b]    = spad + 1 * layout->tile_vec_bytes;
        v_spad[b]    = spad + 2 * layout->tile_vec_bytes;
        g_spad[b]    = spad + 3 * layout->tile_vec_bytes;
        o_spad[b]    = spad + 4 * layout->tile_vec_bytes;
        beta_spad[b] = (float *) (spad + 5 * layout->tile_vec_bytes);
    }

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const uint32_t state_seq_stride = kparams->state_seq_stride;
    const dma_addr_t state_out_dma_base = dst_cache ? dst_cache->data : (dst->data + (size_t) S_v * H * n_seqs * sizeof(float));

    uint32_t ir_prefetch = gctx->row_start + ith;
    int spad_idx = 0;

    // Prefetch preamble (up to 2 steps)
    for (int step = 0; step < 2 && ir_prefetch < row_end; step++) {
        const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
        const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
        const uint32_t piq1 = fastmodulo(piv1, q->ne[1], fd_q1);
        const uint32_t pik1 = fastmodulo(piv1, k->ne[1], fd_k1);
        const uint32_t piq3 = fastdiv(piv3, fd_rq3);
        const uint32_t pik3 = fastdiv(piv3, fd_rk3);
        const uint32_t pis3 = gdn_read_seq_idx(gctx->ids_data, gctx->ids_type, piv3);

        const dma_addr_t ps_in  = state->data + ((size_t) pis3 * state_seq_stride + (size_t) piv1 * S_v * S_v) * sizeof(float);
        const dma_addr_t ps_out = state_out_dma_base + ((size_t) piv3 * H + piv1) * S_v * S_v * sizeof(float);
        const dma_addr_t po_out = dst->data + ((size_t) piv3 * H + piv1) * out_row_bytes;

        dma_queue_push(dma_q, dma_make_data(ps_out, s_work[spad_idx]),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), 0);
        dma_queue_push(dma_q, dma_make_data(po_out, o_spad[spad_idx]),
                       out_row_bytes, out_row_bytes, out_row_bytes, 0);

        dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), S_v);
        gdn_dma_push_tile_inputs(dma_q, q_spad[spad_idx], k_spad[spad_idx], v_spad[spad_idx], g_spad[spad_idx], beta_spad[spad_idx],
                                 q, k, v, g, beta, piq3, piq1, pik3, pik1, piv3, piv1,
                                 0, 1, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);

        ir_prefetch += nth;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    const gdn_step_fn_t step_fn  = gctx->step_fn;

    int curr_spad_idx = 0;
    for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth) {
        for (int d = 0; d < 8; ++d) {
            dma_queue_pop(dma_q);
        }

        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);

        const dma_addr_t s_out  = state_out_dma_base + ((size_t) iv3 * H + iv1) * S_v * S_v * sizeof(float);
        const dma_addr_t po_out = dst->data + ((size_t) iv3 * H + iv1) * out_row_bytes;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        step_fn(gctx, s_work[curr_spad_idx], o_spad[curr_spad_idx],
                q_spad[curr_spad_idx], k_spad[curr_spad_idx], v_spad[curr_spad_idx],
                (const float *) g_spad[curr_spad_idx], beta_spad[curr_spad_idx],
                vtcm_scratch, scale, S_v, NULL, false);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        dma_queue_push(dma_q, dma_make_data(s_out, s_work[curr_spad_idx]),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), S_v);
        dma_queue_push(dma_q, dma_make_data(po_out, o_spad[curr_spad_idx]),
                       out_row_bytes, out_row_bytes, out_row_bytes, 1);

        if (ir_prefetch < row_end) {
            const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
            const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
            const uint32_t piq1 = fastmodulo(piv1, q->ne[1], fd_q1);
            const uint32_t pik1 = fastmodulo(piv1, k->ne[1], fd_k1);
            const uint32_t piq3 = fastdiv(piv3, fd_rq3);
            const uint32_t pik3 = fastdiv(piv3, fd_rk3);
            const uint32_t pis3 = gdn_read_seq_idx(gctx->ids_data, gctx->ids_type, piv3);

            const dma_addr_t ps_in = state->data + ((size_t) pis3 * state_seq_stride + (size_t) piv1 * S_v * S_v) * sizeof(float);

            dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in),
                           S_v * sizeof(float), S_v * sizeof(float),
                           S_v * sizeof(float), S_v);
            gdn_dma_push_tile_inputs(dma_q, q_spad[spad_idx], k_spad[spad_idx], v_spad[spad_idx], g_spad[spad_idx], beta_spad[spad_idx],
                                     q, k, v, g, beta, piq3, piq1, pik3, pik1, piv3, piv1,
                                     0, 1, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);

            ir_prefetch += nth;
            spad_idx ^= 1;
        }

        curr_spad_idx ^= 1;
    }
    dma_queue_flush(dma_q);
}

// Asymmetric master-worker barrier in L2-cached DDR (separate cache lines, zero syncht)
typedef struct __attribute__((aligned(128))) {
    atomic_uint done_count;
    uint8_t     pad0[124];
    atomic_uint go_seq;
    uint8_t     pad1[124];
} gdn_barrier_t;

static inline void gdn_barrier_init(gdn_barrier_t * b) {
    atomic_init(&b->done_count, 0u);
    atomic_init(&b->go_seq, 0u);
}

static inline void gdn_barrier_wait_workers(gdn_barrier_t * b, uint32_t n_workers) {
    if (n_workers <= 1u) {
        return;
    }
    const uint32_t target = n_workers - 1u;
    while (atomic_load_explicit(&b->done_count, memory_order_acquire) != target) {
        hex_pause();
    }
    atomic_store_explicit(&b->done_count, 0u, memory_order_relaxed);
}

static inline void gdn_barrier_release_workers(gdn_barrier_t * b, uint32_t * seq) {
    const uint32_t next = *seq + 1u;
    *seq = next;
    atomic_store_explicit(&b->go_seq, next, memory_order_release);
}

static inline void gdn_barrier_worker_sync(gdn_barrier_t * b, uint32_t * seq) {
    const uint32_t next = *seq + 1u;
    *seq = next;
    atomic_fetch_add_explicit(&b->done_count, 1u, memory_order_release);
    while (atomic_load_explicit(&b->go_seq, memory_order_acquire) != next) {
        hex_pause();
    }
}

static inline void gdn_barrier_all(gdn_barrier_t * b, uint32_t * seq, uint32_t i, uint32_t n_workers) {
    if (i == 0u) {
        gdn_barrier_wait_workers(b, n_workers);
        gdn_barrier_release_workers(b, seq);
    } else {
        gdn_barrier_worker_sync(b, seq);
    }
}

struct htp_gdn_head_ptrs {
    float *  s_state;
    __fp16 * s_col_tiles;
    __fp16 * s_update_tiles;

    void *  q_buf[2];
    void *  k_buf[2];
    void *  v_buf[2];
    void *  o_buf[2];
    float * g_f32;
    float * b_f32;

    __fp16 * k_f16;

    __fp16 * q_row_tiles;
    __fp16 * q_prime_row_tiles;
    __fp16 * k_row_tiles;
    __fp16 * k_col_tiles;
    __fp16 * k_prime_row_tiles;
    __fp16 * k_col_tiles_64x128[2];
    __fp16 * kk_tiles;
    __fp16 * qk_tiles;
    __fp16 * v_inter_tiles;
    __fp16 * o_inter_tiles;
    __fp16 * inv_row_tiles;
    __fp16 * a_row_tiles;
    __fp16 * v_prime_col_tiles;
    __fp16 * delta_tiles;
    __fp16 * o_intra_tiles;
    __fp16 * d_row_tiles;

    __fp16 * gamma;
    __fp16 * lambda_init_f16;
    float *  lambda_init[2];
    __fp16 * decay_a;

    HVX_Vector * vtcm_m;
    HVX_Vector * vtcm_tmp;

    uint32_t   iv1;
    uint32_t   iv3;
    uint32_t   iq1;
    uint32_t   ik1;
    uint32_t   iq3;
    uint32_t   ik3;
    dma_addr_t state_in_dma;
    dma_addr_t state_out_dma;
};

struct gdn_pp_vtcm_layout {
    size_t off_s_state;
    size_t off_s_col_tiles;
    size_t off_s_update_tiles;

    size_t off_q_buf[2];
    size_t off_k_buf[2];
    size_t off_v_buf[2];
    size_t off_o_buf[2];
    size_t off_k_f16;
    size_t off_g_f32;
    size_t off_b_f32;
    size_t off_g_raw[2][2];
    size_t off_b_raw[2][2];

    size_t off_k_row_tiles;
    size_t off_k_prime_row_tiles;
    size_t off_k_col_tiles;
    size_t off_k_col_tiles_64x128[2];
    size_t off_q_row_tiles;
    size_t off_q_prime_row_tiles;
    size_t off_v_inter_tiles;
    size_t off_o_inter_tiles;
    size_t off_o_intra_tiles;
    size_t off_d_row_tiles;

    size_t off_kk_tiles;
    size_t off_qk_tiles;
    size_t off_inv_row_tiles;
    size_t off_a_row_tiles;

    size_t off_gamma;
    size_t off_lambda_init[2];
    size_t off_decay_a;

    size_t off_hvx_scratch;
    size_t off_scales_1;

    size_t state_f32_bytes;
    size_t state_tiles_bytes;
    size_t q_buf_bytes;
    size_t k_buf_bytes;
    size_t v_buf_bytes;
    size_t o_buf_bytes;
    size_t act_f16_bytes;
    size_t dma_scalar_bytes;
    size_t tile_64xSv_bytes;
    size_t tile_64x64_bytes;
    size_t decay_bytes;
    size_t hvx_scratch_bytes;
    size_t hmx_group_pad;
    size_t total_bytes;
    bool   need_k_f16;
    bool   separate_aliases;
};

enum gdn_hmx_op {
    GDN_HMX_OP_H1_FULL = 0,
    GDN_HMX_OP_H1      = 1,
    GDN_HMX_OP_H2      = 2,
    GDN_HMX_OP_H3      = 3,
    GDN_HMX_OP_H3_NEXT = 4,
};

struct htp_gdn_hmx_batch_task {
    const struct htp_gdn_head_ptrs * heads;
    uint32_t                         n_batch;
    uint32_t                         n_sv_tiles;
    uint32_t                         op;
    uint32_t                         buf_idx;
    uint8_t *                        hmx_scales;
};

static inline void gdn_hmx_dot_tile_deep(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tile,
    uint32_t       dot_range
) {
    asm volatile(
        HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
        HMX_STORE_AFTER_F16("%3", "%4")
        :
        : "r"(dot_range), "r"(row_tiles), "r"(col_tiles), "r"(out_tile), "r"(0)
        : "memory"
    );
}

static inline void gdn_hmx_run_gemm(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tiles,
    uint32_t       n_row_tiles,
    uint32_t       n_col_tiles,
    uint32_t       n_dot_tiles
) {
    const size_t   dot_stride = (size_t) n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    const uint32_t dot_range  = n_dot_tiles * HMX_FP16_TILE_SIZE - 1u;
    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * r_tiles = row_tiles + r * dot_stride;
        const __fp16 * c_tiles = col_tiles;
        __fp16 *       o_tile  = out_tiles + r * n_col_tiles * HMX_FP16_TILE_N_ELMS;

        for (uint32_t c = 0; c < n_col_tiles; ++c) {
            gdn_hmx_dot_tile_deep(r_tiles, c_tiles, o_tile, dot_range);
            c_tiles += dot_stride;
            o_tile  += HMX_FP16_TILE_N_ELMS;
        }
    }
}

static void htp_gdn_hmx_batch_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_hmx_batch_task * task = (const struct htp_gdn_hmx_batch_task *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) task->hmx_scales));

    const struct htp_gdn_head_ptrs * heads      = task->heads;
    const uint32_t                   n_batch    = task->n_batch;
    const uint32_t                   n_sv_tiles = task->n_sv_tiles;
    const uint32_t                   buf_idx    = task->buf_idx;

    const size_t   dot_stride_sv = (size_t) n_sv_tiles * HMX_FP16_TILE_N_ELMS;
    const uint32_t dot_range_sv  = n_sv_tiles * HMX_FP16_TILE_SIZE - 1u;

    switch (task->op) {
        case GDN_HMX_OP_H1_FULL:
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_hmx_run_gemm(heads[h].k_row_tiles,       heads[h].k_col_tiles, heads[h].kk_tiles,      2u, 2u,         n_sv_tiles);
                gdn_hmx_run_gemm(heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, 2u, n_sv_tiles, n_sv_tiles);
                gdn_hmx_run_gemm(heads[h].q_row_tiles,       heads[h].k_col_tiles, heads[h].qk_tiles,      2u, 2u,         n_sv_tiles);
                // Split O_inter col 0 into H1 to balance H1 vs H2
                gdn_hmx_dot_tile_deep(heads[h].q_prime_row_tiles,                 heads[h].s_col_tiles, heads[h].o_inter_tiles,                                     dot_range_sv);
                gdn_hmx_dot_tile_deep(heads[h].q_prime_row_tiles + dot_stride_sv, heads[h].s_col_tiles, heads[h].o_inter_tiles + n_sv_tiles * HMX_FP16_TILE_N_ELMS, dot_range_sv);
            }
            break;
        case GDN_HMX_OP_H1:
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_hmx_run_gemm(heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, 2u, n_sv_tiles, n_sv_tiles);
                gdn_hmx_run_gemm(heads[h].q_row_tiles,       heads[h].k_col_tiles, heads[h].qk_tiles,      2u, 2u,         n_sv_tiles);
                gdn_hmx_dot_tile_deep(heads[h].q_prime_row_tiles,                 heads[h].s_col_tiles, heads[h].o_inter_tiles,                                     dot_range_sv);
                gdn_hmx_dot_tile_deep(heads[h].q_prime_row_tiles + dot_stride_sv, heads[h].s_col_tiles, heads[h].o_inter_tiles + n_sv_tiles * HMX_FP16_TILE_N_ELMS, dot_range_sv);
            }
            break;
        case GDN_HMX_OP_H2:
            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_fa_qk_dot_tile(
                    (const __fp16 *) heads[h].vtcm_m,
                    heads[h].inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS,
                    (__fp16 *) heads[h].vtcm_tmp,
                    1u
                );
                hmx_fa_qk_dot_tile(
                    (const __fp16 *) heads[h].vtcm_m + HMX_FP16_TILE_N_ELMS,
                    (const __fp16 *) heads[h].vtcm_tmp,
                    heads[h].inv_row_tiles + 2 * HMX_FP16_TILE_N_ELMS,
                    1u
                );

                // Write delta_tiles in col-major tile order [c][r] so O_INTRA reads in place
                const size_t   dot_stride = 2u * HMX_FP16_TILE_N_ELMS;
                const uint32_t dot_range  = 2u * HMX_FP16_TILE_SIZE - 1u;
                for (uint32_t r = 0; r < 2u; ++r) {
                    const __fp16 * r_tiles = heads[h].inv_row_tiles + r * dot_stride;
                    const __fp16 * c_tiles = heads[h].v_prime_col_tiles;
                    for (uint32_t c = 0; c < n_sv_tiles; ++c) {
                        __fp16 * o_tile = heads[h].delta_tiles + (c * 2u + r) * HMX_FP16_TILE_N_ELMS;
                        gdn_hmx_dot_tile_deep(r_tiles, c_tiles, o_tile, dot_range);
                        c_tiles += dot_stride;
                    }
                }

                gdn_hmx_run_gemm(heads[h].a_row_tiles, heads[h].delta_tiles, heads[h].o_intra_tiles, 2u, n_sv_tiles, 2u);
                for (uint32_t r = 0; r < 2u; ++r) {
                    const __fp16 * r_tiles = heads[h].q_prime_row_tiles + r * dot_stride_sv;
                    const __fp16 * c_tiles = heads[h].s_col_tiles + dot_stride_sv;
                    __fp16 *       o_tile  = heads[h].o_inter_tiles + (r * n_sv_tiles + 1u) * HMX_FP16_TILE_N_ELMS;
                    for (uint32_t c = 1u; c < n_sv_tiles; ++c) {
                        gdn_hmx_dot_tile_deep(r_tiles, c_tiles, o_tile, dot_range_sv);
                        c_tiles += dot_stride_sv;
                        o_tile  += HMX_FP16_TILE_N_ELMS;
                    }
                }
            }
            break;
        case GDN_HMX_OP_H3:
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_hmx_run_gemm(heads[h].d_row_tiles, heads[h].k_col_tiles_64x128[buf_idx], heads[h].s_update_tiles, n_sv_tiles, n_sv_tiles, 2u);
            }
            break;
        case GDN_HMX_OP_H3_NEXT:
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_hmx_run_gemm(heads[h].d_row_tiles, heads[h].k_col_tiles_64x128[buf_idx], heads[h].s_update_tiles, n_sv_tiles, n_sv_tiles, 2u);
                gdn_hmx_run_gemm(heads[h].k_row_tiles, heads[h].k_col_tiles,                 heads[h].kk_tiles,       2u,         2u,         n_sv_tiles);
            }
            break;
        default:
            break;
    }
}

static inline void htp_gdn_push_hmx_batch(
    hmx_queue_t                      q,
    struct htp_gdn_hmx_batch_task *  task,
    const struct htp_gdn_head_ptrs * heads,
    uint32_t                         n_batch,
    uint32_t                         n_sv_tiles,
    uint32_t                         op,
    uint32_t                         buf_idx,
    uint8_t *                        scales
) {
    task->heads      = heads;
    task->n_batch    = n_batch;
    task->n_sv_tiles = n_sv_tiles;
    task->op         = op;
    task->buf_idx    = buf_idx;
    task->hmx_scales = scales;

    hmx_queue_push(q, hmx_queue_make_desc(htp_gdn_hmx_batch_worker, task));
}

static inline void gdn_transpose_stage1_8rows(
    HVX_Vector * restrict dst_tile0,
    HVX_Vector * restrict dst_tile1,
    uint32_t              g,
    HVX_Vector            r0,
    HVX_Vector            r1,
    HVX_Vector            r2,
    HVX_Vector            r3,
    HVX_Vector            r4,
    HVX_Vector            r5,
    HVX_Vector            r6,
    HVX_Vector            r7
) {
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -4);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -4);
    HVX_VectorPair p45 = Q6_W_vshuff_VVR(r5, r4, -4);
    HVX_VectorPair p67 = Q6_W_vshuff_VVR(r7, r6, -4);
    r0 = Q6_V_lo_W(p01); r1 = Q6_V_hi_W(p01);
    r2 = Q6_V_lo_W(p23); r3 = Q6_V_hi_W(p23);
    r4 = Q6_V_lo_W(p45); r5 = Q6_V_hi_W(p45);
    r6 = Q6_V_lo_W(p67); r7 = Q6_V_hi_W(p67);

    HVX_VectorPair p02 = Q6_W_vshuff_VVR(r2, r0, -8);
    HVX_VectorPair p13 = Q6_W_vshuff_VVR(r3, r1, -8);
    HVX_VectorPair p46 = Q6_W_vshuff_VVR(r6, r4, -8);
    HVX_VectorPair p57 = Q6_W_vshuff_VVR(r7, r5, -8);
    r0 = Q6_V_lo_W(p02); r2 = Q6_V_hi_W(p02);
    r1 = Q6_V_lo_W(p13); r3 = Q6_V_hi_W(p13);
    r4 = Q6_V_lo_W(p46); r6 = Q6_V_hi_W(p46);
    r5 = Q6_V_lo_W(p57); r7 = Q6_V_hi_W(p57);

    HVX_VectorPair p04 = Q6_W_vshuff_VVR(r4, r0, -16);
    HVX_VectorPair p15 = Q6_W_vshuff_VVR(r5, r1, -16);
    HVX_VectorPair p26 = Q6_W_vshuff_VVR(r6, r2, -16);
    HVX_VectorPair p37 = Q6_W_vshuff_VVR(r7, r3, -16);

    dst_tile0[ 0 + g] = Q6_V_lo_W(p04); dst_tile0[ 4 + g] = Q6_V_hi_W(p04);
    dst_tile1[ 0 + g] = Q6_V_lo_W(p15); dst_tile1[ 4 + g] = Q6_V_hi_W(p15);
    dst_tile0[ 8 + g] = Q6_V_lo_W(p26); dst_tile0[12 + g] = Q6_V_hi_W(p26);
    dst_tile1[ 8 + g] = Q6_V_lo_W(p37); dst_tile1[12 + g] = Q6_V_hi_W(p37);
}

static inline void gdn_transpose_stage2_pair(
    HVX_Vector * restrict dst_tile0,
    HVX_Vector * restrict dst_tile1
) {
    for (uint32_t t = 0; t < 2; ++t) {
        HVX_Vector * dst = t ? dst_tile1 : dst_tile0;
        for (uint32_t p0 = 0; p0 < 16; p0 += 4) {
            HVX_Vector a = dst[p0 + 0];
            HVX_Vector b = dst[p0 + 1];
            HVX_Vector c = dst[p0 + 2];
            HVX_Vector d = dst[p0 + 3];

            HVX_VectorPair pab  = Q6_W_vshuff_VVR(b, a, -32);
            HVX_VectorPair pcd  = Q6_W_vshuff_VVR(d, c, -32);
            HVX_VectorPair out0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
            HVX_VectorPair out1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);

            dst[p0 + 0] = Q6_V_lo_W(out0);
            dst[p0 + 1] = Q6_V_hi_W(out0);
            dst[p0 + 2] = Q6_V_lo_W(out1);
            dst[p0 + 3] = Q6_V_hi_W(out1);
        }
    }
}

static inline void gdn_transpose_k_pair_tiles_vshuff(
    HVX_Vector * restrict    dst_tile0,
    HVX_Vector * restrict    dst_tile1,
    const uint8_t * restrict src_base,
    size_t                   row_byte_stride
) {
    for (uint32_t g = 0; g < 4; ++g) {
        const uint8_t * p = src_base + (size_t) (8 * g) * row_byte_stride;
        HVX_Vector r0 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r1 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r2 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r3 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r4 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r5 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r6 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r7 = hvx_vmem(p);

        gdn_transpose_stage1_8rows(dst_tile0, dst_tile1, g, r0, r1, r2, r3, r4, r5, r6, r7);
    }

    gdn_transpose_stage2_pair(dst_tile0, dst_tile1);
}

static inline void gdn_interleave_rows_to_tiles_vshuff(
    __fp16 * restrict       vtcm_dst,
    const __fp16 * restrict vtcm_src,
    uint32_t                n_rows,
    uint32_t                n_cols
) {
    const uint32_t n_k_tiles       = n_cols >> 5;
    const uint32_t n_c_iters       = n_k_tiles >> 1;
    const size_t   row_byte_stride = (size_t) n_cols * sizeof(__fp16);
    const size_t   tile_pair_vecs  = 2u * (HMX_FP16_TILE_SIZE / sizeof(HVX_Vector));

    for (uint32_t r_base = 0; r_base < n_rows; r_base += HMX_FP16_TILE_N_ROWS) {
        const uint32_t  ct        = r_base >> 5;
        HVX_Vector *    tile_base = (HVX_Vector *) (vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS);
        const uint8_t * row_src   = (const uint8_t *) (vtcm_src + (size_t) r_base * n_cols);

        for (uint32_t i = 0; i < n_c_iters; ++i) {
            gdn_transpose_k_pair_tiles_vshuff(tile_base, tile_base + 16, row_src + (size_t) i * 128u, row_byte_stride);
            tile_base += tile_pair_vecs;
        }
    }
}

static inline void gdn_f32_to_hmx_row_tiles_and_f16(
    __fp16 * restrict dst_tiles,
    __fp16 * restrict dst_prime_tiles,
    __fp16 * restrict dst_col_tiles,
    __fp16 * restrict dst_f16,
    const float * restrict src,
    const __fp16 * restrict scale_per_row,
    uint32_t n_rows,
    uint32_t n_cols,
    const bool write_f16
) {
    const uint32_t n_col_tiles = n_cols >> 5;
    const uint32_t n_row_tiles = n_rows >> 5;

    uint32_t scale_pairs[32] __attribute__((aligned(128)));
    hvx_vmem(scale_pairs) = hvx_vmem(scale_per_row);

    for (uint32_t c = 0; c < n_col_tiles; c += 2) {
        for (uint32_t r0 = 0; r0 < n_row_tiles; ++r0) {
            HVX_Vector * restrict     tile0   = (HVX_Vector *) (dst_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile1   = (HVX_Vector *) (dst_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile0_s = (HVX_Vector *) (dst_prime_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile1_s = (HVX_Vector *) (dst_prime_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     col0    = dst_col_tiles ? (HVX_Vector *) (dst_col_tiles + ((c + 0) * n_row_tiles + r0) * HMX_FP16_TILE_N_ELMS) : NULL;
            HVX_Vector * restrict     col1    = dst_col_tiles ? (HVX_Vector *) (dst_col_tiles + ((c + 1) * n_row_tiles + r0) * HMX_FP16_TILE_N_ELMS) : NULL;
            const float * restrict    p0      = src + (r0 * 32u) * n_cols + c * 32u;
            const uint32_t * restrict sp      = scale_pairs + r0 * 16u;

            #pragma nounroll
            for (uint32_t r1 = 0; r1 < 16u; ++r1) {
                const HVX_Vector v_scale = Q6_V_vsplat_R(sp[r1]);
                const float *    p1      = p0 + n_cols;

                const HVX_Vector vh0 = hvx_vec_f32_to_f16_shuff(hvx_vmem(p0 + 0),  hvx_vmem(p1 + 0));
                const HVX_Vector vh1 = hvx_vec_f32_to_f16_shuff(hvx_vmem(p0 + 32), hvx_vmem(p1 + 32));
                p0 += 2u * n_cols;

                tile0[r1] = vh0;
                tile1[r1] = vh1;
                if (dst_col_tiles) {
                    col0[r1] = vh0;
                    col1[r1] = vh1;
                }
                tile0_s[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh0, v_scale));
                tile1_s[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh1, v_scale));

                if (write_f16) {
                    const uint32_t r = r0 * 32u + 2u * r1;
                    HVX_VectorPair vp01 = Q6_W_vdeal_VVR(vh1, vh0, -2);
                    hvx_vmem(dst_f16 + (r + 0u) * n_cols + c * 32u) = Q6_V_lo_W(vp01);
                    hvx_vmem(dst_f16 + (r + 1u) * n_cols + c * 32u) = Q6_V_hi_W(vp01);
                }
            }
        }
    }
}

static inline void gdn_f16_to_hmx_row_tiles(
    __fp16 * restrict dst_tiles,
    __fp16 * restrict dst_prime_tiles,
    __fp16 * restrict dst_col_tiles,
    const __fp16 * restrict src,
    const __fp16 * restrict scale_per_row,
    uint32_t n_rows,
    uint32_t n_cols
) {
    const uint32_t n_col_tiles = n_cols >> 5;
    const uint32_t n_row_tiles = n_rows >> 5;

    uint32_t scale_pairs[32] __attribute__((aligned(128)));
    hvx_vmem(scale_pairs) = hvx_vmem(scale_per_row);

    for (uint32_t c = 0; c < n_col_tiles; c += 2) {
        for (uint32_t r0 = 0; r0 < n_row_tiles; ++r0) {
            HVX_Vector * restrict     tile0   = (HVX_Vector *) (dst_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile1   = (HVX_Vector *) (dst_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile0_s = (HVX_Vector *) (dst_prime_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile1_s = (HVX_Vector *) (dst_prime_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     col0    = dst_col_tiles ? (HVX_Vector *) (dst_col_tiles + ((c + 0) * n_row_tiles + r0) * HMX_FP16_TILE_N_ELMS) : NULL;
            HVX_Vector * restrict     col1    = dst_col_tiles ? (HVX_Vector *) (dst_col_tiles + ((c + 1) * n_row_tiles + r0) * HMX_FP16_TILE_N_ELMS) : NULL;
            const __fp16 * restrict   p0      = src + (r0 * 32u) * n_cols + c * 32u;
            const uint32_t * restrict sp      = scale_pairs + r0 * 16u;

            #pragma nounroll
            for (uint32_t r1 = 0; r1 < 16u; ++r1) {
                const HVX_Vector v_scale_pair = Q6_V_vsplat_R(sp[r1]);
                const HVX_Vector v_in0        = hvx_vmem(p0);
                const HVX_Vector v_in1        = hvx_vmem(p0 + n_cols);
                p0 += 2u * n_cols;

                const HVX_VectorPair vp = Q6_W_vshuff_VVR(v_in1, v_in0, -2);
                const HVX_Vector     lo = Q6_V_lo_W(vp);
                const HVX_Vector     hi = Q6_V_hi_W(vp);
                tile0[r1] = lo;
                tile1[r1] = hi;
                if (dst_col_tiles) {
                    col0[r1] = lo;
                    col1[r1] = hi;
                }
                tile0_s[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(lo, v_scale_pair));
                tile1_s[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hi, v_scale_pair));
            }
        }
    }
}

// Solve (I + L) * A = I for 32x32 unit lower-triangular L in L1-cached DDR
static __attribute__((noinline)) void gdn_invert_lower_32x32(
    HVX_Vector * restrict     dst_tile,
    HVX_Vector * restrict     neg_tile,
    const uint16_t * restrict l_l2,
    HVX_Vector * restrict     a_l1
) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_sign    = Q6_Vh_vsplat_R(0x8000);

    {
        const HVX_Vector     a0     = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one_f16);
        const HVX_Vector     neg_l1 = Q6_Vh_vsplat_R(l_l2[32u] ^ 0x8000u);
        const HVX_VectorPred q1_0   = Q6_Q_and_QQn(Q6_Q_vsetq2_R(4), Q6_Q_vsetq2_R(2));
        const HVX_VectorPred q1_1   = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8), Q6_Q_vsetq2_R(6));
        HVX_Vector           t0_out = Q6_V_vmux_QVV(q1_0, neg_l1, a0);
        t0_out                      = Q6_V_vmux_QVV(q1_1, v_one_f16, t0_out);
        a_l1[0]                     = t0_out;
        dst_tile[0]                 = t0_out;
        if (neg_tile) {
            neg_tile[0] = Q6_V_vxor_VV(t0_out, v_sign);
        }
    }

    for (uint32_t r = 1u; r < 16u; ++r) {
        const uint32_t t0 = 2u * r;
        const uint32_t t1 = t0 + 1u;
        const uint32_t * restrict l0_u32 = (const uint32_t *) (l_l2 + t0 * 32u);
        const uint32_t * restrict l1_u32 = (const uint32_t *) (l_l2 + t1 * 32u);

        HVX_Vector inv0_lo = v_zero;
        HVX_Vector inv0_hi = v_zero;
        HVX_Vector inv1_lo = v_zero;
        HVX_Vector inv1_hi = v_zero;

        #pragma nounroll
        for (uint32_t k2 = 0u; k2 < r; ++k2) {
            const HVX_Vector     ak = a_l1[k2];
            const HVX_Vector     w0 = Q6_V_vsplat_R(l0_u32[k2]);
            const HVX_Vector     w1 = Q6_V_vsplat_R(l1_u32[k2]);
            const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(w0, ak);
            const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(w1, ak);
            inv0_lo = Q6_Vqf32_vsub_Vqf32Vqf32(inv0_lo, Q6_V_lo_W(p0));
            inv0_hi = Q6_Vqf32_vsub_Vqf32Vqf32(inv0_hi, Q6_V_hi_W(p0));
            inv1_lo = Q6_Vqf32_vsub_Vqf32Vqf32(inv1_lo, Q6_V_lo_W(p1));
            inv1_hi = Q6_Vqf32_vsub_Vqf32Vqf32(inv1_hi, Q6_V_hi_W(p1));
        }

        const HVX_Vector     v_inv0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(inv0_lo, inv0_hi);
        const HVX_Vector     v_row0    = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_zero, v_inv0_qf));
        const HVX_VectorPred q_diag0   = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8u * r + 2u), Q6_Q_vsetq2_R(8u * r));
        const HVX_Vector     a_even    = Q6_V_vmux_QVV(q_diag0, v_one_f16, v_row0);

        const HVX_Vector     lk_diag   = Q6_Vh_vsplat_R(l_l2[t1 * 32u + t0]);
        HVX_Vector           v_inv1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(inv1_lo, inv1_hi);
        v_inv1_qf = Q6_Vqf32_vsub_Vqf32Vqf32(v_inv1_qf, Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(lk_diag, a_even)));
        const HVX_Vector     v_row1    = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_inv1_qf, v_zero));
        const HVX_VectorPred q_diag1   = (r == 15u) ? Q6_Q_not_Q(Q6_Q_vsetq2_R(126)) : Q6_Q_and_QQn(Q6_Q_vsetq2_R(8u * r + 8u), Q6_Q_vsetq2_R(8u * r + 6u));
        const HVX_Vector     t_out     = Q6_V_vmux_QVV(q_diag1, v_one_f16, Q6_V_vor_VV(a_even, v_row1));

        a_l1[r]     = t_out;
        dst_tile[r] = t_out;
        if (neg_tile) {
            neg_tile[r] = Q6_V_vxor_VV(t_out, v_sign);
        }
    }
}

// l_l2_buf holds [0..1023] l00/l11 (reused), [1024..1087] beta_u16, [1088..2111] a_l1 in L1-cached DDR
static __attribute__((noinline)) void gdn_build_inv_l_blocks(
    __fp16 * restrict inv_row_tiles,
    const __fp16 * restrict kk_tiles,
    const __fp16 * restrict decay_a,
    const float * restrict beta,
    __fp16 * restrict l10_tile,
    __fp16 * restrict neg_a11_tile,
    uint16_t * restrict l_l2_buf
) {
    HVX_Vector * restrict p_l_blk    = (HVX_Vector *) (l_l2_buf + 0);
    uint16_t * restrict   beta_u16   = l_l2_buf + 1024;
    HVX_Vector * restrict a_l1       = (HVX_Vector *) (l_l2_buf + 1088);
    HVX_Vector * restrict p_l10_tile = (HVX_Vector *) l10_tile;

    const HVX_Vector * kk00 = (const HVX_Vector *) (kk_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * kk01 = (const HVX_Vector *) (kk_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * kk10 = (const HVX_Vector *) (kk_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * kk11 = (const HVX_Vector *) (kk_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    HVX_Vector * restrict tile00    = (HVX_Vector *) (inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile01    = (HVX_Vector *) (inv_row_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile11    = (HVX_Vector *) (inv_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict p_neg_a11 = (HVX_Vector *) neg_a11_tile;

    hvx_vmem(beta_u16) = hvx_vec_f32_to_f16(hvx_vmem(beta + 0), hvx_vmem(beta + 32));

    for (uint32_t r = 0; r < 16; ++r) {
        tile01[r] = Q6_V_vzero();
    }

    const HVX_VectorPred q_mask64 = Q6_Q_vsetq2_R(64);
    const uint32_t * restrict beta_u32 = (const uint32_t *) beta_u16;

    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t t0 = 2 * r;
        uint32_t t1 = t0 + 1;

        const HVX_VectorPair kk_p = Q6_W_vdeal_VVR(kk01[r], kk00[r], -2);
        HVX_Vector v_d0 = hvx_vmem(decay_a + t0 * 64);
        HVX_Vector v_d1 = hvx_vmem(decay_a + t1 * 64);
        const uint32_t bw = beta_u32[r];
        HVX_Vector v_b0 = Q6_Vh_vsplat_R(bw & 0xFFFFu);
        HVX_Vector v_b1 = Q6_Vh_vsplat_R(bw >> 16);

        HVX_Vector r0 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_lo_W(kk_p), v_d0), v_b0);
        HVX_Vector r1 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_hi_W(kk_p), v_d1), v_b1);

        p_l_blk[r] = Q6_V_vmux_QVV(q_mask64, r0, Q6_V_vror_VR(r1, 64));
    }

    gdn_invert_lower_32x32(tile00, NULL, l_l2_buf + 0, a_l1);

    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t t0 = 32 + 2 * r;
        uint32_t t1 = t0 + 1;

        const HVX_VectorPair kk_p = Q6_W_vdeal_VVR(kk11[r], kk10[r], -2);
        HVX_Vector v_d0 = hvx_vmem(decay_a + t0 * 64);
        HVX_Vector v_d1 = hvx_vmem(decay_a + t1 * 64);
        const uint32_t bw = beta_u32[16 + r];
        HVX_Vector v_b0 = Q6_Vh_vsplat_R(bw & 0xFFFFu);
        HVX_Vector v_b1 = Q6_Vh_vsplat_R(bw >> 16);

        HVX_Vector r0 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_lo_W(kk_p), v_d0), v_b0);
        HVX_Vector r1 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_hi_W(kk_p), v_d1), v_b1);

        HVX_VectorPair vp_l10 = Q6_W_vshuff_VVR(r1, r0, -2);
        p_l10_tile[r] = Q6_V_lo_W(vp_l10);
        p_l_blk[r] = Q6_V_vmux_QVV(q_mask64, Q6_V_vror_VR(r0, 64), r1);
    }

    gdn_invert_lower_32x32(tile11, p_neg_a11, l_l2_buf + 0, a_l1);
}

static inline void gdn_dma_push_chunk_inputs(
    dma_queue * dma_q,
    void * vtcm_q,
    void * vtcm_k,
    void * vtcm_v,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    uint32_t iq3, uint32_t iq1,
    uint32_t ik3, uint32_t ik1,
    uint32_t iv3, uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t S_v
) {
    const dma_addr_t q_dma = q->data + (iq3 * q->nb[3] + t_chunk * q->nb[2] + iq1 * q->nb[1]);
    const dma_addr_t k_dma = k->data + (ik3 * k->nb[3] + t_chunk * k->nb[2] + ik1 * k->nb[1]);
    const dma_addr_t v_dma = v->data + (iv3 * v->nb[3] + t_chunk * v->nb[2] + iv1 * v->nb[1]);

    const uint32_t q_row_bytes = S_v * ((q->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t k_row_bytes = S_v * ((k->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t v_row_bytes = S_v * ((v->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));

    dma_queue_push(dma_q, dma_make_data(vtcm_q, q_dma), q_row_bytes, q->nb[2], q_row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_k, k_dma), k_row_bytes, k->nb[2], k_row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_v, v_dma), v_row_bytes, v->nb[2], v_row_bytes, chunk_size);
}

static inline void gdn_dma_push_chunk_gb(
    dma_queue * dma_q,
    float * vtcm_g_raw,
    float * vtcm_b_raw,
    const struct htp_tensor * g,
    const struct htp_tensor * beta,
    uint32_t iv3,
    uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t n_batch
) {
    const dma_addr_t g_dma    = g->data + (iv3 * g->nb[3] + t_chunk * g->nb[2] + iv1 * g->nb[1]);
    const dma_addr_t beta_dma = beta->data + (iv3 * beta->nb[3] + t_chunk * beta->nb[2] + iv1 * beta->nb[1]);
    const uint32_t row_bytes  = n_batch * sizeof(float);
    const uint32_t dst_stride = (n_batch > 1) ? row_bytes + sizeof(float) : row_bytes;

    dma_queue_push(dma_q, dma_make_data(vtcm_g_raw, g_dma), dst_stride, g->nb[2], row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_b_raw, beta_dma), dst_stride, beta->nb[2], row_bytes, chunk_size);
}

static inline void gdn_pack_s_col_tiles(
    __fp16 * restrict vtcm_s_col_tiles,
    const float * restrict vtcm_s_state,
    uint32_t S_v
) {
    const uint32_t n_k_tiles = S_v >> 5;
    for (uint32_t r_base = 0; r_base < S_v; r_base += HMX_FP16_TILE_N_ROWS) {
        const uint32_t ct = r_base >> 5;
        for (uint32_t d = 0; d < (S_v >> 6); ++d) {
            HVX_Vector * restrict tile_base = (HVX_Vector *) (vtcm_s_col_tiles + (size_t) (ct * n_k_tiles + 2u * d) * HMX_FP16_TILE_N_ELMS);
            const float * restrict s_base = vtcm_s_state + (size_t) r_base * S_v + d * 64u;

            #pragma nounroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                HVX_Vector rows[8];
                #pragma unroll(4)
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float * s0 = s_base + (size_t) (8u * g + 2u * j + 0u) * S_v;
                    const float * s1 = s_base + (size_t) (8u * g + 2u * j + 1u) * S_v;
                    rows[2u * j + 0u] = hvx_vec_f32_to_f16(hvx_vmem(s0 + 0), hvx_vmem(s0 + 32));
                    rows[2u * j + 1u] = hvx_vec_f32_to_f16(hvx_vmem(s1 + 0), hvx_vmem(s1 + 32));
                }
                gdn_transpose_stage1_8rows(tile_base, tile_base + 16, g,
                                           rows[0], rows[1], rows[2], rows[3],
                                           rows[4], rows[5], rows[6], rows[7]);
            }

            gdn_transpose_stage2_pair(tile_base, tile_base + 16);
        }
    }
}

static inline void gdn_pp_vtcm_layout_build(
    struct gdn_pp_vtcm_layout * L,
    uint32_t S_v,
    uint32_t chunk_size,
    uint32_t n_group_heads,
    uint32_t n_groups,
    size_t   q_elem_sz,
    size_t   k_elem_sz,
    size_t   v_elem_sz,
    size_t   o_elem_sz,
    bool     pad_hmx_banks,
    bool     separate_aliases
) {
    memset(L, 0, sizeof(*L));
    L->need_k_f16       = (k_elem_sz == sizeof(float));
    L->separate_aliases = separate_aliases;

    const size_t total_h        = (size_t) n_group_heads * n_groups;
    const size_t n_sv_tiles     = S_v >> 5;
    // Odd vector strides for HVX buffers and odd tile strides for HMX buffers eliminate VTCM bank aliasing
    const size_t hmx_pad        = pad_hmx_banks ? (size_t) HMX_FP16_TILE_SIZE : 0u;
    const size_t hmx_group_pad  = (pad_hmx_banks && n_groups >= 2u) ? (size_t) HMX_FP16_TILE_SIZE : 0u;
    const size_t state_f32_sz   = hex_round_up(S_v * S_v * sizeof(float), 128) + 128u;
    const size_t state_tiles_sz = n_sv_tiles * n_sv_tiles * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t q_buf_sz       = hex_round_up(chunk_size * S_v * q_elem_sz, 128) + 128u;
    const size_t k_buf_sz       = hex_round_up(chunk_size * S_v * k_elem_sz, 128) + 128u;
    const size_t v_buf_sz       = hex_round_up(chunk_size * S_v * v_elem_sz, 128) + 128u;
    const size_t o_buf_sz       = hex_round_up(chunk_size * S_v * o_elem_sz, 128) + 128u;
    const size_t act_f16_sz     = hex_round_up(chunk_size * S_v * sizeof(__fp16), 128) + 128u;
    const size_t dma_scalar_sz  = hex_round_up(chunk_size * sizeof(float), 128) + 128u;
    const size_t tile_64xSv_sz  = 2u * n_sv_tiles * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t tile_64x64_sz  = 4u * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t decay_sz       = 64u * 64u * sizeof(__fp16) + 128u;
    const size_t hvx_scratch_sz = 64u * 128u + hmx_pad;
    const size_t raw_gb_sz      = hex_round_up((size_t) (n_group_heads + 1u) * chunk_size * sizeof(float), 128);

    L->state_f32_bytes   = state_f32_sz;
    L->state_tiles_bytes = state_tiles_sz;
    L->q_buf_bytes       = q_buf_sz;
    L->k_buf_bytes       = k_buf_sz;
    L->v_buf_bytes       = v_buf_sz;
    L->o_buf_bytes       = o_buf_sz;
    L->act_f16_bytes     = act_f16_sz;
    L->dma_scalar_bytes  = dma_scalar_sz;
    L->tile_64xSv_bytes  = tile_64xSv_sz;
    L->tile_64x64_bytes  = tile_64x64_sz;
    L->decay_bytes       = decay_sz;
    L->hvx_scratch_bytes = hvx_scratch_sz;
    L->hmx_group_pad     = hmx_group_pad;

    size_t off = 0;

    VTCM_LAYOUT_ALLOC(off, off_s_state,        total_h * state_f32_sz);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_s_col_tiles,    total_h * state_tiles_sz + hmx_group_pad);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_s_update_tiles, total_h * state_tiles_sz + hmx_group_pad);

    VTCM_LAYOUT_ALLOC(off, off_q_buf[0], total_h * q_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_q_buf[1], total_h * q_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_buf[0], total_h * k_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_buf[1], total_h * k_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_buf[0], total_h * v_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_buf[1], total_h * v_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_buf[0], total_h * o_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_buf[1], total_h * o_buf_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_f16, total_h * act_f16_sz, L->need_k_f16);
    VTCM_LAYOUT_ALLOC(off, off_g_f32,    total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_b_f32,    total_h * dma_scalar_sz);

    for (uint32_t g = 0u; g < 2u; ++g) {
        const bool alloc_g = (g < n_groups);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_g_raw[g][0], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_g_raw[g][1], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_b_raw[g][0], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_b_raw[g][1], raw_gb_sz, alloc_g);
    }

    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_k_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_prime_row_tiles,     total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles_64x128[0], total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles_64x128[1], total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_q_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_q_prime_row_tiles,     total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_v_inter_tiles,         total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_o_inter_tiles,         total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_o_intra_tiles, total_h * tile_64xSv_sz + hmx_group_pad, separate_aliases);
    VTCM_LAYOUT_ALLOC(off, off_d_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);

    VTCM_LAYOUT_ALLOC(off, off_kk_tiles,      total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_qk_tiles,      total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_inv_row_tiles, total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_a_row_tiles, total_h * tile_64x64_sz + hmx_group_pad, separate_aliases);

    VTCM_LAYOUT_ALLOC(off, off_gamma,          total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_lambda_init[0], total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_lambda_init[1], total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_decay_a,        total_h * decay_sz);

    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_hvx_scratch, total_h * hvx_scratch_sz + hmx_group_pad);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_scales_1, HMX_FP16_TILE_SIZE);

    L->total_bytes = off;
}

static inline bool gdn_pp_solve_layout(
    struct gdn_pp_vtcm_layout * layout_out,
    uint32_t S_v,
    uint32_t chunk_size,
    uint32_t max_heads_in_batch,
    size_t   q_elem_sz,
    size_t   k_elem_sz,
    size_t   v_elem_sz,
    size_t   o_elem_sz,
    size_t   vtcm_budget,
    uint32_t n_hvx,
    uint32_t * group_size_out,
    uint32_t * n_groups_out
) {
    static const uint32_t candidates[] = { 8u, 6u, 4u, 2u, 1u };

    // Prefer 2-group ping-pong when at least 2 heads exist, with HMX bank padding when it fits
    for (uint32_t ng = (max_heads_in_batch >= 2u) ? 2u : 1u; ng >= 1u; --ng) {
        uint32_t max_g = 8u;
        if (max_g > n_hvx) {
            max_g = n_hvx;
        }
        if (max_g > max_heads_in_batch / ng) {
            max_g = max_heads_in_batch / ng;
        }
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
            const uint32_t gs = candidates[i];
            if (gs > max_g) {
                continue;
            }
            const bool want_sep = (n_hvx >= 2u * gs);
            for (int sep = want_sep ? 1 : 0; sep >= 0; --sep) {
                for (int pad = 1; pad >= 0; --pad) {
                    struct gdn_pp_vtcm_layout L;
                    gdn_pp_vtcm_layout_build(&L, S_v, chunk_size, gs, ng,
                                             q_elem_sz, k_elem_sz, v_elem_sz, o_elem_sz,
                                             pad != 0, sep != 0);
                    if (L.total_bytes <= vtcm_budget) {
                        *layout_out     = L;
                        *group_size_out = gs;
                        *n_groups_out   = ng;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

static inline void gdn_init_head_ptrs(
    struct htp_gdn_head_ptrs * head,
    const struct gdn_pp_vtcm_layout * L,
    uint8_t * vtcm_base,
    uint32_t slot,
    uint32_t group_idx,
    uint32_t iv1,
    uint32_t iv3,
    uint32_t is3,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * state,
    const struct htp_tensor * dst,
    const struct htp_tensor * dst_cache,
    const struct htp_gdn_kernel_params * kparams,
    uint32_t S_v,
    uint32_t H,
    uint32_t n_tokens
) {
    const size_t g_pad = (size_t) group_idx * L->hmx_group_pad;

    head->s_state        = VTCM_LAYOUT_PTR(float,  vtcm_base, L->off_s_state + slot * L->state_f32_bytes);
    head->s_col_tiles    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_col_tiles + slot * L->state_tiles_bytes + g_pad);
    head->s_update_tiles = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_update_tiles + slot * L->state_tiles_bytes + g_pad);

    head->q_buf[0] = VTCM_LAYOUT_PTR(void,  vtcm_base, L->off_q_buf[0] + slot * L->q_buf_bytes);
    head->q_buf[1] = VTCM_LAYOUT_PTR(void,  vtcm_base, L->off_q_buf[1] + slot * L->q_buf_bytes);
    head->k_buf[0] = VTCM_LAYOUT_PTR(void,  vtcm_base, L->off_k_buf[0] + slot * L->k_buf_bytes);
    head->k_buf[1] = VTCM_LAYOUT_PTR(void,  vtcm_base, L->off_k_buf[1] + slot * L->k_buf_bytes);
    head->v_buf[0] = VTCM_LAYOUT_PTR(void,  vtcm_base, L->off_v_buf[0] + slot * L->v_buf_bytes);
    head->v_buf[1] = VTCM_LAYOUT_PTR(void,  vtcm_base, L->off_v_buf[1] + slot * L->v_buf_bytes);
    head->o_buf[0] = VTCM_LAYOUT_PTR(void,  vtcm_base, L->off_o_buf[0] + slot * L->o_buf_bytes);
    head->o_buf[1] = VTCM_LAYOUT_PTR(void,  vtcm_base, L->off_o_buf[1] + slot * L->o_buf_bytes);
    head->k_f16    = L->need_k_f16 ? VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_f16 + slot * L->act_f16_bytes) : NULL;
    head->g_f32    = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_g_f32 + slot * L->dma_scalar_bytes);
    head->b_f32    = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_b_f32 + slot * L->dma_scalar_bytes);

    head->k_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_row_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->k_prime_row_tiles     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_prime_row_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->k_col_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->k_col_tiles_64x128[0] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles_64x128[0] + slot * L->tile_64xSv_bytes + g_pad);
    head->k_col_tiles_64x128[1] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles_64x128[1] + slot * L->tile_64xSv_bytes + g_pad);
    head->q_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_row_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->q_prime_row_tiles     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_prime_row_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->v_inter_tiles         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_inter_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->o_inter_tiles         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_inter_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->d_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_d_row_tiles + slot * L->tile_64xSv_bytes + g_pad);

    // Non-overlapping lifetime aliases (separate buffers when dual_hvx runs overlapping phases)
    head->v_prime_col_tiles = head->q_row_tiles;
    head->delta_tiles       = head->v_inter_tiles;
    head->o_intra_tiles     = L->separate_aliases
        ? VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_intra_tiles + slot * L->tile_64xSv_bytes + g_pad)
        : head->k_prime_row_tiles;

    head->kk_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_kk_tiles + slot * L->tile_64x64_bytes + g_pad);
    head->qk_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_qk_tiles + slot * L->tile_64x64_bytes + g_pad);
    head->inv_row_tiles = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_inv_row_tiles + slot * L->tile_64x64_bytes + g_pad);
    head->a_row_tiles   = L->separate_aliases
        ? VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_a_row_tiles + slot * L->tile_64x64_bytes + g_pad)
        : head->kk_tiles;

    head->gamma           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma + slot * L->dma_scalar_bytes);
    head->lambda_init_f16 = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma + slot * L->dma_scalar_bytes + 128);
    head->lambda_init[0]  = VTCM_LAYOUT_PTR(float,  vtcm_base, L->off_lambda_init[0] + slot * L->dma_scalar_bytes);
    head->lambda_init[1]  = VTCM_LAYOUT_PTR(float,  vtcm_base, L->off_lambda_init[1] + slot * L->dma_scalar_bytes);
    head->decay_a         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_decay_a + slot * L->decay_bytes);

    head->vtcm_m   = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_hvx_scratch + slot * L->hvx_scratch_bytes + g_pad);
    head->vtcm_tmp = head->vtcm_m + 32;

    head->iv1 = iv1;
    head->iv3 = iv3;
    head->iq1 = fastmodulo(iv1, q->ne[1], &kparams->div_q1);
    head->ik1 = fastmodulo(iv1, k->ne[1], &kparams->div_k1);
    head->iq3 = fastdiv(iv3, &kparams->div_rq3);
    head->ik3 = fastdiv(iv3, &kparams->div_rk3);

    head->state_in_dma = state->data +
        ((size_t) is3 * kparams->state_seq_stride + (size_t) iv1 * S_v * S_v) * sizeof(float);

    head->state_out_dma = dst_cache ?
        (dst_cache->data + ((size_t) iv3 * H + iv1) * S_v * S_v * sizeof(float)) :
        (dst->data + ((size_t) S_v * H * n_tokens * kparams->n_seqs + ((size_t) iv3 * H + iv1) * S_v * S_v) * sizeof(float));
}

static inline __attribute__((unused)) HVX_Vector hvx_clamp_neg20_0(HVX_Vector v, HVX_Vector v_zero, HVX_Vector v_neg20) {
    return Q6_Vsf_vmax_VsfVsf(v_neg20, Q6_Vsf_vmin_VsfVsf(v_zero, v));
}

static inline HVX_Vector hvx_prefix_scan_f32(HVX_Vector v, HVX_Vector carry_in) {
    const HVX_Vector zero = Q6_V_vzero();

    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  4));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  8));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 16));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 32));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 64));
    v = hvx_vec_add_f32_f32(v, carry_in);

    return v;
}

static inline HVX_Vector hvx_splat_last_f32(HVX_Vector v) {
    return hvx_vec_repl4(Q6_V_vror_VR(v, 124));
}

static __attribute__((noinline)) void gdn_hvx_phase1a(
    struct htp_gdn_head_ptrs * head,
    const float *              vtcm_g_raw,
    const float *              vtcm_b_raw,
    uint32_t                   buf_idx,
    uint32_t                   chunk_idx,
    uint32_t                   n_batch,
    uint32_t                   n_tokens,
    uint32_t                   S_v,
    uint32_t                   head_idx,
    bool                       q_is_f16,
    bool                       k_is_f16,
    bool                       v_is_f16
) {
    if (n_batch == 1u) {
        hvx_vmem(head->g_f32 + 0)  = hvx_vmem(vtcm_g_raw + 0);
        hvx_vmem(head->g_f32 + 32) = hvx_vmem(vtcm_g_raw + 32);
        hvx_vmem(head->b_f32 + 0)  = hvx_vmem(vtcm_b_raw + 0);
        hvx_vmem(head->b_f32 + 32) = hvx_vmem(vtcm_b_raw + 32);
    } else {
        const uint32_t vtcm_stride = (n_batch + 1u) * sizeof(float);
        const HVX_Vector vv = hvx_vec_gather_offsets_w(vtcm_stride);
        const size_t rt_g = (size_t) ((const uint8_t *) vtcm_g_raw + head_idx * sizeof(float));
        const size_t rt_b = (size_t) ((const uint8_t *) vtcm_b_raw + head_idx * sizeof(float));
        const size_t mu   = 32u * vtcm_stride - 1u;

        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32 + 0),  rt_g, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32 + 32), rt_g + 32u * vtcm_stride, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32 + 0),  rt_b, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32 + 32), rt_b + 32u * vtcm_stride, mu, vv);
        hvx_gather_sync(head->b_f32 + 32);
    }

    const uint32_t t_chunk      = chunk_idx * 64u;
    const uint32_t valid_tokens = hex_smin(64u, n_tokens - t_chunk);
    if (valid_tokens < 64u) {
        const HVX_Vector vzero = Q6_V_vzero();
        if (valid_tokens <= 32u) {
            const HVX_VectorPred mask = Q6_Q_vsetq2_R(valid_tokens * sizeof(float));
            hvx_vmem(head->g_f32 + 0)  = (valid_tokens == 0u) ? vzero : Q6_V_vand_QV(mask, hvx_vmem(head->g_f32 + 0));
            hvx_vmem(head->b_f32 + 0)  = (valid_tokens == 0u) ? vzero : Q6_V_vand_QV(mask, hvx_vmem(head->b_f32 + 0));
            hvx_vmem(head->g_f32 + 32) = vzero;
            hvx_vmem(head->b_f32 + 32) = vzero;
        } else {
            const HVX_VectorPred mask = Q6_Q_vsetq2_R((valid_tokens - 32u) * sizeof(float));
            hvx_vmem(head->g_f32 + 32) = Q6_V_vand_QV(mask, hvx_vmem(head->g_f32 + 32));
            hvx_vmem(head->b_f32 + 32) = Q6_V_vand_QV(mask, hvx_vmem(head->b_f32 + 32));
        }
        const uint32_t q_words = q_is_f16 ? (S_v >> 1) : S_v;
        const uint32_t k_words = k_is_f16 ? (S_v >> 1) : S_v;
        const uint32_t v_words = v_is_f16 ? (S_v >> 1) : S_v;
        float * q_dst = (float *) head->q_buf[buf_idx];
        float * k_dst = (float *) head->k_buf[buf_idx];
        float * v_dst = (float *) head->v_buf[buf_idx];
        for (uint32_t t = valid_tokens; t < 64u; ++t) {
            for (uint32_t j = 0; j < q_words; j += 32u) {
                hvx_vmem(q_dst + t * q_words + j) = vzero;
            }
            for (uint32_t j = 0; j < k_words; j += 32u) {
                hvx_vmem(k_dst + t * k_words + j) = vzero;
            }
            for (uint32_t j = 0; j < v_words; j += 32u) {
                hvx_vmem(v_dst + t * v_words + j) = vzero;
            }
        }
    }

    const HVX_Vector v_g0 = hvx_vmem(head->g_f32 + 0);
    const HVX_Vector v_g1 = hvx_vmem(head->g_f32 + 32);

    HVX_Vector v_gamma0 = hvx_prefix_scan_f32(v_g0, Q6_V_vzero());
    HVX_Vector v_carry  = hvx_splat_last_f32(v_gamma0);
    HVX_Vector v_gamma1 = hvx_prefix_scan_f32(v_g1, v_carry);

    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_neg20 = hvx_vec_splat_f32(-20.0f);

    hvx_vmem(head->gamma) = hvx_vec_f32_to_f16(v_gamma0, v_gamma1);

    HVX_Vector v_l0 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma0, v_zero, v_neg20));
    HVX_Vector v_l1 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma1, v_zero, v_neg20));

    hvx_vmem(head->lambda_init[buf_idx] + 0)  = v_l0;
    hvx_vmem(head->lambda_init[buf_idx] + 32) = v_l1;
    hvx_vmem(head->lambda_init_f16)           = hvx_vec_f32_to_f16(v_l0, v_l1);

    if (k_is_f16) {
        const __fp16 * k_f16 = (const __fp16 *) head->k_buf[buf_idx];
        gdn_f16_to_hmx_row_tiles(head->k_row_tiles, head->k_prime_row_tiles, head->k_col_tiles_64x128[buf_idx],
                                 k_f16, head->lambda_init_f16, 64u, S_v);
        gdn_interleave_rows_to_tiles_vshuff(head->k_col_tiles, k_f16, 64u, S_v);
    } else {
        gdn_f32_to_hmx_row_tiles_and_f16(head->k_row_tiles, head->k_prime_row_tiles, head->k_col_tiles_64x128[buf_idx],
                                         head->k_f16, (const float *) head->k_buf[buf_idx], head->lambda_init_f16, 64u, S_v, true);
        gdn_interleave_rows_to_tiles_vshuff(head->k_col_tiles, head->k_f16, 64u, S_v);
    }
}

static __attribute__((noinline)) void gdn_hvx_phase1b(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   buf_idx,
    uint32_t                   S_v,
    bool                       q_is_f16
) {
    if (q_is_f16) {
        gdn_f16_to_hmx_row_tiles(head->q_row_tiles, head->q_prime_row_tiles, NULL,
                                 (const __fp16 *) head->q_buf[buf_idx], head->lambda_init_f16, 64u, S_v);
    } else {
        gdn_f32_to_hmx_row_tiles_and_f16(head->q_row_tiles, head->q_prime_row_tiles, NULL, NULL,
                                         (const float *) head->q_buf[buf_idx], head->lambda_init_f16, 64u, S_v, false);
    }

    const HVX_Vector v_zero_f16  = Q6_V_vzero();
    const HVX_Vector v_one_f16   = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_log2e_f16 = hvx_vec_splat_f16(1.4426950408889634f);
    const HVX_Vector v_neg20_l2e = hvx_vec_splat_f16(-28.853900817779268f);
    const HVX_Vector v_gamma     = hvx_vmem(head->gamma);

    uint16_t gamma_l1[64] __attribute__((aligned(128)));
    hvx_vmem(gamma_l1) = v_gamma;

    HVX_Vector * restrict p_decay_a = (HVX_Vector *) head->decay_a;

    p_decay_a[0] = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one_f16);

    #pragma nounroll
    for (uint32_t t = 1u; t < 63u; ++t) {
        const HVX_Vector v_gamma_t  = Q6_Vh_vsplat_R(gamma_l1[t]);
        HVX_Vector       diff_log2e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(v_gamma_t, v_gamma), v_log2e_f16));
        diff_log2e = Q6_Vhf_vmax_VhfVhf(v_neg20_l2e, Q6_Vhf_vmin_VhfVhf(v_zero_f16, diff_log2e));

        const HVX_Vector v_exp = hvx_vec_exp2_neg_f16(diff_log2e);

        const HVX_VectorPred mask_lt   = Q6_Q_vsetq2_R(2u * t);
        const HVX_VectorPred mask_le   = Q6_Q_vsetq2_R(2u * (t + 1u));
        const HVX_VectorPred mask_diag = Q6_Q_and_QQn(mask_le, mask_lt);

        p_decay_a[t] = Q6_V_vmux_QVV(mask_diag, v_one_f16, Q6_V_vand_QV(mask_lt, v_exp));
    }

    {
        const HVX_Vector v_gamma_t  = Q6_Vh_vsplat_R(gamma_l1[63]);
        HVX_Vector       diff_log2e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(v_gamma_t, v_gamma), v_log2e_f16));
        diff_log2e = Q6_Vhf_vmax_VhfVhf(v_neg20_l2e, Q6_Vhf_vmin_VhfVhf(v_zero_f16, diff_log2e));

        const HVX_Vector v_exp = hvx_vec_exp2_neg_f16(diff_log2e);

        const HVX_VectorPred mask_lt_t = Q6_Q_vsetq2_R(2 * 63);
        const HVX_Vector     v_m       = Q6_V_vand_QV(mask_lt_t, v_exp);

        const HVX_VectorPred mask_le_t = Q6_Q_vcmp_eq_VhVh(v_zero_f16, v_zero_f16);
        const HVX_VectorPred mask_diag = Q6_Q_and_QQn(mask_le_t, mask_lt_t);

        p_decay_a[63] = Q6_V_vmux_QVV(mask_diag, v_one_f16, v_m);
    }
}

static __attribute__((noinline)) void gdn_hvx_phase2(
    struct htp_gdn_head_ptrs * head,
    uint16_t * restrict        l_l2_buf
) {
    gdn_build_inv_l_blocks(
        head->inv_row_tiles,
        head->kk_tiles,
        head->decay_a,
        head->b_f32,
        (__fp16 *) head->vtcm_m,
        (__fp16 *) head->vtcm_m + HMX_FP16_TILE_N_ELMS,
        l_l2_buf
    );
}

static __attribute__((noinline)) void gdn_hvx_phase3(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   curr_buf,
    uint32_t                   S_v,
    bool                       v_is_f16
) {
    const uint32_t          n_col_tiles = S_v >> 5;
    const __fp16 * restrict v_inter     = head->v_inter_tiles;
    __fp16 * restrict       v_prime_col = head->v_prime_col_tiles;

    if (v_is_f16) {
        uint32_t b_pairs_l1[32] __attribute__((aligned(128)));
        hvx_vmem(b_pairs_l1) = hvx_vec_f32_to_f16(hvx_vmem(head->b_f32 + 0), hvx_vmem(head->b_f32 + 32));
        const __fp16 * restrict v_in = (const __fp16 *) head->v_buf[curr_buf];
        for (uint32_t d = 0; d < (S_v >> 6); ++d) {
            const uint32_t c0 = 2u * d;
            for (uint32_t r0 = 0; r0 < 2u; ++r0) {
                const HVX_Vector * restrict t_vi0 = (const HVX_Vector *) (v_inter + (r0 * n_col_tiles + c0 + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict t_vi1 = (const HVX_Vector *) (v_inter + (r0 * n_col_tiles + c0 + 1) * HMX_FP16_TILE_N_ELMS);
                HVX_Vector * restrict       t_vp0 = (HVX_Vector *) (v_prime_col + ((c0 + 0) * 2 + r0) * HMX_FP16_TILE_N_ELMS);
                HVX_Vector * restrict       t_vp1 = (HVX_Vector *) (v_prime_col + ((c0 + 1) * 2 + r0) * HMX_FP16_TILE_N_ELMS);
                const __fp16 * restrict     p_v   = v_in + (r0 * 32u) * S_v + d * 64u;
                const uint32_t * restrict   p_b   = b_pairs_l1 + r0 * 16u;

                #pragma nounroll
                for (uint32_t r1 = 0; r1 < 16u; ++r1) {
                    const HVX_Vector     v_beta_pair = Q6_V_vsplat_R(p_b[r1]);
                    const HVX_Vector     v_row0      = hvx_vmem(p_v);
                    const HVX_Vector     v_row1      = hvx_vmem(p_v + S_v);
                    p_v += 2u * S_v;

                    const HVX_VectorPair vp_v = Q6_W_vshuff_VVR(v_row1, v_row0, -2);
                    t_vp0[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(Q6_V_lo_W(vp_v), t_vi0[r1]), v_beta_pair));
                    t_vp1[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(Q6_V_hi_W(vp_v), t_vi1[r1]), v_beta_pair));
                }
            }
        }
    } else {
        uint32_t b_f32_l1[64] __attribute__((aligned(128)));
        hvx_vmem(b_f32_l1 + 0)  = hvx_vmem(head->b_f32 + 0);
        hvx_vmem(b_f32_l1 + 32) = hvx_vmem(head->b_f32 + 32);
        const HVX_Vector       v_one_hf = Q6_Vh_vsplat_R(0x3C00);
        const float * restrict v_f32    = (const float *) head->v_buf[curr_buf];
        for (uint32_t d = 0; d < (S_v >> 6); ++d) {
            const uint32_t c0 = 2u * d;
            for (uint32_t r0 = 0; r0 < 2u; ++r0) {
                const HVX_Vector * restrict t_vi0 = (const HVX_Vector *) (v_inter + (r0 * n_col_tiles + c0 + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict t_vi1 = (const HVX_Vector *) (v_inter + (r0 * n_col_tiles + c0 + 1) * HMX_FP16_TILE_N_ELMS);
                HVX_Vector * restrict       t_vp0 = (HVX_Vector *) (v_prime_col + ((c0 + 0) * 2 + r0) * HMX_FP16_TILE_N_ELMS);
                HVX_Vector * restrict       t_vp1 = (HVX_Vector *) (v_prime_col + ((c0 + 1) * 2 + r0) * HMX_FP16_TILE_N_ELMS);
                const float * restrict      p_v   = v_f32 + (r0 * 32u) * S_v + d * 64u;
                const uint32_t * restrict   p_b   = b_f32_l1 + r0 * 32u;

                #pragma nounroll
                for (uint32_t r1 = 0; r1 < 16u; ++r1) {
                    const HVX_Vector     vb0  = Q6_V_vsplat_R(p_b[2u * r1 + 0u]);
                    const HVX_Vector     vb1  = Q6_V_vsplat_R(p_b[2u * r1 + 1u]);
                    const float *        p_v1 = p_v + S_v;
                    const HVX_VectorPair p_i0 = Q6_Wqf32_vmpy_VhfVhf(t_vi0[r1], v_one_hf);
                    const HVX_VectorPair p_i1 = Q6_Wqf32_vmpy_VhfVhf(t_vi1[r1], v_one_hf);

                    const HVX_Vector q0_lo = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_sub_f32_f32(hvx_vmem(p_v  + 0),  Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_i0))), vb0);
                    const HVX_Vector q1_lo = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_sub_f32_f32(hvx_vmem(p_v1 + 0),  Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_i0))), vb1);
                    const HVX_Vector q0_hi = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_sub_f32_f32(hvx_vmem(p_v  + 32), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_i1))), vb0);
                    const HVX_Vector q1_hi = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_sub_f32_f32(hvx_vmem(p_v1 + 32), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_i1))), vb1);
                    p_v += 2u * S_v;

                    t_vp0[r1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1_lo, q0_lo));
                    t_vp1[r1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1_hi, q0_hi));
                }
            }
        }
    }

    const HVX_Vector * restrict p_decay_a = (const HVX_Vector *) head->decay_a;
    const HVX_Vector * restrict qk00      = (const HVX_Vector *) (head->qk_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk01      = (const HVX_Vector *) (head->qk_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk10      = (const HVX_Vector *) (head->qk_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk11      = (const HVX_Vector *) (head->qk_tiles + 3 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict       a00       = (HVX_Vector *) (head->a_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict       a01       = (HVX_Vector *) (head->a_row_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict       a10       = (HVX_Vector *) (head->a_row_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict       a11       = (HVX_Vector *) (head->a_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    for (uint32_t r = 0; r < 16u; ++r) {
        const HVX_VectorPair ds = Q6_W_vshuff_VVR(p_decay_a[2u * r + 1u], p_decay_a[2u * r + 0u], -2);
        a00[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qk00[r], Q6_V_lo_W(ds)));
        a01[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qk01[r], Q6_V_hi_W(ds)));
    }
    for (uint32_t r = 0; r < 16u; ++r) {
        const HVX_VectorPair ds = Q6_W_vshuff_VVR(p_decay_a[32u + 2u * r + 1u], p_decay_a[32u + 2u * r + 0u], -2);
        a10[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qk10[r], Q6_V_lo_W(ds)));
        a11[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qk11[r], Q6_V_hi_W(ds)));
    }
}

static __attribute__((noinline)) void gdn_hvx_phase4_range(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   tile_start,
    uint32_t                   tile_end
) {
    uint32_t decay_last_u32[32] __attribute__((aligned(128)));
    hvx_vmem(decay_last_u32) = hvx_vmem(head->decay_a + 63 * 64);

    const HVX_Vector        vzero = Q6_V_vzero();
    const __fp16 * restrict delta = head->delta_tiles;
    __fp16 * restrict       d_row = head->d_row_tiles;

    #pragma nounroll
    for (uint32_t tile = tile_start; tile < tile_end; ++tile) {
        const uint32_t col_half = tile >> 1;
        const uint32_t c0       = tile & 1u;
        const uint32_t r0_base  = col_half * 2u;

        // delta_tiles is stored in col-major tile order [col_tile][row_tile]
        const HVX_Vector * restrict src0 = (const HVX_Vector *) (delta + ((2u * col_half + 0u) * 2u + c0) * HMX_FP16_TILE_N_ELMS);
        const HVX_Vector * restrict src1 = (const HVX_Vector *) (delta + ((2u * col_half + 1u) * 2u + c0) * HMX_FP16_TILE_N_ELMS);
        const uint32_t *            dl   = decay_last_u32 + c0 * 16u;

        const uint32_t        tile0_idx = (r0_base + 0u) * 2u + c0;
        const uint32_t        tile1_idx = (r0_base + 1u) * 2u + c0;
        HVX_Vector * restrict dst0      = (HVX_Vector *) (d_row + tile0_idx * HMX_FP16_TILE_N_ELMS);
        HVX_Vector * restrict dst1      = (HVX_Vector *) (d_row + tile1_idx * HMX_FP16_TILE_N_ELMS);

        // Fuse scaling + transpose stage 1 per 8 rows to avoid VTCM roundtrip through vtcm_m
        #pragma nounroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            HVX_Vector rows[8];
            #pragma unroll(4)
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t       r    = g * 4u + j;
                const HVX_VectorPair vp   = Q6_W_vdeal_VVR(src1[r], src0[r], -2);
                const uint32_t       w    = dl[r];
                const HVX_Vector     vs0  = Q6_Vh_vsplat_R(w & 0xFFFFu);
                const HVX_Vector     vs1  = Q6_Vh_vsplat_R(w >> 16);
                const HVX_VectorPred p_z0 = Q6_Q_vcmp_eq_VhVh(vs0, vzero);
                const HVX_VectorPred p_z1 = Q6_Q_vcmp_eq_VhVh(vs1, vzero);

                rows[2u * j + 0u] = Q6_V_vmux_QVV(p_z0, vzero, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp), vs0)));
                rows[2u * j + 1u] = Q6_V_vmux_QVV(p_z1, vzero, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp), vs1)));
            }
            gdn_transpose_stage1_8rows(dst0, dst1, g,
                                       rows[0], rows[1], rows[2], rows[3],
                                       rows[4], rows[5], rows[6], rows[7]);
        }

        gdn_transpose_stage2_pair(dst0, dst1);
    }
}

static __attribute__((noinline)) void gdn_hvx_phase5(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   curr_buf,
    uint32_t                   S_v,
    float                      scale,
    bool                       dst_is_f16
) {
    const uint32_t          n_col_tiles = S_v >> 5;
    const HVX_Vector        vscale_f32  = hvx_vec_splat_f32(scale);
    const HVX_Vector        vscale_hf   = hvx_vec_f32_to_f16_shuff(vscale_f32, vscale_f32);
    const __fp16 * restrict o_inter     = head->o_inter_tiles;
    const __fp16 * restrict o_intra     = head->o_intra_tiles;

    if (dst_is_f16) {
        __fp16 * restrict o_out = (__fp16 *) head->o_buf[curr_buf];

        for (uint32_t r0 = 0; r0 < 2; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * restrict ti0 = (const HVX_Vector *) (o_inter + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict ti1 = (const HVX_Vector *) (o_inter + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict ta0 = (const HVX_Vector *) (o_intra + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict ta1 = (const HVX_Vector *) (o_intra + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                __fp16 * restrict out0 = o_out + (r0 * 32u) * S_v + d * 64u;
                __fp16 * restrict out1 = out0 + S_v;

                #pragma nounroll
                for (uint32_t r = 0; r < 16u; r += 2u) {
                    const HVX_Vector     o0a    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti0[r + 0u], ta0[r + 0u]), vscale_hf));
                    const HVX_Vector     o1a    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti1[r + 0u], ta1[r + 0u]), vscale_hf));
                    const HVX_Vector     o0b    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti0[r + 1u], ta0[r + 1u]), vscale_hf));
                    const HVX_Vector     o1b    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti1[r + 1u], ta1[r + 1u]), vscale_hf));
                    const HVX_VectorPair dealta = Q6_W_vdeal_VVR(o1a, o0a, -2);
                    const HVX_VectorPair dealtb = Q6_W_vdeal_VVR(o1b, o0b, -2);
                    hvx_vmem(out0)              = Q6_V_lo_W(dealta);
                    hvx_vmem(out1)              = Q6_V_hi_W(dealta);
                    hvx_vmem(out0 + 2u * S_v)   = Q6_V_lo_W(dealtb);
                    hvx_vmem(out1 + 2u * S_v)   = Q6_V_hi_W(dealtb);
                    out0 += 4u * S_v;
                    out1 += 4u * S_v;
                }
            }
        }
    } else {
        float * restrict o_f32    = (float *) head->o_buf[curr_buf];
        const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3C00);

        for (uint32_t r0 = 0; r0 < 2; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * restrict ti0 = (const HVX_Vector *) (o_inter + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict ti1 = (const HVX_Vector *) (o_inter + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict ta0 = (const HVX_Vector *) (o_intra + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict ta1 = (const HVX_Vector *) (o_intra + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                float * restrict out0 = o_f32 + (r0 * 32u) * S_v + d * 64u;
                float * restrict out1 = out0 + S_v;

                #pragma nounroll
                for (uint32_t r = 0; r < 16u; ++r) {
                    const HVX_VectorPair pi0 = Q6_Wqf32_vmpy_VhfVhf(ti0[r], v_one_hf);
                    const HVX_VectorPair pa0 = Q6_Wqf32_vmpy_VhfVhf(ta0[r], v_one_hf);
                    const HVX_VectorPair pi1 = Q6_Wqf32_vmpy_VhfVhf(ti1[r], v_one_hf);
                    const HVX_VectorPair pa1 = Q6_Wqf32_vmpy_VhfVhf(ta1[r], v_one_hf);

                    hvx_vmem(out0 + 0)  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pi0), Q6_V_lo_W(pa0))), vscale_f32));
                    hvx_vmem(out0 + 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pi1), Q6_V_lo_W(pa1))), vscale_f32));
                    hvx_vmem(out1 + 0)  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(pi0), Q6_V_hi_W(pa0))), vscale_f32));
                    hvx_vmem(out1 + 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(pi1), Q6_V_hi_W(pa1))), vscale_f32));
                    out0 += 2u * S_v;
                    out1 += 2u * S_v;
                }
            }
        }
    }
}

static __attribute__((noinline)) void gdn_hvx_phase6(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   curr_buf,
    uint32_t                   c,
    uint32_t                   n_chunks,
    uint32_t                   S_v
) {
    const uint32_t          n_tiles   = S_v >> 5;
    const HVX_Vector        v_l_final = hvx_splat_last_f32(hvx_vmem(head->lambda_init[curr_buf] + 32));
    const HVX_Vector        v_one_hf  = Q6_Vh_vsplat_R(0x3C00);
    const bool              pack_next = (c + 1u < n_chunks);
    const __fp16 * restrict s_upd     = head->s_update_tiles;
    float * restrict        s_state   = head->s_state;

    if (pack_next) {
        __fp16 * restrict s_col_base = head->s_col_tiles;
        for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * restrict t0 = (const HVX_Vector *) (s_upd + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict t1 = (const HVX_Vector *) (s_upd + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                float * restrict s0 = s_state + (r0 * 32u) * S_v + d * 64u;
                float * restrict s1 = s0 + S_v;
                HVX_Vector * restrict tile_base = (HVX_Vector *) (s_col_base + (size_t) (r0 * n_tiles + 2 * d) * HMX_FP16_TILE_N_ELMS);

                // Fuse FP16 conversion + transpose stage 1 per 8 rows to eliminate vtcm_m roundtrip
                #pragma nounroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    HVX_Vector rows[8];
                    #pragma unroll(4)
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t       r    = g * 4u + j;
                        const HVX_VectorPair p_t0 = Q6_Wqf32_vmpy_VhfVhf(t0[r], v_one_hf);
                        const HVX_VectorPair p_t1 = Q6_Wqf32_vmpy_VhfVhf(t1[r], v_one_hf);

                        const HVX_Vector q0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 0),  v_l_final), Q6_V_lo_W(p_t0));
                        const HVX_Vector q0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 32), v_l_final), Q6_V_lo_W(p_t1));
                        const HVX_Vector q1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 0),  v_l_final), Q6_V_hi_W(p_t0));
                        const HVX_Vector q1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 32), v_l_final), Q6_V_hi_W(p_t1));

                        hvx_vmem(s0 + 0)  = Q6_Vsf_equals_Vqf32(q0_lo);
                        hvx_vmem(s0 + 32) = Q6_Vsf_equals_Vqf32(q0_hi);
                        hvx_vmem(s1 + 0)  = Q6_Vsf_equals_Vqf32(q1_lo);
                        hvx_vmem(s1 + 32) = Q6_Vsf_equals_Vqf32(q1_hi);
                        s0 += 2u * S_v;
                        s1 += 2u * S_v;

                        rows[2u * j + 0u] = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q0_hi, q0_lo)));
                        rows[2u * j + 1u] = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1_hi, q1_lo)));
                    }
                    gdn_transpose_stage1_8rows(tile_base, tile_base + 16, g,
                                               rows[0], rows[1], rows[2], rows[3],
                                               rows[4], rows[5], rows[6], rows[7]);
                }

                gdn_transpose_stage2_pair(tile_base, tile_base + 16);
            }
        }
    } else {
        for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * restrict t0 = (const HVX_Vector *) (s_upd + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict t1 = (const HVX_Vector *) (s_upd + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                float * restrict s0 = s_state + (r0 * 32u) * S_v + d * 64u;
                float * restrict s1 = s0 + S_v;

                #pragma nounroll
                for (uint32_t r = 0; r < 16u; ++r) {
                    const HVX_VectorPair p_t0 = Q6_Wqf32_vmpy_VhfVhf(t0[r], v_one_hf);
                    const HVX_VectorPair p_t1 = Q6_Wqf32_vmpy_VhfVhf(t1[r], v_one_hf);

                    const HVX_Vector q0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 0),  v_l_final), Q6_V_lo_W(p_t0));
                    const HVX_Vector q0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 32), v_l_final), Q6_V_lo_W(p_t1));
                    const HVX_Vector q1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 0),  v_l_final), Q6_V_hi_W(p_t0));
                    const HVX_Vector q1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 32), v_l_final), Q6_V_hi_W(p_t1));

                    hvx_vmem(s0 + 0)  = Q6_Vsf_equals_Vqf32(q0_lo);
                    hvx_vmem(s0 + 32) = Q6_Vsf_equals_Vqf32(q0_hi);
                    hvx_vmem(s1 + 0)  = Q6_Vsf_equals_Vqf32(q1_lo);
                    hvx_vmem(s1 + 32) = Q6_Vsf_equals_Vqf32(q1_hi);
                    s0 += 2u * S_v;
                    s1 += 2u * S_v;
                }
            }
        }
    }
}

struct htp_gdn_persistent_ctx {
    const struct gdn_pp_vtcm_layout *    L;
    uint8_t *                            vtcm_base;
    uint16_t *                           ddr_spad;
    float *                              vtcm_g_raw[2][2];
    float *                              vtcm_b_raw[2][2];
    uint8_t *                            vtcm_scales_1;
    hmx_queue_t                          hmx_q;
    gdn_barrier_t *                      barrier;
    struct htp_gdn_head_ptrs *           heads_a;
    struct htp_gdn_head_ptrs *           heads_b;
    struct htp_gdn_hmx_batch_task *      hmx_tasks;

    struct htp_ops_context *             octx;
    const struct htp_gdn_kernel_params * kparams;
    const void *                         ids_buf;
    const int32_t *                      n_rep_buf;
    uint32_t                             ids_type;
    uint32_t                             n_pend;
    bool                                 replay;
    bool                                 keep;
    bool                                 q_is_f16;
    bool                                 k_is_f16;
    bool                                 v_is_f16;
    bool                                 dst_is_f16;

    uint32_t row_start;
    uint32_t nrows;
    uint32_t n_heads_group;
    uint32_t n_groups;
    uint32_t n_sv_tiles;
    uint32_t row_out_bytes;
    uint32_t replay_cap;
};

static void gdn_hvx_persistent_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_gdn_persistent_ctx *      pctx          = (struct htp_gdn_persistent_ctx *) data;
    struct htp_ops_context *             octx          = pctx->octx;
    const struct htp_gdn_kernel_params * kparams       = pctx->kparams;
    struct htp_thread_trace *            tr            = th->trace;
    dma_queue *                          dma_q         = th->dma_q;
    hmx_queue_t                          hmx_q         = pctx->hmx_q;
    gdn_barrier_t *                      barrier       = pctx->barrier;
    const uint32_t                       n_workers     = (uint32_t) n;
    const uint32_t                       H             = kparams->H;
    const uint32_t                       S_v           = kparams->S_v;
    const uint32_t                       n_sv_t        = pctx->n_sv_tiles;
    const uint32_t                       half_sv_t     = n_sv_t >> 1;
    const uint32_t                       n_tokens      = kparams->n_tokens;
    const uint32_t                       chunk_size    = kparams->chunk_size;
    const uint32_t                       n_chunks      = kparams->n_chunks;
    const uint32_t                       max_group     = pctx->n_heads_group;
    const uint32_t                       n_groups      = pctx->n_groups;
    const uint32_t                       row_out_bytes = pctx->row_out_bytes;
    const float                          scale         = kparams->scale;
    const bool                           q_is_f16      = pctx->q_is_f16;
    const bool                           k_is_f16      = pctx->k_is_f16;
    const bool                           v_is_f16      = pctx->v_is_f16;
    const bool                           dst_is_f16    = pctx->dst_is_f16;
    const bool                           replay        = pctx->replay;
    const bool                           keep          = pctx->keep;
    uint8_t * const                      scales_1      = pctx->vtcm_scales_1;
    struct htp_gdn_head_ptrs *           heads_a       = pctx->heads_a;
    struct htp_gdn_head_ptrs *           heads_b       = pctx->heads_b;
    struct htp_gdn_hmx_batch_task *      tasks         = pctx->hmx_tasks;
    uint32_t                             seq           = 0u;
    uint16_t * const                     l_l2_buf      = pctx->ddr_spad + (size_t) i * 2176u;

    const struct htp_tensor * q         = octx->src[0];
    const struct htp_tensor * k         = octx->src[1];
    const struct htp_tensor * v         = octx->src[2];
    const struct htp_tensor * g         = octx->src[3];
    const struct htp_tensor * beta      = octx->src[4];
    const struct htp_tensor * state     = octx->src[5];
    const struct htp_tensor * dst       = octx->dst;
    const struct htp_tensor * dst_cache = octx->dsts[1];

    const bool     dual_hvx = (n_workers >= 2u * max_group) && pctx->L->separate_aliases;
    const uint32_t sub      = (dual_hvx && i >= max_group) ? 1u : 0u;
    const uint32_t h        = dual_hvx ? (i - sub * max_group) : i;

    const uint32_t row_end    = pctx->row_start + pctx->nrows;
    uint32_t       step_heads = 1u;

    for (uint32_t r = pctx->row_start; r < row_end; r += step_heads) {
        const uint32_t head_in_seq         = fastmodulo(r, H, &kparams->div_H);
        const uint32_t iv3                 = fastdiv(r, &kparams->div_H);
        const uint32_t is3                 = gdn_read_seq_idx(pctx->ids_buf, pctx->ids_type, iv3);
        const uint32_t heads_left_in_seq   = H - head_in_seq;
        const uint32_t heads_left_in_range = row_end - r;
        const uint32_t rem                 = hex_smin(heads_left_in_seq, heads_left_in_range);
        const uint32_t cur_a               = hex_smin(max_group, rem);
        const uint32_t cur_b               = (n_groups >= 2u) ? hex_smin(max_group, rem - cur_a) : 0u;
        step_heads                         = cur_a + cur_b;

        const bool active_a = (h < cur_a);
        const bool active_b = (h < cur_b);
        struct htp_gdn_head_ptrs * head_a = active_a ? &heads_a[h] : NULL;
        struct htp_gdn_head_ptrs * head_b = active_b ? &heads_b[h] : NULL;

        // Prologue: DMA state + chunk 0 for both groups, overlap B setup/phase1 with H1_FULL(A, 0)
        const uint32_t chunk0_tokens = hex_smin(chunk_size, n_tokens);
        const uint32_t chunk1_tokens = (n_chunks > 1u) ? hex_smin(chunk_size, n_tokens - chunk_size) : 0u;

        if (active_a && sub == 0u) {
            gdn_init_head_ptrs(head_a, pctx->L, pctx->vtcm_base, h, 0u, head_in_seq + h, iv3, is3,
                               q, k, state, dst, dst_cache, kparams, S_v, H, n_tokens);
            dma_queue_push(dma_q, dma_make_data(head_a->s_state, head_a->state_in_dma),
                           S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
            if (replay) {
                dma_queue_pop(dma_q);
                const int32_t  raw_n_rep = pctx->n_rep_buf[iv3];
                const uint32_t n_steps   = raw_n_rep <= 0 ? 0 : hex_smin((uint32_t) raw_n_rep, pctx->n_pend);
                if (n_steps > 0u) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                    gdn_replay_f32(octx, dma_q, head_a->s_state,
                                   (float *) head_a->k_buf[0], (float *) head_a->v_buf[0], head_a->g_f32, head_a->b_f32,
                                   head_a->vtcm_m, pctx->replay_cap,
                                   head_a->ik1, head_a->iv1, head_a->iv3, n_steps, pctx->n_pend,
                                   kparams->kda != 0, S_v);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                }
                if (keep) {
                    dma_queue_push(dma_q, dma_make_data(head_a->state_out_dma, head_a->s_state),
                                   S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
                    dma_queue_pop(dma_q);
                }
            }
            gdn_dma_push_chunk_inputs(dma_q, head_a->q_buf[0], head_a->k_buf[0], head_a->v_buf[0],
                                      q, k, v, head_a->iq3, head_a->iq1, head_a->ik3, head_a->ik1,
                                      head_a->iv3, head_a->iv1, 0u, chunk0_tokens, S_v);
            if (i == 0u) {
                gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[0][0], pctx->vtcm_b_raw[0][0],
                                      g, beta, iv3, head_in_seq, 0u, chunk0_tokens, cur_a);
            }
        }
        if (active_b && sub == 0u) {
            gdn_init_head_ptrs(head_b, pctx->L, pctx->vtcm_base, max_group + h, 1u, head_in_seq + cur_a + h, iv3, is3,
                               q, k, state, dst, dst_cache, kparams, S_v, H, n_tokens);
            dma_queue_push(dma_q, dma_make_data(head_b->s_state, head_b->state_in_dma),
                           S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
            if (replay) {
                dma_queue_pop(dma_q);
                const int32_t  raw_n_rep = pctx->n_rep_buf[iv3];
                const uint32_t n_steps   = raw_n_rep <= 0 ? 0 : hex_smin((uint32_t) raw_n_rep, pctx->n_pend);
                if (n_steps > 0u) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                    gdn_replay_f32(octx, dma_q, head_b->s_state,
                                   (float *) head_b->k_buf[0], (float *) head_b->v_buf[0], head_b->g_f32, head_b->b_f32,
                                   head_b->vtcm_m, pctx->replay_cap,
                                   head_b->ik1, head_b->iv1, head_b->iv3, n_steps, pctx->n_pend,
                                   kparams->kda != 0, S_v);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                }
                if (keep) {
                    dma_queue_push(dma_q, dma_make_data(head_b->state_out_dma, head_b->s_state),
                                   S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
                    dma_queue_pop(dma_q);
                }
            }
            gdn_dma_push_chunk_inputs(dma_q, head_b->q_buf[0], head_b->k_buf[0], head_b->v_buf[0],
                                      q, k, v, head_b->iq3, head_b->iq1, head_b->ik3, head_b->ik1,
                                      head_b->iv3, head_b->iv1, 0u, chunk0_tokens, S_v);
            if (i == 0u) {
                gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[1][0], pctx->vtcm_b_raw[1][0],
                                      g, beta, iv3, head_in_seq + cur_a, 0u, chunk0_tokens, cur_b);
            }
        }

        if (active_a && sub == 0u) {
            if (!replay) {
                dma_queue_pop(dma_q); // state A
            }
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
            gdn_pack_s_col_tiles(head_a->s_col_tiles, head_a->s_state, S_v);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
            dma_queue_pop(dma_q); // Q A0
            dma_queue_pop(dma_q); // K A0
            dma_queue_pop(dma_q); // V A0
            if (i == 0u) {
                dma_queue_pop(dma_q); // g A0
                dma_queue_pop(dma_q); // b A0
            }
            if (n_chunks > 1u) {
                gdn_dma_push_chunk_inputs(dma_q, head_a->q_buf[1], head_a->k_buf[1], head_a->v_buf[1],
                                          q, k, v, head_a->iq3, head_a->iq1, head_a->ik3, head_a->ik1,
                                          head_a->iv3, head_a->iv1, chunk_size, chunk1_tokens, S_v);
                if (i == 0u) {
                    gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[0][1], pctx->vtcm_b_raw[0][1],
                                          g, beta, iv3, head_in_seq, chunk_size, chunk1_tokens, cur_a);
                }
            }
        }
        gdn_barrier_all(barrier, &seq, i, n_workers);

        if (active_a && sub == 0u) {
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, 0);
            gdn_hvx_phase1a(head_a, pctx->vtcm_g_raw[0][0], pctx->vtcm_b_raw[0][0],
                            0u, 0u, cur_a, n_tokens, S_v, h, q_is_f16, k_is_f16, v_is_f16);
            gdn_hvx_phase1b(head_a, 0u, S_v, q_is_f16);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, 0);
        }
        if (i == 0u) {
            gdn_barrier_wait_workers(barrier, n_workers);
            htp_gdn_push_hmx_batch(hmx_q, &tasks[0], heads_a, cur_a, n_sv_t, GDN_HMX_OP_H1_FULL, 0u, scales_1);
            gdn_barrier_release_workers(barrier, &seq);
        } else {
            gdn_barrier_worker_sync(barrier, &seq);
        }

        if (cur_b > 0u) {
            if (active_b && sub == 0u) {
                if (!replay) {
                    dma_queue_pop(dma_q); // state B
                }
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                gdn_pack_s_col_tiles(head_b->s_col_tiles, head_b->s_state, S_v);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
                dma_queue_pop(dma_q); // Q B0
                dma_queue_pop(dma_q); // K B0
                dma_queue_pop(dma_q); // V B0
                if (i == 0u) {
                    dma_queue_pop(dma_q); // g B0
                    dma_queue_pop(dma_q); // b B0
                }
                if (n_chunks > 1u) {
                    gdn_dma_push_chunk_inputs(dma_q, head_b->q_buf[1], head_b->k_buf[1], head_b->v_buf[1],
                                              q, k, v, head_b->iq3, head_b->iq1, head_b->ik3, head_b->ik1,
                                              head_b->iv3, head_b->iv1, chunk_size, chunk1_tokens, S_v);
                    if (i == 0u) {
                        gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[1][1], pctx->vtcm_b_raw[1][1],
                                              g, beta, iv3, head_in_seq + cur_a, chunk_size, chunk1_tokens, cur_b);
                    }
                }
            }
            gdn_barrier_all(barrier, &seq, i, n_workers);

            if (active_b && sub == 0u) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, 0);
                gdn_hvx_phase1a(head_b, pctx->vtcm_g_raw[1][0], pctx->vtcm_b_raw[1][0],
                                0u, 0u, cur_b, n_tokens, S_v, h, q_is_f16, k_is_f16, v_is_f16);
                gdn_hvx_phase1b(head_b, 0u, S_v, q_is_f16);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, 0);
            }
        }
        if (i == 0u) {
            gdn_barrier_wait_workers(barrier, n_workers);
            hmx_queue_pop(hmx_q); // H1_FULL(A, 0)
            if (cur_b > 0u) {
                htp_gdn_push_hmx_batch(hmx_q, &tasks[1], heads_b, cur_b, n_sv_t, GDN_HMX_OP_H1_FULL, 0u, scales_1);
            }
            gdn_barrier_release_workers(barrier, &seq);
        } else {
            gdn_barrier_worker_sync(barrier, &seq);
        }

        // 2-group ping-pong chunk loop: 6 barriers across both groups (3 per group)
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t curr_buf     = c & 1u;
            const uint32_t next_buf     = (c + 1u) & 1u;
            const uint32_t t_chunk      = c * chunk_size;
            const uint32_t valid_tokens = hex_smin(chunk_size, n_tokens - t_chunk);
            const bool     has_next     = (c + 1u < n_chunks);
            const bool     has_c2       = (c + 2u < n_chunks);
            const uint32_t t_c2         = (c + 2u) * chunk_size;
            const uint32_t c2_tokens    = has_c2 ? hex_smin(chunk_size, n_tokens - t_c2) : 0u;
            const uint16_t info         = (uint16_t) c;

            // Step 1: HVX phase2+3(A, c) + DMA(A) || HMX H1(B, c)
            if (active_a) {
                if (!dual_hvx) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
                    gdn_hvx_phase2(head_a, l_l2_buf);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
                    gdn_hvx_phase3(head_a, curr_buf, S_v, v_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
                    if (has_next) {
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        if (i == 0u) {
                            dma_queue_pop(dma_q);
                            dma_queue_pop(dma_q);
                        }
                    }
                    if (has_c2) {
                        gdn_dma_push_chunk_inputs(dma_q, head_a->q_buf[curr_buf], head_a->k_buf[curr_buf], head_a->v_buf[curr_buf],
                                                  q, k, v, head_a->iq3, head_a->iq1, head_a->ik3, head_a->ik1,
                                                  head_a->iv3, head_a->iv1, t_c2, c2_tokens, S_v);
                        if (i == 0u) {
                            gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[0][curr_buf], pctx->vtcm_b_raw[0][curr_buf],
                                                  g, beta, iv3, head_in_seq, t_c2, c2_tokens, cur_a);
                        }
                    }
                } else if (sub == 0u) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
                    gdn_hvx_phase2(head_a, l_l2_buf);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
                    if (has_next) {
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        if (i == 0u) {
                            dma_queue_pop(dma_q);
                            dma_queue_pop(dma_q);
                        }
                    }
                } else {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
                    gdn_hvx_phase3(head_a, curr_buf, S_v, v_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                if (cur_b > 0u) {
                    hmx_queue_pop(hmx_q); // H1(B, c)
                }
                htp_gdn_push_hmx_batch(hmx_q, &tasks[0], heads_a, cur_a, n_sv_t, GDN_HMX_OP_H2, curr_buf, scales_1);
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 2: HVX phase2+3(B, c) + DMA(B) + pop O(c-1) || HMX H2(A, c)
            if (dual_hvx && active_a && sub == 0u && has_c2) {
                // phase3(A, curr_buf) finished before Step 1 barrier; safe to reuse curr_buf for A(c+2)
                gdn_dma_push_chunk_inputs(dma_q, head_a->q_buf[curr_buf], head_a->k_buf[curr_buf], head_a->v_buf[curr_buf],
                                          q, k, v, head_a->iq3, head_a->iq1, head_a->ik3, head_a->ik1,
                                          head_a->iv3, head_a->iv1, t_c2, c2_tokens, S_v);
                if (i == 0u) {
                    gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[0][curr_buf], pctx->vtcm_b_raw[0][curr_buf],
                                          g, beta, iv3, head_in_seq, t_c2, c2_tokens, cur_a);
                }
            }
            if (active_b) {
                if (!dual_hvx) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
                    gdn_hvx_phase2(head_b, l_l2_buf);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
                    gdn_hvx_phase3(head_b, curr_buf, S_v, v_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
                    if (has_next) {
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        if (i == 0u) {
                            dma_queue_pop(dma_q);
                            dma_queue_pop(dma_q);
                        }
                    }
                } else if (sub == 0u) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
                    gdn_hvx_phase2(head_b, l_l2_buf);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
                    if (has_next) {
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        if (i == 0u) {
                            dma_queue_pop(dma_q);
                            dma_queue_pop(dma_q);
                        }
                    }
                } else {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
                    gdn_hvx_phase3(head_b, curr_buf, S_v, v_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
                }
            }
            if (c > 0u && sub == 0u) {
                if (active_a) {
                    dma_queue_pop(dma_q); // O(A, c-1)
                }
                if (active_b) {
                    dma_queue_pop(dma_q); // O(B, c-1)
                }
            }
            if (!dual_hvx && active_b && has_c2) {
                gdn_dma_push_chunk_inputs(dma_q, head_b->q_buf[curr_buf], head_b->k_buf[curr_buf], head_b->v_buf[curr_buf],
                                          q, k, v, head_b->iq3, head_b->iq1, head_b->ik3, head_b->ik1,
                                          head_b->iv3, head_b->iv1, t_c2, c2_tokens, S_v);
                if (i == 0u) {
                    gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[1][curr_buf], pctx->vtcm_b_raw[1][curr_buf],
                                          g, beta, iv3, head_in_seq + cur_a, t_c2, c2_tokens, cur_b);
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                hmx_queue_pop(hmx_q); // H2(A, c)
                if (cur_b > 0u) {
                    htp_gdn_push_hmx_batch(hmx_q, &tasks[1], heads_b, cur_b, n_sv_t, GDN_HMX_OP_H2, curr_buf, scales_1);
                }
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 3: HVX phase4+5(A, c) + DMA O(A, c) + phase1a(A, c+1) || HMX H2(B, c)
            if (dual_hvx && active_b && sub == 0u && has_c2) {
                // phase3(B, curr_buf) finished before Step 2 barrier; safe to reuse curr_buf for B(c+2)
                gdn_dma_push_chunk_inputs(dma_q, head_b->q_buf[curr_buf], head_b->k_buf[curr_buf], head_b->v_buf[curr_buf],
                                          q, k, v, head_b->iq3, head_b->iq1, head_b->ik3, head_b->ik1,
                                          head_b->iv3, head_b->iv1, t_c2, c2_tokens, S_v);
                if (i == 0u) {
                    gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[1][curr_buf], pctx->vtcm_b_raw[1][curr_buf],
                                          g, beta, iv3, head_in_seq + cur_a, t_c2, c2_tokens, cur_b);
                }
            }
            if (active_a) {
                if (!dual_hvx) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    gdn_hvx_phase4_range(head_a, 0u, n_sv_t);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);
                    gdn_hvx_phase5(head_a, curr_buf, S_v, scale, dst_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

                    const dma_addr_t attn_dma = dst->data +
                        ((size_t) head_a->iv3 * n_tokens * H + (size_t) t_chunk * H + head_a->iv1) * row_out_bytes;
                    dma_queue_push(dma_q, dma_make_data(attn_dma, head_a->o_buf[curr_buf]),
                                   dst->nb[1], row_out_bytes, row_out_bytes, valid_tokens);

                    if (has_next) {
                        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                        gdn_hvx_phase1a(head_a, pctx->vtcm_g_raw[0][next_buf], pctx->vtcm_b_raw[0][next_buf],
                                        next_buf, c + 1u, cur_a, n_tokens, S_v, h, q_is_f16, k_is_f16, v_is_f16);
                        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                    }
                } else if (sub == 0u) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);
                    gdn_hvx_phase5(head_a, curr_buf, S_v, scale, dst_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

                    const dma_addr_t attn_dma = dst->data +
                        ((size_t) head_a->iv3 * n_tokens * H + (size_t) t_chunk * H + head_a->iv1) * row_out_bytes;
                    dma_queue_push(dma_q, dma_make_data(attn_dma, head_a->o_buf[curr_buf]),
                                   dst->nb[1], row_out_bytes, row_out_bytes, valid_tokens);

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    gdn_hvx_phase4_range(head_a, 0u, half_sv_t);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                } else {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    gdn_hvx_phase4_range(head_a, half_sv_t, n_sv_t);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    if (has_next) {
                        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                        gdn_hvx_phase1a(head_a, pctx->vtcm_g_raw[0][next_buf], pctx->vtcm_b_raw[0][next_buf],
                                        next_buf, c + 1u, cur_a, n_tokens, S_v, h, q_is_f16, k_is_f16, v_is_f16);
                        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                    }
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                if (cur_b > 0u) {
                    hmx_queue_pop(hmx_q); // H2(B, c)
                }
                htp_gdn_push_hmx_batch(hmx_q, &tasks[0], heads_a, cur_a, n_sv_t,
                                       has_next ? GDN_HMX_OP_H3_NEXT : GDN_HMX_OP_H3, curr_buf, scales_1);
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 4: HVX phase4+5(B, c) + DMA O(B, c) + phase1a(B, c+1) || HMX H3(A, c) [+ KK(A, c+1)]
            if (active_b) {
                if (!dual_hvx) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    gdn_hvx_phase4_range(head_b, 0u, n_sv_t);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);
                    gdn_hvx_phase5(head_b, curr_buf, S_v, scale, dst_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

                    const dma_addr_t attn_dma = dst->data +
                        ((size_t) head_b->iv3 * n_tokens * H + (size_t) t_chunk * H + head_b->iv1) * row_out_bytes;
                    dma_queue_push(dma_q, dma_make_data(attn_dma, head_b->o_buf[curr_buf]),
                                   dst->nb[1], row_out_bytes, row_out_bytes, valid_tokens);

                    if (has_next) {
                        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                        gdn_hvx_phase1a(head_b, pctx->vtcm_g_raw[1][next_buf], pctx->vtcm_b_raw[1][next_buf],
                                        next_buf, c + 1u, cur_b, n_tokens, S_v, h, q_is_f16, k_is_f16, v_is_f16);
                        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                    }
                } else if (sub == 0u) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);
                    gdn_hvx_phase5(head_b, curr_buf, S_v, scale, dst_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

                    const dma_addr_t attn_dma = dst->data +
                        ((size_t) head_b->iv3 * n_tokens * H + (size_t) t_chunk * H + head_b->iv1) * row_out_bytes;
                    dma_queue_push(dma_q, dma_make_data(attn_dma, head_b->o_buf[curr_buf]),
                                   dst->nb[1], row_out_bytes, row_out_bytes, valid_tokens);

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    gdn_hvx_phase4_range(head_b, 0u, half_sv_t);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                } else {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    gdn_hvx_phase4_range(head_b, half_sv_t, n_sv_t);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
                    if (has_next) {
                        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                        gdn_hvx_phase1a(head_b, pctx->vtcm_g_raw[1][next_buf], pctx->vtcm_b_raw[1][next_buf],
                                        next_buf, c + 1u, cur_b, n_tokens, S_v, h, q_is_f16, k_is_f16, v_is_f16);
                        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                    }
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                hmx_queue_pop(hmx_q); // H3(A, c)
                if (cur_b > 0u) {
                    htp_gdn_push_hmx_batch(hmx_q, &tasks[1], heads_b, cur_b, n_sv_t,
                                           has_next ? GDN_HMX_OP_H3_NEXT : GDN_HMX_OP_H3, curr_buf, scales_1);
                }
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 5: HVX phase6(A, c) + phase1b(A, c+1) [or state DMA store] || HMX H3(B, c) [+ KK(B, c+1)]
            if (active_a) {
                if (!dual_hvx) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
                    gdn_hvx_phase6(head_a, curr_buf, c, n_chunks, S_v);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
                    if (has_next) {
                        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                        gdn_hvx_phase1b(head_a, next_buf, S_v, q_is_f16);
                        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                    } else if (!keep) {
                        dma_queue_push(dma_q, dma_make_data(head_a->state_out_dma, head_a->s_state),
                                       S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
                    }
                } else if (sub == 0u) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
                    gdn_hvx_phase6(head_a, curr_buf, c, n_chunks, S_v);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
                    if (!has_next && !keep) {
                        dma_queue_push(dma_q, dma_make_data(head_a->state_out_dma, head_a->s_state),
                                       S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
                    }
                } else if (has_next) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                    gdn_hvx_phase1b(head_a, next_buf, S_v, q_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                if (cur_b > 0u) {
                    hmx_queue_pop(hmx_q); // H3(B, c)
                }
                if (has_next) {
                    htp_gdn_push_hmx_batch(hmx_q, &tasks[0], heads_a, cur_a, n_sv_t, GDN_HMX_OP_H1, next_buf, scales_1);
                }
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 6: HVX phase6(B, c) + phase1b(B, c+1) [or state DMA store + flush] || HMX H1(A, c+1)
            if (active_b) {
                if (!dual_hvx) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
                    gdn_hvx_phase6(head_b, curr_buf, c, n_chunks, S_v);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
                    if (has_next) {
                        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                        gdn_hvx_phase1b(head_b, next_buf, S_v, q_is_f16);
                        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                    } else if (!keep) {
                        dma_queue_push(dma_q, dma_make_data(head_b->state_out_dma, head_b->s_state),
                                       S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
                    }
                } else if (sub == 0u) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
                    gdn_hvx_phase6(head_b, curr_buf, c, n_chunks, S_v);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
                    if (!has_next && !keep) {
                        dma_queue_push(dma_q, dma_make_data(head_b->state_out_dma, head_b->s_state),
                                       S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
                    }
                } else if (has_next) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                    gdn_hvx_phase1b(head_b, next_buf, S_v, q_is_f16);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, (uint16_t) (c + 1u));
                }
            }
            if (!has_next && sub == 0u && (active_a || active_b)) {
                dma_queue_flush(dma_q);
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                if (has_next) {
                    hmx_queue_pop(hmx_q); // H1(A, c+1)
                    if (cur_b > 0u) {
                        htp_gdn_push_hmx_batch(hmx_q, &tasks[1], heads_b, cur_b, n_sv_t, GDN_HMX_OP_H1, next_buf, scales_1);
                    }
                }
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }
        }
    }
}

static int gated_delta_net_f32_hmx_chunked(
    struct htp_ops_context * octx,
    const struct htp_gdn_kernel_params * kparams,
    uint32_t row_start,
    uint32_t nrows
) {
    if (kparams->n_chunks == 0) {
        return HTP_STATUS_OK;
    }

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const bool replay               = gdn_has_replay(octx);
    const struct htp_tensor * ids   = replay ? NULL : octx->src[6];
    const struct htp_tensor * n_rep = replay ? octx->src[9] : NULL;
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_v        = kparams->S_v;
    const uint32_t H          = kparams->H;
    const uint32_t chunk_size = kparams->chunk_size;
    const uint32_t n_pend     = replay ? (uint32_t) octx->op_params[1] : 0;
    const bool     keep       = replay && octx->op_params[2] != 0;

    const bool   q_is_f16   = (q->type == HTP_TYPE_F16);
    const bool   k_is_f16   = (k->type == HTP_TYPE_F16);
    const bool   v_is_f16   = (v->type == HTP_TYPE_F16);
    const bool   dst_is_f16 = (dst->type == HTP_TYPE_F16);
    const size_t q_elem_sz  = q_is_f16   ? sizeof(__fp16) : sizeof(float);
    const size_t k_elem_sz  = k_is_f16   ? sizeof(__fp16) : sizeof(float);
    const size_t v_elem_sz  = v_is_f16   ? sizeof(__fp16) : sizeof(float);
    const size_t o_elem_sz  = dst_is_f16 ? sizeof(__fp16) : sizeof(float);

    const uint32_t max_batch_heads = hex_smin(H, nrows);
    struct gdn_pp_vtcm_layout L;
    uint32_t n_heads_group = 1u;
    uint32_t n_groups      = 1u;
    if (!gdn_pp_solve_layout(&L, S_v, chunk_size, max_batch_heads,
                             q_elem_sz, k_elem_sz, v_elem_sz, o_elem_sz,
                             octx->ctx->vtcm_size, octx->n_hvx, &n_heads_group, &n_groups)) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const uint32_t n_workers = (octx->n_hvx >= 2u * n_heads_group && L.separate_aliases)
        ? (2u * n_heads_group)
        : n_heads_group;

    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    void *          aux_buf    = NULL;
    const struct htp_tensor * aux_tensor = replay ? n_rep : ids;
    const int       aux_err    = gdn_prepare_aux_data(octx, aux_tensor, &aux_buf);
    if (aux_err != HTP_STATUS_OK) {
        return aux_err;
    }
    const void *    ids_buf   = replay ? NULL : aux_buf;
    const int32_t * n_rep_buf = replay ? (const int32_t *) aux_buf : NULL;
    const uint32_t  ids_type  = ids ? ids->type : 0;

    const size_t aux_spad_off = (aux_buf && aux_buf == octx->ctx->ddr_spad_base)
        ? hex_round_up(htp_tensor_nbytes(aux_tensor), 128)
        : 0;
    const size_t l_l2_bytes = (size_t) n_workers * 2176u * sizeof(uint16_t);
    uint16_t *   l_l2_spad  = NULL;
    bool         l_l2_heap  = false;
    if (aux_spad_off + l_l2_bytes <= octx->ctx->ddr_spad_size) {
        l_l2_spad = (uint16_t *) ((uint8_t *) octx->ctx->ddr_spad_base + aux_spad_off);
    } else {
        l_l2_spad = (uint16_t *) memalign(128, l_l2_bytes);
        if (!l_l2_spad) {
            if (aux_buf && aux_buf != octx->ctx->ddr_spad_base) {
                free(aux_buf);
            }
            return HTP_STATUS_INTERNAL_ERR;
        }
        l_l2_heap = true;
    }

    uint8_t * vtcm_scales_1 = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, L.off_scales_1);
    hmx_init_column_scales(vtcm_scales_1, Q6_V_vsplat_R(0x3c00));

    gdn_barrier_t barrier;
    gdn_barrier_init(&barrier);

    struct htp_gdn_head_ptrs      heads_a[8];
    struct htp_gdn_head_ptrs      heads_b[8];
    struct htp_gdn_hmx_batch_task hmx_tasks[2];

    struct htp_gdn_persistent_ctx pctx;
    pctx.L                 = &L;
    pctx.vtcm_base         = vtcm_base;
    pctx.ddr_spad          = l_l2_spad;
    pctx.vtcm_g_raw[0][0]  = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0][0]);
    pctx.vtcm_g_raw[0][1]  = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0][1]);
    pctx.vtcm_b_raw[0][0]  = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0][0]);
    pctx.vtcm_b_raw[0][1]  = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0][1]);
    pctx.vtcm_g_raw[1][0]  = VTCM_LAYOUT_PTR_OPTIONAL(float, vtcm_base, L.off_g_raw[1][0], n_groups >= 2u);
    pctx.vtcm_g_raw[1][1]  = VTCM_LAYOUT_PTR_OPTIONAL(float, vtcm_base, L.off_g_raw[1][1], n_groups >= 2u);
    pctx.vtcm_b_raw[1][0]  = VTCM_LAYOUT_PTR_OPTIONAL(float, vtcm_base, L.off_b_raw[1][0], n_groups >= 2u);
    pctx.vtcm_b_raw[1][1]  = VTCM_LAYOUT_PTR_OPTIONAL(float, vtcm_base, L.off_b_raw[1][1], n_groups >= 2u);
    pctx.vtcm_scales_1     = vtcm_scales_1;
    pctx.hmx_q             = octx->ctx->hmx_queue;
    pctx.barrier           = &barrier;
    pctx.heads_a           = heads_a;
    pctx.heads_b           = heads_b;
    pctx.hmx_tasks         = hmx_tasks;
    pctx.octx              = octx;
    pctx.kparams           = kparams;
    pctx.ids_buf           = ids_buf;
    pctx.n_rep_buf         = n_rep_buf;
    pctx.ids_type          = ids_type;
    pctx.n_pend            = n_pend;
    pctx.replay            = replay;
    pctx.keep              = keep;
    pctx.q_is_f16          = q_is_f16;
    pctx.k_is_f16          = k_is_f16;
    pctx.v_is_f16          = v_is_f16;
    pctx.dst_is_f16        = dst_is_f16;
    pctx.row_start         = row_start;
    pctx.nrows             = nrows;
    pctx.n_heads_group     = n_heads_group;
    pctx.n_groups          = n_groups;
    pctx.n_sv_tiles        = S_v >> 5;
    pctx.row_out_bytes     = S_v * (uint32_t) o_elem_sz;
    pctx.replay_cap        = (k_is_f16 || v_is_f16) ? (chunk_size >> 1) : chunk_size;

    work_queue_run(octx->ctx->hvx_queue, gdn_hvx_persistent_worker, &pctx, n_workers);

    if (l_l2_heap) {
        free(l_l2_spad);
    }
    if (aux_buf && aux_buf != octx->ctx->ddr_spad_base) {
        free(aux_buf);
    }
    return HTP_STATUS_OK;
}

int op_gated_delta_net(struct htp_ops_context * octx) {
    const struct htp_tensor * dst       = octx->dst;
    const struct htp_tensor * dst_cache = octx->dsts[1];

    for (int i = 0; i < 3; i++) {
        if (octx->src[i]->type != HTP_TYPE_F32 && octx->src[i]->type != HTP_TYPE_F16) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    for (int i = 3; i < 6; i++) {
        if (octx->src[i]->type != HTP_TYPE_F32) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    const bool replay = gdn_has_replay(octx);
    const struct htp_tensor * ids   = replay ? NULL : octx->src[6];
    const struct htp_tensor * n_rep = replay ? octx->src[9] : NULL;
    if (replay) {
        if (!octx->src[8] || !octx->src[9] ||
            octx->src[6]->type != HTP_TYPE_F32 ||
            octx->src[7]->type != HTP_TYPE_F32 ||
            octx->src[8]->type != HTP_TYPE_F32 ||
            octx->src[9]->type != HTP_TYPE_I32) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        if (octx->src[7] || octx->src[8] || octx->src[9]) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (ids && ids->type != HTP_TYPE_I32 && ids->type != HTP_TYPE_I64) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    if (dst_cache) {
        if (dst_cache->type != HTP_TYPE_F32) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (dst->type != HTP_TYPE_F32 && dst->type != HTP_TYPE_F16) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else if (dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_gdn_kernel_params * kparams = (const struct htp_gdn_kernel_params *) octx->kernel_params;
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t S_v        = kparams->S_v;
    const uint32_t n_tokens   = kparams->n_tokens;
    const uint32_t total_rows = kparams->total_rows;
    uint32_t row_start = 0;
    uint32_t nrows     = total_rows;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows,
            1,
            octx->ctx->mdev.idx,
            octx->ctx->mdev.count,
            &octx->ctx->mdev.count_div
        );
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (kparams->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED) {
        return gated_delta_net_f32_hmx_chunked(octx, kparams, row_start, nrows);
    }

    const uint32_t n_hvx = (nrows < octx->n_hvx) ? nrows : octx->n_hvx;

    struct htp_gdn_context gctx;
    gctx.octx      = octx;
    gctx.kparams   = kparams;
    gctx.row_start = row_start;
    gctx.nrows     = nrows;
    gctx.load_q    = (octx->src[0]->type == HTP_TYPE_F16) ? gdn_load_vec_f16_to_f32 : gdn_load_vec_f32;
    gctx.load_k    = (octx->src[1]->type == HTP_TYPE_F16) ? gdn_load_vec_f16_to_f32 : gdn_load_vec_f32;
    gctx.load_v    = (octx->src[2]->type == HTP_TYPE_F16) ? gdn_load_vec_f16_to_f32 : gdn_load_vec_f32;
    gctx.store_out = (dst->type == HTP_TYPE_F16) ? gdn_store_vec_f16 : gdn_store_vec_f32;
    gctx.step_fn   = kparams->kda ? gdn_step_kda_f32 : gdn_step_scalar_f32;

    htp_gdn_vtcm_layout_build(&gctx.layout, S_v, n_hvx);
    gctx.vtcm_base = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, gctx.layout.off_state);

    if (gctx.layout.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    void * aux_buf = NULL;
    const int aux_err = gdn_prepare_aux_data(octx, replay ? n_rep : ids, &aux_buf);
    if (aux_err != HTP_STATUS_OK) {
        return aux_err;
    }
    gctx.ids_type   = ids ? ids->type : 0;
    gctx.ids_data   = replay ? NULL : aux_buf;
    gctx.n_rep_data = replay ? (const int32_t *) aux_buf : NULL;
    gctx.n_pend     = replay ? (uint32_t) octx->op_params[1] : 0;
    gctx.replay     = replay;
    gctx.keep       = replay && octx->op_params[2] != 0;

    FARF(HIGH, "gated-delta-net-f32: q(%ux%ux%ux%u) k(%ux%ux%ux%u) v(%ux%ux%ux%u) state(%ux%ux%ux%u) -> (%ux%ux%ux%u) : "
         "vtcm-size %zu n_hvx %u\n",
         octx->src[0]->ne[0], octx->src[0]->ne[1], octx->src[0]->ne[2], octx->src[0]->ne[3],
         octx->src[1]->ne[0], octx->src[1]->ne[1], octx->src[1]->ne[2], octx->src[1]->ne[3],
         octx->src[2]->ne[0], octx->src[2]->ne[1], octx->src[2]->ne[2], octx->src[2]->ne[3],
         octx->src[5]->ne[0], octx->src[5]->ne[1], octx->src[5]->ne[2], octx->src[5]->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         gctx.layout.total_bytes, n_hvx);

    bool has_replay_work = gctx.keep;
    if (replay && !has_replay_work) {
        for (uint32_t s = 0; s < kparams->n_seqs; ++s) {
            if (gctx.n_rep_data[s] > 0) {
                has_replay_work = true;
                break;
            }
        }
    }

    if (n_tokens == 1 && !has_replay_work) {
        work_queue_run(octx->ctx->hvx_queue, gated_delta_net_f32_tg_thread, &gctx, n_hvx);
    } else {
        work_queue_run(octx->ctx->hvx_queue, gated_delta_net_f32_pp_thread, &gctx, n_hvx);
    }

    if (aux_buf && aux_buf != octx->ctx->ddr_spad_base) {
        free(aux_buf);
    }

    return HTP_STATUS_OK;
}
