#ifndef HTP_MATMUL_HMX_W8A8_H
#define HTP_MATMUL_HMX_W8A8_H

#include "matmul-internal.h"

int hmx_w8a8_mm_2d(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_2d_params_t * p);

int hmx_w8a8_mm_batched(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_batched_params_t * params);

int hmx_w8a8_mm_nx_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams);

int hmx_w8a8_mm_nx_glu_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams);

int hmx_w8a8_mm_id_2d(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_id_2d_params_t * p);

#endif // HTP_MATMUL_HMX_W8A8_H
