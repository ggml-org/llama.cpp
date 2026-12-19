#pragma once

#include "common-context.cuh"

struct ggml_cuda_mm_fusion_args_host {
    const ggml_tensor * x_bias = nullptr; // F32, or BF16 for a BF16 result in MMVQ and MMVF without ids (e.g. the residual)
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * gate_bias = nullptr;
    const ggml_tensor * x_scale = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    const ggml_tensor * src1_scale = nullptr; // scale_b of the fused MUL_MATs, when dst is not a MUL_MAT (MMQ)
    const ggml_tensor * shared_up = nullptr;
    const ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_dst = nullptr;
};

// The static input scale of NVFP4 activations (W4A4): the scale_b of ggml_mul_mat_ext, if it is one value for all columns
// (the checkpoint's input_scale, amax/(6*448) of a calibration). The activations are quantized with it instead of the amax of each column.
// nullptr: no static scale. With fusion dst can be the GLU output; then the scale is in the fusion args.
static inline const ggml_tensor * ggml_cuda_nvfp4_input_scale(const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    const ggml_tensor * s = (dst->op == GGML_OP_MUL_MAT || dst->op == GGML_OP_MUL_MAT_ID) ? ggml_get_src_scale(dst, 1) : nullptr;
    if (s == nullptr && fusion) {
        s = fusion->src1_scale;
    }
    return s && s->type == GGML_TYPE_F32 && ggml_nelements(s) == 1 ? s : nullptr;
}

struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    void * shared_dst = nullptr; // of the type of dst
    uint32_t shared_stride_col_dst = 0;
    ggml_type x_bias_type = GGML_TYPE_F32;
};

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

bool ggml_cuda_should_use_mmf(enum ggml_type type, int cc, int warp_size, const int64_t * scr0_ne, const size_t * src0_nb, const int src1_ncols, bool mul_mat_id);

static constexpr __host__ bool ggml_cuda_mmq_needs_fallback(const int64_t nrows_x) {
    return nrows_x % 128 != 0;
}

// Weight types with a fused gate/up/GLU path (see ggml_cuda_mmq_get_util_funcs).
static constexpr __host__ __device__ bool ggml_cuda_mmq_fusion_supported(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_XS ||
        type == GGML_TYPE_NVFP4;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts);

// The src1 precision of MMQ: GGML_PREC_Q4 for MXFP4 and NVFP4 on Blackwell unless the precision is GGML_PREC_Q8, else GGML_PREC_Q8.
// GGML_CUDA_MMQ_PREC, if set, replaces prec_requested. prec_requested must pass ggml_cuda_mmq_prec_src1_supported (asserted).
ggml_prec ggml_cuda_mmq_get_prec_src1(ggml_type type, ggml_prec prec_requested, int cc);

// Whether MMQ takes this src1 precision request: UNDEFINED, Q8 or Q4 after the GGML_CUDA_MMQ_PREC override.
bool ggml_cuda_mmq_prec_src1_supported(ggml_prec prec_requested);

// prec_requested: the src1 precision requested by the fused MUL_MATs.
bool ggml_cuda_mmq_fusion_is_efficient(ggml_type type, ggml_prec prec_requested, int64_t nrows_x, int64_t ncols, int64_t nchannels, int device);

// [TAG_CONVERT_SCRATCH] GGML_CUDA_CONVERT_FORMAT_MMQ_Q8_1 + mmq_q8_1_ds_layout or GGML_CUDA_CONVERT_FORMAT_MMQ_NVFP4:
// the MMQ src1 format of a quantized MUL_MAT, -1 if a fused gate/up MMQ can not write it
int32_t ggml_cuda_mmq_convert_format(const ggml_tensor * mm, int cc);

// [TAG_CONVERT_SCRATCH] layout of a converted MMQ src1 with ne10 values per column, ne10 % MATRIX_ROW_PADDING == 0, padded for any tile width
// NVFP4: the per-column scales follow the blocks
struct ggml_cuda_mmq_convert_layout {
    size_t scale  = 0; // offset in bytes
    size_t nbytes = 0;
};
ggml_cuda_mmq_convert_layout ggml_cuda_mmq_convert_get_layout(int32_t format, int64_t ne10, int64_t ncols);
