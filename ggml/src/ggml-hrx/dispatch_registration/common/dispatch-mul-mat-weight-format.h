#pragma once

#include "ggml.h"

#include <cstdint>

namespace ggml::hrx {

enum class CommonMulMatWeightFormat {
    Q1_0,
    PQ2_0,   // PrismML group-128 2-bit (ggml-prism.h)
    PTQ1_0,  // PrismML group-128 ternary
    Q2K,
    Q3K,
    Q4K,
    Q4KRow64,
    Q5K,
    Q6K,
    Q6KRow64,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ2_S,
    IQ3_S,
    IQ4_NL,
    MXFP4,
    NVFP4,
    Q2_0,
    TQ1_0,
    TQ2_0,
    IQ4_XS,
    Q8_0,
    Q8_1,
    F16,
    BF16,
    F32,
};

// GUARD (engine #3809, fork #557): decode matvec kernels are refused for IQ4_NL weights on the owned-group SDK until
// the page fault behind dense.iq4_nl.f32_f32_decode_wave64.1.1024.640 (2026-12-04; the second fault hung strixhalo) is
// proven fixed on hardware in an attended window. A refused matvec takes the next matcher (dense WMMA or the CPU).
// Used by every matcher whose kernel imports that body: the dense decode matchers (dispatch-mul-mat.cpp), the SwiGLU
// decode (dispatch-gated-mul-mat.cpp), the attention Q/K/V decode (dispatch-attention-qkv.cpp) and the routed decode
// (dispatch-mul-mat-id-decode.cpp). Not the k-quant decode family: ops/kquant_decode_f32.loom has its own body.
inline bool common_decode_matvec_format_refused(CommonMulMatWeightFormat format) {
    return format == CommonMulMatWeightFormat::IQ4_NL;
}

inline bool common_mul_mat_format_for_type(ggml_type type, CommonMulMatWeightFormat & format) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            format = CommonMulMatWeightFormat::Q1_0;
            return true;
        case GGML_TYPE_PQ2_0:
            format = CommonMulMatWeightFormat::PQ2_0;
            return true;
        case GGML_TYPE_PTQ1_0:
            format = CommonMulMatWeightFormat::PTQ1_0;
            return true;
        case GGML_TYPE_Q2_K:
            format = CommonMulMatWeightFormat::Q2K;
            return true;
        case GGML_TYPE_Q3_K:
            format = CommonMulMatWeightFormat::Q3K;
            return true;
        case GGML_TYPE_Q4_K:
            format = CommonMulMatWeightFormat::Q4K;
            return true;
        case GGML_TYPE_Q5_K:
            format = CommonMulMatWeightFormat::Q5K;
            return true;
        case GGML_TYPE_Q6_K:
            format = CommonMulMatWeightFormat::Q6K;
            return true;
        case GGML_TYPE_Q4_0:
            format = CommonMulMatWeightFormat::Q4_0;
            return true;
        case GGML_TYPE_Q4_1:
            format = CommonMulMatWeightFormat::Q4_1;
            return true;
        case GGML_TYPE_Q5_0:
            format = CommonMulMatWeightFormat::Q5_0;
            return true;
        case GGML_TYPE_Q5_1:
            format = CommonMulMatWeightFormat::Q5_1;
            return true;
        case GGML_TYPE_IQ3_XXS:
            format = CommonMulMatWeightFormat::IQ3_XXS;
            return true;
        case GGML_TYPE_IQ1_S:
            format = CommonMulMatWeightFormat::IQ1_S;
            return true;
        case GGML_TYPE_IQ1_M:
            format = CommonMulMatWeightFormat::IQ1_M;
            return true;
        case GGML_TYPE_IQ2_XXS:
            format = CommonMulMatWeightFormat::IQ2_XXS;
            return true;
        case GGML_TYPE_IQ2_XS:
            format = CommonMulMatWeightFormat::IQ2_XS;
            return true;
        case GGML_TYPE_IQ2_S:
            format = CommonMulMatWeightFormat::IQ2_S;
            return true;
        case GGML_TYPE_IQ3_S:
            format = CommonMulMatWeightFormat::IQ3_S;
            return true;
        case GGML_TYPE_IQ4_NL:
            format = CommonMulMatWeightFormat::IQ4_NL;
            return true;
        case GGML_TYPE_MXFP4:
            format = CommonMulMatWeightFormat::MXFP4;
            return true;
        case GGML_TYPE_NVFP4:
            format = CommonMulMatWeightFormat::NVFP4;
            return true;
        case GGML_TYPE_Q2_0:
            format = CommonMulMatWeightFormat::Q2_0;
            return true;
        case GGML_TYPE_TQ1_0:
            format = CommonMulMatWeightFormat::TQ1_0;
            return true;
        case GGML_TYPE_TQ2_0:
            format = CommonMulMatWeightFormat::TQ2_0;
            return true;
        case GGML_TYPE_IQ4_XS:
            format = CommonMulMatWeightFormat::IQ4_XS;
            return true;
        case GGML_TYPE_Q8_0:
            format = CommonMulMatWeightFormat::Q8_0;
            return true;
        case GGML_TYPE_Q8_1:
            format = CommonMulMatWeightFormat::Q8_1;
            return true;
        case GGML_TYPE_F16:
            format = CommonMulMatWeightFormat::F16;
            return true;
        case GGML_TYPE_BF16:
            format = CommonMulMatWeightFormat::BF16;
            return true;
        case GGML_TYPE_F32:
            format = CommonMulMatWeightFormat::F32;
            return true;
        default:
            return false;
    }
}

inline int64_t common_mul_mat_format_config_value(CommonMulMatWeightFormat format) {
    switch (format) {
        case CommonMulMatWeightFormat::Q1_0:
            return 10;
        case CommonMulMatWeightFormat::Q2_0:
            return 42;
        case CommonMulMatWeightFormat::PQ2_0:
            return 72;
        case CommonMulMatWeightFormat::PTQ1_0:
            return 73;
        case CommonMulMatWeightFormat::Q2K:
            return 12;
        case CommonMulMatWeightFormat::Q3K:
            return 11;
        case CommonMulMatWeightFormat::Q4K:
            return 4;
        case CommonMulMatWeightFormat::Q4KRow64:
            return 44;
        case CommonMulMatWeightFormat::Q5K:
            return 5;
        case CommonMulMatWeightFormat::Q6K:
            return 6;
        case CommonMulMatWeightFormat::Q6KRow64:
            return 46;
        case CommonMulMatWeightFormat::Q4_0:
            return 40;
        case CommonMulMatWeightFormat::Q4_1:
            return 41;
        case CommonMulMatWeightFormat::Q5_0:
            return 50;
        case CommonMulMatWeightFormat::Q5_1:
            return 51;
        case CommonMulMatWeightFormat::IQ3_XXS:
            return 28;
        case CommonMulMatWeightFormat::IQ1_S:
            return 26;
        case CommonMulMatWeightFormat::IQ1_M:
            return 27;
        case CommonMulMatWeightFormat::IQ2_XXS:
            return 24;
        case CommonMulMatWeightFormat::IQ2_XS:
            return 25;
        case CommonMulMatWeightFormat::IQ2_S:
            return 22;
        case CommonMulMatWeightFormat::IQ3_S:
            return 21;
        case CommonMulMatWeightFormat::IQ4_NL:
            return 20;
        case CommonMulMatWeightFormat::MXFP4:
            return 39;
        case CommonMulMatWeightFormat::NVFP4:
            return 43;  // not its ggml type id (40): HRX's format 40 is Q4_0
        case CommonMulMatWeightFormat::TQ1_0:
            return 34;
        case CommonMulMatWeightFormat::TQ2_0:
            return 35;
        case CommonMulMatWeightFormat::IQ4_XS:
            return 23;
        case CommonMulMatWeightFormat::Q8_0:
            return 80;
        case CommonMulMatWeightFormat::Q8_1:
            return 81;
        case CommonMulMatWeightFormat::F16:
            return 16;
        case CommonMulMatWeightFormat::BF16:
            return 30;
        case CommonMulMatWeightFormat::F32:
            return 32;
    }
    return 0;
}

inline bool common_mul_mat_dense_float_format(CommonMulMatWeightFormat format) {
    return format == CommonMulMatWeightFormat::F16 || format == CommonMulMatWeightFormat::BF16 ||
           format == CommonMulMatWeightFormat::F32;
}

inline bool common_mul_mat_supported_dense_input_size(CommonMulMatWeightFormat format, int64_t input_size) {
    switch (format) {
        case CommonMulMatWeightFormat::Q1_0:
        case CommonMulMatWeightFormat::PQ2_0:
        case CommonMulMatWeightFormat::PTQ1_0:
            return input_size >= 256 && input_size <= 32768 && input_size % 128 == 0;
        case CommonMulMatWeightFormat::Q2_0:
            return input_size >= 256 && input_size <= 32768 && input_size % 64 == 0;
        case CommonMulMatWeightFormat::NVFP4:
            // 64-value blocks (four 16-value scale groups)
            return input_size >= 256 && input_size <= 32768 && input_size % 64 == 0;
        case CommonMulMatWeightFormat::Q4_0:
        case CommonMulMatWeightFormat::Q4_1:
        case CommonMulMatWeightFormat::Q5_0:
        case CommonMulMatWeightFormat::Q5_1:
        case CommonMulMatWeightFormat::IQ4_NL:
        case CommonMulMatWeightFormat::MXFP4:
        case CommonMulMatWeightFormat::Q8_0:
        case CommonMulMatWeightFormat::Q8_1:
            return input_size >= 256 && input_size <= 32768 && input_size % 32 == 0;
        default:
            return input_size >= 256 && input_size <= 32768 && input_size % 256 == 0;
    }
}

// Element-wise weight formats decode value by value and the wmma core rounds the contraction up to whole
// 256-blocks: `padded_input_size = input_size + 255` and `quant_block_count = padded / 256` are what the
// *weight* decode walks, with `valid_k` gating every 4-value packet it contributes, while the activation side is a
// masked `vector.load` (`valid_input`) whose mask is `[input_k to input_size)`. A K tail therefore contributes
// zeros on both sides and can never read past the last weight block. The only alignment these formats need is the
// 4-value packet the reader loads at once, which is why the contraction may be `% 4` rather than `% 32`: a packet
// starts inside the row exactly when `input_size % 4 == 0`. Block formats keep the granularity their block layout
// requires, and the dispatcher still gates them at their own `%256`/`%128`/`%64`/`%32` from
// common_mul_mat_supported_dense_input_size().
inline bool common_mul_mat_supported_plain_dense_input_size(CommonMulMatWeightFormat format, int64_t input_size) {
    if (common_mul_mat_dense_float_format(format)) {
        return input_size >= 4 && input_size <= 32768 && input_size % 4 == 0;
    }
    return common_mul_mat_supported_dense_input_size(format, input_size);
}

inline bool common_mul_mat_alternate_format_for_type(ggml_type type, CommonMulMatWeightFormat & format) {
    switch (type) {
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
            return common_mul_mat_format_for_type(type, format);
        default:
            return false;
    }
}

}  // namespace ggml::hrx
