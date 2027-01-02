#pragma once

#include "ggml-backend.h"

#include <CL/cl.h>

#include <unordered_map>
#include <vector>

struct ggml_backend_opencl_context;

struct ggml_opencl_add_kernels {
    cl_kernel kernel_add;
    cl_kernel kernel_add_row;
    cl_kernel kernel_add_f16;
    cl_kernel kernel_add_row_f16;
};

struct ggml_opencl_add_id_kernels {
    cl_kernel kernel_add_id;
};

struct ggml_opencl_mul_kernels {
    cl_kernel kernel_mul;
    cl_kernel kernel_mul_row;
    cl_kernel kernel_mul_f16;
    cl_kernel kernel_mul_row_f16;
    cl_kernel kernel_mul_mat_scale = nullptr;
};

struct ggml_opencl_div_kernels {
    cl_kernel kernel_div;
    cl_kernel kernel_div_row;
    cl_kernel kernel_div_f16;
    cl_kernel kernel_div_row_f16;
};

struct ggml_opencl_sub_kernels {
    cl_kernel kernel_sub;
    cl_kernel kernel_sub_row;
    cl_kernel kernel_sub_f16;
    cl_kernel kernel_sub_row_f16;
};

struct ggml_opencl_scale_kernels {
    cl_kernel kernel_scale_f32;
    cl_kernel kernel_scale_f32_4;
    cl_kernel kernel_scale_f32_nc;
    cl_kernel kernel_scale_f16;
    cl_kernel kernel_scale_f16_4;
    cl_kernel kernel_scale_f16_nc;
};

struct ggml_opencl_sqr_kernels {
    cl_kernel kernel_sqr_cont_f32;
    cl_kernel kernel_sqr_cont_f32_4;
    cl_kernel kernel_sqr_cont_f16;
    cl_kernel kernel_sqr_cont_f16_4;
};

struct ggml_opencl_sqrt_kernels {
    cl_kernel kernel_sqrt_cont_f32;
    cl_kernel kernel_sqrt_cont_f32_4;
    cl_kernel kernel_sqrt_cont_f16;
    cl_kernel kernel_sqrt_cont_f16_4;
};

struct ggml_opencl_mean_kernels {
    cl_kernel kernel_mean_f32;
    cl_kernel kernel_mean_f32_4;
};

struct ggml_opencl_silu_kernels {
    cl_kernel kernel_silu;
    cl_kernel kernel_silu_4;
    cl_kernel kernel_silu_nc;
    cl_kernel kernel_silu_f16;
    cl_kernel kernel_silu_f16_4;
    cl_kernel kernel_silu_f16_nc;
};

struct ggml_opencl_gelu_kernels {
    cl_kernel kernel_gelu;
    cl_kernel kernel_gelu_4;
    cl_kernel kernel_gelu_erf;
    cl_kernel kernel_gelu_erf_4;
    cl_kernel kernel_gelu_quick;
    cl_kernel kernel_gelu_quick_4;
};

struct ggml_opencl_relu_kernels {
    cl_kernel kernel_relu;
    cl_kernel kernel_leaky_relu;
};

struct ggml_opencl_sigmoid_kernels {
    cl_kernel kernel_sigmoid_f32;
    cl_kernel kernel_sigmoid_f16;
    cl_kernel kernel_sigmoid_f32_nc;
    cl_kernel kernel_sigmoid_f16_nc;
};

struct ggml_opencl_tri_kernels {
    cl_kernel kernel_tri;
};

struct ggml_opencl_fill_kernels {
    cl_kernel kernel_fill;
    cl_kernel kernel_fill_f16;
};

struct ggml_opencl_arange_kernels {
    cl_kernel kernel_arange;
};

struct ggml_opencl_clamp_kernels {
    cl_kernel kernel_clamp;
    cl_kernel kernel_clamp_nc;
};

struct ggml_opencl_glu_kernels {
    cl_kernel kernel_geglu;
    cl_kernel kernel_reglu;
    cl_kernel kernel_swiglu;
    cl_kernel kernel_swiglu_oai;
    cl_kernel kernel_swiglu_clamp;
    cl_kernel kernel_geglu_erf;
    cl_kernel kernel_geglu_quick;
    cl_kernel kernel_geglu_f16;
    cl_kernel kernel_reglu_f16;
    cl_kernel kernel_swiglu_f16;
    cl_kernel kernel_swiglu_oai_f16;
    cl_kernel kernel_swiglu_clamp_f16;
    cl_kernel kernel_geglu_erf_f16;
    cl_kernel kernel_geglu_quick_f16;
};

struct ggml_opencl_norm_kernels {
    cl_kernel kernel_norm;
    cl_kernel kernel_norm_mul_add;
};

struct ggml_opencl_rms_norm_kernels {
    cl_kernel kernel_rms_norm;
    cl_kernel kernel_rms_norm_mul;
    cl_kernel kernel_rms_norm_mul_add;
    cl_kernel kernel_add_rms_norm_mul = nullptr;   // residual add folded into the following rms_norm * w
};

struct ggml_opencl_l2_norm_kernels {
    cl_kernel kernel_l2_norm_f32;
};

struct ggml_opencl_group_norm_kernels {
    cl_kernel kernel_group_norm;
    cl_kernel kernel_group_norm_mul_add;
};

struct ggml_opencl_diag_kernels {
    cl_kernel kernel_diag_f32;
};

struct ggml_opencl_soft_max_kernels {
    cl_kernel kernel_soft_max;
    cl_kernel kernel_soft_max_4;
    cl_kernel kernel_soft_max_f16;
    cl_kernel kernel_soft_max_4_f16;
};

struct ggml_opencl_get_rows_kernels {
    cl_kernel kernel_get_rows_f32;
    cl_kernel kernel_get_rows_i32;
    cl_kernel kernel_get_rows_f16;
    cl_kernel kernel_get_rows_q4_0;
    cl_kernel kernel_get_rows_q8_0, kernel_get_rows_q8_0_soa, kernel_get_rows_q8_0_soa_trans;
};

struct ggml_opencl_set_rows_kernels {
    cl_kernel kernel_set_rows_f32_i64;
    cl_kernel kernel_set_rows_f32_i32;
    cl_kernel kernel_set_rows_f16_i64;
    cl_kernel kernel_set_rows_f16_i32;
    cl_kernel kernel_set_rows_q8_0_i64;
    cl_kernel kernel_set_rows_q8_0_i32;
    cl_kernel kernel_set_rows_q8_0_soa_i64;
    cl_kernel kernel_set_rows_q8_0_soa_i32;
    cl_kernel kernel_set_rows_q4_0_i64;
    cl_kernel kernel_set_rows_q4_0_i32;
    cl_kernel kernel_set_rows_q4_0_soa_i64;
    cl_kernel kernel_set_rows_q4_0_soa_i32;
};

struct ggml_opencl_rope_kernels {
    cl_kernel kernel_rope_norm_f32;
    cl_kernel kernel_rope_norm_f16;
    cl_kernel kernel_rope_neox_f32;
    cl_kernel kernel_rope_neox_f16;
    cl_kernel kernel_rope_multi_f32;
    cl_kernel kernel_rope_multi_f16;
    cl_kernel kernel_rope_vision_f32;
    cl_kernel kernel_rope_vision_f16;
};

struct ggml_opencl_cpy_kernels {
    cl_kernel kernel_cpy_f16_f16;
    cl_kernel kernel_cpy_f16_f32;
    cl_kernel kernel_cpy_f32_f16;
    cl_kernel kernel_cpy_f32_f32;
    cl_kernel kernel_cpy_f32_f32_pack;
    cl_kernel kernel_cpy_i32_i32;
    cl_kernel kernel_cpy_i32_f32;
    cl_kernel kernel_cpy_f32_i32;
    cl_kernel kernel_cpy_f32_f32_flat;
    cl_kernel kernel_cpy_f32_q8_0;
    cl_kernel kernel_cpy_f32_q4_0;
};

struct ggml_opencl_solve_tri_kernels {
    cl_kernel kernel_solve_tri_f32;
};

struct ggml_opencl_im2col_kernels {
    cl_kernel kernel_im2col_f32;
    cl_kernel kernel_im2col_f16;
};

struct ggml_opencl_im2col_3d_kernels {
    cl_kernel kernel_im2col_3d_f32;
    cl_kernel kernel_im2col_3d_f16;
};

struct ggml_opencl_col2im_1d_kernels {
    cl_kernel kernel_f32;
    cl_kernel kernel_f16;
};

struct ggml_opencl_argmax_kernels {
    cl_kernel kernel_argmax_f32_i32;
};

struct ggml_opencl_top_k_kernels {
    cl_kernel kernel_top_k_f32;
    cl_kernel kernel_top_k_merge_f32;
};

struct ggml_opencl_top_k_mask_kernels {
    cl_kernel kernel_top_k_mask[2];
    cl_kernel kernel_top_k_mask_fill[2];
};

struct ggml_opencl_lightning_indexer_kernels {
    cl_kernel kernel_lightning_indexer;
};

struct ggml_opencl_argsort_kernels {
    cl_kernel kernel_argsort_f32_i32;
};

struct ggml_opencl_sum_rows_kernels {
    cl_kernel kernel_sum_rows_f32;
    cl_kernel kernel_sum_rows_f32_4;
};

struct ggml_opencl_dsv4_hc_kernels {
    cl_kernel kernel_dsv4_hc_pre = nullptr;
    cl_kernel kernel_dsv4_hc_post[2] = {};
    size_t local_dsv4_hc_pre = 0;
    size_t local_dsv4_hc_post[2] = {};
};

struct ggml_opencl_cumsum_kernels {
    cl_kernel kernel_cumsum_blk;
    cl_kernel kernel_cumsum_add;
};

struct ggml_opencl_repeat_kernels {
    cl_kernel kernel_repeat_f32;
    cl_kernel kernel_repeat_f16;
    cl_kernel kernel_repeat_i32;
};

struct ggml_opencl_pad_kernels {
    cl_kernel kernel_pad;
    cl_kernel kernel_pad_reflect_1d;
};

struct ggml_opencl_tanh_kernels {
    cl_kernel kernel_tanh_f32;
    cl_kernel kernel_tanh_f32_4;
    cl_kernel kernel_tanh_f32_nc;
    cl_kernel kernel_tanh_f16;
    cl_kernel kernel_tanh_f16_4;
    cl_kernel kernel_tanh_f16_nc;
};

struct ggml_opencl_neg_kernels {
    cl_kernel kernel_neg_f32;
    cl_kernel kernel_neg_f32_4;
    cl_kernel kernel_neg_f32_nc;
    cl_kernel kernel_neg_f16;
    cl_kernel kernel_neg_f16_4;
    cl_kernel kernel_neg_f16_nc;
};

struct ggml_opencl_exp_kernels {
    cl_kernel kernel_exp_f32;
    cl_kernel kernel_exp_f32_4;
    cl_kernel kernel_exp_f32_nc;
    cl_kernel kernel_exp_f16;
    cl_kernel kernel_exp_f16_4;
    cl_kernel kernel_exp_f16_nc;
};

struct ggml_opencl_expm1_kernels {
    cl_kernel kernel_expm1_f32;
    cl_kernel kernel_expm1_f32_4;
    cl_kernel kernel_expm1_f32_nc;
    cl_kernel kernel_expm1_f16;
    cl_kernel kernel_expm1_f16_4;
    cl_kernel kernel_expm1_f16_nc;
};

struct ggml_opencl_abs_kernels {
    cl_kernel kernel_abs_f32;
    cl_kernel kernel_abs_f32_4;
    cl_kernel kernel_abs_f32_nc;
    cl_kernel kernel_abs_f16;
    cl_kernel kernel_abs_f16_4;
    cl_kernel kernel_abs_f16_nc;
};

struct ggml_opencl_xielu_kernels {
    cl_kernel kernel_xielu_f32;
    cl_kernel kernel_xielu_f16;
};

struct ggml_opencl_unary_ext_kernels {
    cl_kernel kernel_sgn_f32;
    cl_kernel kernel_sgn_f32_4;
    cl_kernel kernel_sgn_f32_nc;
    cl_kernel kernel_sgn_f16;
    cl_kernel kernel_sgn_f16_4;
    cl_kernel kernel_sgn_f16_nc;
    cl_kernel kernel_step_f32;
    cl_kernel kernel_step_f32_4;
    cl_kernel kernel_step_f32_nc;
    cl_kernel kernel_step_f16;
    cl_kernel kernel_step_f16_4;
    cl_kernel kernel_step_f16_nc;
    cl_kernel kernel_elu_f32;
    cl_kernel kernel_elu_f32_4;
    cl_kernel kernel_elu_f32_nc;
    cl_kernel kernel_elu_f16;
    cl_kernel kernel_elu_f16_4;
    cl_kernel kernel_elu_f16_nc;
    cl_kernel kernel_hardswish_f32;
    cl_kernel kernel_hardswish_f32_4;
    cl_kernel kernel_hardswish_f32_nc;
    cl_kernel kernel_hardswish_f16;
    cl_kernel kernel_hardswish_f16_4;
    cl_kernel kernel_hardswish_f16_nc;
    cl_kernel kernel_hardsigmoid_f32;
    cl_kernel kernel_hardsigmoid_f32_4;
    cl_kernel kernel_hardsigmoid_f32_nc;
    cl_kernel kernel_hardsigmoid_f16;
    cl_kernel kernel_hardsigmoid_f16_4;
    cl_kernel kernel_hardsigmoid_f16_nc;
    cl_kernel kernel_floor_f32;
    cl_kernel kernel_floor_f32_4;
    cl_kernel kernel_floor_f32_nc;
    cl_kernel kernel_floor_f16;
    cl_kernel kernel_floor_f16_4;
    cl_kernel kernel_floor_f16_nc;
    cl_kernel kernel_ceil_f32;
    cl_kernel kernel_ceil_f32_4;
    cl_kernel kernel_ceil_f32_nc;
    cl_kernel kernel_ceil_f16;
    cl_kernel kernel_ceil_f16_4;
    cl_kernel kernel_ceil_f16_nc;
    cl_kernel kernel_round_f32;
    cl_kernel kernel_round_f32_4;
    cl_kernel kernel_round_f32_nc;
    cl_kernel kernel_round_f16;
    cl_kernel kernel_round_f16_4;
    cl_kernel kernel_round_f16_nc;
    cl_kernel kernel_trunc_f32;
    cl_kernel kernel_trunc_f32_4;
    cl_kernel kernel_trunc_f32_nc;
    cl_kernel kernel_trunc_f16;
    cl_kernel kernel_trunc_f16_4;
    cl_kernel kernel_trunc_f16_nc;
    cl_kernel kernel_log_f32;
    cl_kernel kernel_log_f32_4;
    cl_kernel kernel_log_f32_nc;
    cl_kernel kernel_log_f16;
    cl_kernel kernel_log_f16_4;
    cl_kernel kernel_log_f16_nc;
};

struct ggml_opencl_softplus_kernels {
    cl_kernel kernel_softplus_f32;
    cl_kernel kernel_softplus_f32_4;
    cl_kernel kernel_softplus_f32_nc;
    cl_kernel kernel_softplus_f16;
    cl_kernel kernel_softplus_f16_4;
    cl_kernel kernel_softplus_f16_nc;
};

struct ggml_opencl_upscale_kernels {
    cl_kernel kernel_upscale;
    cl_kernel kernel_upscale_bilinear;
};

struct ggml_opencl_concat_kernels {
    cl_kernel kernel_concat_b1;
    cl_kernel kernel_concat_b2;
    cl_kernel kernel_concat_b4;
    cl_kernel kernel_concat_b8;
    cl_kernel kernel_concat_b4_pack;
    cl_kernel kernel_concat_b4_t = nullptr;
};

struct ggml_opencl_conv_2d_kernels {
    cl_kernel kernel_conv_2d_f16;
    cl_kernel kernel_conv_2d_f32;
    cl_kernel kernel_conv_2d_f16_f32;
};

struct ggml_opencl_conv_2d_dw_kernels {
    cl_kernel kernel_conv2d_dw_f32_f32;
    cl_kernel kernel_conv2d_dwf16_f32;
};

struct ggml_opencl_conv_3d_kernels {
    cl_kernel kernel_conv_3d_f32;
    cl_kernel kernel_conv_3d_f16_f32;
};

struct ggml_opencl_ssm_conv_kernels {
    cl_kernel kernel_ssm_conv_f32_f32;
    cl_kernel kernel_ssm_conv_f32_f32_4;
    cl_kernel kernel_ssm_conv_f32_f32_lt;
};

struct ggml_opencl_gated_delta_net_kernels {
    cl_kernel kernel_gated_delta_net_f32[4][2][2][2];
    // GDN_FUSED_IO=1 variants, built on first use from the same options
    cl_kernel kernel_gated_delta_net_f32_fused[4][2][2][2];
    // Chunkwise (WY) gated_delta_net prefill, S_V=128 scalar gate only; see
    // kernels/gated_delta_net_chunk.cl. Default on for X2-class Adreno; GGML_OPENCL_GDN_CHUNK=0/1
    // forces it off/on.
    cl_kernel kernel_gdn_chunk_prep;
    cl_kernel kernel_gdn_chunk_scan;
};

struct ggml_opencl_ssm_scan_kernels {
    cl_kernel kernel_ssm_scan_f32;
    cl_kernel kernel_ssm_scan_f32_mamba2_d128;
    cl_kernel kernel_ssm_scan_f32_mamba2_d128_r4;  // 4 dim rows per WG
    cl_kernel kernel_ssm_scan_f32_mamba2_d256;
};

struct ggml_opencl_timestep_embedding_kernels {
    cl_kernel kernel_timestep_embedding;
};

struct ggml_opencl_repack_kernels {
    cl_kernel kernel_convert_block_q1_0;
    cl_kernel kernel_restore_block_q1_0;
    cl_kernel kernel_convert_block_q4_0;
    cl_kernel kernel_restore_block_q4_0;
    cl_kernel kernel_convert_block_q4_0_trans4_ns;
    cl_kernel kernel_restore_block_q4_0_trans4_ns;
    cl_kernel kernel_convert_block_q4_1;
    cl_kernel kernel_restore_block_q4_1;
    cl_kernel kernel_convert_block_q4_1_trans4_ns;
    cl_kernel kernel_restore_block_q4_1_trans4_ns;
    cl_kernel kernel_convert_block_q5_0;
    cl_kernel kernel_restore_block_q5_0;
    cl_kernel kernel_convert_block_q5_0_trans4_ns;
    cl_kernel kernel_restore_block_q5_0_trans4_ns;
    cl_kernel kernel_convert_block_q5_1;
    cl_kernel kernel_restore_block_q5_1;
    cl_kernel kernel_convert_block_q5_1_trans4_ns;
    cl_kernel kernel_restore_block_q5_1_trans4_ns;
    cl_kernel kernel_convert_block_q4_k_trans4_ns;
    cl_kernel kernel_restore_block_q4_k_trans4_ns;
    cl_kernel kernel_convert_block_q5_k_trans4_ns;
    cl_kernel kernel_restore_block_q5_k_trans4_ns;
    cl_kernel kernel_convert_block_q6_k_trans4_ns;
    cl_kernel kernel_restore_block_q6_k_trans4_ns;
    cl_kernel kernel_convert_block_mxfp4;
    cl_kernel kernel_convert_block_mxfp4_trans;
    cl_kernel kernel_restore_block_mxfp4;
    cl_kernel kernel_restore_block_mxfp4_trans;
    cl_kernel kernel_convert_block_mxfp4_trans4_ns;
    cl_kernel kernel_restore_block_mxfp4_trans4_ns;
    cl_kernel kernel_convert_block_q8_0;
    cl_kernel kernel_restore_block_q8_0;
    cl_kernel kernel_restore_block_q8_0_trans;
    cl_kernel kernel_dequant_q8_0_f16_view_aos;
    cl_kernel kernel_dequant_q8_0_f32_view_aos;
    cl_kernel kernel_dequant_q4_0_f16_view_aos;
    cl_kernel kernel_dequant_q4_0_f32_view_aos;
    cl_kernel kernel_convert_block_q6_K_noshuffle;
    cl_kernel kernel_restore_block_q6_K_noshuffle;
    cl_kernel kernel_convert_bf16_to_f16;
    cl_kernel kernel_convert_f16_to_bf16;
    cl_kernel kernel_convert_block_q4_0_noshuffle;
    cl_kernel kernel_restore_block_q4_0_noshuffle;
    cl_kernel kernel_convert_block_q4_1_noshuffle;
    cl_kernel kernel_restore_block_q4_1_noshuffle;
    cl_kernel kernel_convert_block_q5_0_noshuffle;
    cl_kernel kernel_restore_block_q5_0_noshuffle;
    cl_kernel kernel_convert_block_q5_1_noshuffle;
    cl_kernel kernel_restore_block_q5_1_noshuffle;
    cl_kernel kernel_convert_block_q4_K_noshuffle;
    cl_kernel kernel_restore_block_q4_K_noshuffle;
    cl_kernel kernel_convert_block_q4_K;
    cl_kernel kernel_restore_block_q4_K;
    cl_kernel kernel_convert_block_q5_K;
    cl_kernel kernel_restore_block_q5_K;
    cl_kernel kernel_convert_block_q5_K_noshuffle;
    cl_kernel kernel_restore_block_q5_K_noshuffle;
    cl_kernel kernel_convert_block_q2_k_noshuffle;
    cl_kernel kernel_restore_block_q2_k_noshuffle;
    cl_kernel kernel_convert_block_q2_K;
    cl_kernel kernel_restore_block_q2_K;
    cl_kernel kernel_convert_block_q3_K;
    cl_kernel kernel_restore_block_q3_K;
    cl_kernel kernel_convert_block_q3_k_noshuffle;
    cl_kernel kernel_restore_block_q3_k_noshuffle;
    cl_kernel kernel_convert_block_iq2_xxs;
    cl_kernel kernel_restore_block_iq2_xxs;
    cl_kernel kernel_convert_block_iq2_xs;
    cl_kernel kernel_restore_block_iq2_xs;
    cl_kernel kernel_convert_block_iq2_s;
    cl_kernel kernel_restore_block_iq2_s;
    cl_kernel kernel_convert_block_q2_0;
    cl_kernel kernel_restore_block_q2_0;
    cl_kernel kernel_convert_block_iq1_m;
    cl_kernel kernel_restore_block_iq1_m;
    cl_kernel kernel_convert_block_iq1_s;
    cl_kernel kernel_restore_block_iq1_s;
    cl_kernel kernel_convert_block_iq3_xxs;
    cl_kernel kernel_restore_block_iq3_xxs;
    cl_kernel kernel_convert_block_iq3_s;
    cl_kernel kernel_restore_block_iq3_s;
    cl_kernel kernel_convert_block_iq4_xs;
    cl_kernel kernel_restore_block_iq4_xs;
    cl_kernel kernel_convert_block_iq4_xs_noshuffle;
    cl_kernel kernel_restore_block_iq4_xs_noshuffle;
    cl_kernel kernel_convert_block_q6_K;
    cl_kernel kernel_restore_block_q6_K;
    cl_kernel kernel_convert_block_iq4_nl;
    cl_kernel kernel_restore_block_iq4_nl;
    cl_kernel kernel_convert_block_iq4_nl_noshuffle;
    cl_kernel kernel_restore_block_iq4_nl_noshuffle;
    cl_kernel kernel_moe_expand_scale_q8_0;
    cl_kernel kernel_moe_expand_scale_q5_0;
    cl_kernel kernel_moe_expand_scale_q5_K;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    cl_kernel kernel_convert_block_q4_k_tiled_ns;
    cl_kernel kernel_convert_block_q6_k_tiled_ns;
#endif
};

struct ggml_cl_a7_dp4a_gemm {
    cl_kernel gemm       = nullptr;
    cl_mem    cm         = nullptr;
    int       tile_words = 0;
    bool      tn_first   = false;
    int       k_align    = 256;
    int       order      = 0;
    int       bias       = 0;
};

struct ggml_opencl_mul_mat_kernels {
    cl_kernel kernel_mul_mat_f32_f32;
    cl_kernel kernel_mul_mv_f32_f32_r2 = nullptr;
    cl_kernel kernel_fwht[2];
    size_t fwht_workgroup_size[2];
    cl_kernel kernel_mul_mat_f16_f16;
    cl_kernel kernel_mul_mat_f16_f32_1row;
    cl_kernel kernel_mul_mat_f16_f32_mrow;
    cl_kernel kernel_mul_mat_f16_f32_mrow_r2;
    cl_kernel kernel_mul_mat_f16_f32_mrow_r4;
    cl_kernel kernel_mul_mat_f16_f32_mrow_h8;
    cl_kernel kernel_mul_mat_f16_f32_mrow_h8r2;
    cl_kernel kernel_mul_mat_f16_f32;
    cl_kernel kernel_mul_mat_f16_f32_l4;
    cl_kernel kernel_mul_mv_f16_f32_pl[2][3] = {};
    cl_kernel kernel_mul_mat_f16_f32_l4_dr;
    cl_kernel kernel_mul_mat_f16_f32_l4_dr_ls;
    cl_kernel kernel_mul_mat_f16_f32_l4_dr_lq;
    cl_kernel kernel_mul_mat_f16_f32_l4_x8;
    cl_kernel kernel_mul_mat_f16_f32_l4_x8_pair;
    cl_kernel kernel_mul_mat_f16_f32_l4_x8_gqa4;
    cl_kernel kernel_mul_mat_f16_f32_l4_x8_gqa4_img;
    cl_kernel kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img;
    cl_kernel kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img;
    cl_kernel kernel_mul_mat_f16_f32_l4_y8;
    cl_kernel kernel_mul_mat_f16_f32_l4_y8_gqa;
    cl_kernel kernel_mul_mat_f16_f32_l4_y8_gqa_img;
    cl_kernel kernel_mul_mat_f16_f32_tiled;
    cl_kernel kernel_adreno_xmem_pack_src_f32;
    cl_kernel kernel_adreno_xmem_prepack_weight_f16;
    cl_kernel kernel_gemm_xmem_f16_f32_os8;
    cl_kernel kernel_adreno_xmem_store_dst_f32;
    cl_kernel kernel_mul_mm_f16_f32_kqv;
    cl_kernel kernel_mul_mm_f16_f32_kq;
    cl_kernel kernel_mul_mat_q4_0_f32;
    cl_kernel kernel_mul_mat_q4_0_f32_v;
    cl_kernel kernel_mul_mat_q4_0_f32_8x_flat;
    cl_kernel kernel_mul_mv_q1_0_f32;
    cl_kernel kernel_mul_mv_q1_0_f32_flat;
    cl_kernel kernel_mul_mv_q2_K_f32;
    cl_kernel kernel_mul_mv_q2_K_f32_flat;
    cl_kernel kernel_mul_mv_q3_K_f32;
    cl_kernel kernel_mul_mv_q3_K_f32_flat;
    cl_kernel kernel_mul_mv_q2_0_f32;
    cl_kernel kernel_mul_mv_q2_0_f32_flat;
    cl_kernel kernel_mul_mv_iq2_s_f32;
    cl_kernel kernel_mul_mv_iq2_s_f32_flat;
    cl_kernel kernel_mul_mv_iq2_xs_f32;
    cl_kernel kernel_mul_mv_iq2_xs_f32_flat;
    cl_kernel kernel_mul_mv_iq2_xxs_f32;
    cl_kernel kernel_mul_mv_iq2_xxs_f32_flat;
    cl_kernel kernel_mul_mv_iq1_m_f32;
    cl_kernel kernel_mul_mv_iq1_m_f32_flat;
    cl_kernel kernel_mul_mv_iq1_s_f32;
    cl_kernel kernel_mul_mv_iq1_s_f32_flat;
    cl_kernel kernel_mul_mv_iq3_s_f32;
    cl_kernel kernel_mul_mv_iq3_s_f32_flat;
    cl_kernel kernel_mul_mv_iq3_xxs_f32;
    cl_kernel kernel_mul_mv_iq3_xxs_f32_flat;
    cl_kernel kernel_mul_mv_iq4_xs_f32;
    cl_kernel kernel_mul_mv_iq4_xs_f32_flat;
    cl_kernel kernel_mul_mat_q4_0_f32_1d_8x_flat  = nullptr;
    cl_kernel kernel_mul_mat_q4_0_f32_1d_16x_flat = nullptr;
    cl_kernel kernel_mul_mv_q4_1_f32;
    cl_kernel kernel_mul_mv_q4_1_f32_flat;
    cl_kernel kernel_mul_mv_q5_0_f32;
    cl_kernel kernel_mul_mv_q5_0_f32_flat;
    cl_kernel kernel_mul_mv_q5_1_f32;
    cl_kernel kernel_mul_mv_q5_1_f32_flat;
    cl_kernel kernel_mul_mv_q4_K_f32;
    cl_kernel kernel_mul_mv_q4_K_f32_flat;
    cl_kernel kernel_mul_mv_q4_K_f32_flat_ndst4 = nullptr; // few-row variant (Adreno): N_DST=4
    cl_kernel kernel_mul_mv_q5_K_f32;
    cl_kernel kernel_mul_mv_q5_K_f32_flat;
    cl_kernel kernel_mul_mv_q6_K_f32;
    cl_kernel kernel_mul_mv_q6_K_f32_flat;
    cl_kernel kernel_mul_mv_mxfp4_f32;
    cl_kernel kernel_mul_mv_mxfp4_f32_flat;
    cl_kernel kernel_mul_mv_q8_0_f32;
    cl_kernel kernel_mul_mv_q8_0_f32_flat;
    cl_kernel kernel_mul_mv_iq4_nl_f32;
    cl_kernel kernel_mul_mv_iq4_nl_f32_flat;
    cl_kernel kernel_mul_mm_f32_f32_l4_lm;
    cl_kernel kernel_gemv_f32_f32_mc;
    cl_kernel kernel_gemv_f32_f32_mcr = nullptr;
    cl_kernel kernel_mul_mm_f16_f32_l4_lm;
    cl_kernel kernel_mul_mm_f16_f32_l4_lm_n8;
    cl_kernel kernel_mul_mm_f16_f32_skinny_direct_img[11] = {}; // by N, 2..10
    cl_kernel kernel_mul_mm_f16_f32_l4_lm_splitk_reduce = nullptr;
    cl_kernel kernel_mul_mm_f16_f32_skinny = nullptr;
    // skinny tile: rows per cluster, columns per lane, lanes per cluster (K step 8*kl), clusters per group
    int mm_skinny_tr = 2;
    int mm_skinny_tc = 16;
    int mm_skinny_kl = 4;
    int mm_skinny_cr = 16;
    int mm_skinny_bn_max = 64;
    cl_kernel kernel_mul_mm_q1_0_f32_l4_lm;
    cl_kernel kernel_mul_mm_q2_k_f32_l4_lm;
    cl_kernel kernel_mul_mm_q3_k_f32_l4_lm;
    cl_kernel kernel_mul_mm_q2_0_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq2_s_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq2_xs_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq2_xxs_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq1_m_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq1_s_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq3_s_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq3_xxs_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq4_xs_f32_l4_lm;
    cl_kernel kernel_mul_mm_q4_0_f32_l4_lm;
    cl_kernel kernel_mul_mm_q4_1_f32_l4_lm;
    cl_kernel kernel_mul_mm_q5_0_f32_l4_lm;
    cl_kernel kernel_mul_mm_q5_1_f32_l4_lm;
    cl_kernel kernel_mul_mm_q8_0_f32_l4_lm;
    cl_kernel kernel_mul_mm_q4_k_f32_l4_lm;
    cl_kernel kernel_mul_mm_q5_k_f32_l4_lm;
    cl_kernel kernel_mul_mm_q6_k_f32_l4_lm;
    cl_kernel kernel_mul_mm_iq4_nl_f32_l4_lm;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    cl_kernel kernel_transpose_32;
    cl_kernel kernel_transpose_32_16;
    cl_kernel kernel_transpose_16;
    cl_kernel kernel_transpose_8_buf;
    cl_kernel kernel_transpose_16_buf;
    cl_kernel kernel_transpose_32_buf;
    cl_kernel kernel_transpose_16_4x1;
    cl_kernel kernel_gemm_noshuffle_q4_0_f32;
    cl_kernel kernel_gemv_noshuffle_q4_0_f32;
    cl_kernel kernel_gemv_noshuffle_q4_0_f32_mc3;
    cl_kernel kernel_gemv_noshuffle_q4_0_f32_splitk = nullptr;
    cl_kernel kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin;
    cl_kernel kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin;
    cl_kernel kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin;
    cl_kernel kernel_gemv_noshuffle_q4_0_f32_32b_trans;
    cl_kernel kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk = nullptr; // split-K across WGs (small-M decode)
    cl_kernel kernel_gemv_noshuffle_q4_0_f32_4096_1_11008;
    cl_kernel kernel_gemv_noshuffle_q4_0_f32_4096_1_4096;
    cl_kernel kernel_gemv_noshuffle_q4_0_f32_11008_1_4096;
    cl_kernel kernel_gemv_noshuffle_q4_0_f32_32000_1_4096;
    cl_kernel kernel_gemv_noshuffle_q4_1_f32;
    cl_kernel kernel_gemv_noshuffle_q4_1_f32_mc3;
    cl_kernel kernel_gemm_noshuffle_q4_1_f32;
    cl_kernel kernel_gemm_noshuffle_q8_0_f32;
    cl_kernel kernel_gemm_noshuffle_q8_0_f32_bin;
    cl_kernel kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin = nullptr;
    cl_kernel kernel_gemm_noshuffle_q8_0_q8_1_dp4a;
    cl_kernel kernel_gemm_noshuffle_q8_0_q8_1_dp4a_act_vload4;
    cl_kernel kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg;
    cl_kernel kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin;
    cl_kernel kernel_gemv_noshuffle_q8_0_f32;
    cl_kernel kernel_gemv_noshuffle_q8_0_f32_splitk;
    cl_kernel kernel_gemv_noshuffle_q8_0_f32_mc;
    cl_kernel kernel_gemm_noshuffle_q1_0_f32;
    cl_kernel kernel_gemv_noshuffle_q1_0_f32;
    cl_kernel kernel_gemv_noshuffle_q1_0_f32_nsg1;
    cl_kernel kernel_gemv_noshuffle_q2_k_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_q2_k_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_q2_k_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_q2_k_q8_1_dp4a_narrow = nullptr;
    int q2_k_mv_rows = 4;
    int q2_k_mv_nsg = 4;
    cl_kernel kernel_gemv_noshuffle_q3_k_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_q3_k_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_q3_k_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_q3_k_q8_1_dp4a_narrow = nullptr;
    int q3_k_mv_rows = 2;
    int q3_k_mv_nsg = 8;
    cl_kernel kernel_gemv_noshuffle_q2_0_f32 = nullptr;
    cl_kernel kernel_gemv_noshuffle_q2_0_f32_wide = nullptr;
    size_t q2_0_mv_workgroup_size = 512;
    size_t q2_0_mv_workgroup_size_wide = 512;
    cl_kernel kernel_gemm_noshuffle_q2_0_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_q2_0_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_q2_0_q8_1_dp4a_narrow = nullptr;
    int q2_0_mv_nsg = 32;
    cl_kernel kernel_gemv_noshuffle_iq2_s_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_s_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_s_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_s_q8_1_dp4a_narrow = nullptr;
    int iq2_s_mv_nsg = 8;
    cl_kernel kernel_gemv_noshuffle_iq2_xs_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_xs_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a_narrow = nullptr;
    int iq2_xs_mv_nsg = 4;
    cl_kernel kernel_gemv_noshuffle_iq2_xxs_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_xxs_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a_narrow = nullptr;
    int iq2_xxs_mv_nsg = 4;
    cl_kernel kernel_gemv_noshuffle_iq1_m_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq1_m_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq1_m_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq1_m_q8_1_dp4a_narrow = nullptr;
    int iq1_m_mv_nsg = 4;
    cl_kernel kernel_gemv_noshuffle_iq1_s_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq1_s_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq1_s_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq1_s_q8_1_dp4a_narrow = nullptr;
    int iq1_s_mv_nsg = 4;
    cl_kernel kernel_gemv_noshuffle_iq3_xxs_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq3_xxs_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a_narrow = nullptr;
    int iq3_xxs_mv_nsg = 4;
    cl_kernel kernel_gemv_noshuffle_iq3_s_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq3_s_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq3_s_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq3_s_q8_1_dp4a_narrow = nullptr;
    int iq3_s_mv_nsg = 4;
    cl_kernel kernel_gemv_noshuffle_iq4_xs_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq4_xs_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a_narrow = nullptr;
    int iq4_xs_mv_nsg = 8;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_o4;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_tiled;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_tiled2 = nullptr;  // same layout, per-sub-block arithmetic
    cl_kernel kernel_gemm_noshuffle_q4_K_f32_tiled_dp4a = nullptr;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_splitk;
    cl_kernel kernel_gemv_splitk_reduce_f32;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_glu;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_bin     = nullptr;  // two-row GEMV over the bin plane
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_glu_bin = nullptr;
    cl_kernel kernel_gemv_q4_k_bin_r4 = nullptr;
    cl_kernel kernel_gemv_q4_k_bin_r4_glu = nullptr;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_mc3;
    cl_kernel kernel_gemm_noshuffle_q4_k_f32;
    cl_kernel kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin;
    cl_kernel kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin;
    cl_kernel kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_32b_trans;
    cl_kernel kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk = nullptr;  // K split over workgroups
    cl_kernel kernel_gemm_noshuffle_q4_k_q8_1_dp4a;
    cl_kernel kernel_gemm_noshuffle_q4_k_q8_1_dp4a_act_vload4;
    cl_kernel kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg;
    cl_kernel kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow;
    cl_kernel kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg;
    cl_kernel kernel_gemm_noshuffle_q5_k_q8_1_dp4a;
    cl_kernel kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4;
    cl_kernel kernel_gemm_noshuffle_q6_k_q8_1_dp4a;
    cl_kernel kernel_gemm_noshuffle_q6_k_q8_1_dp4a_act_vload4;
    cl_kernel kernel_quant_a_q8_1;
    cl_kernel kernel_quant_b_q8_1_dp4a_a7 = nullptr;
    ggml_cl_a7_dp4a_gemm a7_dp4a_q4_0;
    ggml_cl_a7_dp4a_gemm a7_dp4a_q4_K;
    ggml_cl_a7_dp4a_gemm a7_dp4a_q6_K;
    ggml_cl_a7_dp4a_gemm a7_dp4a_q5_K;
    ggml_cl_a7_dp4a_gemm a7_dp4a_q8_0;

    cl_kernel kernel_gemm_noshuffle_q4_k_f32_r1;
    cl_kernel kernel_gemm_noshuffle_q4_k_f32_kimg;
    cl_kernel kernel_gemm_noshuffle_q4_k_f32_cok;
    cl_kernel kernel_gemv_noshuffle_q6_K_f32;
    cl_kernel kernel_gemv_noshuffle_q6_K_f32_o4;
    cl_kernel kernel_gemv_noshuffle_q6_K_f32_o4_global;
    cl_kernel kernel_gemv_noshuffle_q6_K_f32_tiled;
    cl_kernel kernel_gemv_noshuffle_q6_K_f32_tiled_h = nullptr;
    cl_kernel kernel_gemv_noshuffle_q6_K_f32_tiled_mc3;  // tiled multi-column (N 2..4) verify lm_head
    cl_kernel kernel_gemv_noshuffle_q6_K_f32_tiled_mc8;  // tiled multi-column (N 5..8) verify lm_head
    cl_kernel kernel_gemm_noshuffle_q6_K_f32_tiled;
    cl_kernel kernel_gemm_noshuffle_q6_K_f32_tiled_nt2 = nullptr; // same source, -DNTILES=2
    cl_kernel kernel_gemm_noshuffle_q6_K_f32_tiled_nt1 = nullptr; // same source, -DNTILES=1
    int q6k_tiled_gemm_ntiles = 4;
    cl_kernel kernel_gemv_noshuffle_q6_K_f32_mc3;
    cl_kernel kernel_gemm_noshuffle_q6_K_f32;
    size_t q6k_noshuffle_gemm_max_wg = 0;
    cl_kernel kernel_gemm_noshuffle_q6_K_f32_cok;
    cl_kernel kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin;
    cl_kernel kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin;
    cl_kernel kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin;
    cl_kernel kernel_gemv_noshuffle_q6_k_f32_32b_trans;
    cl_kernel kernel_gemv_noshuffle_q5_k_f32;
    cl_kernel kernel_gemv_noshuffle_q5_k_f32_mc3;
    cl_kernel kernel_gemm_noshuffle_q5_k_f32;
    cl_kernel kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin;
    cl_kernel kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin;
    cl_kernel kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin;
    cl_kernel kernel_gemv_noshuffle_q5_k_f32_32b_trans;
    cl_kernel kernel_gemv_noshuffle_q5_0_f32;
    cl_kernel kernel_gemv_noshuffle_q5_0_f32_splitk;
    cl_kernel kernel_gemm_noshuffle_q5_0_f32;
    cl_kernel kernel_gemm_noshuffle_q5_0_q8_1_dp4a;
    cl_kernel kernel_gemm_noshuffle_q5_0_q8_1_dp4a_wimg;
    cl_kernel kernel_gemv_noshuffle_q5_1_f32;
    cl_kernel kernel_gemm_noshuffle_q5_1_f32;
    cl_kernel kernel_gemv_noshuffle_iq4_nl_f32;
    cl_kernel kernel_gemm_noshuffle_iq4_nl_f32;
    cl_kernel kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a;
    cl_kernel kernel_gemm_noshuffle_q4_0_q8_1_dp4a;
    cl_kernel kernel_gemm_noshuffle_q4_0_q8_1_dp4a_act_vload4;
    cl_kernel kernel_pack_b_f16_coopmat;
    cl_kernel kernel_gemm_noshuffle_q4_0_f32_coopmat;
    cl_kernel kernel_gemm_noshuffle_q4_1_f32_coopmat;
    cl_kernel kernel_gemm_noshuffle_q5_0_f32_coopmat;
    cl_kernel kernel_gemm_noshuffle_q8_0_f32_coopmat;
    cl_kernel kernel_q8_0_flat_to_ns_pad = nullptr;
    cl_kernel kernel_q8_0_flat_to_ns_pad_d = nullptr;
    cl_kernel kernel_copy_rows_unpad_f32 = nullptr;
    cl_kernel kernel_gemm_noshuffle_q4_k_f32_coopmat;
    cl_kernel kernel_gemm_noshuffle_q4_k_f32_coopmat_q16;
    cl_kernel kernel_pack_b_f16_attn_coopmat;
    cl_kernel kernel_mul_mm_f16_f32_attn_coopmat;
    cl_kernel kernel_gemm_noshuffle_q5_k_f32_coopmat;
    cl_kernel kernel_gemm_noshuffle_q6_k_f32_coopmat;
    cl_kernel kernel_gemm_coopk_q4_0_q8_1_dp4a_c4;
    cl_kernel kernel_gemm_coopk_q4_0_q8_1_dp4a_c2;
    int       nsg_coopk_dp4a_q4_0  = 8;
    int       rows_coopk_dp4a_q4_0 = 4;
    cl_kernel kernel_gemm_coopk_q4_0_q8_1_dp4a_bin_c8 = nullptr;
    cl_kernel kernel_quant_a_q8_1_eo = nullptr;
    int       nsg_coopk_dp4a_q4_0_bin_c8  = 6;
    int       rows_coopk_dp4a_q4_0_bin_c8 = 4;
    cl_kernel kernel_gemm_coopk_q4_k_q8_1_dp4a_c4;
    cl_kernel kernel_gemm_coopk_q4_k_q8_1_dp4a_c2;
    int       nsg_coopk_dp4a_q4_k  = 8;
    int       rows_coopk_dp4a_q4_k = 4;
    cl_kernel kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c4;
    cl_kernel kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c2;
    int       nsg_coopk_dp4a_q4_k_bin_c4 = 8;
    int       nsg_coopk_dp4a_q4_k_bin_c2 = 8;
    cl_kernel kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c8 = nullptr;
    cl_kernel kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8 = nullptr;
    cl_kernel kernel_quant_a_q8_1_k4 = nullptr;
    int       nsg_coopk_dp4a_q4_k_bin_c8 = 4;
    cl_kernel kernel_gemm_coopk_q6_k_q8_1_dp4a_c4;
    cl_kernel kernel_gemm_coopk_q6_k_q8_1_dp4a_c2;
    int       nsg_coopk_dp4a_q6_k  = 8;
    int       rows_coopk_dp4a_q6_k = 4;
    cl_kernel kernel_gemm_coopk_q6_k_q8_1_dp4a_bin_c8 = nullptr;
    cl_kernel kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8 = nullptr;
    cl_kernel kernel_quant_a_q8_1_k4h = nullptr;
    int       nsg_coopk_dp4a_q6_k_bin_c8 = 4;
#endif
};

struct ggml_opencl_mul_mat_id_kernels {
    cl_kernel kernel_add_id_add_id_swiglu_oai;
    cl_kernel kernel_gemv_moe_q4_0_f32_ns;
    cl_kernel kernel_gemm_moe_q4_0_f32_ns;
    cl_kernel kernel_gemm_moe_q4_0_f32_ns_bin;
    cl_kernel kernel_gemm_moe_q8_0_f32_ns;
    cl_kernel kernel_gemm_moe_f16_f32_ns = nullptr;
    cl_kernel kernel_gemv_moe_q4_1_f32_ns;
    cl_kernel kernel_gemm_moe_q4_1_f32_ns;
    cl_kernel kernel_gemm_moe_q4_1_f32_ns_bin;
    cl_kernel kernel_gemv_moe_q5_0_f32_ns;
    cl_kernel kernel_gemm_moe_q5_0_f32_ns;
    cl_kernel kernel_gemv_moe_q5_1_f32_ns;
    cl_kernel kernel_gemm_moe_q5_1_f32_ns;
    cl_kernel kernel_gemv_moe_q4_k_f32_ns;
    cl_kernel kernel_gemm_moe_q4_k_f32_ns;
    cl_kernel kernel_gemm_moe_q4_k_f32_ns_bin;
    cl_kernel kernel_gemv_moe_q4_k_f32_ns_wimg;
    cl_kernel kernel_gemm_moe_q4_k_q8_1_dp4a;
    cl_kernel kernel_gemm_moe_q4_k_q8_1_dp4a_rb2 = nullptr; // two rows per lane (-DMOE_RB2), ne01 % 128 == 0
    cl_kernel kernel_gemm_moe_q4_k_q8_1_dp4a_bin;
    cl_kernel kernel_moe_reorder_quant_a_q8_1;
    cl_kernel kernel_gemm_moe_q8_1_dp4a_q80;
    cl_kernel kernel_gemm_moe_q8_1_dp4a_q50;
    cl_kernel kernel_gemm_moe_q8_1_dp4a_q5k;
    cl_kernel kernel_gemv_moe_q5_k_f32_ns;
    cl_kernel kernel_gemm_moe_q5_k_f32_ns;
    cl_kernel kernel_gemv_moe_q6_k_f32_ns;
    cl_kernel kernel_gemm_moe_q6_k_f32_ns;
    cl_kernel kernel_gemm_moe_q6_k_f32_ns_bin;
    cl_kernel kernel_gemm_moe_q6_k_q8_1_dp4a;
    cl_kernel kernel_gemm_moe_q6_k_q8_1_dp4a_bin;
    cl_kernel kernel_gemm_moe_q4_1_q8_1_dp4a_bin = nullptr;
    cl_kernel kernel_gemm_moe_q5_0_q8_1_dp4a_bin = nullptr;
    cl_kernel kernel_gemm_moe_q5_1_q8_1_dp4a_bin = nullptr;
    cl_kernel kernel_gemm_moe_q5_k_q8_1_dp4a_bin = nullptr;
    cl_kernel kernel_gemv_moe_mxfp4_f32;
    cl_kernel kernel_gemm_moe_mxfp4_f32;
    cl_kernel kernel_gemv_moe_mxfp4_f32_ns;
    cl_kernel kernel_gemm_moe_mxfp4_f32_ns;
    cl_kernel kernel_gemm_moe_mxfp4_f32_ns_bin;
    cl_kernel kernel_gemv_moe_mxfp4_f32_ns_wimg;
    cl_kernel kernel_gemm_moe_mxfp4_q8_1_dp4a;
    cl_kernel kernel_gemm_moe_q4_0_q8_1_dp4a;
    cl_kernel kernel_gemm_moe_q4_1_q8_1_dp4a = nullptr;    // q4_1 MoE GEMM (-DMOE_Q41)
    cl_kernel kernel_gemm_moe_q4_0_q8_1_dp4a_rb2 = nullptr; // two rows per lane (-DMOE_RB2), ne01 % 128 == 0
    cl_kernel kernel_gemm_moe_q4_1_q8_1_dp4a_rb2 = nullptr;
    cl_kernel kernel_gemm_moe_mxfp4_q8_1_dp4a_bin;
    cl_kernel kernel_gemm_moe_mxfp4_q8_1_dp4a_ldck_bin;
    cl_kernel kernel_gemm_moe_mxfp4_q8_1_dp4a_malu_bin = nullptr;
    cl_kernel kernel_gemm_moe_q4_0_q8_1_dp4a_malu_bin = nullptr;
    cl_kernel kernel_gemm_moe_q4_1_q8_1_dp4a_malu_bin = nullptr;
    cl_kernel kernel_gemm_moe_q5_0_q8_1_dp4a_malu_bin = nullptr;
    cl_kernel kernel_gemm_moe_q5_1_q8_1_dp4a_malu_bin = nullptr;
    cl_kernel kernel_gemm_moe_q4_k_q8_1_dp4a_malu_bin = nullptr;
    cl_kernel kernel_gemm_moe_q5_k_q8_1_dp4a_malu_bin = nullptr;
    cl_kernel kernel_gemm_moe_q6_k_q8_1_dp4a_malu_bin = nullptr;
    cl_kernel kernel_gemm_moe_q4_0_q8_1_dp4a_bin;
    cl_kernel kernel_transpose_activation_q8;
    cl_kernel kernel_moe_reorder_b;
    cl_kernel kernel_moe_reorder_b_f16 = nullptr;
    cl_kernel kernel_moe_reorder_b_f16_packed = nullptr;          // packed f16 B for the _rp coopmat MoE GEMMs
    // the register-A / packed-B (-DMOE_RP) build of each coopmat MoE GEMM, keyed by the original
    std::unordered_map<cl_kernel, cl_kernel> moe_coopmat_rp;
    cl_kernel kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp = nullptr;  // register-A / packed-B coopmat mxfp4 MoE GEMM
    cl_kernel kernel_gemm_moe_mxfp4_f32_ns_coopmat = nullptr;
    cl_kernel kernel_gemm_moe_q4_0_f32_ns_coopmat = nullptr;
    cl_kernel kernel_gemm_moe_q4_1_f32_ns_coopmat = nullptr;
    cl_kernel kernel_gemm_moe_q5_0_f32_ns_coopmat = nullptr;
    cl_kernel kernel_gemm_moe_q5_1_f32_ns_coopmat = nullptr;
    cl_kernel kernel_gemm_moe_q4_k_f32_ns_coopmat = nullptr;
    cl_kernel kernel_gemm_moe_q5_k_f32_ns_coopmat = nullptr;
    cl_kernel kernel_gemm_moe_q6_k_f32_ns_coopmat = nullptr;
    cl_kernel kernel_gemm_moe_q8_0_f32_ns_coopmat = nullptr;
    cl_kernel kernel_moe_histogram;
    cl_kernel kernel_moe_zero_dst;
    cl_kernel kernel_moe_scan;
    cl_kernel kernel_moe_fill;
    cl_kernel kernel_moe_scatter;
    cl_kernel kernel_moe_scatter_stable;
    cl_kernel kernel_moe_combine_f32;
    cl_kernel kernel_moe_combine_bias_f32;
    cl_kernel kernel_mul_mv_id_f32_f32;
    cl_kernel kernel_mul_mm_id_f32_f32;
    cl_kernel kernel_mul_mv_id_q4_0_f32_8x_flat;
    cl_kernel kernel_mul_mv_id_q8_0_f32;
    cl_kernel kernel_mul_mv_id_q8_0_f32_flat;
    // IQ experts, read as AoS blocks (ggml_cl_iq_moe_aos)
    cl_kernel kernel_mul_mv_id_iq4_xs_f32 = nullptr;
    // built from the dense mul_mv_<type>_f32 programs (same file, same options)
    cl_kernel kernel_mul_mv_id_iq2_xxs_f32 = nullptr;
    cl_kernel kernel_mul_mv_id_iq2_xs_f32  = nullptr;
    cl_kernel kernel_mul_mv_id_iq2_s_f32   = nullptr;
    cl_kernel kernel_mul_mv_id_iq1_m_f32   = nullptr;
    cl_kernel kernel_mul_mv_id_iq3_xxs_f32 = nullptr;
    cl_kernel kernel_mul_mv_id_iq3_s_f32   = nullptr;
    // tiled MoE prefill GEMMs over AoS IQ experts (same program as the GEMV of the type)
    cl_kernel kernel_gemm_moe_iq4_xs_f32_aos  = nullptr;
    cl_kernel kernel_gemm_moe_iq4_xs_q8_1_dp4a = nullptr;
    cl_kernel kernel_gemm_moe_iq2_xxs_f32_aos = nullptr;
    cl_kernel kernel_gemm_moe_iq2_xs_f32_aos  = nullptr;
    cl_kernel kernel_gemm_moe_iq2_s_f32_aos   = nullptr;
    cl_kernel kernel_gemm_moe_iq1_m_f32_aos   = nullptr;
    cl_kernel kernel_gemm_moe_iq3_xxs_f32_aos = nullptr;
    cl_kernel kernel_gemm_moe_iq3_s_f32_aos   = nullptr;
    cl_kernel kernel_mul_mv_id_f16_f32 = nullptr;
    cl_kernel kernel_mul_mv_id_mxfp4_f32;
    cl_kernel kernel_mul_mv_id_mxfp4_f32_flat;
};

void ggml_cl_init_fa_dims_table();
bool ggml_opencl_fa_e17_shuffle_loop_crash(const ggml_backend_opencl_context * backend_ctx);
bool ggml_opencl_supports_fa_prefill_512(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op);
bool ggml_opencl_ensure_fa_f32_f16_vec_512(ggml_backend_opencl_context * backend_ctx);
bool use_fa_bin_kernels_prefill(
        const ggml_backend_opencl_context * backend_ctx,
        const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v);
bool ggml_cl_fa_coopmat_can_use(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op);
bool ggml_cl_fa_coopmat_i8_enabled();

void ggml_cl_get_rows(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_set_rows(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_add(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_add_id(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_div(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_sub(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_sqr(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_sqrt(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mean(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_ssm_conv(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_ssm_scan(ggml_backend_t backend, ggml_tensor * dst);
void ggml_cl_gelu(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_gelu_erf(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_gelu_quick(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_silu(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_relu(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_sigmoid(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_tri(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_fill(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_arange(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_clamp(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_norm(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_rms_norm(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_group_norm(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_l2_norm(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_tanh(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_neg(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_exp(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_expm1(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_abs(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_xielu(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_sgn(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_step(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_elu(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_hardswish(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_hardsigmoid(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_floor(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_ceil(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_round(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_trunc(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_log(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_softplus(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_repeat(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_concat(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cl_mul_mv_f16_pl(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1,
                           ggml_tensor * dst, const ggml_tensor * gate);
const ggml_tensor * ggml_cl_f16_shadow_view(const ggml_tensor * src0, ggml_tensor * tmp, struct ggml_tensor_extra_cl * tmp_extra);
void ggml_cl_conv_2d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_conv2_dw(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_conv_3d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_id(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_ext(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

void ggml_cl_scale(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_cpy(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_dup(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_set(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_diag(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_soft_max(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_rope(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_solve_tri(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_im2col(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_im2col_3d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_col2im_1d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_pool_1d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_pool_2d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_argmax(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_lightning_indexer(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_top_k(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_top_k_mask(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_argsort(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_dsv4_hc(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_sum_rows(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_cumsum(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_glu(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_pad(ggml_backend_t backend, const ggml_tensor * src0, ggml_tensor * dst);
void ggml_cl_pad_reflect_1d(ggml_backend_t backend, const ggml_tensor * src0, ggml_tensor * dst);
void ggml_cl_upscale(ggml_backend_t backend, const ggml_tensor * src0, ggml_tensor * dst);
void ggml_cl_timestep_embedding(ggml_backend_t backend, const ggml_tensor * src0, ggml_tensor * dst);
void ggml_cl_flash_attn(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst);
void ggml_cl_gated_delta_net(ggml_backend_t backend, ggml_tensor * dst);
bool ggml_cl_mul_mat_can_use_fwht(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// returns false when it declines the op
bool ggml_cl_flash_attn_gmem(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst);

// adreno mul_mat
bool ggml_cl_can_use_adreno_xmem_gemm_f16_f32(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cl_mul_mat_f16_f32_adreno_xmem(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cl_mul_mat_f16_f32_attn_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_kq_kqv_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, bool is_kq);
void ggml_cl_mul_mat_q1_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q2_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q2_k_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q3_k_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq2_s_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq2_xs_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq2_xxs_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq1_m_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq1_s_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq3_s_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq3_xxs_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq4_xs_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q4_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q4_1_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q5_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q5_1_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_iq4_nl_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q8_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q4_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q6_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cl_mul_mat_q5_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

// fused ops
void ggml_opencl_op_rms_norm_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor);
void ggml_opencl_op_add_rms_norm_mul_fused(ggml_backend_t backend, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul);
bool ggml_opencl_can_fuse_add_rms_norm(const ggml_backend_opencl_context * backend_ctx, const struct ggml_cgraph * cgraph, int i);
void ggml_opencl_op_rms_norm_mul_add_fused(ggml_backend_t backend, ggml_tensor * rms_norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * add_tensor);
void ggml_opencl_op_norm_fused(ggml_backend_t backend, ggml_tensor * norm_tensor, ggml_tensor * mul_tensor, ggml_tensor * add_tensor);
void ggml_opencl_op_group_norm_fused(ggml_backend_t backend, ggml_tensor * gn_tensor, ggml_tensor * mul_tensor, ggml_tensor * add_tensor);
void ggml_cl_moe_combine_fused(ggml_backend_t backend, const ggml_tensor * mul, const ggml_tensor * dst);
void ggml_cl_moe_bias_glu_fused(ggml_backend_t backend, ggml_tensor * gate_mm, const ggml_tensor * gate_add,
                                ggml_tensor * up_mm, const ggml_tensor * up_add, const ggml_tensor * glu);
void ggml_cl_moe_bias_combine_fused(ggml_backend_t backend, const ggml_tensor * add,
                                    const ggml_tensor * mul, const ggml_tensor * dst);
void ggml_cl_mul_mat_q4_K_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor);

// gated_delta_net fused with its neighbouring graph nodes; matchers and dispatch are defined with the op.
struct ggml_opencl_gdn_fused {
    const ggml_tensor * snap_view   = nullptr; // [D, n_seqs, n_written] cache view the snapshots go to
    cl_ulong            slot_stride = 0;       // floats between rollback groups
    // input side: the kernel reads cache row ids[0] itself and the get_rows that gathered it is skipped
    const ggml_tensor * state_rows       = nullptr; // [D, mem_size] view of the cache
    const ggml_tensor * state_ids        = nullptr; // I32 ids, element 0 is the row
    cl_ulong            state_row_stride = 0;       // floats between cache rows
};
int  ggml_opencl_try_gdn_cache_fusion(ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph, int node_idx,
                                      ggml_opencl_gdn_fused & fused);
int  ggml_opencl_try_gdn_state_fusion(ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph, int node_idx,
                                      ggml_opencl_gdn_fused & fused);
void ggml_opencl_mark_gdn_state_fusions(ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph,
                                        std::vector<char> & skip_node);
void ggml_cl_gated_delta_net_recurrent(ggml_backend_t backend, ggml_tensor * dst, const ggml_opencl_gdn_fused * fused,
                                       cl_uint t0, cl_mem tail_state, cl_ulong off_tail_state);

// kernel loaders
void ggml_cl_load_kernels_unary_ext(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_get_rows(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_set_rows(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_add(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_add_id(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_mul(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_div(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_sub(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_sqr(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_sqrt(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_mean(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_ssm_conv(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_ssm_scan(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_gelu(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_silu(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_relu(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_sigmoid(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_tri(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_fill(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_arange(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_clamp(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_norm(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_rms_norm(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_group_norm(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_l2_norm(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_tanh(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_neg(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_exp(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_expm1(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_abs(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_xielu(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_softplus(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_repeat(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_pad(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_upscale(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_concat(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_timestep_embedding(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_flash_attn(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_mul_mat(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_mul_mat_adreno(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_conv_2d(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_conv_2d_dw(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_conv_3d(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_mul_mat_id(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_scale(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_cpy(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_diag(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_soft_max(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_rope(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_solve_tri(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_im2col(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_im2col_3d(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_col2im_1d(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_pool_1d(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_pool_2d(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_argmax(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_lightning_indexer(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_top_k(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_top_k_mask(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_argsort(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_dsv4_hc(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_sum_rows(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_cumsum(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_glu(ggml_backend_opencl_context * backend_ctx);
void ggml_cl_load_kernels_gated_delta_net(ggml_backend_opencl_context * backend_ctx);
