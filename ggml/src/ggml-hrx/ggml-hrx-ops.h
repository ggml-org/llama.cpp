#pragma once

#include "ggml.h"

struct ggml_hrx_device_context;
struct ggml_backend_hrx_context;

// supports_X must return true only for nodes that op_X can run. op_X returns false on failure.

bool ggml_hrx_supports_fill(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_fill(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_binary(const ggml_hrx_device_context * dev, const ggml_tensor * op); // ADD SUB MUL DIV
bool ggml_hrx_op_binary(ggml_backend_hrx_context * ctx,
                        const ggml_tensor *        node,
                        const char *               binary_kernel,
                        const char *               rows_kernel);
bool ggml_hrx_supports_scale(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_scale(ggml_backend_hrx_context * ctx,
                       const ggml_tensor *        node,
                       const char *               unary_kernel,
                       const char *               rows_kernel);
bool ggml_hrx_supports_unary(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_unary(ggml_backend_hrx_context * ctx,
                       const ggml_tensor *        node,
                       const char *               unary_kernel,
                       const char *               rows_kernel);
bool ggml_hrx_supports_glu(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_glu(ggml_backend_hrx_context * ctx,
                     const ggml_tensor *        node,
                     const char *               swiglu_kernel,
                     const char *               rows_kernel);

bool ggml_hrx_supports_cpy(const ggml_hrx_device_context * dev, const ggml_tensor * op); // CPY DUP CONT
bool ggml_hrx_op_cpy(ggml_backend_hrx_context * ctx,
                     const ggml_tensor *        node,
                     const char *               copy_kernel,
                     const char *               stream_kernel);
bool ggml_hrx_supports_concat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_concat(ggml_backend_hrx_context * ctx,
                        const ggml_tensor *        node,
                        const char *               concat_kernel,
                        const char *               tiled_kernel);
bool ggml_hrx_supports_pad(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_pad(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const char * pad_kernel);

bool ggml_hrx_supports_set_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_set_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const char * rows_kernel);

bool ggml_hrx_supports_get_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_get_rows(ggml_backend_hrx_context * ctx,
                          const ggml_tensor *        node,
                          const char *               q4_k_kernel,
                          const char *               stream_kernel,
                          const char *               rows_kernel,
                          const char *               f32_kernel);

bool ggml_hrx_supports_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_norm(ggml_backend_hrx_context * ctx,
                      const ggml_tensor *        node,
                      const char *               norm_kernel,
                      const char *               rows_kernel,
                      const char *               wg_kernel);
bool ggml_hrx_supports_rms_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_rms_norm(ggml_backend_hrx_context * ctx,
                          const ggml_tensor *        node,
                          const char *               rms_norm_kernel,
                          const char *               rows_kernel,
                          const char *               wg_kernel);
bool ggml_hrx_supports_l2_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_l2_norm(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const char * l2_norm_kernel);

bool ggml_hrx_supports_rope(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_rope(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const char * rope_kernel);

bool ggml_hrx_supports_soft_max(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_soft_max(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const char * soft_max_kernel);

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx,
                         const ggml_tensor *        node,
                         const char *               vec_xs_kernel,
                         const char *               tiled_kernel,
                         const char *               wmma_kernel,
                         const char *               vec_kernel,
                         const char *               wmma128_kernel,
                         const char *               wmma256c_kernel,
                         const char *               x_f16_kernel);
