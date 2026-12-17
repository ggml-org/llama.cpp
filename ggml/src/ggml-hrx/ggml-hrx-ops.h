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

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx,
                         const ggml_tensor *        node,
                         const char *               vec_kernel,
                         const char *               tiled_kernel,
                         const char *               wmma_kernel);
