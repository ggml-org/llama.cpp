#pragma once

#include "ggml.h"

struct xblasContext;

namespace baidu::xpu::api {
class Context;
}

bool ggml_kunlun_check(int status, const char * expr, const char * file, int line);
#define GGML_KUNLUN_CHECK(expr) ggml_kunlun_check((expr), #expr, __FILE__, __LINE__)

xblasContext * ggml_kunlun_xblas_init(void * stream);
void          ggml_kunlun_xblas_free(xblasContext * handle);

baidu::xpu::api::Context * ggml_kunlun_xdnn_init(void * stream);
void                      ggml_kunlun_xdnn_free(baidu::xpu::api::Context * ctx);

bool ggml_kunlun_supports_mul_mat(const ggml_tensor * op);
bool ggml_kunlun_op_mul_mat(xblasContext * handle, const ggml_tensor * op);

bool ggml_kunlun_xdnn_supports_op(const ggml_tensor * op);
bool ggml_kunlun_xdnn_compute(baidu::xpu::api::Context * ctx, const ggml_tensor * op);
