#pragma once

#include "ggml.h"

struct xblasContext;

bool ggml_kunlun_check(int status, const char * expr, const char * file, int line);
#define GGML_KUNLUN_CHECK(expr) ggml_kunlun_check((expr), #expr, __FILE__, __LINE__)

xblasContext * ggml_kunlun_xblas_init(void * stream);
void          ggml_kunlun_xblas_free(xblasContext * handle);

bool ggml_kunlun_supports_mul_mat(const ggml_tensor * op);
bool ggml_kunlun_op_mul_mat(xblasContext * handle, const ggml_tensor * op);
