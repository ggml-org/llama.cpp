#pragma once

#include "common.hpp"

// GGML_OP_HEAD_SCAN2 (see ggml_head_scan2 in ggml.h): coarse 2-bit scan of a draft LM head
void ggml_sycl_op_head_scan2(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_supports_head_scan2(const ggml_tensor * op);
