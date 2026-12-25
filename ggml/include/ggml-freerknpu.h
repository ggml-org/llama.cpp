#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// MUL_MAT converts F32 activations to F16. F32 output does not imply F32 accumulation.
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_freerknpu_reg(void);

#ifdef __cplusplus
}
#endif
