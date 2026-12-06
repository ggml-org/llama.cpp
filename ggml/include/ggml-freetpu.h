#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Note: F32 MUL_MAT ops offloaded to FreeTPU are dynamically quantized per row to INT8
// on hardware, which introduces measurable quality loss vs CPU F32.
// See docs/backend/FreeTPU.md for details.

GGML_BACKEND_API ggml_backend_t ggml_backend_freetpu_init(void);

GGML_BACKEND_API bool ggml_backend_is_freetpu(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_freetpu_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_freetpu_reg(void);

#ifdef __cplusplus
}
#endif
