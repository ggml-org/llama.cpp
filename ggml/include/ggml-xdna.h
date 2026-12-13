#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

#define GGML_XDNA_NAME "XDNA"

GGML_BACKEND_API ggml_backend_t             ggml_backend_xdna_init(size_t device);
GGML_BACKEND_API bool                       ggml_backend_is_xdna(ggml_backend_t backend);
GGML_BACKEND_API int                        ggml_backend_xdna_get_device_count(void);
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_xdna_buffer_type(size_t device);
GGML_BACKEND_API ggml_backend_reg_t         ggml_backend_xdna_reg(void);

#ifdef __cplusplus
}
#endif  // __cplusplus
