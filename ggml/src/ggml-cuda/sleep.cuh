#include "common-context.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
GGML_NORETURN
#endif
void ggml_cuda_op_sleep(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
