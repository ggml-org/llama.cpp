#include "common-context.cuh"

// k_src, rows: fused GET_ROWS, the keys are the rows [n_kv*n_stream] of k_src [n_embd, n_rows] instead of dst->src[1]
void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * k_src = nullptr, const ggml_tensor * rows = nullptr);
bool ggml_cuda_lightning_indexer_supported_k(ggml_type type);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
