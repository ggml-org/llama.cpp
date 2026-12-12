#pragma once

#include "repack-cutlass-blockscaled.cuh"

#ifdef GGML_CUDA_CUTLASS
struct ggml_cuda_moe_projection {
    const ggml_tensor * mm   = nullptr;
    const ggml_tensor * bias = nullptr;
};

struct ggml_cuda_moe_ffn {
    ggml_cuda_moe_projection gate;
    ggml_cuda_moe_projection up; // Empty for a merged gate/up weight.
    ggml_cuda_moe_projection down;
    const ggml_tensor * glu;
    const ggml_tensor * weights;
    ggml_tensor * dst;
};

struct ggml_cuda_moe_routes {
    const int32_t * ids;
    int64_t stride;
    int slots;
    int experts;
    int count;
    int * bounds;
    int * rows;

    __device__ int expert(int route) const {
        return ids[(route / slots) * stride + route % slots];
    }

    // Each group's scale rows start at a 128-row tile boundary.
    __device__ int64_t scale_row(int e) const {
        return (int64_t(bounds[e]) + 127 * e) / 128 * 128;
    }
};

struct ggml_cuda_moe_input {
    uint8_t * values;
    uint8_t * scales;
    float * row_scale;
    int k;
};

void ggml_cuda_quantize_moe_input(const ggml_tensor * x, ggml_cuda_moe_input dst, ggml_cuda_moe_routes routes,
        bool mx, cudaStream_t stream);
void ggml_cuda_quantize_moe_glu(const ggml_cuda_moe_ffn & ffn, const float * acc, const float * row_scale,
        ggml_cuda_moe_input dst, ggml_cuda_moe_routes routes, bool mx, cudaStream_t stream);
void ggml_cuda_moe_scatter(const ggml_cuda_moe_projection & proj, const float * acc, const float * row_scale,
        ggml_cuda_moe_routes routes, const ggml_tensor * weights, ggml_tensor * dst, cudaStream_t stream);

bool ggml_cuda_mul_mat_id_cutlass(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_moe_cutlass(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_ffn & ffn);
#endif
