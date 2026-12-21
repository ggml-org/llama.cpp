#pragma once

#include "common-context.cuh"
#include "u4-kernels.cuh"

#include <functional>

// MUL_MAT with GGML_TYPE_Q4_U weights for any number of columns, see u4-kernels.cuh
// GGML_CUDA_U4_BITS: bits of the activations, 12 (default) or 16

bool ggml_cuda_u4_supported(const ggml_tensor * op);
bool ggml_cuda_u4_is_mm(const ggml_tensor * t);

// launches a kernel that writes the quantized activations, in place of the one that reads src1 (see u4_store)
// act: for ggml_cuda_u4_dispatch
using ggml_cuda_u4_source = std::function<void(void * act, int n_units, int ncg, int n_column_groups)>;

void ggml_cuda_u4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_u4_source * source = nullptr);

// y = w*x for one column of x, waits for the result and does not use the scratch memory of a context
void ggml_cuda_u4_mul_vec(cudaStream_t stream, const ggml_tensor * w, const float * x, float * y);

// product of the units (256 columns each) in the bit mask plus the estimate from rows and coef, for at most 16 columns
// maxima: the largest result of every 64 rows
void ggml_cuda_u4_mul_mat_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst, uint32_t units, const u4_row * rows, const float * coef, u4_max * maxima);

// Fusions: up + gate + SwiGLU, matrix + rank-1 LoRA, and neighboring matrices with the same activations.
// Returns the number of nodes to skip. Off with GGML_CUDA_U4_FUSION=0.
int ggml_cuda_u4_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, const ggml_cuda_u4_source * source = nullptr);

// called from graph_optimize: moves matmuls with the same activations next to each other
void ggml_cuda_u4_gather(ggml_cgraph * cgraph);

// The same in two steps, for kernels that write the quantized activations themselves
struct ggml_cuda_u4_plan {
    const ggml_tensor * x = nullptr; // activations
    u4_mats       mats   = {};
    const float * lora_a = nullptr;
    const float * lora_b = nullptr;
    float lora_scale     = 0.0f;
    bool  swiglu         = false;
    int   n_reads        = 0; // reads of x by the planned nodes
    int   last           = 0; // last node
    int   nu   = 0;           // units of 256 values per column
    int   ncol = 0;
    int   ncg  = 0;           // groups of 8 columns per block. Up to 32 columns: act[unit][ncg], 8*ncg >= ncol
};

int      ggml_cuda_u4_planes   ();
size_t   ggml_cuda_u4_act_size (const ggml_cuda_u4_plan & plan); // bytes of the quantized activations
bool     ggml_cuda_u4_make_plan(const ggml_cgraph * cgraph, int i, ggml_cuda_u4_plan & plan);
void     ggml_cuda_u4_launch   (ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, const void * act);
u4_first ggml_cuda_u4_first    (const ggml_cuda_u4_plan & plan, int & lines); // GGML_CUDA_U4_PREFETCH: KiB, default 2048, 0 turns it off

// calls fn(act, P) with the type of the activations in use
template <typename F>
static void ggml_cuda_u4_dispatch(const void * act, F fn) {
    if (ggml_cuda_u4_planes() == 3) {
        fn((u4_act<3> *) act, std::integral_constant<int, 3>());
    } else {
        fn((u4_act<4> *) act, std::integral_constant<int, 4>());
    }
}
