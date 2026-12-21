#include "bf16.cuh"
#include "dflash2.cuh"
#include "ggml-lprof.h"

bool ggml_cuda_bf16_supported(const ggml_tensor * mm) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    return (ggml_draftopt() & 512) && mm->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_BF16 && ggml_is_contiguous(w) && ggml_is_matrix(w) && w->ne[0] % 64 == 0 && w->ne[1] % 16 == 0 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nrows(x) <= 16 && (uintptr_t) w->data % 16 == 0 && (uintptr_t) x->data % 16 == 0 &&
        mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm);
}

void ggml_cuda_bf16_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * mm, const bf16_act * act) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const int nu   = w->ne[0]/64;
    const int ncol = ggml_nrows(x);

    ggml_cuda_pool_alloc<bf16_act> tmp(ctx.pool());
    if (!act) {
        act = tmp.alloc(nu);
        bf16_convert<<<dim3((nu + 3)/4, 2), dim3(32, 8), 0, ctx.stream()>>>((const float *) x->data, w->ne[0], tmp.ptr, nu, ncol);
    }
    constexpr int nt = 1, nw = 8; // fastest of 1-4 and 4-16 on an RTX 3090
    bf16_mul_mat<nt, nw><<<w->ne[1]/(16*nt), dim3(32, nw), (nw - 1)*nt*8*32*sizeof(float), ctx.stream()>>>(
        (const char *) w->data, act, (float *) mm->data, nu, (int) w->ne[1], ncol);
    CUDA_CHECK(cudaGetLastError());
}
