#include "norm-gated.cuh"
#include "convert.cuh"
#include "common-reduce.cuh"

static constexpr int norm_gated_rows = 4; // warps per block, one row per warp

template <typename TX, typename TG, typename TD>
static __global__ void rms_norm_sigmoid_gate(
        const TX * __restrict__ x, const float * __restrict__ w, const TG * __restrict__ g, TD * __restrict__ dst,
        const int ncols, const int64_t nrows, const int64_t ne1, const int64_t ne2,
        const int64_t sx1, const int64_t sx2, const int64_t sx3, const int64_t sg1, const int64_t sg2, const int64_t sg3,
        const float eps) {
    const int64_t row  = (int64_t) blockIdx.x*norm_gated_rows + threadIdx.x/WARP_SIZE;
    const int     lane = threadIdx.x % WARP_SIZE;
    if (row >= nrows) {
        return;
    }
    const int64_t i1 = row % ne1;
    const int64_t i2 = (row / ne1) % ne2;
    const int64_t i3 = row / (ne1*ne2);

    const TX * xr = x + i1*sx1 + i2*sx2 + i3*sx3;
    const TG * gr = g + i1*sg1 + i2*sg2 + i3*sg3;
    TD       * dr = dst + row*ncols;

    float sum = 0.0f;
    for (int c = lane; c < ncols; c += WARP_SIZE) {
        const float v = ggml_cuda_cast<float>(xr[c]);
        sum += v*v;
    }
    sum = warp_reduce_sum(sum);
    const float r = rsqrtf(sum/ncols + eps);

    for (int c = lane; c < ncols; c += WARP_SIZE) {
        const float v  = ggml_cuda_cast<float>(xr[c]);
        const float gv = ggml_cuda_cast<float>(gr[c]);
        dr[c] = ggml_cuda_cast<TD>(v*r*w[c] / (1.0f + expf(-gv)));
    }
}

template <typename TX, typename TG, typename TD>
static void rms_norm_sigmoid_gate_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
                                       const ggml_tensor * g, float eps, ggml_tensor * dst) {
    const int64_t ncols = x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    const size_t  tx = ggml_type_size(x->type);
    const size_t  tg = ggml_type_size(g->type);
    const dim3 grid((nrows + norm_gated_rows - 1)/norm_gated_rows);
    rms_norm_sigmoid_gate<TX, TG, TD><<<grid, norm_gated_rows*WARP_SIZE, 0, ctx.stream()>>>(
        (const TX *) x->data, (const float *) w->data, (const TG *) g->data, (TD *) dst->data,
        (int) ncols, nrows, x->ne[1], x->ne[2],
        x->nb[1]/tx, x->nb[2]/tx, x->nb[3]/tx, g->nb[1]/tg, g->nb[2]/tg, g->nb[3]/tg, eps);
    CUDA_CHECK(cudaGetLastError());
}

template <typename TX, typename TG>
static void rms_norm_sigmoid_gate_dst(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
                                      const ggml_tensor * g, float eps, ggml_tensor * dst) {
    if (dst->type == GGML_TYPE_F32) {
        rms_norm_sigmoid_gate_cuda<TX, TG, float>(ctx, x, w, g, eps, dst);
    } else {
        rms_norm_sigmoid_gate_cuda<TX, TG, nv_bfloat16>(ctx, x, w, g, eps, dst);
    }
}

template <typename TX>
static void rms_norm_sigmoid_gate_g(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
                                    const ggml_tensor * g, float eps, ggml_tensor * dst) {
    if (g->type == GGML_TYPE_F32) {
        rms_norm_sigmoid_gate_dst<TX, float>(ctx, x, w, g, eps, dst);
    } else {
        rms_norm_sigmoid_gate_dst<TX, nv_bfloat16>(ctx, x, w, g, eps, dst);
    }
}

void ggml_cuda_rms_norm_sigmoid_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
                                     const ggml_tensor * g, float eps, ggml_tensor * dst) {
    if (x->type == GGML_TYPE_F32) {
        rms_norm_sigmoid_gate_g<float>(ctx, x, w, g, eps, dst);
    } else {
        rms_norm_sigmoid_gate_g<nv_bfloat16>(ctx, x, w, g, eps, dst);
    }
}
