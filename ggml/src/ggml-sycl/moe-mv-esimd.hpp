#ifndef GGML_SYCL_MOE_MV_ESIMD_HPP
#define GGML_SYCL_MOE_MV_ESIMD_HPP

#include "common.hpp"

// mv: matrix-vector product. Routed-expert mat-vec of one token, with the f32 activation as input:
//   dst = w * y                    without w_up
//   dst = swiglu(w * y, w_up * y)  with it, clamped to glu_limit
struct ggml_sycl_moe_mv {
    ggml_type       type;
    bool            reordered;
    const void *    w;       // expert weights, the gate with w_up
    const void *    w_up;    // up weights of the same type and layout, or null
    const float *   y;       // one activation row, or one per routed expert
    const int32_t * ids;
    float *         dst;
    int             ncols;
    int             nrows;
    int             n_used;  // routed experts
    int             n_y;     // activation rows: 1 or n_used
    size_t          expert_stride;
    size_t          dst_stride;
    float           glu_limit; // clamp of SWIGLU_CLAMP, infinite for SWIGLU
};

// true if there is a kernel for the type, layout and shape
bool ggml_sycl_moe_mv_esimd_supported(const ggml_sycl_moe_mv & mv);

// Launches the kernel. False if there is none, nothing is launched then.
bool ggml_sycl_moe_mv_esimd(const ggml_sycl_moe_mv & mv, dpct::queue_ptr stream);

#endif // GGML_SYCL_MOE_MV_ESIMD_HPP
