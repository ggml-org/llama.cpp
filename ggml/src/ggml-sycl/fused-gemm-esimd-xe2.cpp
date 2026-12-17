// The Xe2 / Xe-HPC (dpas 16 wide) instances of the ESIMD grouped GEMM, in a device image of their own:
// see fused-gemm-esimd.cpp.
#define GGML_SYCL_GROUPED_GEMM_ESIMD_NW 16
#include "fused-gemm-esimd.cpp"
