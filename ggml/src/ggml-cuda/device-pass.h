// Force-included by the GPU backends; marks device compilation passes.
#pragma once

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(__MUSA_ARCH__)
#    define GGML_IS_DEVICE_COMPILE
#endif
