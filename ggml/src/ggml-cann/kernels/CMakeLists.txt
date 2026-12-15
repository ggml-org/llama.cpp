# AscendC kernels for the CANN backend.
#
# This file is included from ggml-cann/CMakeLists.txt after AscendC's ascendc.cmake has been loaded (it provides ascendc_library).
# Add new kernel source files to the list below.

ascendc_library(ggml_cann_kernels STATIC
    gdn_kernel.cpp
)
