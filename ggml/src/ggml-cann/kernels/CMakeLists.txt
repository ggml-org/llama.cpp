# AscendC kernels for the CANN backend.
#
# This file is included from ggml-cann/CMakeLists.txt after AscendC's ascendc.cmake has been loaded (it provides ascendc_library).
# Add new kernel source files to the list below. Sources must be passed to ascendc_library itself: that call marks them LANGUAGE ASC.

set(GGML_CANN_KERNEL_SOURCES
    gdn/gdn_kernel.cpp
    gdn/gdn_chunk_kernel.cpp
)

ascendc_library(ggml_cann_kernels STATIC ${GGML_CANN_KERNEL_SOURCES})

# the ASC host/stub pass needs the SOC macro too: it does not define __NPU_ARCH__
target_compile_definitions(ggml_cann_kernels PRIVATE ${SOC_TYPE_COMPILE_OPTION})
