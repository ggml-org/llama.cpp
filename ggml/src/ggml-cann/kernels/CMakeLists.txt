# AscendC kernels for the CANN backend.
#
# This file is included from ggml-cann/CMakeLists.txt after AscendC's ascendc.cmake has been loaded (it provides ascendc_library).
# Add new kernel source files to the list below. Sources must be passed to ascendc_library itself: that call marks them LANGUAGE ASC.

set(GGML_CANN_KERNEL_SOURCES
    gdn/gdn_kernel.cpp
)

# dav-m200 (310P) only: the chunked GDN prefill kernel.
if (SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_310P")
    list(APPEND GGML_CANN_KERNEL_SOURCES gdn/gdn_chunk_kernel_310p.cpp)
endif()

# dav-2201 (910B) only: the chunked GDN prefill kernel.
if (CMAKE_ASC_ARCHITECTURES STREQUAL "dav-2201")
    list(APPEND GGML_CANN_KERNEL_SOURCES gdn/gdn_chunk_kernel_910b.cpp)
endif()

ascendc_library(ggml_cann_kernels STATIC ${GGML_CANN_KERNEL_SOURCES})

# the ASC host/stub pass needs the SOC macro too: it does not define __NPU_ARCH__
target_compile_definitions(ggml_cann_kernels PRIVATE ${SOC_TYPE_COMPILE_OPTION})
