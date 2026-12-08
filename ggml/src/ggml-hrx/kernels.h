#pragma once

#include "ggml-hrx-common.h"
#include "kernels.generated.h"

#include <cstring>

// The kernels of the backend. The ops pass them to ggml_hrx_get_kernel.
//
// kernels.generated.h has the .loomb file of each kernel source: ggml_hrx_loomb_<file name>.
// It also has the function name of each kernel: ggml_hrx_symbol_<kernel name>.
// The kernel name is the file name and the function name, without the ggml_ prefix and without a repeated file name.
// Example: ggml_mul_mat_tiled in mul_mat.loom has the name mul_mat_tiled. ggml_cpy_f32_stream in cpy_f32.loom has the name cpy_f32_stream.
// The build fails if two kernels have the same name.

// copy/cpy_f32.loom
inline constexpr ggml_hrx_loomb ggml_hrx_kernel_cpy_f32 = {
    "cpy_f32", ggml_hrx_symbol_cpy_f32, ggml_hrx_loomb_cpy_f32, sizeof(ggml_hrx_loomb_cpy_f32)
};

// copy/cpy_f32.loom
inline constexpr ggml_hrx_loomb ggml_hrx_kernel_cpy_f32_stream = {
    "cpy_f32_stream", ggml_hrx_symbol_cpy_f32_stream, ggml_hrx_loomb_cpy_f32, sizeof(ggml_hrx_loomb_cpy_f32)
};

// rows/set_rows_f32.loom
inline constexpr ggml_hrx_loomb ggml_hrx_kernel_set_rows_f32 = {
    "set_rows_f32", ggml_hrx_symbol_set_rows_f32, ggml_hrx_loomb_set_rows_f32, sizeof(ggml_hrx_loomb_set_rows_f32)
};

// matmul/mul_mat.loom
inline constexpr ggml_hrx_loomb ggml_hrx_kernel_mul_mat_vec_xs = {
    "mul_mat_vec_xs", ggml_hrx_symbol_mul_mat_vec_xs, ggml_hrx_loomb_mul_mat, sizeof(ggml_hrx_loomb_mul_mat)
};

// matmul/mul_mat.loom
inline constexpr ggml_hrx_loomb ggml_hrx_kernel_mul_mat_tiled = {
    "mul_mat_tiled", ggml_hrx_symbol_mul_mat_tiled, ggml_hrx_loomb_mul_mat, sizeof(ggml_hrx_loomb_mul_mat)
};

// matmul/mul_mat_wmma.loom
inline constexpr ggml_hrx_loomb ggml_hrx_kernel_mul_mat_wmma = {
    "mul_mat_wmma", ggml_hrx_symbol_mul_mat_wmma, ggml_hrx_loomb_mul_mat_wmma, sizeof(ggml_hrx_loomb_mul_mat_wmma)
};

// The target records of each device architecture: @ggml_wave32, @ggml_wave64, @ggml_gfx11 and @ggml_gfx12.
// The names are in ggml_hrx_kernel_targets in kernels/kernels.cmake.
inline constexpr ggml_hrx_loomb ggml_hrx_targets[] = {
    { "gfx1100", nullptr, ggml_hrx_target_gfx1100, sizeof(ggml_hrx_target_gfx1100) },
    { "gfx1101", nullptr, ggml_hrx_target_gfx1101, sizeof(ggml_hrx_target_gfx1101) },
    { "gfx1102", nullptr, ggml_hrx_target_gfx1102, sizeof(ggml_hrx_target_gfx1102) },
    { "gfx1103", nullptr, ggml_hrx_target_gfx1103, sizeof(ggml_hrx_target_gfx1103) },
    { "gfx1150", nullptr, ggml_hrx_target_gfx1150, sizeof(ggml_hrx_target_gfx1150) },
    { "gfx1151", nullptr, ggml_hrx_target_gfx1151, sizeof(ggml_hrx_target_gfx1151) },
    { "gfx1152", nullptr, ggml_hrx_target_gfx1152, sizeof(ggml_hrx_target_gfx1152) },
    { "gfx1200", nullptr, ggml_hrx_target_gfx1200, sizeof(ggml_hrx_target_gfx1200) },
    { "gfx1201", nullptr, ggml_hrx_target_gfx1201, sizeof(ggml_hrx_target_gfx1201) },
};

// Returns nullptr if there is no target file for the kernel target.
inline const ggml_hrx_loomb * ggml_hrx_find_target(const char * kernel_target) {
    for (const ggml_hrx_loomb & target : ggml_hrx_targets) {
        if (std::strcmp(target.name, kernel_target) == 0) {
            return &target;
        }
    }
    return nullptr;
}
