#pragma once

#include "ggml-hrx-common.h"
#include "kernels.generated.h"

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
