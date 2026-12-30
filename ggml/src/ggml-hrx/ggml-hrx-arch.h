#pragma once

#include "ggml.h"

#include <cstdint>

enum ggml_hrx_matrix_op {
    GGML_HRX_MATRIX_OP_NONE,
    GGML_HRX_MATRIX_OP_WMMA_GFX11,
    GGML_HRX_MATRIX_OP_WMMA_GFX12, // The operand layout is different from gfx11. The WMMA motifs have gfx12 providers.
};

// ggml_mul_mat_vec and ggml_mul_mat_vec_xs.
struct ggml_hrx_mul_mat_vec_tune {
    int64_t max_cols;        // At most 8. More input columns use the tiled kernels.
    int64_t xs_max_k;        // At most 4096. The vec_xs kernel keeps 16 superblocks of activations in registers.
    int64_t xs_wg_per_cu;
    int64_t xs_depth;        // At most 4. Pipeline depth of the vec_xs row passes.
    int64_t rows;            // At most 32. Weight rows of a workgroup, one wave each.
    int64_t read_ahead_cols; // The vec kernel reads ahead only for this many input columns or fewer.
    int64_t vec_depth;       // At most 4. Pipeline depth of the vec kernels.
};

struct ggml_hrx_norm_tune {
    int64_t wg_size;   // Multiple of 64, at most 1024.
    int64_t rows_max;  // Maximum width for packed rows. Zero disables packing.
    int64_t lanes_max; // 16, 32 or 64 lanes per packed row.
};

// Op dispatch values for one architecture.
struct ggml_hrx_tune {
    int nodes_per_submit;   // Nodes between stream flushes.
    int nodes_first_submit; // The interval starts here and doubles up to nodes_per_submit.
    // get_tensor_async copies through mapped host memory instead of hrx_stream_copy_d2h.
    bool mapped_readback;

    // Index: the weight tensor type (src0).
    ggml_hrx_mul_mat_vec_tune mul_mat_vec[GGML_TYPE_COUNT];

    int64_t elementwise_wg_size; // Multiple of 64, at most 1024.
    int64_t l2_norm_wg_size;     // Multiple of 64, at most 1024.
    int64_t concat_tile;         // 16, 32 or 64. Square tile of the transposed concat.
    // At most 16. Workgroup limit for each CU of the grid-stride copy kernel. 0 disables this kernel.
    int64_t stream_wg_per_cu;

    // Prefill matmul: the 128-column tile kernel runs for at least this many input columns.
    int64_t mul_mat_wmma_wide_min_cols;
    // Wide tile with 256 columns and 16 waves.
    int64_t mul_mat_wmma_c256;

    ggml_hrx_norm_tune norm;
    ggml_hrx_norm_tune rms_norm;

    // SOFT_MAX: one workgroup of 64 to 1024 lanes for each row. A lane gets about this many values of a row. 1 or more.
    int64_t soft_max_values_per_lane;
};

struct ggml_hrx_arch {
    const char *          name;        // Architecture that the device reports.
    const char *          loom_target; // Loom AMDGPU target of the kernels.
    bool                  wave32;
    ggml_hrx_matrix_op    matrix_op;
    uint32_t              max_workgroups_x;  // Workgroup count limit in x.
    uint32_t              max_workgroups_yz; // Workgroup count limit in y and z.
    const ggml_hrx_tune * tune;
};

// Returns nullptr if the backend does not support the architecture.
const ggml_hrx_arch * ggml_hrx_arch_find(const char * name);
