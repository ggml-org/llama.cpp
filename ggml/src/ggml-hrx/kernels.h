#pragma once

#include "ggml-hrx-ops.h"
#include "kernels.generated.h"

#include <cstring>
#include <functional>
#include <initializer_list>
#include <vector>

// kernels.generated.h contains a string constant for each kernel.def in the listed
// Loom kernel sources. For example, ggml_hrx_symbol_set_rows_f32 holds "ggml_set_rows_f32".
// loomb.cmake reads the kernel.def names from the .loom files to generate these constants.
//
// The build also runs loom-link once per distinct kernel or library source to produce
// its .loomb bytecode. loomb.cmake embeds each file as a byte array in the same header
// and generates ggml_hrx_loomb_files, a table of relative filenames, byte arrays, and sizes.

namespace ggml_hrx_kernels {

using supports_fn = bool(const ggml_hrx_device_context *, const ggml_tensor *);

struct registry_entry {
    supports_fn *                                                        supports;
    std::function<bool(ggml_backend_hrx_context *, const ggml_tensor *)> compute;
    std::vector<const char *>                                            kernels;
};

// Opcodes with the same handlers and kernels share one entry. The scheduler queries the support predicate,
// and graph execution calls its compute handler using the same opcode lookup.
class registry {
  public:
    registry() {
        register_op({ GGML_OP_FILL },
                    /* compute  */ ggml_hrx_op_fill,
                    /* supports */ ggml_hrx_supports_fill);
        register_op({ GGML_OP_ADD, GGML_OP_SUB, GGML_OP_MUL, GGML_OP_DIV },
                    /* compute  */ ggml_hrx_op_binary,
                    /* supports */ ggml_hrx_supports_binary,
                    /* kernels  */
                    // elementwise/binary_f32.loom
                    ggml_hrx_symbol_binary_f32, ggml_hrx_symbol_binary_f32_rows);
        register_op({ GGML_OP_SCALE },
                    /* compute  */ ggml_hrx_op_scale,
                    /* supports */ ggml_hrx_supports_scale,
                    /* kernels  */
                    // elementwise/unary_f32.loom
                    ggml_hrx_symbol_unary_f32, ggml_hrx_symbol_unary_f32_rows);
        register_op({ GGML_OP_UNARY },
                    /* compute  */ ggml_hrx_op_unary,
                    /* supports */ ggml_hrx_supports_unary,
                    /* kernels  */
                    // elementwise/unary_f32.loom
                    ggml_hrx_symbol_unary_f32, ggml_hrx_symbol_unary_f32_rows);
        register_op({ GGML_OP_GLU },
                    /* compute  */ ggml_hrx_op_glu,
                    /* supports */ ggml_hrx_supports_glu,
                    /* kernels  */
                    // elementwise/swiglu_f32.loom
                    ggml_hrx_symbol_swiglu_f32, ggml_hrx_symbol_swiglu_f32_rows);
        register_op({ GGML_OP_DUP, GGML_OP_CPY, GGML_OP_CONT },
                    /* compute  */ ggml_hrx_op_cpy,
                    /* supports */ ggml_hrx_supports_cpy,
                    /* kernels  */
                    // copy/cpy_f32.loom
                    ggml_hrx_symbol_cpy_f32, ggml_hrx_symbol_cpy_f32_stream);
        register_op({ GGML_OP_CONCAT },
                    /* compute  */ ggml_hrx_op_concat,
                    /* supports */ ggml_hrx_supports_concat,
                    /* kernels  */
                    // copy/concat_f32.loom
                    ggml_hrx_symbol_concat_f32, ggml_hrx_symbol_concat_f32_tiled);
        register_op({ GGML_OP_PAD },
                    /* compute  */ ggml_hrx_op_pad,
                    /* supports */ ggml_hrx_supports_pad,
                    /* kernels  */
                    // copy/pad_f32.loom
                    ggml_hrx_symbol_pad_f32);
        register_op({ GGML_OP_SET_ROWS },
                    /* compute  */ ggml_hrx_op_set_rows,
                    /* supports */ ggml_hrx_supports_set_rows,
                    /* kernels  */
                    // rows/set_rows_f32.loom
                    ggml_hrx_symbol_set_rows_f32);
        register_op({ GGML_OP_GET_ROWS },
                    /* compute  */ ggml_hrx_op_get_rows,
                    /* supports */ ggml_hrx_supports_get_rows,
                    /* kernels  */
                    // rows/get_rows_q4_k.loom
                    ggml_hrx_symbol_get_rows_q4_k,
                    // rows/get_rows_f32.loom
                    ggml_hrx_symbol_get_rows_f32_stream, ggml_hrx_symbol_get_rows_f32_rows, ggml_hrx_symbol_get_rows_f32);
        register_op({ GGML_OP_NORM },
                    /* compute  */ ggml_hrx_op_norm,
                    /* supports */ ggml_hrx_supports_norm,
                    /* kernels  */
                    // norm/norm_f32.loom
                    ggml_hrx_symbol_norm_f32, ggml_hrx_symbol_norm_f32_rows, ggml_hrx_symbol_norm_f32_wg);
        register_op({ GGML_OP_RMS_NORM },
                    /* compute  */ ggml_hrx_op_rms_norm,
                    /* supports */ ggml_hrx_supports_rms_norm,
                    /* kernels  */
                    // norm/rms_norm_f32.loom
                    ggml_hrx_symbol_rms_norm_f32, ggml_hrx_symbol_rms_norm_f32_rows, ggml_hrx_symbol_rms_norm_f32_wg);
        register_op({ GGML_OP_L2_NORM },
                    /* compute  */ ggml_hrx_op_l2_norm,
                    /* supports */ ggml_hrx_supports_l2_norm,
                    /* kernels  */
                    // norm/l2_norm_f32.loom
                    ggml_hrx_symbol_l2_norm_f32);
        register_op({ GGML_OP_ROPE },
                    /* compute  */ ggml_hrx_op_rope,
                    /* supports */ ggml_hrx_supports_rope,
                    /* kernels  */
                    // rope/rope_f32.loom
                    ggml_hrx_symbol_rope_f32);
        register_op({ GGML_OP_SOFT_MAX },
                    /* compute  */ ggml_hrx_op_soft_max,
                    /* supports */ ggml_hrx_supports_soft_max,
                    /* kernels  */
                    // softmax/soft_max_f32.loom
                    ggml_hrx_symbol_soft_max_f32);
        register_op({ GGML_OP_MUL_MAT },
                    /* compute  */ ggml_hrx_op_mul_mat,
                    /* supports */ ggml_hrx_supports_mul_mat,
                    /* kernels  */
                    // matmul/mul_mat.loom
                    ggml_hrx_symbol_mul_mat_vec_xs, ggml_hrx_symbol_mul_mat_tiled,
                    // matmul/mul_mat_wmma.loom
                    ggml_hrx_symbol_mul_mat_wmma,
                    // matmul/mul_mat.loom
                    ggml_hrx_symbol_mul_mat_vec,
                    // matmul/mul_mat_wmma.loom
                    ggml_hrx_symbol_mul_mat_wmma128, ggml_hrx_symbol_mul_mat_wmma256c,
                    // matmul/x_f16.loom
                    ggml_hrx_symbol_x_f16_mul_mat_x_f16);
    }

    bool supports(const ggml_hrx_device_context * dev, const ggml_tensor * node) const {
        const auto & op = (*this)[node->op];
        return op.supports && op.supports(dev, node);
    }

    bool compute(ggml_backend_hrx_context * ctx, const ggml_tensor * node) const {
        const auto & op = (*this)[node->op];
        return op.compute && op.compute(ctx, node);
    }

    const registry_entry & operator[](ggml_op op) const { return entries[entry_index[op]]; }

  private:
    // List symbols in compute parameter order. The docs generator reads this same list
    // to show which kernels each handler can select.
    template <class... Args, class... Kernels>
    void register_op(std::initializer_list<ggml_op> ops,
                     bool (*compute)(ggml_backend_hrx_context *, const ggml_tensor *, Args...),
                     supports_fn * supports,
                     Kernels... kernels) {
        static_assert(sizeof...(Args) == sizeof...(Kernels), "HRX compute kernel count differs from registration");
        const size_t index = entries.size();
        entries.push_back(registry_entry{
            /* .supports = */ supports,
            /* .compute  = */
            [=](ggml_backend_hrx_context * ctx, const ggml_tensor * node) { return compute(ctx, node, kernels...); },
            /* .kernels  = */ { kernels... },
        });
        for (ggml_op op : ops) {
            entry_index[op] = index;
        }
    }

    // Unregistered opcodes index the empty entry at zero.
    std::vector<registry_entry> entries                    = { registry_entry{} };
    size_t                      entry_index[GGML_OP_COUNT] = {};
};

inline const registry & kernels() {
    static const registry ops;
    return ops;
}

} // namespace ggml_hrx_kernels

// The target records of each device architecture: @ggml_wave32, @ggml_wave64, @ggml_gfx11 and @ggml_gfx12.
// The names are in ggml_hrx_kernel_targets in kernels/kernels.cmake.
inline constexpr ggml_hrx_loomb_file ggml_hrx_targets[] = {
    { "gfx1100", ggml_hrx_target_gfx1100, sizeof(ggml_hrx_target_gfx1100) },
    { "gfx1101", ggml_hrx_target_gfx1101, sizeof(ggml_hrx_target_gfx1101) },
    { "gfx1102", ggml_hrx_target_gfx1102, sizeof(ggml_hrx_target_gfx1102) },
    { "gfx1103", ggml_hrx_target_gfx1103, sizeof(ggml_hrx_target_gfx1103) },
    { "gfx1150", ggml_hrx_target_gfx1150, sizeof(ggml_hrx_target_gfx1150) },
    { "gfx1151", ggml_hrx_target_gfx1151, sizeof(ggml_hrx_target_gfx1151) },
    { "gfx1152", ggml_hrx_target_gfx1152, sizeof(ggml_hrx_target_gfx1152) },
    { "gfx1200", ggml_hrx_target_gfx1200, sizeof(ggml_hrx_target_gfx1200) },
    { "gfx1201", ggml_hrx_target_gfx1201, sizeof(ggml_hrx_target_gfx1201) },
};

// Returns nullptr if there is no target file for the kernel target.
inline const ggml_hrx_loomb_file * ggml_hrx_find_target(const char * kernel_target) {
    for (const ggml_hrx_loomb_file & target : ggml_hrx_targets) {
        if (std::strcmp(target.name, kernel_target) == 0) {
            return &target;
        }
    }
    return nullptr;
}
