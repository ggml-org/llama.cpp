# Each source builds into its own .loomb. The device JIT indexes them all together.
set(GGML_HRX_KERNEL_SOURCES
    copy/cpy_f32.loom
    rows/set_rows_f32.loom
    matmul/mul_mat.loom
    matmul/mul_mat_wmma.loom
    copy/concat_f32.loom
    copy/pad_f32.loom
    elementwise/binary_f32.loom
    elementwise/swiglu_f32.loom
    elementwise/unary_f32.loom
    norm/l2_norm_f32.loom
    norm/rms_norm_f32.loom
    rope/rope_f32.loom
    rows/get_rows_f32.loom
    rows/get_rows_q4_k.loom
    softmax/soft_max_f32.loom
    matmul/x_f16.loom
)

set(GGML_HRX_KERNEL_LIBS
    matmul/lib/mm_core.loom
    matmul/lib/mm_vec.loom
    motifs/common.loom
    motifs/q4_0.loom
    matmul/lib/mm_wmma.loom
    motifs/wmma.loom
    motifs/get_rows.loom
    motifs/float.loom
    motifs/kq.loom
    motifs/q6_k.loom
    motifs/q8_0.loom
)

# The device architectures. Each one gets a .loomb file of its target records. The names must match the loom_target values in ggml-hrx-arch.cpp.
ggml_hrx_kernel_targets(gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1200 gfx1201)
