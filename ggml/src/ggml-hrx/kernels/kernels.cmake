# The Loom files of the HRX backend. The build converts each kernel source and its LIBS to one .loomb file.
# A Loom file with a kernel.def is a kernel source. Each other Loom file must be in the LIBS of a kernel source.
# The build fails if a Loom file is not listed or a listed file does not exist.

ggml_hrx_kernel_source(copy/cpy_f32.loom)

ggml_hrx_kernel_source(rows/set_rows_f32.loom)

ggml_hrx_kernel_source(matmul/mul_mat.loom
    LIBS
        matmul/lib/mm_core.loom
        matmul/lib/mm_vec.loom
        motifs/common.loom
        motifs/q4_0.loom)

ggml_hrx_kernel_source(matmul/mul_mat_wmma.loom
    LIBS
        matmul/lib/mm_core.loom
        matmul/lib/mm_wmma.loom
        motifs/common.loom
        motifs/q4_0.loom
        motifs/wmma.loom)

# The device architectures. Each one gets a .loomb file of its target records. The names must match the loom_target values in ggml-hrx-arch.cpp.
ggml_hrx_kernel_targets(gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1200 gfx1201)
