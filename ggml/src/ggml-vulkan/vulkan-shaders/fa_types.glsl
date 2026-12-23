#if !defined(GGML_FA_TYPES_COMP)
#define GGML_FA_TYPES_COMP

#include "ggml_type_ids.glsl"

// Number of matrix elements per buffer block, derived from the K/V type spec
// constant. F32 is treated as a vec4 "block" of 4 floats. F16 uses block size 1
// and bypasses the dequant path entirely. Quants follow their ggml block sizes.
#define fa_block_elems(ty) (                        \
    (ty) == GGML_TYPE_F32    ? 4u :                 \
    (ty) == GGML_TYPE_F8_E4M3 ? 4u :                \
    (ty) == GGML_TYPE_Q4_0   ? uint(QUANT_K_Q4_0) : \
    (ty) == GGML_TYPE_Q4_1   ? uint(QUANT_K_Q4_1) : \
    (ty) == GGML_TYPE_Q5_0   ? uint(QUANT_K_Q5_0) : \
    (ty) == GGML_TYPE_Q5_1   ? uint(QUANT_K_Q5_1) : \
    (ty) == GGML_TYPE_Q8_0   ? uint(QUANT_K_Q8_0) : \
    (ty) == GGML_TYPE_IQ4_NL ? uint(QUANT_K_IQ4_NL) : 1u)

// QUANT_R_MMQ for FA-eligible K types. Q4_*/Q5_* store two nibbles per byte
// (R==2); Q8_0 stores one byte per element (R==1). Used to derive the number
// of int32s per 32-element block on the MMQ K path: ints_per_block == 8 / R.
#define fa_quant_r_mmq(ty) (                      \
    (ty) == GGML_TYPE_Q4_0 ? uint(QUANT_R_Q4_0) : \
    (ty) == GGML_TYPE_Q4_1 ? uint(QUANT_R_Q4_1) : \
    (ty) == GGML_TYPE_Q5_0 ? uint(QUANT_R_Q5_0) : \
    (ty) == GGML_TYPE_Q5_1 ? uint(QUANT_R_Q5_1) : \
    (ty) == GGML_TYPE_Q8_0 ? uint(QUANT_R_Q8_0) : 1u)

#define fa_type_needs_shmem(ty) ((ty) == GGML_TYPE_IQ4_NL)

#endif // !defined(GGML_FA_TYPES_COMP)
