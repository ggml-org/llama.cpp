#include "common.h"
#include "dequantize.h"
#include "fa_vec_common.metal"

#define FA_TYPES \
    half, \
    half, \
    half, \
    float, \
    float, \
    float

#define FA_TYPES_F32 \
    half, \
    float, \
    float, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext_vec<FA_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;

template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk32_dv32")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  32, 32, 4>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk64_dv64")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  64, 64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk96_dv96")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  96, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk96_dv64")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  96, 64, 4>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk128_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk128_dv96")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  128, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk192_dv192")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk192_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk256_dv256")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk320_dv256")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  320, 256, 2>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk512_dv512")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  512, 512, 1>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk576_dv512")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  576, 512, 2>;
#undef FA_TYPES
#undef FA_TYPES_F32
