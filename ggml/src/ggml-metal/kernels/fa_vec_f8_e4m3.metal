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

typedef decltype(kernel_flash_attn_ext_vec<FA_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;

template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk32_dv32")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 32, 32, FA_VEC_NE(32, 32)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk64_dv64")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 64, 64, FA_VEC_NE(64, 64)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk96_dv96")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 96, 96, FA_VEC_NE(96, 96)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk96_dv64")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 96, 64, FA_VEC_NE(96, 64)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk128_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 128, 128, FA_VEC_NE(128, 128)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk128_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 128, 96, FA_VEC_NE(128, 96)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk192_dv192")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 192, 192, FA_VEC_NE(192, 192)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk192_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 192, 128, FA_VEC_NE(192, 128)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk256_dv256")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 256, 256, FA_VEC_NE(256, 256)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk320_dv256")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 320, 256, FA_VEC_NE(320, 256)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk512_dv512")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 512, 512, FA_VEC_NE(512, 512)>;
template [[host_name("kernel_flash_attn_ext_vec_f8_e4m3_dk576_dv512")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_f8_e4m3, 8, dequantize_f8_e4m3_t4,  block_f8_e4m3, 8, dequantize_f8_e4m3_t4, 576, 512, FA_VEC_NE(576, 512)>;
#undef FA_TYPES
