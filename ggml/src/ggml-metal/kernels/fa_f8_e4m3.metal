#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

#define FA_TYPES_BF \
    bfloat, \
    bfloat, \
    bfloat, \
    float,  \
    float,  \
    half

#define FA_TYPES_F32 \
    half,  \
    float, \
    float, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk32_dv32"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  32,  32>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk64_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  64,  64>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk96_dv96"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  96,  96>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk96_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  96,  64>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk128_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  128, 128>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk128_dv96" )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  128, 96>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk192_dv192")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  192, 192>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk192_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  192, 128>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk256_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  256, 256>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk320_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  320, 256>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk512_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  512, 512>;
template [[host_name("kernel_flash_attn_ext_f8_e4m3_dk576_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_f8_e4m3, 2, dequantize_f8_e4m3,  block_f8_e4m3, 2, dequantize_f8_e4m3,  576, 512>;
#undef FA_TYPES
#undef FA_TYPES_BF
#undef FA_TYPES_F32
