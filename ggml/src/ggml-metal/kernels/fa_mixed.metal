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

void dequantize_fa_mixed_k(device const block_fa_mixed_k *, short, thread half4x4 &) {}
void dequantize_fa_mixed_v(device const block_fa_mixed_v *, short, thread half4x4 &) {}

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_mixed_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 32,  32>;
template [[host_name("kernel_flash_attn_ext_mixed_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 40,  40>;
template [[host_name("kernel_flash_attn_ext_mixed_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 48,  48>;
template [[host_name("kernel_flash_attn_ext_mixed_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 64,  64>;
template [[host_name("kernel_flash_attn_ext_mixed_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 72,  72>;
template [[host_name("kernel_flash_attn_ext_mixed_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 80,  80>;
template [[host_name("kernel_flash_attn_ext_mixed_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 96,  96>;
template [[host_name("kernel_flash_attn_ext_mixed_dk96_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 96,  64>;
template [[host_name("kernel_flash_attn_ext_mixed_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 112, 112>;
template [[host_name("kernel_flash_attn_ext_mixed_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 128, 128>;
template [[host_name("kernel_flash_attn_ext_mixed_dk128_dv96" )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 128, 96>;
template [[host_name("kernel_flash_attn_ext_mixed_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 192, 192>;
template [[host_name("kernel_flash_attn_ext_mixed_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 192, 128>;
template [[host_name("kernel_flash_attn_ext_mixed_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 256, 256>;
template [[host_name("kernel_flash_attn_ext_mixed_dk320_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 320, 256>;
template [[host_name("kernel_flash_attn_ext_mixed_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 512, 512>;
template [[host_name("kernel_flash_attn_ext_mixed_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_fa_mixed_k, 1, dequantize_fa_mixed_k, block_fa_mixed_v, 1, dequantize_fa_mixed_v, 576, 512>;

#undef FA_TYPES
