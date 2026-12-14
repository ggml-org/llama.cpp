#pragma once

#include "qwen35-metal-config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace q35_metal {

struct tensor_slice {
    uint32_t off   = 0;
    uint32_t dtype = Q35M_TYPE_F32;
};

struct layer_weights {
    bool is_gdn = false;

    tensor_slice attn_norm;   // [2560] F32
    tensor_slice post_norm;   // [2560] F32

    // GDN weights
    tensor_slice wqkvz;       // [2560, 12288] Q4_0 (8192 qkv || 4096 z)
    tensor_slice wab;         // [2560, 64]    Q8_0 (32 alpha || 32 beta)
    tensor_slice ssm_conv1d;  // [4, 8192]     F32
    tensor_slice ssm_a;       // [32]          F32
    tensor_slice ssm_dt;      // [32]          F32
    tensor_slice ssm_norm;    // [128]         F32
    tensor_slice ssm_out;     // [4096, 2560]  Q8_0

    // Full-Attn weights
    tensor_slice wqkvg;       // [2560, 10240] Q4_0 (8192 q+gate || 1024 k || 1024 v)
    tensor_slice attn_q_norm; // [256]         F32
    tensor_slice attn_k_norm; // [256]         F32
    tensor_slice wo;          // [4096, 2560]  Q4_0

    // FFN weights
    tensor_slice wgate_up;    // [2560, 18432] Q4_0 (9216 gate || 9216 up)
    tensor_slice wdown;       // [9216, 2560]  Q4_0 or Q4_1
};

struct model_weights {
#ifdef __OBJC__
    id<MTLDevice> device     = nil;
    id<MTLBuffer> embd_buf   = nil; // token_embd (+ output if untied)
    id<MTLBuffer> layers_buf = nil; // all 32 layers + output_norm
#else
    void * device     = nullptr;
    void * embd_buf   = nullptr;
    void * layers_buf = nullptr;
#endif
    size_t embd_bytes   = 0;
    size_t layers_bytes = 0;

    tensor_slice tok_embd;    // in embd_buf
    tensor_slice output;      // in embd_buf (tied to tok_embd if untied absent)
    tensor_slice output_norm; // in layers_buf

    layer_weights layers[Q35M_N_LAYER];
};

bool load_qwen35_4b_metal_weights(
        const std::string              & path_model,
        const std::vector<std::string> & splits,
        bool                             no_alloc,
        model_weights                  & out,
        std::string                    & err);

void free_qwen35_4b_metal_weights(model_weights & w);

} // namespace q35_metal
