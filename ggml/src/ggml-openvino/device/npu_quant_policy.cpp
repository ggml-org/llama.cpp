#include "npu_quant_policy.h"

#include "ggml-impl.h"
#include "ggml.h"

#include <mutex>
#include <string>

ExtraQuantType ggml_openvino_get_npu_requant_type() {
    const std::string policy = ggml_openvino_getenv_str("GGML_OPENVINO_NPU_REQUANT_POLICY", "group-128");
    if (policy == "group-128") {
        return ExtraQuantType::Q4_0_128;
    }
    if (policy == "channel-wise") {
        return ExtraQuantType::Q4_0_C;
    }
    if (policy == "int8") {
        return ExtraQuantType::Q8_0_C;
    }
    GGML_ABORT("Unknown GGML_OPENVINO_NPU_REQUANT_POLICY: %s", policy.c_str());
}

std::optional<ExtraQuantType> ggml_openvino_npu_token_embd_requant_type(const ggml_tensor * tensor) {
    // A Q6_K embedding table is stored as q8_0_c by default on the NPU. The int4 layouts only pay off for a tied
    // embedding, where the table is also the lm_head weight and GET_ROWS gathers the packed rows
    // before dequantizing them (see gather_compressed_rows). Q4_K and Q5_K tables default to the channel-wise
    // int8 of ggml_openvino_get_requant_type() and follow this setting only when it is set explicitly
    // (Gemma 4 E2B: a tied Q4_K table is 384 MiB as int8, 198 MiB as q4_0_128).
    // A Q3_K table defaults to q4_0_128, or q4_0_c when a row is not a multiple of 128.
    const bool is_q3_k = tensor->type == GGML_TYPE_Q3_K;
    if (tensor->type != GGML_TYPE_Q6_K && !is_q3_k &&
        !((tensor->type == GGML_TYPE_Q4_K || tensor->type == GGML_TYPE_Q5_K) &&
          ggml_openvino_getenv_str("GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT") != nullptr)) {
        return std::nullopt;
    }
    const std::string quant =
        ggml_openvino_getenv_str("GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT", is_q3_k ? "q4_0_128" : "q8_0_c");
    ExtraQuantType type;
    if (quant == "f16") {
        type = ExtraQuantType::F16;
    } else if (quant == "q8_0_c") {
        type = ExtraQuantType::Q8_0_C;
    } else if (quant == "q4_0_128") {
        type = tensor->ne[0] % 128 == 0 ? ExtraQuantType::Q4_0_128 : ExtraQuantType::Q4_0_C;
    } else if (quant == "q4_0_c") {
        type = ExtraQuantType::Q4_0_C;
    } else {
        GGML_ABORT("Unknown GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT: %s", quant.c_str());
    }
    static std::once_flag logged;
    std::call_once(logged, [&] {
        GGML_LOG_INFO("ggml-openvino: NPU token_embd.weight requant type: %s\n",
                      type == ExtraQuantType::Q4_0_C ? "q4_0_c" : quant.c_str());
    });
    return type;
}

bool ggml_openvino_npu_keeps_q8_0() {
    return ggml_openvino_getenv_str("GGML_OPENVINO_NPU_REQUANT_POLICY") == nullptr ||
           ggml_openvino_get_npu_requant_type() == ExtraQuantType::Q8_0_C;
}

std::optional<ExtraQuantType> ggml_openvino_npu_weight_requant_type(const ggml_tensor * tensor) {
    // The NPU compiler rejects a per-channel quantized weight with fewer than 16 output channels ("Number of scales
    // '16' in per-axis quantized type do not match the quantized dimension size '2'"). Such weights are small
    // classifier heads (a reranker's cls.output), so keep them in f16.
    if (tensor->ne[1] < 16) {
        return ExtraQuantType::F16;
    }
    // Q8_0 weights keep 8 bits (channel-wise) unless a 4-bit policy is set: at 4 bits, embedding models lose the
    // accuracy their Q8_0 files are chosen for.
    if (tensor->type == GGML_TYPE_Q8_0 && ggml_openvino_npu_keeps_q8_0()) {
        return ExtraQuantType::Q8_0_C;
    }
    const ExtraQuantType type = ggml_openvino_get_npu_requant_type();
    // a group must fit within a row
    if (type == ExtraQuantType::Q4_0_128 && tensor->ne[0] % 128 != 0) {
        return ExtraQuantType::Q4_0_C;
    }
    return type;
}
